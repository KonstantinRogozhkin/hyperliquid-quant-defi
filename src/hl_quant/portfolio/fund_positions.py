"""Positions the fund itself holds: every funded sleeve's book, scaled to the fund's share of it.

``payback.open_positions`` lists the paper books in their own dollars, including books the fund does
not hold. The rows built here (``payback.fund_positions``) are in fund dollars only, so they can be
summed: a book position times ``allocation / book equity``, plus the reserves and Crisis-CTA legs the
fund holds directly. The P&L of a row is what the fund itself earned on it (``portfolio.open_leg_pnl``), not the
book's P&L since it opened the position times today's share.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.domain.positions import PositionSnapshot, position_rows, position_schema, to_snapshot
from hl_quant.domain.strategy_registry import PAPER_SLEEVE_ENGINES, STRATEGY_REGISTRY, engine_of
from hl_quant.portfolio.open_leg_pnl import IDLE_LEG, LegPnl, fund_leg_pnl, fund_lot_pnl, is_resting_order
from hl_quant.portfolio.yield_stack_mix import YieldStackSwitchPolicy, any_cost_measured, lot_return

__all__ = [
    "SleeveBook",
    "build_fund_positions",
    "fill_sleeve_open_pnl",
    "fund_gross_exposure",
    "is_resting_order",
    "yield_stack_rows",
]

_SCALED_KEYS = ("notional_usd", "entry_plus_exit_cost_usd", "carry_per_day_usd")
_USD_KEYS = (*_SCALED_KEYS, "earned_carry_usd", "basis_mtm_usd", "net_pnl_usd")
# The book's free cash in Tier-0; Spot+Perp lists its own row under the same name.
_SWEEP_SYMBOL = "Tier-0 Treasury Sweep"
# Engines whose positions are one outright leg per coin; the others hold hedged pairs.
_LEG_ENGINES = frozenset({"xsec", "event", "listing"})
_RESERVE_LABELS: dict[str, tuple[str, str]] = {
    "tier0_lending_reserve": ("Tier-0 Lending Reserve", "Резерв Tier-0 лендинга"),
    "hlp_savings_reserve": ("HLP Savings Reserve", "Резерв HLP"),
    "hyperevm_yield_stack": ("HyperEVM Yield Stack", "HyperEVM Yield Stack"),
    "crisis_cta": ("Crisis CTA", "Защитный CTA"),
}


@dataclass(frozen=True, slots=True)
class SleeveBook:
    """One paper book in its own dollars.

    ``state`` is the book's own file. ``rows`` are ready payback rows (the pair books); a book without them is read
    from ``state`` through the position contract. ``idle_usd`` is its free cash parked in Tier-0.
    """

    equity_usd: float
    rows: Sequence[Mapping[str, Any]] | None = None
    state: Mapping[str, Any] | None = None
    exit_cost_rate: float = 0.0
    idle_usd: float = 0.0
    idle_apr_pct: float = 0.0


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def _labels(sleeve: str) -> tuple[str, str]:
    if sleeve in _RESERVE_LABELS:
        return _RESERVE_LABELS[sleeve]
    spec = STRATEGY_REGISTRY.resolve(sleeve)
    name = spec.display_name if spec is not None and spec.display_name else sleeve
    return name, name


def _reserve_row(symbol: str, direction: str, usd: float, apr_pct: float, earned_usd: float | None) -> dict[str, Any]:
    return {
        "category": "reserve",
        "symbol": symbol,
        "direction": direction,
        "side": None,
        "notional_usd": usd,
        "hours_held": None,
        "entry_plus_exit_cost_usd": 0.0,
        "earned_carry_usd": earned_usd,
        "basis_mtm_usd": 0.0,
        "net_pnl_usd": earned_usd,
        "payback_pct": 100.0,
        "carry_payback_pct": 100.0,
        "carry_per_day_usd": usd * apr_pct / 36_500.0,
        "live_apr_pct": round(apr_pct, 2),
        "eta_breakeven_hours": 0.0,
        "status_code": "in_profit",
        "status_en": "Zero-fee lending reserve",
        "status_ru": "Резерв лендинга (0% комиссий)",
    }


def _hours_held(snap: PositionSnapshot, now_ms: int) -> float | None:
    if snap.opened_ms is not None and now_ms > snap.opened_ms:
        return round(max(snap.hours_held or 0.0, (now_ms - snap.opened_ms) / 3_600_000.0), 1)
    return _round(snap.hours_held, 1)


def _book_row(
    sleeve: str,
    raw: Mapping[str, Any],
    snap: PositionSnapshot,
    *,
    exit_cost_rate: float,
    funding_apr_by_coin: Mapping[str, Any],
    now_ms: int,
) -> dict[str, Any]:
    """Payback row (book dollars, no P&L) of a position known only through the position contract."""
    is_leg = engine_of(sleeve) in _LEG_ENGINES
    notional = snap.notional_usd or 0.0
    entry_cost = abs(
        as_float(raw.get("cum_cost_usd"), as_float(raw.get("entry_cost_usd"), as_float(raw.get("entry_fee_usd"))))
    )
    side = snap.side.lower() if is_leg and snap.side else None
    apr = snap.apr_pct
    if apr is None and side is not None and snap.coins:
        coin = snap.coins[0]
        funding = opt_finite_float(
            funding_apr_by_coin.get(coin, funding_apr_by_coin.get(coin.split(":", 1)[-1].upper()))
        )
        # Longs pay positive funding, shorts receive it.
        apr = None if funding is None else (-funding if side == "long" else funding)
    return {
        "category": "leg" if is_leg else "spread",
        "symbol": snap.label,
        "direction": f"{'Long' if side == 'long' else 'Short'} Perp" if side else (snap.side or snap.label),
        "side": side,
        "notional_usd": notional,
        "hours_held": _hours_held(snap, now_ms),
        "entry_plus_exit_cost_usd": entry_cost + notional * exit_cost_rate,
        "payback_pct": None,
        "carry_payback_pct": None,
        "carry_per_day_usd": None if apr is None else notional * apr / 36_500.0,
        "live_apr_pct": _round(apr),
        "eta_breakeven_hours": None,
        "status_code": "recovering",
        "status_en": "Basket leg" if is_leg else "Fixed-rate lock",
        "status_ru": "Нога корзины" if is_leg else "Фиксированная ставка",
    }


def _own_pnl(earned: LegPnl | None) -> dict[str, float | None]:
    """P&L columns of a row from what the fund earned on it; all unknown when that is not known."""
    if earned is None:
        return {"earned_carry_usd": None, "basis_mtm_usd": None, "net_pnl_usd": None}
    return {
        "earned_carry_usd": earned.funding,
        "basis_mtm_usd": earned.net + earned.cost - earned.funding,
        "net_pnl_usd": earned.net,
    }


def _book_rows(
    sleeve: str,
    book: SleeveBook,
    earned: Mapping[str, LegPnl | None],
    *,
    funding_apr_by_coin: Mapping[str, Any],
    now_ms: int,
) -> list[dict[str, Any]]:
    """Rows of one book: sizes in book dollars, P&L already the fund's own."""
    if book.rows is not None:
        keys = {
            str(raw.get("base_symbol") or raw.get("coin") or raw.get("key")): str(raw.get("key"))
            for raw in position_rows(sleeve, book.state)
        }
        out = []
        for row in book.rows:
            reserve = "reserve" in str(row.get("direction") or "").lower()
            key = IDLE_LEG if row.get("symbol") == _SWEEP_SYMBOL else keys.get(str(row.get("symbol")), "")
            out.append({**row, "category": "reserve" if reserve else "spread", "side": None, **_own_pnl(earned.get(key))})
        return out
    schema = position_schema(sleeve)
    out = []
    for raw in position_rows(sleeve, book.state):
        if not isinstance(raw, Mapping) or is_resting_order(raw):
            continue
        snap = to_snapshot(schema, raw)
        if snap is None or (snap.notional_usd or 0.0) < 0.01:
            continue
        row = _book_row(
            sleeve, raw, snap,
            exit_cost_rate=book.exit_cost_rate, funding_apr_by_coin=funding_apr_by_coin, now_ms=now_ms,
        )
        row |= _own_pnl(earned.get(str(raw.get("key"))))
        if as_float(row["net_pnl_usd"]) > 0.0:
            row["status_code"] = "in_profit"
        out.append(row)
    return out


def yield_stack_rows(
    fund_state: Mapping[str, Any],
    alloc_usd: float,
    *,
    stack_apr_pct: float,
    tier0_apr_pct: float,
    exit_cost_bps: float,
    blocked: bool,
    now_ms: int = 0,
) -> list[dict[str, Any]]:
    """One row per lot the stack holds; the part no lot takes earns Tier-0 inside the sleeve.

    Each lot leaves at its own measured cost; ``exit_cost_bps`` is for a stack no lot of which was measured yet.

    A lot's P&L is what the fund earned on it since it bought it (``portfolio.yield_lot_pnl``). It stays unknown for a
    lot the ledger could not date, and for the cash part, which the fund books only inside the sleeve.
    """
    held = {
        str(p): as_float(f)
        for p, f in (fund_state.get("yield_stack_held_mix") or {}).items()
        if as_float(f) > 1e-9
    }
    if not held:
        stack_w = as_float(fund_state.get("yield_stack_weight"))
        by_nav = fund_state.get("yield_stack_protocol_weights") or {}
        held = {str(p): as_float(w) / stack_w for p, w in by_nav.items() if as_float(w) > 1e-9} if stack_w > 0.0 else {}
    lots = fund_state.get("yield_stack_held_lots") or {}

    policy = YieldStackSwitchPolicy()
    measured = any_cost_measured(held, lots)

    def _row(symbol: str, usd: float, apr_pct: float, maturity_ms: Any = None, cost_bps: float = 0.0) -> dict[str, Any]:
        bps = cost_bps if measured else exit_cost_bps
        return {
            **_reserve_row(symbol, "HyperEVM Yield Stack Reserve", usd, 0.0 if blocked else apr_pct, None),
            "entry_plus_exit_cost_usd": usd * max(0.0, bps) / 1e4,
            "basis_mtm_usd": None,
            "payback_pct": None,
            "carry_payback_pct": None,
            "eta_breakeven_hours": None,
            "status_code": "flat",
            "status_en": "Yield Stack lot",
            "status_ru": "Лот Yield Stack",
            "maturity_ms": maturity_ms,
        }

    if not held:
        return [_row("HyperEVM Yield Stack", alloc_usd, stack_apr_pct)]
    rows: list[dict[str, Any]] = []
    for protocol, fraction in held.items():
        raw_lot = lots.get(protocol)
        lot: Mapping[str, Any] = raw_lot if isinstance(raw_lot, Mapping) else {}
        apr = as_float(lot.get("mark_apr_pct"), stack_apr_pct)
        name = str(lot.get("instrument") or protocol)
        row = _row(name, alloc_usd * fraction, apr, lot.get("maturity_ms"), policy.leg_cost_bps(lot))
        opened_ms, earned = fund_lot_pnl(fund_state, protocol, lot)
        row |= _own_pnl(earned)
        if opened_ms is not None and now_ms > opened_ms:
            row["hours_held"] = round((now_ms - opened_ms) / 3_600_000.0, 1)
        if not blocked:
            row["carry_per_day_usd"] = alloc_usd * fraction * lot_return(name, apr, 24.0)  # as the fund accrues it
        if lot.get("asset_px"):
            price = as_float(lot["asset_px"])
            row |= {"asset_px": price, "status_en": f"Stablecoin at ${price:.3f}", "status_ru": f"Стейблкоин по ${price:.3f}"}
        rows.append(row)
    rest_usd = alloc_usd * max(0.0, 1.0 - sum(held.values()))
    if rest_usd >= 1.0:
        rows.append(_row("Tier-0 Lending", rest_usd, tier0_apr_pct))
    return rows


def build_fund_positions(
    sleeves: Iterable[Any],
    *,
    books: Mapping[str, SleeveBook],
    fund_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    fund_state: Mapping[str, Any] | None = None,
    overlay_usd: Mapping[str, Any] | None = None,
    funding_apr_by_coin: Mapping[str, Any] | None = None,
    now_ms: int,
) -> list[dict[str, Any]]:
    """Rows of ``payback.fund_positions``, largest sleeve first.

    ``fund_rows`` are the positions the fund holds directly (reserves, CTA legs), already in fund
    dollars. ``fund_state`` holds the ledger of what the fund earned on each leg; without it that P&L is unknown.
    ``overlay_usd`` is the unfunded Portable Alpha exposure on top of a sleeve's allocation:
    it scales the book's positions but not its idle cash.
    """
    out: list[dict[str, Any]] = []
    allocated: list[tuple[str, float, float]] = []
    for sleeve in sleeves:
        if isinstance(sleeve, Mapping):
            name = str(sleeve.get("name") or "")
            alloc = as_float(sleeve.get("allocation_usd"))
            if alloc > 0.01 or as_float((overlay_usd or {}).get(name)) > 0.01:
                allocated.append((name, max(0.0, alloc), as_float(sleeve.get("actual_weight_pct"))))
    for name, alloc, weight_pct in sorted(allocated, key=lambda item: -item[1]):
        rows: list[dict[str, Any]] = []
        scale = 1.0
        if name in fund_rows:
            rows = [{"side": None, "category": "reserve", **row} for row in fund_rows[name]]
        elif name in books:
            book = books[name]
            equity = max(book.equity_usd, 1.0)
            scale = (alloc + max(0.0, as_float((overlay_usd or {}).get(name)))) / equity
            earned = fund_leg_pnl(fund_state, name, book.state)
            rows = _book_rows(name, book, earned, funding_apr_by_coin=funding_apr_by_coin or {}, now_ms=now_ms)
            for row in rows:
                row_scale = alloc / equity if row["category"] == "reserve" else scale
                row.update({k: None if row.get(k) is None else as_float(row[k]) * row_scale for k in _SCALED_KEYS})
            idle = book.idle_usd * alloc / equity
            if idle >= 1.0:
                yield_usd = earned[IDLE_LEG]
                rows.append(
                    _reserve_row(
                        _SWEEP_SYMBOL, "HyperEVM Lending Reserve", idle, book.idle_apr_pct,
                        None if yield_usd is None else yield_usd.net,
                    )
                )
        label_en, label_ru = _labels(name)
        rows.sort(key=lambda r: (r["category"] == "reserve", -as_float(r.get("notional_usd"))))
        for row in rows:
            out.append(
                {
                    **row,
                    **{k: _round(opt_finite_float(row.get(k))) for k in _USD_KEYS},
                    "strategy_id": name,
                    "strategy_label_en": label_en,
                    "strategy_label_ru": label_ru,
                    "sleeve_weight_pct": round(weight_pct, 2),
                    "sleeve_allocation_usd": round(alloc, 2),
                    "fund_scale": round(scale, 6),
                }
            )
    return out


def fund_gross_exposure(fund_dir: Path) -> float | None:
    """Notional of the market positions a fund portfolio holds through its books, from its last tick; no reserves."""
    return opt_finite_float(dict_or_empty(read_json_safe(fund_dir / "netting_snapshot.json")).get("gross_order_notional_usd"))


def fill_sleeve_open_pnl(
    rows: Iterable[dict[str, Any]],
    fund_state: Mapping[str, Any] | None,
    load_state: Callable[[str], Mapping[str, Any] | None],
) -> float | None:
    """Fill each sleeve row's P&L with what the fund earned on the positions its book holds now; returns the total.

    Reserves and flat books stay ``None``. So does a sleeve with a leg whose P&L is not known (or with no ledger of
    its legs at all), and then the total is unknown too: a part is not the answer.
    """
    known: list[float] = []
    complete = True
    for row in rows:
        row["pnl_usd"] = None
        sleeve = str(row["label"])
        spec = STRATEGY_REGISTRY.find(sleeve)
        path = spec.state_file if spec is not None and spec.engine in PAPER_SLEEVE_ENGINES else None
        if not as_float(row.get("notional_usd")):
            continue
        if path is None:
            complete = complete and spec is None  # a funded CTA or shadow book: held, but not booked per leg
            continue
        legs = [pnl for key, pnl in fund_leg_pnl(fund_state, sleeve, load_state(path)).items() if key != IDLE_LEG]
        if any(pnl is None for pnl in legs):
            complete = False
        elif legs:
            total = sum(pnl.net for pnl in legs if pnl is not None)
            row["pnl_usd"] = _round(total)
            known.append(total)
    return sum(known) if known and complete else None
