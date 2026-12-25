"""Positions the fund itself holds: every funded sleeve's book, scaled to the fund's share of it.

``payback.open_positions`` lists the paper books in their own dollars, including books the fund does
not hold. The rows built here (``payback.fund_positions``) are in fund dollars only, so they can be
summed: a book position times ``allocation / book equity``, plus the reserves and Crisis-CTA legs the
fund holds directly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.domain.positions import PositionSnapshot, position_rows, position_schema, to_snapshot
from hl_quant.domain.strategy_registry import PAPER_SLEEVE_ENGINES, STRATEGY_REGISTRY, engine_of
from hl_quant.portfolio.yield_stack_mix import YieldStackSwitchPolicy, any_cost_measured, lot_return

__all__ = [
    "SleeveBook",
    "build_fund_positions",
    "fill_sleeve_open_pnl",
    "is_resting_order",
    "open_pnl_share",
    "yield_stack_rows",
]

_USD_KEYS = (
    "notional_usd",
    "entry_plus_exit_cost_usd",
    "earned_carry_usd",
    "basis_mtm_usd",
    "net_pnl_usd",
    "carry_per_day_usd",
)
# Engines whose positions are one outright leg per coin; the others hold hedged pairs.
_LEG_ENGINES = frozenset({"xsec", "event", "listing"})
_RESERVE_LABELS: dict[str, tuple[str, str]] = {
    "tier0_lending_reserve": ("Tier-0 Lending Reserve", "Резерв Tier-0 лендинга"),
    "hlp_savings_reserve": ("HLP Savings Reserve", "Резерв HLP"),
    "hyperevm_yield_stack": ("HyperEVM Yield Stack", "HyperEVM Yield Stack"),
    "crisis_cta": ("Crisis CTA", "Защитный CTA"),
}


def is_resting_order(row: Mapping[str, Any]) -> bool:
    """True for a Micro-Alpha ALO order that has not been filled: a quote, not a position."""
    return str(row.get("status") or "") == "resting_alo"


@dataclass(frozen=True, slots=True)
class SleeveBook:
    """One paper book in its own dollars.

    ``rows`` are ready payback rows (the pair books); a book without them is read from ``state``
    through the position contract. ``idle_usd`` is its free cash parked in Tier-0.
    """

    equity_usd: float
    rows: Sequence[Mapping[str, Any]] | None = None
    state: Mapping[str, Any] | None = None
    exit_cost_rate: float = 0.0
    idle_usd: float = 0.0
    idle_apr_pct: float = 0.0
    idle_yield_usd: float = 0.0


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
    """Payback row (book dollars) of a position known only through the position contract."""
    is_leg = engine_of(sleeve) in _LEG_ENGINES
    notional = snap.notional_usd or 0.0
    entry_cost = abs(
        as_float(raw.get("cum_cost_usd"), as_float(raw.get("entry_cost_usd"), as_float(raw.get("entry_fee_usd"))))
    )
    earned = as_float(raw.get("cum_funding_usd"))
    net = snap.pnl_usd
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
        "earned_carry_usd": earned,
        "basis_mtm_usd": None if net is None else net + entry_cost - earned,
        "net_pnl_usd": net,
        "payback_pct": None,
        "carry_payback_pct": None,
        "carry_per_day_usd": None if apr is None else notional * apr / 36_500.0,
        "live_apr_pct": _round(apr),
        "eta_breakeven_hours": None,
        "status_code": "in_profit" if net is not None and net > 0.0 else "recovering",
        "status_en": "Basket leg" if is_leg else "Fixed-rate lock",
        "status_ru": "Нога корзины" if is_leg else "Фиксированная ставка",
    }


def _book_rows(
    sleeve: str, book: SleeveBook, *, funding_apr_by_coin: Mapping[str, Any], now_ms: int
) -> list[dict[str, Any]]:
    if book.rows is not None:
        return [
            {**row, "category": "reserve" if "reserve" in str(row.get("direction") or "").lower() else "spread", "side": None}
            for row in book.rows
        ]
    schema = position_schema(sleeve)
    out: list[dict[str, Any]] = []
    for raw in position_rows(sleeve, book.state):
        if not isinstance(raw, Mapping) or is_resting_order(raw):
            continue
        snap = to_snapshot(schema, raw)
        if snap is None or (snap.notional_usd or 0.0) < 0.01:
            continue
        out.append(
            _book_row(
                sleeve, raw, snap,
                exit_cost_rate=book.exit_cost_rate, funding_apr_by_coin=funding_apr_by_coin, now_ms=now_ms,
            )
        )
    return out


def yield_stack_rows(
    fund_state: Mapping[str, Any],
    alloc_usd: float,
    *,
    stack_apr_pct: float,
    tier0_apr_pct: float,
    exit_cost_bps: float,
    blocked: bool,
) -> list[dict[str, Any]]:
    """One row per lot the stack holds; the part no lot takes earns Tier-0 inside the sleeve.

    Each lot leaves at its own measured cost; ``exit_cost_bps`` is for a stack no lot of which was measured yet.

    The fund books the stack's P&L per sleeve, not per lot, so a lot's P&L and payback stay unknown.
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
    overlay_usd: Mapping[str, Any] | None = None,
    funding_apr_by_coin: Mapping[str, Any] | None = None,
    now_ms: int,
) -> list[dict[str, Any]]:
    """Rows of ``payback.fund_positions``, largest sleeve first.

    ``fund_rows`` are the positions the fund holds directly (reserves, CTA legs), already in fund
    dollars. ``overlay_usd`` is the unfunded Portable Alpha exposure on top of a sleeve's allocation:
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
            rows = _book_rows(name, book, funding_apr_by_coin=funding_apr_by_coin or {}, now_ms=now_ms)
            for row in rows:
                row_scale = alloc / equity if row["category"] == "reserve" else scale
                row.update({k: None if row.get(k) is None else as_float(row[k]) * row_scale for k in _USD_KEYS})
            idle = book.idle_usd * alloc / equity
            if idle >= 1.0:
                rows.append(
                    _reserve_row(
                        "Tier-0 Treasury Sweep", "HyperEVM Lending Reserve", idle, book.idle_apr_pct,
                        book.idle_yield_usd * alloc / equity,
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


def open_pnl_share(sleeve: str, state: Mapping[str, Any] | None) -> float | None:
    """Net P&L of a book's open positions per dollar of its equity; ``None`` when the book reports none."""
    equity = as_float((state or {}).get("equity_usd"))
    if equity <= 0.0:
        return None
    pnls = [
        snap.pnl_usd
        for raw in position_rows(sleeve, state)
        if isinstance(raw, Mapping)
        and (snap := to_snapshot(position_schema(sleeve), raw)) is not None
        and snap.pnl_usd is not None
        and math.isfinite(snap.pnl_usd)
    ]
    return sum(pnls) / equity if pnls else None


def fill_sleeve_open_pnl(
    rows: Iterable[dict[str, Any]],
    load_state: Callable[[str], Mapping[str, Any] | None],
    shares: dict[str, float | None],
) -> None:
    """Fill each sleeve row's P&L: its book's open positions, scaled to the capital the fund has in it.

    Sleeves without a position book (reserves, the Yield Stack, Crisis-CTA) stay ``None``. ``load_state``
    reads a book's state file; ``shares`` caches the books, which every fund portfolio shares.
    """
    for row in rows:
        sleeve = str(row["label"])
        if sleeve not in shares:
            spec = STRATEGY_REGISTRY.find(sleeve)
            path = spec.state_file if spec is not None and spec.engine in PAPER_SLEEVE_ENGINES else None
            shares[sleeve] = open_pnl_share(sleeve, load_state(path)) if path else None
        share, notional = shares[sleeve], opt_finite_float(row.get("notional_usd"))
        row["pnl_usd"] = _round(share * notional) if share is not None and notional is not None else None
