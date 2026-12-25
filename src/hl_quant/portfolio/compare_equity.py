"""Equity basis shared by portfolio tick comparisons and their live overlays."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import opt_finite_float


def _r(value: float | None, digits: int = 2) -> float | None:
    return round(value, digits) if value is not None else None


def is_open_position(row: dict[str, Any], *, pid: str = "") -> bool:
    """Drop empty slots: zero-allocation Autopilot sleeves, flat CTA/MM legs."""
    notional = row.get("notional_usd")
    weight = row.get("weight_pct")
    if pid in {"crisis_cta", "mm_paper_queue"}:
        return notional is not None and abs(notional) >= 0.01
    if notional is not None and abs(notional) >= 0.01:
        return True
    if weight is not None and abs(weight) >= 0.01:
        return True
    return notional is None and weight is None


def cash_balances(
    state: dict[str, Any] | None,
    *,
    equity: float | None,
    open_count: int,
) -> tuple[float | None, float | None, float | None]:
    """Resolve ``(free_cash_usd, idle_cash_usd, swept_treasury_usd)`` cleanly from a book state."""
    if not isinstance(state, dict):
        return None, None, None
    raw_free = opt_finite_float(state.get("free_cash_usd"))
    raw_idle = opt_finite_float(state.get("idle_cash_usd"))
    raw_swept = opt_finite_float(state.get("swept_treasury_usd"))
    swept = max(0.0, raw_swept) if raw_swept is not None else 0.0
    free = max(0.0, raw_free) if raw_free is not None else 0.0
    idle = max(0.0, raw_idle) if raw_idle is not None else 0.0
    if open_count == 0 and equity is not None and equity > 0.0 and free <= 1e-6 and idle <= 1e-6:
        if swept > 1e-6:
            idle = swept
        else:
            free = equity
            idle = equity
    elif raw_free is None and raw_idle is None and raw_swept is None:
        return None, None, None
    return _r(free), _r(idle), _r(swept) if raw_swept is not None else None


def filter_mm_raw_positions(raw_positions: list[Any]) -> list[Any]:
    """Keep only MM queue entries with non-zero inventory or notional exposure (>= $0.01)."""
    return [
        rp
        for rp in raw_positions
        if isinstance(rp, dict)
        and (
            abs(opt_finite_float(rp.get("inventory_usd")) or 0.0) >= 0.01
            or abs(opt_finite_float(rp.get("notional_usd")) or 0.0) >= 0.01
        )
    ]


def build_mm_open_rows(
    raw_positions: list[Any],
    snapshots: list[Any],
    compact_fn: Any,
) -> list[dict[str, Any]]:
    """Build open MM rows preserving non-zero ``inventory_usd`` when schema notional is None."""
    rows: list[dict[str, Any]] = []
    for rp, snap in zip(raw_positions, snapshots, strict=False):
        inv = opt_finite_float(rp.get("inventory_usd"))
        ntl = opt_finite_float(rp.get("notional_usd"))
        eff_ntl = abs(ntl) if (ntl is not None and abs(ntl) >= 0.01) else (abs(inv) if inv is not None else 0.0)
        if eff_ntl < 0.01:
            continue
        row_c = compact_fn(snap)
        row_c["notional_usd"] = _r(eff_ntl)
        if inv is not None:
            row_c["signed_notional_usd"] = _r(inv)
        rows.append(row_c)
    return rows


def cash_fields(
    state: dict[str, Any] | None,
    *,
    equity: float | None,
    gross_equity: float | None,
    is_fund: bool,
    open_count: int,
) -> dict[str, float]:
    """Optional equity/cash keys added to a compare portfolio card."""
    out: dict[str, float] = {}
    if is_fund and gross_equity is not None:
        out["gross_equity_usd"] = round(gross_equity, 2)
    free, idle, swept = cash_balances(state, equity=equity, open_count=open_count)
    if free is not None:
        out["free_cash_usd"] = free
    if idle is not None:
        out["idle_cash_usd"] = idle
    if swept is not None:
        out["swept_treasury_usd"] = swept
    return out


def backfill_capital_base(bases: Sequence[float | None]) -> list[float | None]:
    """Give Testnet audit records written before ``capital_base_usd`` existed the base of the next record that has it.

    Today's total of deposits is not their base: it counts money that came later.
    """
    out = list(bases)
    known: float | None = None
    for i in range(len(out) - 1, -1, -1):
        if out[i] is None:
            out[i] = known
        else:
            known = out[i]
    return out


def testnet_daily_equity(records: list[tuple[int, float, float | None]], start: float) -> dict[str, float]:
    """Last ``(ts_ms, equity, capital base)`` of each UTC day, moved to today's capital: ``start`` plus the P&L so far."""
    records = sorted(records, key=lambda r: r[0])
    out: dict[str, float] = {}
    for (ts_ms, equity, _), base in zip(records, backfill_capital_base([b for _, _, b in records]), strict=True):
        day = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        out[day] = start + (equity - base) if base else equity
    return out


def testnet_net_flow(data_root: Path) -> float | None:
    """Deposits minus withdrawals of the Testnet account."""
    for rel in ("hl_testnet_attribution/attribution.json", "hl_testnet_hwm.json"):
        flow = opt_finite_float(dict_or_empty(read_json_safe(data_root / rel)).get("net_external_flow_usd"))
        if flow is not None:
            return flow
    return None


def cumulative_pnl(
    equity: float | None, net: float | None, start: float | None, return_pct: float | None,
) -> float | None:
    """P&L since inception; without a start it follows from the return, which holds only for a book without flows."""
    basis = net if net is not None else equity
    if basis is not None and start is not None and start > 0:
        return basis - start
    if basis is not None and return_pct is not None and return_pct > -100:
        return basis - basis / (1.0 + return_pct / 100.0)
    return None


def marked_return(
    equity: float | None, net: float | None, return_pct: float | None, delta: float,
) -> float | None:
    basis = net if net is not None else equity
    if not delta or basis is None or basis <= 0 or return_pct is None:
        return return_pct
    return ((1.0 + return_pct / 100.0) * (1.0 + delta / basis) - 1.0) * 100.0


def anchor_virtual_curve(
    dates: list[str],
    gross: list[float],
    net: list[float] | None,
    anchor_fn: Any,
) -> tuple[list[str], list[float], list[float] | None]:
    """Only prepend the synthetic prior-day anchor when fewer than two daily points exist."""
    if len(dates) < 2:
        return anchor_fn(dates, gross, net)
    return dates, gross, net


def tier0_rates(recorded: Iterable[Any], fallback_apr: float) -> list[float]:
    """Tier-0 APR of every tick of a ledger: the recorded one, else the last recorded before it.

    Ticks older than the first record take that first rate, not today's: history must not move with the current rate.
    """
    aprs = [opt_finite_float(v) or 0.0 for v in recorded]
    rate = next((a for a in aprs if a > 0.0), fallback_apr)
    out: list[float] = []
    for apr in aprs:
        rate = apr if apr > 0.0 else rate
        out.append(rate)
    return out


def _share_on_or_before(shares: dict[str, float], days: list[str], day: str) -> float | None:
    best: float | None = None
    for d in days:
        if d > day:
            break
        best = shares[d]
    return best


def tier0_return_between(shares: dict[str, float], start: str, end: str) -> float | None:
    if not shares:
        return None
    days = sorted(shares)
    s0 = _share_on_or_before(shares, days, start)
    if s0 is None:
        s0 = 1.0 if start <= days[0] else None
    s1 = _share_on_or_before(shares, days, end)
    if s0 is None or s1 is None or s0 <= 0.0:
        return None
    return (s1 / s0 - 1.0) * 100.0
