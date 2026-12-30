"""Idle cash of a paper book parked in Tier-0 lending: its accrual over a tick and the sweep written to the state.

Pure math: the caller resolves the lending rate and the reserve guard (``hl_quant.autopilot.reserve_yield``) and passes the
tick time.
"""

from __future__ import annotations

from typing import Any

from hl_quant.common.num import lenient_float as _sf


def idle_cash_reserve_accrual(
    state: dict[str, Any],
    *,
    now_ms: int,
    locked_capital_usd: float,
    equity_usd: float,
    reserve_apr_pct: float,
    has_open_positions: bool = False,
    margin_buffer_share: float = 0.05,
    dt_cap_hours: float = 24.0,
    prev_tick_ms: int | None = None,
    enabled: bool = True,
) -> dict[str, Any]:
    """Tier-0 yield the book's idle cash earned since its last accrual, at a resolved ``reserve_apr_pct``.

    Idempotent: never accrues twice when ``now_ms <= last_idle_accrual_ms``. The state is only read;
    :func:`apply_idle_cash_reserve_sweep_to_state` books the result.
    """
    last_ms = int(_sf(state.get("last_idle_accrual_ms"), 0.0))
    cap_h = max(0.0, _sf(dt_cap_hours, 24.0))
    if last_ms > 0:
        dt_hours = 0.0 if now_ms <= last_ms else min(cap_h, (now_ms - last_ms) / 3_600_000.0)
    elif prev_tick_ms is not None and prev_tick_ms > 0 and now_ms > prev_tick_ms:
        dt_hours = min(cap_h, (now_ms - prev_tick_ms) / 3_600_000.0)
    else:
        dt_hours = 0.0

    eq = max(0.0, _sf(equity_usd, 0.0))
    locked = max(0.0, _sf(locked_capital_usd, 0.0))
    unallocated = max(0.0, eq - locked)
    buf_share = min(0.10, max(0.0, _sf(margin_buffer_share, 0.05)))
    buf_usd = 0.0 if not has_open_positions else min(unallocated, eq * buf_share)
    computed_swept = max(0.0, unallocated - buf_usd) if (enabled and reserve_apr_pct > 0.0) else 0.0
    prev_swept_raw = state.get("swept_treasury_usd")
    prev_swept = max(0.0, _sf(prev_swept_raw, 0.0)) if prev_swept_raw is not None else -1.0

    if enabled and reserve_apr_pct > 0.0:
        if prev_swept > 0.0:
            accrual_base = min(prev_swept, unallocated) if unallocated > 0.0 else 0.0
        else:
            accrual_base = computed_swept
        tick_yield = accrual_base * (reserve_apr_pct / 100.0) * (dt_hours / 8_760.0) if dt_hours > 0.0 else 0.0
    else:
        accrual_base = 0.0
        tick_yield = 0.0

    return {
        "reserve_apr_pct": round(reserve_apr_pct, 4),
        "dt_hours": round(dt_hours, 6),
        "accrual_base_usd": round(accrual_base, 4),
        "tick_reserve_yield_usd": round(tick_yield, 6),
        "prev_swept_usd": round(max(0.0, prev_swept), 4) if prev_swept >= 0.0 else 0.0,
        "last_idle_accrual_ms": last_ms,
    }


def apply_idle_cash_reserve_sweep_to_state(
    state: dict[str, Any],
    *,
    now_ms: int,
    locked_capital_usd: float,
    equity_usd: float,
    reserve_apr_pct: float,
    tick_reserve_yield_usd: float,
    has_open_positions: bool,
    margin_buffer_share: float = 0.05,
    prev_swept_usd: float = 0.0,
    prev_last_idle_ms: int = 0,
    signal_triggered: bool = False,
    nav_guard_triggered: bool = False,
    enabled: bool = True,
) -> dict[str, Any]:
    """Persist standardized Tier-0 idle-cash sweep & reserve yield telemetry onto a sleeve state."""
    eq = max(0.0, _sf(equity_usd, 0.0))
    locked = max(0.0, _sf(locked_capital_usd, 0.0))
    unallocated = max(0.0, eq - locked)
    eff_apr = max(0.0, _sf(reserve_apr_pct, 0.0)) if enabled else 0.0
    buf_share = min(0.10, max(0.0, _sf(margin_buffer_share, 0.05)))
    if enabled:
        buf_usd = 0.0 if not has_open_positions else min(unallocated, eq * buf_share)
        swept_usd = max(0.0, unallocated - buf_usd)
        free_cash_usd = buf_usd
    else:
        buf_usd = 0.0
        swept_usd = 0.0
        free_cash_usd = unallocated

    prev_sw = max(0.0, _sf(prev_swept_usd, 0.0))
    pulled_back = max(0.0, prev_sw - swept_usd) if (enabled and prev_sw > swept_usd) else 0.0
    in_treasury = bool(enabled and (not has_open_positions) and swept_usd > 0.0)
    eff_tick_yield = 0.0 if nav_guard_triggered else max(0.0, _sf(tick_reserve_yield_usd, 0.0))

    prev_cum = max(
        0.0,
        _sf(state.get("cum_idle_yield_usd"), _sf(state.get("reserve_yield_usd"), 0.0)),
    )
    new_cum = round(prev_cum + eff_tick_yield, 4)

    state["idle_cash_usd"] = round(swept_usd if enabled else unallocated, 4)
    state["free_cash_usd"] = round(free_cash_usd, 4)
    state["margin_buffer_usd"] = round(buf_usd, 4)
    state["swept_treasury_usd"] = round(swept_usd, 4)
    state["swept_to_treasury_usd"] = round(swept_usd, 4)
    state["pooled_treasury_usd"] = round(swept_usd, 4)
    state["in_centralized_treasury"] = in_treasury
    state["capital_pullback_on_signal"] = bool(signal_triggered and pulled_back > 0.0)
    state["capital_pulled_back_usd"] = round(pulled_back, 4)
    state["reserve_apr_pct"] = round(eff_apr, 4)
    state["treasury_lending_apr_pct"] = round(eff_apr, 2)
    state["tick_reserve_yield_usd"] = round(eff_tick_yield, 4)
    state["tick_idle_yield_usd"] = round(eff_tick_yield, 4)
    state["reserve_yield_usd"] = new_cum
    state["idle_cash_yield_usd"] = new_cum
    state["cum_idle_yield_usd"] = new_cum
    state["cum_tier0_lending_yield_usd"] = round(
        max(new_cum, _sf(state.get("cum_tier0_lending_yield_usd"), 0.0)), 4
    )
    state["last_idle_accrual_ms"] = int(prev_last_idle_ms) if nav_guard_triggered else int(now_ms)
    return {
        "idle_cash_usd": state["idle_cash_usd"],
        "free_cash_usd": state["free_cash_usd"],
        "swept_treasury_usd": state["swept_treasury_usd"],
        "reserve_apr_pct": state["reserve_apr_pct"],
        "tick_reserve_yield_usd": state["tick_reserve_yield_usd"],
        "reserve_yield_usd": state["reserve_yield_usd"],
    }
