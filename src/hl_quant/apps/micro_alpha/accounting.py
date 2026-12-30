"""Pure accounting of the sleeve: locked margin, reserve sweep, summary, drawdown, trimmed Sharpe."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from hl_quant.apps.micro_alpha.config import MicroAlphaPaperConfig
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.autopilot.reserve_yield import reserve_yield_blocked, resolve_live_reserve_benchmark_apr


# Legacy private aliases kept for backward-compatible external access
# (canonical implementations live in ``hl_quant.common``).
_f = as_float


_opt_f = opt_finite_float


def _int_safe(v: object, default: int = 0) -> int:
    if v is None or isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return default
    if isinstance(v, int):
        return v
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    try:
        return int(x)
    except (TypeError, ValueError, OverflowError):
        return default


def _resolve_reserve_sweep_config(
    state_dir: Path, cfg: MicroAlphaPaperConfig, *, now_ms: int, has_open_positions: bool = True
) -> tuple[bool, float]:
    """Resolve Tier-0 idle-cash reserve sweep toggle and live benchmark APR (%), 0 while the reserve guard blocks it."""
    enabled = (
        bool(cfg.reserve_sweep_enabled)
        if cfg.reserve_sweep_enabled is not None
        else ((cfg.idle_cash_lending_apr_pct > 0.0) or (not has_open_positions))
    )
    if not enabled:
        return False, 0.0
    fallback = cfg.idle_cash_lending_apr_pct if cfg.idle_cash_lending_apr_pct > 0.0 else 10.42
    if cfg.use_live_reserve_benchmark:
        parent = state_dir.parent
        eff_root = (
            parent.parent
            if (
                parent.name == "paper"
                and not (parent / "hl_hyperevm_defi").exists()
                and not (parent / "hl_hyperevm_yield_stack").exists()
            )
            else parent
        )
        if reserve_yield_blocked(parent, now_ms):
            return True, 0.0
        tier0_apr = resolve_live_reserve_benchmark_apr(eff_root, default_tier0_apr_pct=fallback)[0]
        return True, round(max(0.0, float(tier0_apr)), 4)
    return True, round(max(0.0, float(fallback)), 4)


def _compute_locked_margin_usd(
    positions: dict[str, dict[str, Any]],
    settlement_positions: dict[str, dict[str, Any]],
    cfg: MicroAlphaPaperConfig,
) -> float:
    """Compute conservative margin locked across open/resting H2 bounce & beta-hedged :00 settlement legs."""
    margin_ratio = max(0.05, min(1.0, as_float(cfg.settlement_margin_ratio, 0.25)))
    bounce_ratio = max(
        0.05,
        min(
            1.0,
            as_float(
                cfg.bounce_margin_ratio if cfg.bounce_margin_ratio is not None else cfg.settlement_margin_ratio,
                margin_ratio,
            ),
        ),
    )
    locked = 0.0
    for pos in positions.values():
        if not isinstance(pos, dict):
            continue
        status = pos.get("status")
        if status == "open":
            m = as_float(pos.get("margin_locked_usd"), 0.0)
            locked += m if m > 0.0 else max(0.0, as_float(pos.get("notional_usd"))) * bounce_ratio
        elif status == "resting_alo":
            m = as_float(pos.get("margin_locked_usd"), 0.0)
            if m > 0.0:
                locked += m
    for spos in settlement_positions.values():
        if not isinstance(spos, dict):
            continue
        m = as_float(spos.get("margin_locked_usd"), 0.0)
        if m > 0.0:
            locked += m
        else:
            ntl = max(0.0, as_float(spos.get("notional_usd")))
            h_ntl = max(0.0, as_float(spos.get("hedge_notional_usd"))) if bool(spos.get("beta_hedged", False)) else 0.0
            locked += (ntl + h_ntl) * margin_ratio
    return round(locked, 4)


def compute_sharpe_ex_outliers(returns_bps: list[float]) -> float:
    """Compute per-trade Sharpe ratio after trimming top/bottom 5% outlier trades."""
    vals = sorted(float(x) for x in returns_bps if opt_finite_float(x) is not None)
    if len(vals) < 5:
        return 0.0
    k = max(1, int(len(vals) * 0.05))
    trimmed = vals[k : len(vals) - k]
    if len(trimmed) < 3:
        return 0.0
    mean_r = sum(trimmed) / len(trimmed)
    var_r = sum((x - mean_r) ** 2 for x in trimmed) / (len(trimmed) - 1)
    std_r = math.sqrt(var_r)
    if not math.isfinite(std_r) or std_r <= 1e-9:
        return 0.0
    res = mean_r / std_r
    return round(res, 4) if math.isfinite(res) else 0.0


def build_summary(state: dict[str, Any]) -> dict[str, Any]:
    """Build the standardized Autopilot/API/metrics summary dict."""
    start_cap = max(as_float(state.get("starting_capital_usd"), 1.0), 1e-9)
    equity = as_float(state.get("equity_usd"), start_cap)
    net_pnl = equity - start_cap
    ret_pct = (net_pnl / start_cap) * 100.0
    raw_pos = state.get("positions")
    positions = raw_pos if isinstance(raw_pos, dict) else {}
    raw_spos = state.get("settlement_positions")
    settlement_positions = raw_spos if isinstance(raw_spos, dict) else {}
    open_filled = [p for p in positions.values() if isinstance(p, dict) and p.get("status") == "open"]
    gross_notional = sum(max(0.0, as_float(p.get("notional_usd"))) for p in open_filled) + sum(
        max(0.0, as_float(p.get("notional_usd"))) for p in settlement_positions.values() if isinstance(p, dict)
    )
    leverage = gross_notional / max(equity, 1.0)
    idle_yield = max(0.0, as_float(state.get("cum_idle_yield_usd"), as_float(state.get("reserve_yield_usd"), 0.0)))
    closed_cnt = max(
        0,
        _int_safe(
            state.get("closed_trades_count"),
            _int_safe(state.get("settlement_trades_count"), 0) + _int_safe(state.get("bounce_trades_count"), 0),
        ),
    )
    raw_rets = state.get("closed_trade_returns_bps")
    clean_rets = (
        [float(x) for x in raw_rets if opt_finite_float(x) is not None]
        if isinstance(raw_rets, list)
        else []
    )
    sharpe_ex = as_float(
        state.get("sharpe_ex_outliers"),
        compute_sharpe_ex_outliers(clean_rets),
    )
    return {
        "equity_usd": round(equity, 4),
        "starting_capital_usd": round(start_cap, 4),
        "return_pct": round(ret_pct, 4),
        "net_pnl_usd": round(net_pnl, 4),
        "funding_pnl_usd": round(as_float(state.get("cum_funding_usd")), 4),
        "settlement_price_pnl_usd": round(as_float(state.get("cum_settlement_price_pnl_usd")), 4),
        "bounce_pnl_usd": round(as_float(state.get("cum_bounce_pnl_usd")), 4),
        "settlement_capture_usd": round(as_float(state.get("cum_settlement_capture_usd")), 4),
        "hedge_pnl_usd": round(as_float(state.get("cum_hedge_pnl_usd")), 4),
        "avg_unhedged_beta_usd": round(max(0.0, as_float(state.get("avg_unhedged_beta_usd"), 0.0)), 4),
        "costs_usd": round(as_float(state.get("cum_costs_usd")), 4),
        "idle_cash_usd": round(max(0.0, as_float(state.get("idle_cash_usd"), equity)), 2),
        "reserve_yield_usd": round(idle_yield, 4),
        "idle_cash_yield_usd": round(idle_yield, 4),
        "reserve_apr_pct": round(max(0.0, as_float(state.get("reserve_apr_pct"), as_float(state.get("treasury_lending_apr_pct"), 0.0))), 2),
        "reserve_sweep_enabled": bool(state.get("reserve_sweep_enabled", False)),
        "open_positions": len(positions) + len(settlement_positions),
        "leverage": round(leverage, 4),
        "max_dd_pct": round(as_float(state.get("max_dd_pct")), 4),
        "current_dd_pct": round(as_float(state.get("current_dd_pct")), 4),
        "share_price": round(equity / start_cap, 6),
        "nav_guard_active": bool(state.get("nav_guard_triggered", False)),
        "closed_trades_count": closed_cnt,
        "sharpe_ex_outliers": round(sharpe_ex, 4),
    }


def _update_dd_and_leverage(state: dict[str, Any]) -> None:
    raw_pos = state.get("positions")
    positions = raw_pos if isinstance(raw_pos, dict) else {}
    raw_spos = state.get("settlement_positions")
    settlement_positions = raw_spos if isinstance(raw_spos, dict) else {}
    equity = as_float(state.get("equity_usd"), 0.0)
    gross_notional = sum(
        max(0.0, as_float(p.get("notional_usd"))) for p in positions.values() if isinstance(p, dict) and p.get("status") == "open"
    ) + sum(max(0.0, as_float(p.get("notional_usd"))) for p in settlement_positions.values() if isinstance(p, dict))
    state["gross_notional_usd"] = round(gross_notional, 2)
    state["gross_leverage"] = round(gross_notional / max(equity, 1.0), 4)

    hwm = max(as_float(state.get("hwm_equity_usd"), equity), equity)
    state["hwm_equity_usd"] = round(hwm, 4)
    cur_dd = max(0.0, (hwm - equity) / hwm * 100.0) if hwm > 0.0 else 0.0
    state["current_dd_pct"] = round(cur_dd, 4)
    state["max_dd_pct"] = round(max(as_float(state.get("max_dd_pct")), cur_dd), 4)
