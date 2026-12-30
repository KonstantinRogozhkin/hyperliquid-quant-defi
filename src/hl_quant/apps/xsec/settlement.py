from __future__ import annotations

from pathlib import Path
from typing import Any

from collections.abc import Mapping
from hl_quant.alpha.xsec.config import XSecAlphaConfig, _fmt_iso_utc
from hl_quant.apps.xsec.fills import ExecutionBatch, execute_targets
from hl_quant.apps.xsec.factor_limits import record_fill_exposures
from hl_quant.apps.xsec.state import build_summary
from hl_quant.apps.xsec.stop_validation import record_stop_forward
from hl_quant.common.num import as_float
from hl_quant.portfolio.reserve_sweep import apply_idle_cash_reserve_sweep_to_state
from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts
from hl_quant.portfolio.accounting import TickPnl
from hl_quant.storage.paper_ledger import commit_paper_tick


def apply_xsec_alpha_fills(
    plan: dict[str, Any],
    *,
    fee_override_by_coin: Mapping[str, float | dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Commit planned cross-sectional fills (with optional pre-trade netted cost overrides) and persist ledgers."""
    if plan.get("skipped"):
        return {
            "skipped": True,
            "reason": plan.get("reason", "min_tick_interval"),
            "state": plan["state"],
            "summary": plan["summary"],
            "tick": None,
            "trades": [],
        }

    ts_ms: int = int(plan["ts_ms"])
    state_dir: Path = plan["state_dir"]
    cfg: XSecAlphaConfig = plan["cfg"]
    state: dict[str, Any] = plan["state"]
    positions: dict[str, dict[str, Any]] = plan["positions"]
    ctxs: dict[str, dict[str, Any]] = plan["ctxs"]
    sig_meta: dict[str, Any] = plan["sig_meta"]
    fresh_betas: dict[str, float] = plan.get("fresh_betas") or {}
    exec_planned_targets: dict[str, float] | None = plan["exec_planned_targets"]
    exec_valid_coins: list[str] = plan["exec_valid_coins"]
    did_rebalance: bool = bool(plan["did_rebalance"])
    did_drift_recenter: bool = bool(plan["did_drift_recenter"])
    dd_cur: float = float(plan["dd_cur"])
    dt_hours: float = float(plan["dt_hours"])
    prev_equity: float = float(plan["prev_equity"])
    prev_swept: float = float(plan["prev_swept"])
    prev_last_idle_ms: int = int(plan["prev_last_idle_ms"])
    eff_idle_apr_pct: float = float(plan["eff_idle_apr_pct"])
    tick_price_pnl: float = float(plan["tick_price_pnl"])
    tick_funding_pnl: float = float(plan["tick_funding_pnl"])
    tick_idle_yield_usd: float = float(plan["tick_idle_yield_usd"])
    tick_costs: float = float(plan["tick_costs"])
    rebal_turnover_usd: float = float(plan["rebal_turnover_usd"])
    trade_rows: list[dict[str, Any]] = list(plan["trade_rows"])
    closed_returns_bps: list[float] = list(plan["closed_returns_bps"])
    nav_guard_triggered: bool = bool(plan["nav_guard_triggered"])
    build_sha: str = str(plan["build_sha"])
    cfg_hash: str = str(plan["cfg_hash"])
    stopped_coins: dict[str, float] = dict(plan.get("stopped_coins") or {})
    soft_trimmed_coins: dict[str, dict[str, float]] = dict(plan.get("soft_trimmed_coins") or {})
    stop_neutrality_trimmed_coins: set[str] = set(plan.get("stop_neutrality_trimmed_coins") or ())
    btc_px_now: float = as_float(plan.get("btc_px_now"), as_float((ctxs.get("BTC") or {}).get("mark_px"), 0.0))
    batch = ExecutionBatch(
        ts_ms=ts_ms,
        state_dir=state_dir,
        state=state,
        positions=positions,
        ctxs=ctxs,
        trade_rows=trade_rows,
        cfg=cfg,
        fresh_betas=fresh_betas,
        stopped_coins=stopped_coins,
        dd_cur=dd_cur,
        btc_px_now=btc_px_now,
        closed_returns_bps=closed_returns_bps,
        did_rebalance=did_rebalance,
        did_drift_recenter=did_drift_recenter,
        stop_neutrality_trimmed_coins=stop_neutrality_trimmed_coins,
        soft_trimmed_coins=soft_trimmed_coins,
        sig_meta=sig_meta,
        exec_valid_coins=exec_valid_coins,
        exec_planned_targets=exec_planned_targets,
        build_sha=build_sha,
        cfg_hash=cfg_hash,
    )
    stale = state.get("last_stale_loser_stops") or {}
    stopped = {coin: dict(positions[coin]) for coin in stale.get("coins", {})
               if stale.get("ts_ms") == ts_ms and coin in positions and coin in stopped_coins}
    tick_costs, rebal_turnover_usd = execute_targets(
        tick_costs=tick_costs,
        rebal_turnover_usd=rebal_turnover_usd,
        fee_override_by_coin=fee_override_by_coin,
        batch=batch,
    )

    record_stop_forward(batch, stopped, plan.get("stop_forward_funding") or {}, guarded=nav_guard_triggered)

    # 5. Finalize equity, margin/sweep state, drawdown, and persist atomically
    tick_net_pnl = TickPnl(funding=tick_funding_pnl, mark=tick_price_pnl, reserve_yield=tick_idle_yield_usd).net(
        tick_costs
    )
    final_equity = round(prev_equity + tick_net_pnl, 4)
    state["equity_usd"] = final_equity
    state["hwm_equity_usd"] = round(
        max(as_float(state.get("hwm_equity_usd"), cfg.starting_capital_usd), final_equity), 4
    )
    cur_dd = max(0.0, (state["hwm_equity_usd"] - final_equity) / max(state["hwm_equity_usd"], 1.0) * 100.0)
    state["current_dd_pct"] = round(cur_dd, 4)
    state["max_dd_pct"] = round(max(as_float(state.get("max_dd_pct"), 0.0), cur_dd), 4)
    state["cum_funding_usd"] = round(as_float(state.get("cum_funding_usd")) + tick_funding_pnl, 4)
    state["cum_price_pnl_usd"] = round(as_float(state.get("cum_price_pnl_usd")) + tick_price_pnl, 4)
    state["cum_costs_usd"] = round(as_float(state.get("cum_costs_usd")) + tick_costs, 4)
    state["positions"] = positions
    state["closed_trade_returns_bps"] = closed_returns_bps[-500:]
    state["last_tick_ms"] = ts_ms

    gross_ntl = sum(abs(as_float(p.get("notional_usd"))) for p in positions.values())
    net_dollar = sum(as_float(p.get("signed_notional_usd")) for p in positions.values())
    net_beta_usd = sum(
        as_float(p.get("signed_notional_usd")) * as_float(p.get("btc_beta"), 1.0) for p in positions.values()
    )
    locked_end = gross_ntl / max(cfg.per_leg_margin_leverage, 1.0)
    state["gross_notional_usd"] = round(gross_ntl, 2)
    state["gross_leverage"] = round(gross_ntl / max(final_equity, 1.0), 4)
    state["margin_locked_usd"] = round(locked_end, 2)
    state["net_dollar_exposure_usd"] = round(net_dollar, 2)
    state["net_delta_pct"] = round((net_dollar / max(final_equity, 1.0)) * 100.0, 4)
    state["net_btc_beta"] = round(net_beta_usd / max(final_equity, 1.0), 4)
    state["ex_ante_beta_btc"] = state["net_btc_beta"]
    record_fill_exposures(state, cfg, sig_meta, positions, final_equity)

    apply_idle_cash_reserve_sweep_to_state(
        state,
        now_ms=ts_ms,
        locked_capital_usd=locked_end,
        equity_usd=final_equity,
        reserve_apr_pct=eff_idle_apr_pct,
        tick_reserve_yield_usd=tick_idle_yield_usd,
        has_open_positions=bool(positions),
        margin_buffer_share=cfg.margin_buffer_share,
        prev_swept_usd=prev_swept,
        prev_last_idle_ms=prev_last_idle_ms,
        signal_triggered=did_rebalance,
        nav_guard_triggered=nav_guard_triggered,
    )

    tick_row = {
        "ts_ms": ts_ms,
        "observed_at_utc": _fmt_iso_utc(ts_ms),
        "dt_hours": round(dt_hours, 4),
        "equity_usd": final_equity,
        "open_positions": len(positions),
        "gross_notional_usd": state["gross_notional_usd"],
        "gross_leverage": state["gross_leverage"],
        "margin_locked_usd": state["margin_locked_usd"],
        "net_dollar_exposure_usd": state["net_dollar_exposure_usd"],
        "net_delta_pct": state["net_delta_pct"],
        "net_btc_beta": state["net_btc_beta"],
        "idle_cash_usd": state.get("idle_cash_usd", 0.0),
        "swept_treasury_usd": state.get("swept_treasury_usd", 0.0),
        "tick_price_pnl_usd": round(tick_price_pnl, 4),
        "tick_funding_usd": round(tick_funding_pnl, 4),
        "tick_reserve_yield_usd": round(tick_idle_yield_usd, 6),
        "tick_costs_usd": round(tick_costs, 4),
        "tick_net_pnl_usd": round(tick_net_pnl, 4),
        "did_rebalance": bool(did_rebalance),
        "did_drift_recenter": bool(did_drift_recenter),
        "rebalance_turnover_usd": round(rebal_turnover_usd, 2),
        "nav_guard_triggered": bool(nav_guard_triggered),
        "build_sha": build_sha,
        "config_hash": cfg_hash,
    }
    if "pending_funding" in state:
        tick_row["funding_unconfirmed_count"] = state["funding_unconfirmed_count"]
        tick_row["funding_estimate_pending_usd"] = state["funding_estimate_pending_usd"]
    stamp_strategy_tick_artifacts(
        state,
        trade_rows,
        cfg=cfg,
        build_sha=build_sha,
        ts_ms=ts_ms,
        tick_rows=[tick_row],
    )
    commit_paper_tick(
        state_dir,
        state,
        ticks=[tick_row],
        trades=trade_rows,
        expected_version=plan.get("checkpoint_version"),
        require_nonnegative=True,
    )
    return {
        "skipped": False,
        "state": state,
        "summary": build_summary(state),
        "tick": tick_row,
        "trades": trade_rows,
    }
