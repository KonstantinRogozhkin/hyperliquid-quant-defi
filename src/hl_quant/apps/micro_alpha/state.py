"""Ledger state of the micro-alpha sleeve: load, migrate and sanitize."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from hl_quant.apps.micro_alpha.accounting import _int_safe, build_summary, compute_sharpe_ex_outliers
from hl_quant.apps.micro_alpha.config import MicroAlphaPaperConfig
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.storage.paper_ledger import read_paper_state


def _sanitize_bounce_position(raw_pos: dict[str, Any], cfg: MicroAlphaPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["coin"] = str(pos.get("coin") or "").strip().upper()
    pos["sleeve"] = str(pos.get("sleeve") or "h2_bounce")
    pos["status"] = str(pos.get("status") or "resting_alo")
    pos["side"] = str(pos.get("side") or "long")
    pos["notional_usd"] = max(0.0, as_float(pos.get("notional_usd"), cfg.bounce_slot_notional_usd))
    pos["wall_usd"] = max(0.0, as_float(pos.get("wall_usd"), 0.0))
    pos["wall_dist_pct"] = max(0.0, as_float(pos.get("wall_dist_pct"), 0.0))
    pos["bounce_offset_pct"] = max(0.0, as_float(pos.get("bounce_offset_pct"), 0.0))
    pos["limit_px"] = max(0.0, as_float(pos.get("limit_px"), 0.0))
    pos["tp_px"] = max(0.0, as_float(pos.get("tp_px"), 0.0))
    pos["sl_px"] = max(0.0, as_float(pos.get("sl_px"), 0.0))
    pos["opened_ms"] = max(0, _int_safe(pos.get("opened_ms"), 0))
    pos["hours_held"] = max(0.0, as_float(pos.get("hours_held"), 0.0))
    pos["cum_pnl_usd"] = as_float(pos.get("cum_pnl_usd"), 0.0)
    pos["cum_cost_usd"] = as_float(pos.get("cum_cost_usd"), 0.0)
    pos["net_pnl_usd"] = as_float(pos.get("net_pnl_usd"), pos["cum_pnl_usd"] - pos["cum_cost_usd"])
    if "entry_px" in pos:
        pos["entry_px"] = max(0.0, as_float(pos.get("entry_px"), pos["limit_px"]))
    if "last_px" in pos:
        pos["last_px"] = max(0.0, as_float(pos.get("last_px"), pos.get("entry_px", pos["limit_px"])))
    if "qty" in pos:
        pos["qty"] = max(0.0, as_float(pos.get("qty"), 0.0))
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _sanitize_settlement_position(raw_pos: dict[str, Any], cfg: MicroAlphaPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["coin"] = str(pos.get("coin") or "").strip().upper()
    pos["side"] = str(pos.get("side") or "short")
    pos["notional_usd"] = max(0.0, as_float(pos.get("notional_usd"), cfg.settlement_slot_notional_usd))
    pos["entry_mark_px"] = max(0.0, as_float(pos.get("entry_mark_px"), 0.0))
    pos["funding_hourly_bps"] = as_float(pos.get("funding_hourly_bps"), 0.0)
    pos["opened_ms"] = max(0, _int_safe(pos.get("opened_ms"), 0))
    pos["opened_snap_ms"] = max(0, _int_safe(pos.get("opened_snap_ms"), 0))
    pos["settlement_hour_ms"] = max(0, _int_safe(pos.get("settlement_hour_ms"), 0))
    pos["exit_horizon_min"] = max(1, _int_safe(pos.get("exit_horizon_min"), 5))
    pos["entry_lead_sec"] = max(0, _int_safe(pos.get("entry_lead_sec"), cfg.settlement_entry_lead_sec))
    pos["beta_hedged"] = bool(pos.get("beta_hedged", False))
    if "hedge_coin" in pos:
        pos["hedge_coin"] = str(pos.get("hedge_coin") or cfg.settlement_hedge_coin).strip().upper()
    for hk in (
        "hedge_entry_px",
        "hedge_notional_usd",
        "beta_value",
        "unhedged_beta_usd",
        "entry_fee_usd",
        "margin_locked_usd",
        "vol_scale",
        "adaptive_clip_scale",
    ):
        if hk in pos:
            pos[hk] = max(0.0, as_float(pos.get(hk), 0.0))
    for opt_k in ("residual_vol_18m_bps", "snr", "entry_l2_slip_bps"):
        if opt_k in pos:
            pos[opt_k] = opt_finite_float(pos.get(opt_k))
    if "adaptive_l2_resized" in pos:
        pos["adaptive_l2_resized"] = bool(pos.get("adaptive_l2_resized", False))
    if "hedge_funding_hourly_bps" in pos:
        pos["hedge_funding_hourly_bps"] = as_float(pos.get("hedge_funding_hourly_bps"), 0.0)
    if "opened_lag_sec" in pos and pos.get("opened_lag_sec") is not None:
        pos["opened_lag_sec"] = as_float(pos.get("opened_lag_sec"), 0.0)
    if "entry_funding_apr_pct" in pos:
        pos["entry_funding_apr_pct"] = as_float(pos.get("entry_funding_apr_pct"), 0.0)
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: MicroAlphaPaperConfig) -> dict[str, Any]:
    st = read_paper_state(state_path)
    if st is not None:
        start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        st["starting_capital_usd"] = start_cap if start_cap > 0.0 else cfg.starting_capital_usd
        st["equity_usd"] = as_float(st.get("equity_usd"), st["starting_capital_usd"])
        st["hwm_equity_usd"] = max(st["starting_capital_usd"], as_float(st.get("hwm_equity_usd"), st["equity_usd"]), st["equity_usd"])
        st["max_dd_pct"] = max(0.0, as_float(st.get("max_dd_pct"), 0.0))
        st["current_dd_pct"] = max(0.0, as_float(st.get("current_dd_pct"), 0.0))
        raw_cum_funding, raw_cum_capture = as_float(st.get("cum_funding_usd"), 0.0), as_float(st.get("cum_settlement_capture_usd"), 0.0)
        if "cum_settlement_price_pnl_usd" not in st and "cum_settlement_capture_usd" in st:
            # Idempotent one-time migration of legacy ledgers where cum_funding_usd stored
            # funding + settlement price/hedge PnL while cum_settlement_capture_usd stored pure funding.
            st["cum_funding_usd"] = round(raw_cum_capture, 4)
            st["cum_settlement_price_pnl_usd"] = round(raw_cum_funding - raw_cum_capture, 4)
        else:
            st["cum_funding_usd"] = raw_cum_funding
            st["cum_settlement_price_pnl_usd"] = as_float(st.get("cum_settlement_price_pnl_usd"), 0.0)
        st["cum_settlement_capture_usd"] = raw_cum_capture
        st["cum_hedge_pnl_usd"] = as_float(st.get("cum_hedge_pnl_usd"), 0.0)
        st["cum_bounce_pnl_usd"] = as_float(st.get("cum_bounce_pnl_usd"), 0.0)
        st["cum_costs_usd"] = as_float(st.get("cum_costs_usd"), 0.0)
        st["cum_idle_yield_usd"] = max(0.0, as_float(st.get("cum_idle_yield_usd"), as_float(st.get("reserve_yield_usd"), 0.0)))
        st["cum_tier0_lending_yield_usd"] = max(
            st["cum_idle_yield_usd"], as_float(st.get("cum_tier0_lending_yield_usd"), st["cum_idle_yield_usd"])
        )
        st["reserve_yield_usd"] = round(st["cum_idle_yield_usd"], 4)
        st["idle_cash_yield_usd"] = round(st["cum_idle_yield_usd"], 4)
        st["reserve_apr_pct"] = max(0.0, as_float(st.get("reserve_apr_pct"), as_float(st.get("treasury_lending_apr_pct"), 0.0)))
        st["reserve_sweep_enabled"] = bool(st.get("reserve_sweep_enabled", False))
        st["swept_treasury_usd"] = max(0.0, as_float(st.get("swept_treasury_usd"), as_float(st.get("pooled_treasury_usd"), 0.0)))
        st["pooled_treasury_usd"] = max(0.0, as_float(st.get("pooled_treasury_usd"), st["swept_treasury_usd"]))
        st["idle_cash_usd"] = max(0.0, as_float(st.get("idle_cash_usd"), st["equity_usd"]))
        st["free_cash_usd"] = max(0.0, as_float(st.get("free_cash_usd"), st["idle_cash_usd"]))
        st["margin_locked_usd"] = max(0.0, as_float(st.get("margin_locked_usd"), 0.0))
        st["avg_unhedged_beta_usd"] = max(0.0, as_float(st.get("avg_unhedged_beta_usd"), 0.0))
        st["unhedged_beta_sum_usd"] = max(0.0, as_float(st.get("unhedged_beta_sum_usd"), 0.0))
        st["unhedged_beta_samples"] = max(0, _int_safe(st.get("unhedged_beta_samples"), 0))
        st["last_tick_ms"] = max(0, _int_safe(st.get("last_tick_ms"), 0))
        st["last_idle_accrual_ms"] = max(0, _int_safe(st.get("last_idle_accrual_ms"), st["last_tick_ms"]))
        st["last_clamped_ms"] = max(0, _int_safe(st.get("last_clamped_ms"), 0))
        st["last_trade_ms"] = max(0, _int_safe(st.get("last_trade_ms"), 0))
        st["snapshot_observed_at_ms"] = max(0, _int_safe(st.get("snapshot_observed_at_ms"), 0))
        raw_rets = st.get("closed_trade_returns_bps")
        clean_rets = (
            [float(x) for x in raw_rets if opt_finite_float(x) is not None][-1000:]
            if isinstance(raw_rets, list)
            else []
        )
        st["closed_trade_returns_bps"] = clean_rets
        st["closed_trades_count"] = max(
            0,
            _int_safe(
                st.get("closed_trades_count"),
                _int_safe(st.get("settlement_trades_count"), 0) + _int_safe(st.get("bounce_trades_count"), 0),
            ),
        )
        st["sharpe_ex_outliers"] = as_float(
            st.get("sharpe_ex_outliers"),
            compute_sharpe_ex_outliers(clean_rets),
        )
        raw_positions = st.get("positions")
        if isinstance(raw_positions, dict):
            clean_positions: dict[str, dict[str, Any]] = {}
            for k, v in raw_positions.items():
                if isinstance(v, dict):
                    sp = _sanitize_bounce_position(v, cfg)
                    if not sp["coin"]:
                        sp["coin"] = str(k).strip().upper()
                    clean_positions[str(k)] = sp
            st["positions"] = clean_positions
        else:
            st["positions"] = {}
        raw_settlement = st.get("settlement_positions")
        if isinstance(raw_settlement, dict):
            clean_settlement: dict[str, dict[str, Any]] = {}
            for k, v in raw_settlement.items():
                if isinstance(v, dict):
                    ssp = _sanitize_settlement_position(v, cfg)
                    if not ssp["coin"]:
                        ssp["coin"] = str(k).strip().upper()
                    clean_settlement[str(k)] = ssp
            st["settlement_positions"] = clean_settlement
        else:
            st["settlement_positions"] = {}
        raw_seen = st.get("seen_settlement_keys")
        st["seen_settlement_keys"] = [str(k) for k in raw_seen if isinstance(k, str)] if isinstance(raw_seen, list) else []
        raw_coin_cd = st.get("coin_loss_cooldown_until_ms")
        st["coin_loss_cooldown_until_ms"] = (
            {
                str(k).strip().upper(): _int_safe(v, 0)
                for k, v in raw_coin_cd.items()
                if str(k).strip() and _int_safe(v, 0) > 0
            }
            if isinstance(raw_coin_cd, dict)
            else {}
        )
        st["settlement_trades_count"] = max(0, _int_safe(st.get("settlement_trades_count"), 0))
        st["bounce_trades_count"] = max(0, _int_safe(st.get("bounce_trades_count"), 0))
        st["signals_passed_count"] = max(0, _int_safe(st.get("signals_passed_count"), 0))
        if not isinstance(st.get("gate_rejections"), dict):
            st["gate_rejections"] = {}
        else:
            st["gate_rejections"] = {
                str(gk): max(0, _int_safe(gv, 0)) for gk, gv in st["gate_rejections"].items()
            }
        if not isinstance(st.get("recent_gate_rejections"), list):
            st["recent_gate_rejections"] = []
        st["nav_guard_triggers"] = max(0, _int_safe(st.get("nav_guard_triggers"), 0))
        st["nav_guard_triggered"] = bool(st.get("nav_guard_triggered", False))
        st["nav_guard_reason"] = str(st.get("nav_guard_reason") or "")
        ng_pend = _int_safe(st.get("nav_guard_pending_ms"), 0)
        st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
        st["nav_guard_pending_ret_pct"] = opt_finite_float(st.get("nav_guard_pending_ret_pct"))
        for opt_num_k in ("gross_notional_usd", "gross_leverage"):
            if opt_num_k in st:
                st[opt_num_k] = max(0.0, as_float(st.get(opt_num_k), 0.0))
        if isinstance(st.get("summary"), dict):
            st["summary"] = build_summary(st)
        for k, v in list(st.items()):
            if isinstance(v, float) and not math.isfinite(v):
                st[k] = 0.0
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "hwm_equity_usd": cfg.starting_capital_usd,
        "max_dd_pct": 0.0,
        "current_dd_pct": 0.0,
        "cum_funding_usd": 0.0,
        "cum_settlement_price_pnl_usd": 0.0,
        "cum_settlement_capture_usd": 0.0,
        "cum_hedge_pnl_usd": 0.0,
        "cum_bounce_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "reserve_yield_usd": 0.0,
        "idle_cash_yield_usd": 0.0,
        "reserve_apr_pct": 0.0,
        "reserve_sweep_enabled": False,
        "swept_treasury_usd": 0.0,
        "pooled_treasury_usd": 0.0,
        "idle_cash_usd": cfg.starting_capital_usd,
        "free_cash_usd": cfg.starting_capital_usd,
        "margin_locked_usd": 0.0,
        "avg_unhedged_beta_usd": 0.0,
        "unhedged_beta_sum_usd": 0.0,
        "unhedged_beta_samples": 0,
        "last_tick_ms": 0,
        "last_idle_accrual_ms": 0,
        "last_clamped_ms": 0,
        "last_trade_ms": 0,
        "snapshot_observed_at_ms": 0,
        "positions": {},
        "settlement_positions": {},
        "seen_settlement_keys": [],
        "coin_loss_cooldown_until_ms": {},
        "settlement_trades_count": 0,
        "bounce_trades_count": 0,
        "signals_passed_count": 0,
        "gate_rejections": {},
        "recent_gate_rejections": [],
        "nav_guard_triggers": 0,
        "nav_guard_triggered": False,
        "nav_guard_reason": "",
        "nav_guard_pending_ms": None,
        "nav_guard_pending_ret_pct": None,
    }
