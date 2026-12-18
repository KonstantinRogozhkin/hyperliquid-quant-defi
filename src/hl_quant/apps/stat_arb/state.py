"""Ledger state of the stat-arb paper sleeve: load and sanitize."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from hl_quant.apps.stat_arb.config import StatArbPaperConfig
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.storage.paper_ledger import read_paper_state


def _sanitize_stat_arb_position(raw_pos: dict[str, Any], cfg: StatArbPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["opened_ms"] = max(0, as_int(pos.get("opened_ms"), 0))
    pos["last_accrual_ms"] = max(0, as_int(pos.get("last_accrual_ms"), 0))
    for opt_k in (
        "entry_hurst",
        "entry_adf_tstat",
        "entry_half_life_hours",
        "entry_limit_px_a",
        "entry_limit_px_b",
        "mae_bps",
        "mfe_bps",
        "trailing_stop_bps",
        "partial_realized_gross_pnl_usd",
        "partial_realized_cost_usd",
    ):
        if opt_k in pos:
            pos[opt_k] = opt_finite_float(pos.get(opt_k))
    if "partial_tp_taken" in pos:
        pos["partial_tp_taken"] = bool(pos.get("partial_tp_taken", False))
    float_defaults: dict[str, float] = {
        "sign_a": 1.0,
        "notional_a_usd": cfg.slot_notional_usd,
        "notional_b_usd": cfg.slot_notional_usd,
        "vol_scale": 1.0,
        "entry_spread_vol": 0.0,
        "entry_diff_vol": 0.0,
        "entry_hedge_beta": 1.0,
        "margin_locked_usd": 0.0,
        "last_px_a": 0.0,
        "last_px_b": 0.0,
        "entry_z": 0.0,
        "cum_cost_usd": 0.0,
        "cum_slippage_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_pair_pnl_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "net_pnl_usd": 0.0,
        "hours_held": 0.0,
    }
    for fk, fdef in float_defaults.items():
        if fk in pos:
            pos[fk] = as_float(pos.get(fk), fdef)
    if "cum_price_pnl_usd" not in pos and "cum_pair_pnl_usd" in pos:
        pos["cum_price_pnl_usd"] = round(as_float(pos.get("cum_pair_pnl_usd")) - as_float(pos.get("cum_funding_usd")), 4)
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: StatArbPaperConfig) -> dict[str, Any]:
    st = read_paper_state(state_path)
    if st is not None:
        start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        if start_cap <= 0.0:
            start_cap = cfg.starting_capital_usd
        st["starting_capital_usd"] = start_cap
        st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
        st["free_cash_usd"] = as_float(st.get("free_cash_usd"), st["equity_usd"])
        if st.get("swept_treasury_usd") is None:
            legacy_swept = st.get("swept_to_treasury_usd")
            if legacy_swept is None:
                legacy_swept = st.get("pooled_treasury_usd")
            st["swept_treasury_usd"] = max(0.0, as_float(legacy_swept, 0.0))
        else:
            st["swept_treasury_usd"] = max(0.0, as_float(st.get("swept_treasury_usd"), 0.0))
        st["swept_to_treasury_usd"] = max(0.0, as_float(st.get("swept_to_treasury_usd"), st["swept_treasury_usd"]))
        st["pooled_treasury_usd"] = max(0.0, as_float(st.get("pooled_treasury_usd"), st["swept_treasury_usd"]))
        st.setdefault("in_centralized_treasury", False)
        st.setdefault("capital_pullback_on_signal", False)
        st["capital_pulled_back_usd"] = as_float(st.get("capital_pulled_back_usd"), 0.0)
        st["cum_idle_yield_usd"] = as_float(st.get("cum_idle_yield_usd"), 0.0)
        st["cum_tier0_lending_yield_usd"] = as_float(st.get("cum_tier0_lending_yield_usd"), st["cum_idle_yield_usd"])
        st["reserve_yield_usd"] = as_float(st.get("reserve_yield_usd"), st["cum_idle_yield_usd"])
        st["idle_cash_yield_usd"] = as_float(st.get("idle_cash_yield_usd"), st["cum_idle_yield_usd"])
        st["tier0_reserve_usd"] = max(0.0, as_float(st.get("tier0_reserve_usd"), st["swept_treasury_usd"]))
        st["idle_cash_usd"] = max(0.0, as_float(st.get("idle_cash_usd"), st["free_cash_usd"]))
        st["reserve_apr_pct"] = max(0.0, as_float(st.get("reserve_apr_pct"), as_float(st.get("treasury_lending_apr_pct"), 0.0)))
        raw_positions = st.get("positions")
        st["positions"] = (
            {
                str(pid): _sanitize_stat_arb_position(p_v, cfg)
                for pid, p_v in raw_positions.items()
                if isinstance(p_v, dict)
            }
            if isinstance(raw_positions, dict)
            else {}
        )
        raw_cd = st.get("pair_cooldowns_ms")
        st["pair_cooldowns_ms"] = (
            {
                str(k): as_int(v, 0)
                for k, v in raw_cd.items()
                if as_int(v, 0) > 0
            }
            if isinstance(raw_cd, dict)
            else {}
        )
        st["cum_pair_pnl_usd"] = as_float(st.get("cum_pair_pnl_usd"), 0.0)
        st["cum_funding_usd"] = as_float(st.get("cum_funding_usd"), 0.0)
        st["cum_price_pnl_usd"] = round(
            as_float(st.get("cum_price_pnl_usd"), st["cum_pair_pnl_usd"] - st["cum_funding_usd"]),
            4,
        )
        st["cum_costs_usd"] = as_float(st.get("cum_costs_usd"), 0.0)
        st["cum_slippage_usd"] = as_float(st.get("cum_slippage_usd"), 0.0)
        if "cum_netted_fee_savings_usd" in st:
            st["cum_netted_fee_savings_usd"] = as_float(st.get("cum_netted_fee_savings_usd"), 0.0)
        st["closed_pairs_count"] = as_int(st.get("closed_pairs_count"), 0)
        st["payback_achieved_count"] = as_int(st.get("payback_achieved_count"), 0)
        st["nav_guard_triggers"] = as_int(st.get("nav_guard_triggers"), 0)
        st["last_tick_ms"] = as_int(st.get("last_tick_ms"), 0)
        st["last_clamped_ms"] = as_int(st.get("last_clamped_ms"), 0)
        ng_pend = as_int(st.get("nav_guard_pending_ms"), 0)
        st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
        if st.get("nav_guard_pending_ret_pct") is not None:
            ng_ret = as_float(st.get("nav_guard_pending_ret_pct"), float("nan"))
            st["nav_guard_pending_ret_pct"] = ng_ret if math.isfinite(ng_ret) else None
        if not isinstance(st.get("gate_rejections"), dict):
            st["gate_rejections"] = {}
        if not isinstance(st.get("recent_gate_rejections"), list):
            st["recent_gate_rejections"] = []
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "free_cash_usd": cfg.starting_capital_usd,
        "swept_treasury_usd": 0.0,
        "swept_to_treasury_usd": 0.0,
        "pooled_treasury_usd": 0.0,
        "in_centralized_treasury": False,
        "capital_pullback_on_signal": False,
        "capital_pulled_back_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "reserve_yield_usd": 0.0,
        "idle_cash_yield_usd": 0.0,
        "tier0_reserve_usd": 0.0,
        "idle_cash_usd": cfg.starting_capital_usd,
        "reserve_apr_pct": 0.0,
        "margin_locked_usd": 0.0,
        "positions": {},
        "pair_cooldowns_ms": {},
        "cum_pair_pnl_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_slippage_usd": 0.0,
        "closed_pairs_count": 0,
        "payback_achieved_count": 0,
        "nav_guard_triggers": 0,
        "last_tick_ms": 0,
        "gate_rejections": {},
        "recent_gate_rejections": [],
    }
