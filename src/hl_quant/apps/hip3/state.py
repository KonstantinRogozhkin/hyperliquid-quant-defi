"""Ledger state of the HIP-3 paper sleeve: load and sanitize, streaks, protective re-entry blocks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from hl_quant.apps.hip3.config import Hip3PaperConfig
from hl_quant.common.env import soft_persistence_entry_enabled
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.storage.paper_ledger import read_paper_state


def _soft_persistence_env_enabled() -> bool:
    return soft_persistence_entry_enabled()


def _sanitize_streak_val(raw_s: object) -> Any:
    if isinstance(raw_s, dict):
        return {
            "n": max(0, as_int(raw_s.get("n"), 0)),
            "first_ms": max(0, as_int(raw_s.get("first_ms"), 0)),
            "last_inc_ms": max(0, as_int(raw_s.get("last_inc_ms"), 0)),
        }
    return max(0, as_int(raw_s, 0))


PROTECTIVE_EXIT_REASONS = frozenset({"basis_blowout", "oracle_divergence"})


def _active_protective_blocks(raw: Any, now_ms: int) -> dict[str, int]:
    """Base symbols still blocked after a protective exit (``{base: until_ms}``), expired ones dropped."""
    if not isinstance(raw, dict):
        return {}
    return {str(k): as_int(v, 0) for k, v in raw.items() if as_int(v, 0) > now_ms}


def _advance_basis_widen(pos: dict[str, Any], cfg: Hip3PaperConfig) -> bool:
    """Count consecutive ticks with the mark basis widened past entry; True when the stop fires.

    The pair is short the rich leg, so it loses when ``short - long`` grows. Positions without an
    executed entry basis have no reference and are never stopped here.
    """
    entry_raw = pos.get("entry_exec_basis_bps")
    limit = float(cfg.exit_basis_widen_bps)
    widen = as_float(pos.get("live_mark_basis_bps"), float("nan")) - as_float(entry_raw, float("nan"))
    if entry_raw is None or limit <= 0.0 or not math.isfinite(widen) or widen <= limit:
        pos.pop("basis_widen_ticks", None)
        return False
    ticks = max(0, as_int(pos.get("basis_widen_ticks"), 0)) + 1
    pos["basis_widen_ticks"] = ticks
    return widen > limit * max(1.0, float(cfg.extreme_basis_widen_mult)) or ticks >= max(1, int(cfg.basis_widen_confirm_ticks))


def _sanitize_hip3_position(raw_pos: dict[str, Any], cfg: Hip3PaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["opened_ms"] = max(0, as_int(pos.get("opened_ms"), 0))
    pos["last_accrual_ms"] = max(0, as_int(pos.get("last_accrual_ms"), 0))
    pos["clean_streak"] = max(0, as_int(pos.get("clean_streak"), 0))
    pos["missing_quote_ticks"] = max(0, as_int(pos.get("missing_quote_ticks"), 0))
    for streak_k in ("missing_streak", "oracle_div_streak", "hard_flip_streak", "ewma_exit_streak", "low_apr_streak"):
        if streak_k in pos:
            pos[streak_k] = _sanitize_streak_val(pos.get(streak_k))
    for opt_k in ("limit_px", "entry_short_limit_px", "entry_long_limit_px", "entry_alo_fill_prob", "mae_bps", "mfe_bps"):
        if opt_k in pos:
            pos[opt_k] = opt_finite_float(pos.get(opt_k))
    float_defaults: dict[str, float] = {
        "leg_notional_usd": cfg.slot_notional_usd,
        "short_qty": 0.0,
        "long_qty": 0.0,
        "short_notional_usd": 0.0,
        "long_notional_usd": 0.0,
        "net_delta_usd": 0.0,
        "margin_locked_usd": 0.0,
        "per_leg_leverage": cfg.per_leg_leverage,
        "hours_held": 0.0,
        "entry_short_px": 0.0,
        "entry_long_px": 0.0,
        "last_short_px": 0.0,
        "last_long_px": 0.0,
        "entry_spread_apr_pct": 0.0,
        "live_spread_apr_pct": 0.0,
        "ewma_spread_apr_pct": 0.0,
        "net_apr_split_margin_pct": 0.0,
        "entry_oracle_div_bps": 0.0,
        "live_oracle_div_bps": 0.0,
        "entry_fee_bps": 0.6,
        "entry_alo_adverse_bps": 0.0,
        "entry_l2_slip_bps": 2.0,
        "entry_exec_basis_bps": 0.0,
        "entry_credited_basis_bps": 0.0,
        "live_mark_basis_bps": 0.0,
        "entry_payback_hours": 0.0,
        "entry_expected_half_life_hours": cfg.default_expected_half_life_hours,
        "entry_hl_to_breakeven_ratio": 0.0,
        "entry_cost_usd": 0.0,
        "cum_cost_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_short_funding_usd": 0.0,
        "cum_long_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "net_pnl_usd": 0.0,
        "est_exit_cost_usd": 0.0,
        "liquidation_net_pnl_usd": 0.0,
        "neg_carry_streak_hours": 0.0,
        "neg_carry_cum_bleed_usd": 0.0,
        "ewma_12h_apr_pct": 0.0,
    }
    for fk, fdef in float_defaults.items():
        if fk in pos:
            pos[fk] = as_float(pos.get(fk), fdef)
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: Hip3PaperConfig) -> dict[str, Any]:
    st = read_paper_state(state_path)
    if st is not None:
        start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        if start_cap <= 0.0:
            start_cap = cfg.starting_capital_usd
        st["starting_capital_usd"] = start_cap
        st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
        if not isinstance(st.get("clean_streaks"), dict):
            st["clean_streaks"] = {}
        raw_ewma = st.get("ewma_apr_by_key")
        st["ewma_apr_by_key"] = (
            {
                str(k): as_float(v, float("nan"))
                for k, v in raw_ewma.items()
                if math.isfinite(as_float(v, float("nan")))
            }
            if isinstance(raw_ewma, dict)
            else {}
        )
        raw_ora_h = st.get("oracle_div_history_by_key")
        st["oracle_div_history_by_key"] = (
            {
                str(k): [as_float(x, float("nan")) for x in v if math.isfinite(as_float(x, float("nan")))]
                for k, v in raw_ora_h.items()
                if isinstance(v, list)
            }
            if isinstance(raw_ora_h, dict)
            else {}
        )
        raw_med_ora = st.get("median_oracle_div_bps_by_key")
        st["median_oracle_div_bps_by_key"] = (
            {
                str(k): as_float(v, float("nan"))
                for k, v in raw_med_ora.items()
                if math.isfinite(as_float(v, float("nan")))
            }
            if isinstance(raw_med_ora, dict)
            else {}
        )
        raw_apr_h = st.get("apr_history_by_key")
        st["apr_history_by_key"] = (
            {
                str(k): [
                    [float(t_f), float(a_f)]
                    for row in v
                    if isinstance(row, (list, tuple)) and len(row) >= 2
                    for t_f, a_f in [(as_float(row[0], float("nan")), as_float(row[1], float("nan")))]
                    if math.isfinite(t_f) and math.isfinite(a_f)
                ]
                for k, v in raw_apr_h.items()
                if isinstance(v, list)
            }
            if isinstance(raw_apr_h, dict)
            else {}
        )
        raw_positions = st.get("positions")
        st["positions"] = (
            {
                str(b): _sanitize_hip3_position(p_v, cfg)
                for b, p_v in raw_positions.items()
                if isinstance(p_v, dict)
            }
            if isinstance(raw_positions, dict)
            else {}
        )
        st["cum_funding_usd"] = as_float(st.get("cum_funding_usd"), 0.0)
        st["cum_basis_mtm_usd"] = as_float(st.get("cum_basis_mtm_usd"), 0.0)
        st["cum_costs_usd"] = as_float(st.get("cum_costs_usd"), 0.0)
        st["closed_pairs_count"] = as_int(st.get("closed_pairs_count"), 0)
        st["payback_achieved_count"] = as_int(st.get("payback_achieved_count"), 0)
        st["nav_guard_triggers"] = as_int(st.get("nav_guard_triggers"), 0)
        st["nav_guard_triggered"] = bool(st.get("nav_guard_triggered", False))
        st["nav_guard_reason"] = str(st.get("nav_guard_reason") or "")
        ng_pend = as_int(st.get("nav_guard_pending_ms"), 0)
        st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
        if st.get("nav_guard_pending_ret_pct") is not None:
            ng_ret = as_float(st.get("nav_guard_pending_ret_pct"), float("nan"))
            st["nav_guard_pending_ret_pct"] = ng_ret if math.isfinite(ng_ret) else None
        st["last_tick_ms"] = as_int(st.get("last_tick_ms"), 0)
        st["last_clamped_ms"] = as_int(st.get("last_clamped_ms"), 0)
        st["last_risk_check_ms"] = as_int(st.get("last_risk_check_ms"), 0)
        if not isinstance(st.get("gate_rejections"), dict):
            st["gate_rejections"] = {}
        if not isinstance(st.get("recent_gate_rejections"), list):
            st["recent_gate_rejections"] = []
        st["last_idle_accrual_ms"] = as_int(st.get("last_idle_accrual_ms"), st["last_tick_ms"])
        st["cum_idle_yield_usd"] = as_float(st.get("cum_idle_yield_usd"), 0.0)
        st["cum_tier0_lending_yield_usd"] = as_float(st.get("cum_tier0_lending_yield_usd"), st["cum_idle_yield_usd"])
        st["free_cash_usd"] = as_float(st.get("free_cash_usd"), st["equity_usd"])
        st["margin_buffer_usd"] = as_float(st.get("margin_buffer_usd"), 0.0)
        st["swept_treasury_usd"] = as_float(st.get("swept_treasury_usd"), 0.0)
        st["swept_to_treasury_usd"] = as_float(st.get("swept_to_treasury_usd"), 0.0)
        st["pooled_treasury_usd"] = as_float(st.get("pooled_treasury_usd"), 0.0)
        st.setdefault("in_centralized_treasury", False)
        st.setdefault("capital_pullback_on_signal", False)
        st["capital_pulled_back_usd"] = as_float(st.get("capital_pulled_back_usd"), 0.0)
        st["treasury_lending_apr_pct"] = as_float(
            st.get("treasury_lending_apr_pct"), float(cfg.idle_cash_lending_apr_pct or 0.0)
        )
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "return_pct": 0.0,
        "margin_locked_usd": 0.0,
        "margin_utilization_pct": 0.0,
        "net_delta_usd": 0.0,
        "free_cash_usd": 0.0,
        "margin_buffer_usd": 0.0,
        "swept_treasury_usd": cfg.starting_capital_usd,
        "swept_to_treasury_usd": cfg.starting_capital_usd,
        "pooled_treasury_usd": cfg.starting_capital_usd,
        "in_centralized_treasury": True,
        "capital_pullback_on_signal": False,
        "capital_pulled_back_usd": 0.0,
        "treasury_lending_apr_pct": float(cfg.idle_cash_lending_apr_pct or 0.0),
        "cum_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "last_tick_ms": 0,
        "last_risk_check_ms": 0,
        "last_clamped_ms": 0,
        "last_idle_accrual_ms": 0,
        "ny_session": "",
        "positions": {},  # base_symbol -> position dict
        "clean_streaks": {},  # "BASE:short_sym->long_sym" -> consecutive clean ticks
        "ewma_apr_by_key": {},  # "BASE:short_sym->long_sym" -> smoothed EWMA spread APR (%)
        "oracle_div_history_by_key": {},  # "BASE:short_sym->long_sym" -> rolling oracle_div_bps list
        "median_oracle_div_bps_by_key": {},  # "BASE:short_sym->long_sym" -> rolling median oracle_div_bps
        "apr_history_by_key": {},  # "BASE:short_sym->long_sym" -> list[[ts_ms, spread_apr_pct]]
        "closed_pairs_count": 0,
        "payback_achieved_count": 0,
        "nav_guard_triggers": 0,
        "nav_guard_triggered": False,
        "nav_guard_reason": "",
        "nav_guard_pending_ms": None,
        "nav_guard_pending_ret_pct": None,
        "gate_rejections": {},
        "recent_gate_rejections": [],
    }


def _resolve_hip3_data_root(state_dir: Path) -> Path:
    parent = state_dir.parent
    if (parent / "hl_hyperevm_defi").exists() or (parent / "hl_hyperevm_yield_stack").exists():
        return parent
    if parent.name == "paper":
        gp = parent.parent
        if (gp / "hl_hyperevm_defi").exists() or (gp / "hl_hyperevm_yield_stack").exists():
            return gp
    return parent


def _load_external_clean_streaks(frontier_summary_path: Path | None) -> dict[str, int]:
    """Read verified zero-flip active clean streaks from ``hl_frontier_history/latest_summary.json``."""
    if frontier_summary_path is None or not frontier_summary_path.is_file():
        return {}
    try:
        raw = json.loads(frontier_summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, int] = {}
    for row in raw.get("hip3_persistence") or []:
        if not isinstance(row, dict):
            continue
        if row.get("active_in_latest_tick") is False:
            continue
        if int(row.get("direction_flips", 0) or 0) > 0:
            continue
        base = str(row.get("base_symbol") or "").upper()
        short_sym = str(row.get("short_symbol") or "")
        long_sym = str(row.get("long_symbol") or "")
        streak = int(row.get("clean_streak", 0) or 0)
        if base and short_sym and long_sym and streak > 0:
            out[f"{base}:{short_sym}->{long_sym}"] = streak
    return out
