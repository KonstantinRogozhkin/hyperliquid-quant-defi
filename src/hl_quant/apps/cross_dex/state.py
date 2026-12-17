"""Cross-DEX paper ledger state: load/sanitize, soft-persistence switches, blacklist and slot rotation helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
from typing import Any

from hl_quant.alpha.carry import lifecycle as lc
from hl_quant.apps.cross_dex.config import DEFAULT_TOXIC_BLACKLIST, CrossDexPaperConfig
from hl_quant.common.config_loader import (
    build_eligibility_policy_from_config,
    load_instruments_config,
)
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.hl_payback import resolve_live_reserve_benchmark_apr
from hl_quant.instrument_registry import canonicalize_coin
from hl_quant.storage.paper_ledger import read_paper_state


def _soft_persistence_env_enabled() -> bool:
    return os.environ.get("HL_ENABLE_SOFT_PERSISTENCE_ENTRY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _resolve_soft_persistence_tier0_roe_floor_pct(
    eff_idle_apr_pct: float,
    data_root: Path,
    *,
    fallback_floor_pct: float = 7.0,
) -> float:
    """Return strict Tier-0 ROE floor (%) for soft-persistence starter entries (INV-04 guard)."""
    tier0_apr = float(eff_idle_apr_pct) if eff_idle_apr_pct > 0.0 else 0.0
    if tier0_apr <= 0.0:
        tier0_apr = float(
            resolve_live_reserve_benchmark_apr(
                data_root,
                default_tier0_apr_pct=fallback_floor_pct,
            )[0]
        )
    return max(tier0_apr, float(fallback_floor_pct))


def _sanitize_streak_val(raw_s: object) -> Any:
    if isinstance(raw_s, dict):
        return {
            "n": max(0, as_int(raw_s.get("n"), 0)),
            "first_ms": max(0, as_int(raw_s.get("first_ms"), 0)),
            "last_inc_ms": max(0, as_int(raw_s.get("last_inc_ms"), 0)),
        }
    return max(0, as_int(raw_s, 0))


def _sanitize_cross_dex_position(raw_pos: dict[str, Any], cfg: CrossDexPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["opened_ms"] = max(0, as_int(pos.get("opened_ms"), 0))
    pos["last_accrual_ms"] = max(0, as_int(pos.get("last_accrual_ms"), 0))
    if "other_next_funding_ms" in pos:
        pos["other_next_funding_ms"] = max(0, as_int(pos.get("other_next_funding_ms"), 0))
    pos["persistence_streak"] = max(0, as_int(pos.get("persistence_streak"), 0))
    pos["combo_persistence_streak"] = max(0, as_int(pos.get("combo_persistence_streak"), 0))
    pos["missing_quote_ticks"] = max(0, as_int(pos.get("missing_quote_ticks"), 0))
    for streak_k in ("missing_streak", "hard_flip_streak", "sustained_neg_streak", "ewma_exit_streak", "low_apr_streak", "underwater_roe_streak"):
        if streak_k in pos:
            pos[streak_k] = _sanitize_streak_val(pos.get(streak_k))
    for opt_k in ("limit_px", "entry_hl_limit_px", "entry_other_limit_px", "entry_alo_fill_prob", "mae_bps", "mfe_bps"):
        if opt_k in pos:
            pos[opt_k] = opt_finite_float(pos.get(opt_k))
    float_defaults: dict[str, float] = {
        "hl_sign": -1.0,
        "leg_notional_usd": cfg.slot_notional_usd,
        "hl_qty": 0.0,
        "other_qty": 0.0,
        "hl_notional_usd": cfg.slot_notional_usd,
        "other_notional_usd": cfg.slot_notional_usd,
        "hours_held": 0.0,
        "entry_hl_px": 0.0,
        "entry_other_px": 0.0,
        "last_hl_px": 0.0,
        "last_other_px": 0.0,
        "entry_lt_px": 0.0,
        "last_lt_px": 0.0,
        "entry_spread_apr_pct": 0.0,
        "live_spread_apr_pct": 0.0,
        "ewma_24h_apr_at_entry": 0.0,
        "ewma_spread_apr_pct": 0.0,
        "entry_l2_slip_bps": 0.0,
        "entry_exec_basis_bps": 0.0,
        "entry_book_mid_basis_bps": 0.0,
        "entry_credited_basis_bps": 0.0,
        "live_mark_basis_bps": 0.0,
        "entry_breakeven_hours": 0.0,
        "entry_expected_half_life_hours": cfg.default_expected_half_life_hours,
        "entry_hl_to_breakeven_ratio": 0.0,
        "entry_cost_usd": 0.0,
        "cum_cost_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_hl_funding_usd": 0.0,
        "cum_other_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "net_pnl_usd": 0.0,
        "est_exit_cost_usd": 0.0,
        "liquidation_net_pnl_usd": 0.0,
    }
    for fk, fdef in float_defaults.items():
        if fk in pos:
            pos[fk] = as_float(pos.get(fk), fdef)
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _expired_ttl_blacklist_symbols(now_ms: int | None) -> set[str]:
    """Return symbols in ``toxic_blacklist_meta`` whose review TTL has elapsed and are eligible for graduation."""
    if not now_ms or now_ms <= 0:
        return set()
    try:
        doc = load_instruments_config()
    except Exception:
        return set()
    meta = doc.get("toxic_blacklist_meta")
    if not isinstance(meta, dict):
        return set()
    graduated: set[str] = set()
    for sym, info in meta.items():
        if not isinstance(info, dict):
            continue
        if str(info.get("evidence_status") or "").strip().lower() != "ttl_review_eligible":
            continue
        added_raw = str(info.get("added_at") or "").strip()
        try:
            ttl_days = float(info.get("ttl_days") or 0.0)
        except (TypeError, ValueError):
            continue
        if not added_raw or not math.isfinite(ttl_days) or ttl_days <= 0.0:
            continue
        try:
            added_dt = datetime.fromisoformat(added_raw.replace("Z", "+00:00"))
            if added_dt.tzinfo is None:
                added_dt = added_dt.replace(tzinfo=timezone.utc)
            expiry_ms = int(added_dt.timestamp() * 1000.0 + ttl_days * 86_400_000.0)
        except ValueError:
            continue
        if int(now_ms) >= expiry_ms:
            sym_u = str(sym).strip().upper()
            if sym_u:
                graduated.add(sym_u)
                canon = canonicalize_coin(sym_u)
                if canon:
                    graduated.add(canon.upper())
    return graduated


def _resolve_canonical_blacklist(
    cfg: CrossDexPaperConfig,
    *,
    now_ms: int | None = None,
) -> frozenset[str]:
    """Resolve canonical toxic/illiquid blacklist from ``config/instruments.yaml`` + ``cfg.blacklisted_pairs``."""
    coins: set[str] = set()
    if cfg.enforce_canonical_blacklist:
        try:
            policy = build_eligibility_policy_from_config()
            if policy.blacklist:
                coins.update(str(b).strip().upper() for b in policy.blacklist if str(b).strip())
            else:
                coins.update(DEFAULT_TOXIC_BLACKLIST)
        except Exception:
            coins.update(DEFAULT_TOXIC_BLACKLIST)
        if cfg.respect_blacklist_ttl:
            coins.difference_update(_expired_ttl_blacklist_symbols(now_ms))
    for raw in cfg.blacklisted_pairs:
        s = str(raw or "").strip()
        if not s:
            continue
        coins.add(s.upper())
        if "@" not in s:
            canon = canonicalize_coin(s)
            if canon:
                coins.add(canon.upper())
    return frozenset(coins)


def _is_underwater_rotatable_pos(
    pos_d: dict[str, Any],
    *,
    tier0_apr_pct: float,
    default_slot_usd: float,
    default_lev: float,
    min_hold_h: float,
) -> bool:
    """Return True if an open slot is underwater vs Tier-0 (ROE < Tier-0 or live APR <= Tier-0) and past min hold."""
    if bool(pos_d.get("split_margin_leg_liquidated")):
        return False
    if as_float(pos_d.get("hours_held"), 0.0) < max(0.0, float(min_hold_h)):
        return False
    p_ntl = max(1.0, as_float(pos_d.get("leg_notional_usd"), default_slot_usd))
    p_lev = max(as_float(pos_d.get("per_leg_leverage"), default_lev), 1.0)
    return lc.slot_underwater_vs_tier0(
        carry_apr_pct=as_float(pos_d.get("live_spread_apr_pct"), 0.0),
        notional_usd=p_ntl,
        locked_capital_usd=max(1.0, as_float(pos_d.get("margin_locked_usd"), 2.0 * p_ntl / p_lev)),
        tier0_apr_pct=tier0_apr_pct,
    )


def _rotation_excess_carry_usd(
    item: tuple[str, dict[str, Any], bool], *, cfg: CrossDexPaperConfig, disc: float, idle_apr_frac: float
) -> float:
    """Rotation key of a ``(coin, position, is_underwater)`` slot: lowest excess carry rotates out first."""
    pos_d = item[1]
    p_ntl = max(1.0, float(pos_d.get("leg_notional_usd", cfg.slot_notional_usd) or cfg.slot_notional_usd))
    p_lev = max(float(pos_d.get("per_leg_leverage") or cfg.per_leg_leverage), 1.0)
    return lc.rotation_excess_carry_usd(
        notional_usd=p_ntl,
        carry_apr_pct=float(pos_d.get("live_spread_apr_pct", 0.0) or 0.0),
        carry_discount=disc,
        locked_capital_usd=float(pos_d.get("margin_locked_usd") or (2.0 * p_ntl / p_lev)),
        idle_apr_frac=idle_apr_frac,
    )


def _load_or_init_state(state_path: Path, cfg: CrossDexPaperConfig) -> dict[str, Any]:
    st = read_paper_state(state_path)
    if st is not None:
        start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        if start_cap <= 0.0:
            start_cap = cfg.starting_capital_usd
        st["starting_capital_usd"] = start_cap
        st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
        raw_positions = st.get("positions")
        st["positions"] = (
            {
                str(c): _sanitize_cross_dex_position(p_v, cfg)
                for c, p_v in raw_positions.items()
                if isinstance(p_v, dict)
            }
            if isinstance(raw_positions, dict)
            else {}
        )
        if not isinstance(st.get("spread_streaks"), dict):
            st["spread_streaks"] = {}
        if not isinstance(st.get("combo_streaks"), dict):
            st["combo_streaks"] = {}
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
        raw_sh = st.get("spread_history_by_key")
        st["spread_history_by_key"] = (
            {
                str(k): [
                    [float(t_f), float(a_f)]
                    for row in v
                    if isinstance(row, (list, tuple)) and len(row) >= 2
                    for t_f, a_f in [(as_float(row[0], float("nan")), as_float(row[1], float("nan")))]
                    if math.isfinite(t_f) and math.isfinite(a_f)
                ]
                for k, v in raw_sh.items()
                if isinstance(v, list)
            }
            if isinstance(raw_sh, dict)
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
        st["last_risk_check_ms"] = as_int(st.get("last_risk_check_ms"), 0)
        st["last_clamped_ms"] = as_int(st.get("last_clamped_ms"), 0)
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
        "positions": {},  # coin -> position dict
        "spread_streaks": {},  # "COIN@dex:dir" -> consecutive qualifying ticks
        "combo_streaks": {},  # same keys, threshold combo_min_apr_pct (H1 combo persistence)
        "ewma_apr_by_key": {},  # "COIN@dex:dir" -> smoothed EWMA spread APR (%)
        "spread_history_by_key": {},  # "COIN@dex:dir" -> list[[ts_ms, spread_apr_pct]]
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
