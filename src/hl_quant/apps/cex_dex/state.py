from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.alpha.carry.cex_dex.models import DEFAULT_TOXIC_BLACKLIST, CexDexPaperConfig
from hl_quant.common.config_loader import build_eligibility_policy_from_config, load_instruments_config
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.domain.instruments import canonicalize_coin
from hl_quant.hl_payback import resolve_live_reserve_benchmark_apr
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
    cfg: CexDexPaperConfig,
    *,
    now_ms: int | None = None,
) -> frozenset[str]:
    """Resolve canonical toxic/illiquid blacklist from ``config/instruments.yaml`` + ``cfg.blacklisted_coins``."""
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
    for raw in cfg.blacklisted_coins:
        s = str(raw or "").strip()
        if not s:
            continue
        coins.add(s.upper())
        if "@" not in s:
            canon = canonicalize_coin(s)
            if canon:
                coins.add(canon.upper())
    return frozenset(coins)


def _sanitize_cex_dex_position(raw_pos: dict[str, Any], cfg: CexDexPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["opened_ms"] = max(0, as_int(pos.get("opened_ms"), 0))
    pos["last_accrual_ms"] = max(0, as_int(pos.get("last_accrual_ms"), 0))
    pos["missing_quote_ticks"] = max(0, as_int(pos.get("missing_quote_ticks"), 0))
    for streak_k in (
        "missing_streak",
        "hard_flip_streak",
        "ewma_exit_streak",
        "low_apr_streak",
        "underwater_roe_streak",
    ):
        if streak_k in pos:
            pos[streak_k] = _sanitize_streak_val(pos.get(streak_k))
    for opt_k in ("limit_px", "entry_hl_limit_px", "entry_cex_limit_px", "entry_alo_fill_prob", "mae_bps", "mfe_bps"):
        if opt_k in pos:
            pos[opt_k] = opt_finite_float(pos.get(opt_k))
    float_defaults: dict[str, float] = {
        "hl_sign": -1.0,
        "leg_notional_usd": cfg.slot_notional_usd,
        "hl_notional_usd": cfg.slot_notional_usd,
        "cex_notional_usd": cfg.slot_notional_usd,
        "hl_margin_usd": 0.0,
        "cex_margin_usd": 0.0,
        "margin_locked_usd": 0.0,
        "per_leg_leverage": cfg.per_leg_leverage,
        "last_hl_px": 0.0,
        "last_cex_px": 0.0,
        "entry_spread_apr_pct": 0.0,
        "live_spread_apr_pct": 0.0,
        "ewma_24h_apr_at_entry": 0.0,
        "ewma_spread_apr_pct": 0.0,
        "entry_l2_slip_bps": 0.0,
        "entry_exec_basis_bps": 0.0,
        "entry_breakeven_hours": 0.0,
        "entry_expected_half_life_hours": cfg.default_expected_half_life_hours,
        "entry_hl_to_breakeven_ratio": 0.0,
        "cum_cost_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_basis_mtm_usd": 0.0,
        "net_pnl_usd": 0.0,
        "hours_held": 0.0,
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


def _load_or_init_state(state_path: Path, cfg: CexDexPaperConfig) -> dict[str, Any]:
    st = read_paper_state(state_path)
    if st is not None:
        start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        if start_cap <= 0.0:
            start_cap = cfg.starting_capital_usd
        st["starting_capital_usd"] = start_cap
        st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
        raw_positions = st.get("positions")
        st["positions"] = (
            {str(c): _sanitize_cex_dex_position(p_v, cfg) for c, p_v in raw_positions.items() if isinstance(p_v, dict)}
            if isinstance(raw_positions, dict)
            else {}
        )
        if not isinstance(st.get("spread_streaks"), dict):
            st["spread_streaks"] = {}
        raw_ewma = st.get("ewma_apr_by_key")
        st["ewma_apr_by_key"] = (
            {str(k): as_float(v, float("nan")) for k, v in raw_ewma.items() if math.isfinite(as_float(v, float("nan")))}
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
        st["last_clamped_ms"] = as_int(st.get("last_clamped_ms"), 0)
        st["last_risk_check_ms"] = as_int(st.get("last_risk_check_ms"), 0)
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
        if not isinstance(st.get("gate_rejections"), dict):
            st["gate_rejections"] = {}
        if not isinstance(st.get("recent_gate_rejections"), list):
            st["recent_gate_rejections"] = []
        return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "share_price": 1.0,
        "return_pct": 0.0,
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
        "last_idle_accrual_ms": 0,
        "last_clamped_ms": 0,
        "positions": {},
        "spread_streaks": {},
        "ewma_apr_by_key": {},
        "spread_history_by_key": {},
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


def _compute_30d_leverage_stats(ticks_path: Path, cur_lev: float, now_ms: int) -> tuple[float, float]:
    vals = [cur_lev]
    if ticks_path.is_file():
        try:
            df = pd.read_parquet(ticks_path)
            if not df.empty and "gross_leverage" in df.columns and "tick_ms" in df.columns:
                cutoff = now_ms - 30 * 24 * 3_600_000
                recent = df.loc[df["tick_ms"] >= cutoff, "gross_leverage"].dropna().astype(float).tolist()
                vals = recent + [cur_lev]
        except Exception:
            pass
    return round(sum(vals) / len(vals), 3), round(max(vals), 3)
