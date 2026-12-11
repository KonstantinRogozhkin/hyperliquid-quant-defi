"""Sleeve expected APR, observation days/vol, uncertainty-adjusted APR and rebalance carry.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from hl_quant.portfolio.projection import _sleeve_sharpe_and_vol as _sleeve_sharpe_and_vol
from hl_quant.common.num import as_float
from hl_quant.autopilot.config import (
    AutopilotConfig,
    HOURS_PER_YEAR,
    _EVENT_ALPHA_SLEEVES,
    _PORTABLE_ALPHA_VOL_FLOOR_PCT,
    _XSEC_ALPHA_SLEEVES,
)
from hl_quant.autopilot.yield_stack import _compute_yield_stack_blended_apr, _effective_yield_stack_cap


def estimate_sleeve_expected_apr_pct(
    k_name: str,
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    tier0_apr_pct: float,
) -> float:
    """Estimate expected net APR (%) for rebalance payback & carry-tilted optimization.

    For reserve sleeves and sleeves publishing an explicit ``apr_pct``, preserves the exact
    reported yield. For event/mean-reversion sleeves (``stat_arb_paper``, ``micro_alpha_paper``)
    that frequently sit flat in Tier-0 between trades, blends Bayesian-shrunk realized tick
    return with the Tier-0 reserve floor instead of treating a temporarily flat timestamp as
    zero alpha (which previously blocked Autopilot from allocating capital into profitable
    mean-reversion sleeves).
    """
    if k_name == "crisis_cta":
        cta_info = sleeves.get("crisis_cta") or {}
        if cta_info.get("apr_pct") is not None:
            return round(max(-25.0, as_float(cta_info.get("apr_pct"))), 2)
        idle_share_est = (
            max(0.0, min(cfg.cta_max_idle_collateral_share, as_float(cta_info.get("idle_collateral_swept_share"), cfg.cta_max_idle_collateral_share)))
            if cfg.enable_cta_collateral_yield
            else 0.0
        )
        idle_base_apr = idle_share_est * max(0.0, tier0_apr_pct)
        # Positive trend-convexity prior when upgraded Crisis-CTA v2 (cov-VT or Donchian blend) is enabled
        prior_alpha_apr = 6.0 if (cfg.enable_cta_cov_vol_target or cfg.enable_cta_donchian_blend) else 0.0
        prior_cta_apr = (idle_base_apr + prior_alpha_apr) if cfg.enable_cta_collateral_yield else (-2.0 + prior_alpha_apr)
        cta_rets = [
            float(r)
            for r in (cta_info.get("returns") or [])
            if isinstance(r, (int, float)) and math.isfinite(float(r))
        ]
        cta_dts = cta_info.get("returns_dt_hours")
        if len(cta_rets) >= 3:
            if isinstance(cta_dts, list) and len(cta_dts) == len(cta_rets):
                tot_h = sum(max(0.05, as_float(d, 1.0)) for d in cta_dts)
            else:
                tot_h = max(1.0, float(len(cta_rets)) * 4.0)
            if tot_h >= 6.0:
                ann_realized = max(-15.0, min(35.0, sum(cta_rets) * (HOURS_PER_YEAR / tot_h) * 100.0))
                w_obs = min(0.80, tot_h / (tot_h + 14.0 * 24.0))
                return round(w_obs * ann_realized + (1.0 - w_obs) * prior_cta_apr, 2)
        return round(prior_cta_apr, 2)
    if k_name == "hyperevm_yield_stack":
        t0_info_exp = sleeves.get("tier0_lending_reserve") or {}
        ys_cap_exp = _effective_yield_stack_cap(cfg, t0_info_exp)
        blended_ys, _ = _compute_yield_stack_blended_apr(cfg, t0_info_exp, ys_cap_exp)
        return blended_ys
    s_info = sleeves.get(k_name) or {}
    if s_info.get("apr_pct") is not None:
        raw_s_apr = as_float(s_info.get("apr_pct"))
        if bool(s_info.get("fee_churn_warning", False)):
            raw_s_apr -= max(0.0, as_float(s_info.get("churn_fee_drag_apr_pct"), 0.0))
        return round(max(-25.0, raw_s_apr), 3)

    dep = max(0.0, min(1.0, as_float(s_info.get("deployed_frac"), 0.0)))
    pos_c = int(as_float(s_info.get("positions_count"), 0.0))
    swept_sh = max(0.0, min(1.0, as_float(s_info.get("swept_share"), 0.0)))
    raw_res_apr = as_float(s_info.get("reserve_apr_pct"), 0.0)
    res_apr = raw_res_apr if raw_res_apr > 0.0 else tier0_apr_pct
    idle_apr = swept_sh * res_apr if (swept_sh > 0.0 and res_apr > 0.0) else 0.0

    # Bayesian-shrunk realized APR from tick history (XSec sleeves with >=24h positive alpha
    # use a 3-day shrinkage half-life and +75% cap so proven high-Sharpe sleeves outrank passive reserves)
    shrunk_realized_apr: float | None = None
    rets, dts_raw = _select_payback_return_series(s_info)
    half_life_h = max(24.0, float(cfg.event_sleeve_shrinkage_half_life_days) * 24.0)
    is_xsec_s = k_name in _XSEC_ALPHA_SLEEVES
    if len(rets) >= 3:
        if isinstance(dts_raw, list) and len(dts_raw) == len(rets):
            tot_h = sum(max(0.05, as_float(d, 1.0)) for d in dts_raw)
        else:
            tot_h = max(1.0, float(len(rets)) * 4.0)
        if tot_h >= 6.0:
            cum_ret = sum(rets)
            ann_cap_hi = 75.0 if (is_xsec_s and cum_ret > 0.0 and tot_h >= 24.0) else 45.0
            eff_hl_h = min(half_life_h, 72.0) if (is_xsec_s and tot_h >= 24.0) else half_life_h
            ann_realized = max(-25.0, min(ann_cap_hi, cum_ret * (HOURS_PER_YEAR / tot_h) * 100.0))
            w_obs = min(0.85, tot_h / (tot_h + eff_hl_h))
            shrunk_realized_apr = w_obs * ann_realized + (1.0 - w_obs) * res_apr
    elif k_name in _EVENT_ALPHA_SLEEVES:
        eq_v = as_float(s_info.get("equity_usd"), 0.0)
        st_v = as_float(s_info.get("starting_capital_usd"), 0.0)
        obs_ticks = max(0, int(as_float(s_info.get("ticks"), 0.0)))
        if eq_v > 0.0 and st_v > 0.0 and obs_ticks >= 3:
            est_h = max(24.0, float(obs_ticks) * 1.0)
            cum_ret_eq = (eq_v / st_v) - 1.0
            ann_cap_hi = 75.0 if (is_xsec_s and cum_ret_eq > 0.0 and est_h >= 24.0) else 45.0
            eff_hl_h = min(half_life_h, 72.0) if (is_xsec_s and est_h >= 24.0) else half_life_h
            ann_realized = max(-25.0, min(ann_cap_hi, cum_ret_eq * (HOURS_PER_YEAR / est_h) * 100.0))
            w_obs = min(0.85, est_h / (est_h + eff_hl_h))
            shrunk_realized_apr = w_obs * ann_realized + (1.0 - w_obs) * res_apr

    if k_name in _EVENT_ALPHA_SLEEVES:
        if shrunk_realized_apr is not None:
            return round(max(idle_apr, shrunk_realized_apr) if shrunk_realized_apr >= res_apr else shrunk_realized_apr, 3)
        if pos_c > 0:
            active_est = max(16.0, res_apr + 4.0)
            return round(dep * active_est + (1.0 - dep) * res_apr, 3)
        return round(idle_apr, 3)

    if pos_c > 0:
        deployed_est = max(12.0, res_apr + 2.0)
        if shrunk_realized_apr is not None:
            deployed_est = max(0.0, 0.5 * deployed_est + 0.5 * shrunk_realized_apr)
        active_apr = dep * deployed_est
    else:
        active_apr = 0.0
    return round(active_apr + idle_apr, 3)


_PAYBACK_EXEMPT_RESERVE_SLEEVES: frozenset[str] = frozenset(
    {
        "tier0_lending_reserve",
        "hlp_savings_reserve",
        "hyperevm_yield_stack",
    }
)


def _select_payback_return_series(s_info: dict[str, Any]) -> tuple[list[float], list[float] | None]:
    """Select return series for payback APR & maturity estimation without post-deploy amnesia on profitable sleeves.

    Epoch slicing protects upgraded sleeves from legacy pre-upgrade losses, but when an ALREADY-profitable
    sleeve (``equity_usd >= starting_capital_usd * 1.001``) gets a minor config deploy, its brand-new
    epoch (<72h) would otherwise collapse ``obs_days`` to <1d and discount its LCB APR down to Tier-0.
    """
    rets = [float(r) for r in (s_info.get("returns") or []) if isinstance(r, (int, float)) and math.isfinite(float(r))]
    raw_dts = s_info.get("returns_dt_hours")
    dts = [float(d) for d in raw_dts] if isinstance(raw_dts, list) and len(raw_dts) == len(rets) else None
    full_raw = s_info.get("full_returns")
    if isinstance(full_raw, list) and len(full_raw) > len(rets):
        full_rets = [float(r) for r in full_raw if isinstance(r, (int, float)) and math.isfinite(float(r))]
        full_dts_raw = s_info.get("full_returns_dt_hours")
        full_dts = (
            [float(d) for d in full_dts_raw]
            if isinstance(full_dts_raw, list) and len(full_dts_raw) == len(full_rets)
            else None
        )
        ep_h = sum(max(0.05, as_float(d, 1.0)) for d in dts) if dts is not None else float(len(rets)) * 4.0
        full_h = sum(max(0.05, as_float(d, 1.0)) for d in full_dts) if full_dts is not None else float(len(full_rets)) * 4.0
        st_cap = as_float(s_info.get("starting_capital_usd"), 0.0)
        cur_eq = as_float(s_info.get("equity_usd"), 0.0)
        if (
            ep_h < 72.0
            and full_h >= ep_h + 12.0
            and st_cap > 0.0
            and cur_eq >= st_cap * 1.001
            and sum(rets) >= -0.005
        ):
            return full_rets, full_dts
    return rets, dts


def estimate_sleeve_obs_days_and_vol_pct(
    k_name: str,
    sleeves: dict[str, dict[str, Any]],
) -> tuple[float, float]:
    """Estimate effective observation days and annualized volatility (%) for uncertainty-aware payback."""
    s_info = sleeves.get(k_name) or {}
    obs_candidates: list[float] = []
    for key in ("elapsed_days", "days_tracked", "confirmed_track_days"):
        v = as_float(s_info.get(key), -1.0)
        if v > 0.0:
            obs_candidates.append(v)
    dr = s_info.get("daily_returns")
    if isinstance(dr, (dict, list, tuple)) and len(dr) > 0:
        obs_candidates.append(float(len(dr)))
    rets, dts = _select_payback_return_series(s_info)
    if rets:
        if dts is not None:
            tot_h = sum(max(0.05, as_float(d, 1.0)) for d in dts)
            if tot_h > 0.0:
                obs_candidates.append(tot_h / 24.0)
        else:
            obs_candidates.append(float(len(rets)) / 6.0)
    obs_days = max(obs_candidates) if obs_candidates else 0.0

    explicit_vol = s_info.get("ann_vol_pct")
    if explicit_vol is not None:
        v_exp = as_float(explicit_vol, -1.0)
        if v_exp >= 0.0:
            return obs_days, min(200.0, v_exp)

    vol_pct = 0.0
    if len(rets) >= 3:
        _, vol_dec = _sleeve_sharpe_and_vol(rets, dt_hours=dts)
        vol_pct = max(0.0, vol_dec * 100.0)
    elif isinstance(dr, dict) and len(dr) >= 2:
        vals = np.asarray([as_float(v) for v in dr.values()], dtype=float)
        if len(vals) >= 2:
            vol_pct = float(np.std(vals, ddof=1)) * math.sqrt(365.0) * 100.0
    elif isinstance(dr, (list, tuple)) and len(dr) >= 2:
        vals = np.asarray([as_float(v) for v in dr], dtype=float)
        if len(vals) >= 2:
            vol_pct = float(np.std(vals, ddof=1)) * math.sqrt(365.0) * 100.0

    vol_floor = _PORTABLE_ALPHA_VOL_FLOOR_PCT.get(
        k_name,
        5.0 if k_name in _EVENT_ALPHA_SLEEVES else 2.0,
    )
    if vol_pct < 0.5:
        vol_pct = vol_floor
    else:
        vol_pct = max(vol_pct, 0.5 * vol_floor)
    return obs_days, min(200.0, vol_pct)


def compute_uncertainty_adjusted_apr_pct(
    k_name: str,
    point_apr_pct: float,
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    tier0_apr_pct: float,
) -> tuple[float, dict[str, float]]:
    """Compute conservative lower-confidence-bound APR (%) for a sleeve receiving increased capital.

    Shrinks positive excess APR over Tier-0 by ``min(1, sqrt(obs_days / payback_min_eff_days))``
    and subtracts ``payback_uncertainty_z * eff_se_apr`` where ``se_apr = ann_vol_pct / sqrt(max(obs_days, 1) / 365)``
    is capped smoothly by maturity so mature sleeves barely move while young noisy sleeves cannot
    justify expensive turnover. Reserve sleeves and sleeves at/below Tier-0 are never penalized.
    """
    if k_name in _PAYBACK_EXEMPT_RESERVE_SLEEVES or not cfg.enable_uncertainty_adjusted_payback:
        return round(point_apr_pct, 4), {
            "point_apr_pct": round(point_apr_pct, 4),
            "lcb_apr_pct": round(point_apr_pct, 4),
            "obs_days": 0.0,
            "ann_vol_pct": 0.0,
            "reliability": 1.0,
            "raw_se_apr_pct": 0.0,
            "eff_se_apr_pct": 0.0,
            "penalty_apr_pct": 0.0,
        }
    obs_days, ann_vol_pct = estimate_sleeve_obs_days_and_vol_pct(k_name, sleeves)
    if point_apr_pct <= tier0_apr_pct:
        return round(point_apr_pct, 4), {
            "point_apr_pct": round(point_apr_pct, 4),
            "lcb_apr_pct": round(point_apr_pct, 4),
            "obs_days": round(obs_days, 3),
            "ann_vol_pct": round(ann_vol_pct, 3),
            "reliability": 1.0,
            "raw_se_apr_pct": 0.0,
            "eff_se_apr_pct": 0.0,
            "penalty_apr_pct": 0.0,
        }
    min_eff_days = max(1.0, float(cfg.payback_min_eff_days))
    z_mult = max(0.0, float(cfg.payback_uncertainty_z))
    reliability = min(1.0, math.sqrt(max(obs_days, 0.0) / min_eff_days))
    excess_apr = point_apr_pct - tier0_apr_pct
    shrunk_excess = excess_apr * reliability
    eff_days_denom = max(obs_days, 1.0)
    raw_se_apr = ann_vol_pct / math.sqrt(eff_days_denom / 365.0)
    # Cap SE smoothly with sample maturity so mature sleeves barely move while 1-3d noisy sleeves
    # lose their speculative APR excess over Tier-0.
    se_cap_apr = ann_vol_pct * 0.25 * (min_eff_days / eff_days_denom)
    eff_se_apr = min(raw_se_apr, se_cap_apr)
    lcb_excess = max(0.0, shrunk_excess - z_mult * eff_se_apr)
    lcb_apr = tier0_apr_pct + lcb_excess
    return round(lcb_apr, 4), {
        "point_apr_pct": round(point_apr_pct, 4),
        "lcb_apr_pct": round(lcb_apr, 4),
        "obs_days": round(obs_days, 3),
        "ann_vol_pct": round(ann_vol_pct, 3),
        "reliability": round(reliability, 4),
        "raw_se_apr_pct": round(raw_se_apr, 4),
        "eff_se_apr_pct": round(eff_se_apr, 4),
        "penalty_apr_pct": round(max(0.0, point_apr_pct - lcb_apr), 4),
    }


def compute_rebalance_expected_daily_carry_usd(
    actual_weights: dict[str, float],
    planned_weights: dict[str, float],
    sleeves: dict[str, dict[str, Any]],
    *,
    gross_equity_usd: float,
    cfg: AutopilotConfig,
    tier0_apr_pct: float,
) -> tuple[float, dict[str, Any]]:
    """Compute expected daily net carry uplift (USD/day) for a planned rebalance.

    Uses marginal weight flows ``dw_k = planned_w_k - actual_w_k``. When
    ``cfg.enable_uncertainty_adjusted_payback`` is enabled, only non-reserve sleeves being
    INCREASED (``dw_k > 0``) are evaluated at their conservative lower-confidence-bound APR;
    decreasing/risk-reducing flows and Tier-0/reserve parking are never penalized.
    """
    if gross_equity_usd <= 0.0:
        return 0.0, {
            "enabled": bool(cfg.enable_uncertainty_adjusted_payback),
            "point_delta_daily_usd": 0.0,
            "adjusted_delta_daily_usd": 0.0,
            "increased_sleeve_adjustments": {},
        }
    all_keys = sorted(set(planned_weights) | set(actual_weights))
    point_delta_daily = 0.0
    adjusted_delta_daily = 0.0
    adjustments: dict[str, dict[str, float]] = {}
    for k in all_keys:
        dw = as_float(planned_weights.get(k), 0.0) - as_float(actual_weights.get(k), 0.0)
        if abs(dw) <= 1e-12:
            continue
        point_apr = estimate_sleeve_expected_apr_pct(k, sleeves, cfg=cfg, tier0_apr_pct=tier0_apr_pct)
        point_delta_daily += gross_equity_usd * dw * (point_apr / 100.0) / 365.0
        if cfg.enable_uncertainty_adjusted_payback and dw > 1e-9 and k not in _PAYBACK_EXEMPT_RESERVE_SLEEVES:
            eff_apr, diag = compute_uncertainty_adjusted_apr_pct(
                k, point_apr, sleeves, cfg=cfg, tier0_apr_pct=tier0_apr_pct
            )
            adjustments[k] = diag
        else:
            eff_apr = point_apr
        adjusted_delta_daily += gross_equity_usd * dw * (eff_apr / 100.0) / 365.0
    eff_delta = adjusted_delta_daily if cfg.enable_uncertainty_adjusted_payback else point_delta_daily
    return eff_delta, {
        "enabled": bool(cfg.enable_uncertainty_adjusted_payback),
        "point_delta_daily_usd": round(point_delta_daily, 4),
        "adjusted_delta_daily_usd": round(adjusted_delta_daily, 4),
        "increased_sleeve_adjustments": adjustments,
    }
