"""Sleeve expected APR, observation days/vol, uncertainty-adjusted APR and rebalance carry.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from hl_quant.portfolio.projection import _sleeve_sharpe_and_vol as _sleeve_sharpe_and_vol
from hl_quant.common.num import as_float
from hl_quant.domain.strategy_registry import carry_stress_ids
from hl_quant.autopilot.config import (
    AutopilotConfig,
    HOURS_PER_YEAR,
    _EVENT_ALPHA_SLEEVES,
    _PORTABLE_ALPHA_VOL_FLOOR_PCT,
    _XSEC_ALPHA_SLEEVES,
)
from hl_quant.autopilot.yield_stack import _compute_yield_stack_blended_apr, _effective_yield_stack_cap


_XS_ROBUST_WINSOR_K = 3.0  # clip daily returns at median +/- 3 robust sigmas
_XS_ROBUST_TRIM_BEST_FRAC = 0.10  # drop the best ceil(10%) days (at least one) before the mean
_XS_ROBUST_APR_CAP_PCT = 45.0
_XS_ROBUST_APR_FLOOR_PCT = -25.0
# Quoted-APR carry sleeves whose book quote is blended toward the realized track.
_QUOTED_CARRY_SLEEVES: frozenset[str] = frozenset(carry_stress_ids())
_CARRY_REALIZED_MAX_WEIGHT = 0.9
# A new config epoch may lose this many of the sleeve's own sigmas (over the epoch length) before
# its pre-upgrade history stops counting.
_EPOCH_LOSS_TOLERANCE_SIGMA = 2.0
_EPOCH_LOSS_TOLERANCE_MIN = 0.005


def _compound_return(rets: list[float]) -> float:
    """Cumulative return of a per-tick return series: ``prod(1 + r) - 1``.

    Summing simple tick returns is an arithmetic drift, not growth: a book that gains 0.5% and then
    gives it back (-0.4975%) ends flat yet sums to +0.0025% every two ticks (~10.9% APR hourly). A tick
    at or below -100% counts as a full loss.
    """
    log_growth = 0.0
    for r in rets:
        log_growth += math.log1p(max(float(r), -0.999999))
    return math.expm1(log_growth)


def realized_track_apr_pct(s_info: dict[str, Any]) -> tuple[float, float] | None:
    """``(APR %, days)`` of the sleeve's whole compounded live track, or ``None`` below one day.

    Uses ``full_returns`` (config epochs are not cut) and annualizes the compounded return linearly
    over elapsed hours, the same convention as the analytics leaderboard's simple APR.
    """
    full_raw = s_info.get("full_returns")
    if isinstance(full_raw, list) and len(full_raw) >= 2:
        rets = [float(r) for r in full_raw if isinstance(r, (int, float)) and math.isfinite(float(r))]
        raw_dts = s_info.get("full_returns_dt_hours")
        dts = [float(d) for d in raw_dts] if isinstance(raw_dts, list) and len(raw_dts) == len(rets) else None
    else:
        rets, dts = _select_payback_return_series(s_info)
    if len(rets) < 2:
        return None
    tot_h = sum(max(0.05, d) for d in dts) if dts is not None else float(len(rets)) * 4.0
    if tot_h < 24.0:
        return None
    return _compound_return(rets) * (HOURS_PER_YEAR / tot_h) * 100.0, tot_h / 24.0


def _bucket_returns_by_day(rets: list[float], dts: list[float] | None) -> list[float]:
    """Compound per-tick returns into consecutive 24h buckets of elapsed time (4h per tick without intervals)."""
    buckets: dict[int, float] = {}
    elapsed_h = 0.0
    for i, r in enumerate(rets):
        dt_h = max(0.05, as_float(dts[i], 1.0)) if dts is not None else 4.0
        elapsed_h += dt_h
        day_idx = int(max(0.0, elapsed_h - 1e-9) // 24.0)
        prev = buckets.get(day_idx, 0.0)
        buckets[day_idx] = (1.0 + prev) * (1.0 + max(float(r), -0.999999)) - 1.0
    return [buckets[k] for k in sorted(buckets)]


def robust_xs_expected_apr_pct(
    k_name: str,
    rets: list[float],
    dts: list[float] | None,
    *,
    res_apr: float,
    cfg: AutopilotConfig,
) -> tuple[float, dict[str, float]] | None:
    """Outlier-robust expected APR (%) for a cross-sectional sleeve, or ``None`` below one day of history.

    Annualizing the cumulative return lets one lucky day (a single +15% coin) dominate the estimate
    for weeks. Instead: per-tick returns are summed into daily buckets, each day is winsorized at
    ``median +/- 3 * max(1.4826 * MAD, vol floor)``, the best ``ceil(10%)`` days are dropped, and only
    the part of the mean daily excess over ``res_apr`` that survives ``xs_expected_apr_z`` standard
    errors counts (capped at 45% APR). That lower bound is shrunk toward ``res_apr`` with a >= 14 day
    half-life (weight <= 0.85). Realized under-performance (untrimmed winsorized mean below
    ``res_apr``, floored at -25% APR) is shrunk the same way but not discounted, so losing sleeves
    still rank below the reserve; a positive but statistically indistinguishable mean earns ``res_apr``.
    """
    tot_h = sum(max(0.05, as_float(d, 1.0)) for d in dts) if dts is not None else float(len(rets)) * 4.0
    if len(rets) < 3 or tot_h < 24.0:
        return None
    daily = np.asarray(_bucket_returns_by_day(rets, dts), dtype=float)
    if daily.size < 2:
        return None
    vol_floor_pct = _PORTABLE_ALPHA_VOL_FLOOR_PCT.get(k_name, 5.0)
    floor_daily = vol_floor_pct / 100.0 / math.sqrt(365.0)
    med = float(np.median(daily))
    mad_sigma = 1.4826 * float(np.median(np.abs(daily - med)))
    scale = max(mad_sigma, floor_daily)
    clipped = np.clip(daily, med - _XS_ROBUST_WINSOR_K * scale, med + _XS_ROBUST_WINSOR_K * scale)
    n_trim = max(1, math.ceil(_XS_ROBUST_TRIM_BEST_FRAC * clipped.size)) if clipped.size >= 3 else 0
    kept = np.sort(clipped)[: clipped.size - n_trim] if n_trim else clipped
    trimmed_mean_apr = float(np.mean(kept)) * 365.0 * 100.0
    full_mean_apr = float(np.mean(clipped)) * 365.0 * 100.0
    sd_d = max(float(np.std(kept, ddof=1)) if kept.size >= 2 else 0.0, floor_daily)
    se_apr = sd_d / math.sqrt(float(kept.size)) * 365.0 * 100.0
    z_mult = max(0.0, float(cfg.xs_expected_apr_z))
    lcb_excess = trimmed_mean_apr - res_apr - z_mult * se_apr
    if lcb_excess > 0.0:
        # Gains count only beyond z standard errors of the best-day-trimmed winsorized mean.
        evidence_excess = min(lcb_excess, _XS_ROBUST_APR_CAP_PCT - res_apr)
    elif full_mean_apr < res_apr:
        # Losses use the untrimmed winsorized mean (trimming the best days would overstate them).
        evidence_excess = max(full_mean_apr - res_apr, _XS_ROBUST_APR_FLOOR_PCT - res_apr)
    else:
        evidence_excess = 0.0
    half_life_h = max(14.0, float(cfg.xs_expected_apr_half_life_days)) * 24.0
    w_obs = min(0.85, tot_h / (tot_h + half_life_h))
    est = res_apr + w_obs * evidence_excess
    return est, {
        "days": float(daily.size),
        "clipped_days": float(int(np.sum(np.abs(clipped - daily) > 1e-12))),
        "trimmed_days": float(n_trim),
        "mean_apr_pct": round(full_mean_apr, 3),
        "trimmed_mean_apr_pct": round(trimmed_mean_apr, 3),
        "se_apr_pct": round(se_apr, 3),
        "w_obs": round(w_obs, 4),
        "expected_apr_pct": round(est, 3),
    }


def _blend_quote_with_realized_apr(
    quote_apr_pct: float,
    s_info: dict[str, Any],
    *,
    cfg: AutopilotConfig,
    ceiling_apr_pct: float | None = None,
) -> float:
    """Shrink a quoted carry book APR (%) toward the sleeve's realized APR, never above the ceiling.

    The quote annualizes the current funding spread of open pairs; it ignores basis MTM, early exits
    and fees, and one dislocated pair can pin it at the 100% cap (HIP-3 EWY: 97.5% quoted against a
    1.7% realized track over 17 days). The realized track gets weight ``h / (h + half_life)`` (<= 0.9),
    so a fresh sleeve still trusts its quote. A book quoting below its history keeps the lower quote.

    ``quote_apr_pct`` may already be net of measured fee churn. That churn is the cost of the rotation
    which produced the realized track, and the realized track is already net of it, so the ceiling
    (default: ``quote_apr_pct``) is the gross book quote: capping at the net quote charged the fees but
    never credited the rotation they bought (CEXxDEX: -1.9% expected on a 13% realized track).
    """
    parts = _quote_realized_parts(quote_apr_pct, s_info, cfg=cfg)
    ceiling = quote_apr_pct if ceiling_apr_pct is None else max(quote_apr_pct, ceiling_apr_pct)
    return quote_apr_pct if parts is None else min(ceiling, parts["blended_apr_pct"])


def _quote_realized_parts(quote_apr_pct: float, s_info: dict[str, Any], *, cfg: AutopilotConfig) -> dict[str, float] | None:
    """Realized APR, its hours and weight, and the quote/realized blend; ``None`` when the quote is used alone."""
    half_life_h = max(0.0, float(cfg.carry_quote_realized_half_life_days)) * 24.0
    if half_life_h <= 0.0:
        return None
    # The whole track, not the current config epoch: a new exit rule does not make old quotes more honest.
    full_raw = s_info.get("full_returns")
    if isinstance(full_raw, list) and len(full_raw) >= 3:
        rets = [float(r) for r in full_raw if isinstance(r, (int, float)) and math.isfinite(float(r))]
        full_dts = s_info.get("full_returns_dt_hours")
        dts = [float(d) for d in full_dts] if isinstance(full_dts, list) and len(full_dts) == len(rets) else None
    else:
        rets, dts = _select_payback_return_series(s_info)
    if len(rets) < 3:
        return None
    tot_h = sum(max(0.05, d) for d in dts) if dts is not None else float(len(rets)) * 4.0
    if tot_h < 24.0:
        return None
    realized_apr = max(-25.0, min(75.0, _compound_return(rets) * (HOURS_PER_YEAR / tot_h) * 100.0))
    w_obs = min(_CARRY_REALIZED_MAX_WEIGHT, tot_h / (tot_h + half_life_h))
    return {
        "realized_apr_pct": realized_apr,
        "realized_hours": tot_h,
        "realized_weight": w_obs,
        "blended_apr_pct": w_obs * realized_apr + (1.0 - w_obs) * quote_apr_pct,
    }


def explain_sleeve_expected_apr_pct(
    k_name: str,
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    tier0_apr_pct: float,
) -> dict[str, Any]:
    """Telemetry: how ``estimate_sleeve_expected_apr_pct`` reached a sleeve's expected APR (%).

    ``source`` names the branch: ``quote`` (book quote, minus measured fee churn, blended toward the
    realized track for carry sleeves), ``robust_xs`` (outlier-robust estimate of the realized track)
    or ``model`` (reserves, Crisis-CTA, event sleeves, cold starts). Never feeds back into weights.
    """
    expected = estimate_sleeve_expected_apr_pct(k_name, sleeves, cfg=cfg, tier0_apr_pct=tier0_apr_pct)
    out: dict[str, Any] = {"source": "model", "expected_apr_pct": round(expected, 3)}
    s_info = sleeves.get(k_name) or {}
    special = k_name in ("uninvested_cash", "crisis_cta", "hyperevm_yield_stack") or (
        k_name == "tier0_lending_reserve" and (sleeves.get("tier0_lending_reserve") or {}).get("reserve_blocked")
    )
    if special:
        return out
    if s_info.get("apr_pct") is not None:
        quote = as_float(s_info.get("apr_pct"))
        drag = max(0.0, as_float(s_info.get("churn_fee_drag_apr_pct"), 0.0))
        out.update(
            source="quote",
            quote_apr_pct=round(quote, 3),
            churn_fee_drag_apr_pct=round(drag, 3),
            quote_net_apr_pct=round(quote - drag, 3),
        )
        if k_name in _QUOTED_CARRY_SLEEVES:
            parts = _quote_realized_parts(quote - drag, s_info, cfg=cfg)
            if parts is not None:
                out.update({k: round(v, 4 if k == "realized_weight" else 3) for k, v in parts.items()})
                out["capped_by_quote"] = bool(parts["blended_apr_pct"] > max(quote - drag, quote))
        _add_track_calibration(out, s_info)
        return out
    if k_name in _XSEC_ALPHA_SLEEVES and float(cfg.payback_mean_shrink_days) > 0.0:
        from hl_quant.portfolio.xs_payback import xs_aligned_shrunk_apr

        raw_res_apr = as_float(s_info.get("reserve_apr_pct"), 0.0)
        res_apr = raw_res_apr if raw_res_apr > 0.0 else tier0_apr_pct
        aligned = xs_aligned_shrunk_apr(
            k_name,
            s_info,
            res_apr=res_apr,
            shrink_days=float(cfg.payback_mean_shrink_days),
            xs_lookback_days=int(cfg.payback_xs_lookback_days),
            vol_floor_pct=_PORTABLE_ALPHA_VOL_FLOOR_PCT.get(k_name, 5.0),
            winsor_k=_XS_ROBUST_WINSOR_K,
            apr_floor_pct=_XS_ROBUST_APR_FLOOR_PCT,
            apr_cap_pct=_XS_ROBUST_APR_CAP_PCT,
            bucket_daily=_bucket_returns_by_day,
            fallback_series=_select_payback_return_series,
        )
        if aligned is not None:
            aligned_meta = {mk: mv for mk, mv in aligned[1].items() if mk != "uncapped_shrunk_apr_pct"}
            out.update(source="aligned_xs_shrunk", reserve_apr_pct=round(res_apr, 3), **aligned_meta)
            _add_track_calibration(out, s_info)
            return out
    if k_name in _XSEC_ALPHA_SLEEVES and bool(cfg.enable_robust_xs_expected_apr):
        raw_res_apr = as_float(s_info.get("reserve_apr_pct"), 0.0)
        res_apr = raw_res_apr if raw_res_apr > 0.0 else tier0_apr_pct
        rets, dts = _select_payback_return_series(s_info)
        robust = robust_xs_expected_apr_pct(k_name, rets, dts, res_apr=res_apr, cfg=cfg)
        if robust is not None:
            out.update(source="robust_xs", reserve_apr_pct=round(res_apr, 3), **robust[1])
    _add_track_calibration(out, s_info)
    return out


def _add_track_calibration(out: dict[str, Any], s_info: dict[str, Any]) -> None:
    """Put the compounded live-track APR beside the estimate so forecast error is visible per sleeve."""
    track = realized_track_apr_pct(s_info)
    if track is None:
        return
    track_apr, track_days = track
    out["track_apr_pct"] = round(track_apr, 3)
    out["track_days"] = round(track_days, 2)
    out["expected_minus_track_pp"] = round(as_float(out.get("expected_apr_pct")) - track_apr, 3)


def estimate_sleeve_expected_apr_pct(
    k_name: str,
    sleeves: dict[str, dict[str, Any]],
    *,
    cfg: AutopilotConfig,
    tier0_apr_pct: float,
) -> float:
    """Estimate expected net APR (%) for rebalance payback & carry-tilted optimization.

    Deduct observed rotation drag once from quoted carry. Preserve reserve yields
    and already net realized returns. For event/mean-reversion sleeves (``stat_arb_paper``, ``micro_alpha_paper``)
    that frequently sit flat in Tier-0 between trades, blends Bayesian-shrunk realized tick
    return with the Tier-0 reserve floor instead of treating a temporarily flat timestamp as
    zero alpha (which previously blocked Autopilot from allocating capital into profitable
    mean-reversion sleeves).
    """
    if k_name == "uninvested_cash":
        return 0.0
    if k_name in ("tier0_lending_reserve", "hyperevm_yield_stack") and (
        sleeves.get("tier0_lending_reserve") or {}
    ).get("reserve_blocked"):
        return 0.0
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
                ann_realized = max(-15.0, min(35.0, _compound_return(cta_rets) * (HOURS_PER_YEAR / tot_h) * 100.0))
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
        quote_gross_apr = as_float(s_info.get("apr_pct"))
        # The warning affects admission. Measured turnover costs apply before that threshold too.
        raw_s_apr = quote_gross_apr - max(0.0, as_float(s_info.get("churn_fee_drag_apr_pct"), 0.0))
        if k_name in _QUOTED_CARRY_SLEEVES:
            raw_s_apr = _blend_quote_with_realized_apr(raw_s_apr, s_info, cfg=cfg, ceiling_apr_pct=quote_gross_apr)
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
    robust_xs = is_xsec_s and bool(cfg.enable_robust_xs_expected_apr)
    if robust_xs:
        # No 75% cap / 72h half-life boost: xs sleeves share one LIQ30 universe, so a single lucky day
        # must not lift them to the ceiling weight.
        robust_est = robust_xs_expected_apr_pct(k_name, rets, dts_raw, res_apr=res_apr, cfg=cfg)
        if robust_est is not None:
            shrunk_realized_apr = robust_est[0]
        elif len(rets) < 3 and k_name in _EVENT_ALPHA_SLEEVES:
            eq_v = as_float(s_info.get("equity_usd"), 0.0)
            st_v = as_float(s_info.get("starting_capital_usd"), 0.0)
            obs_ticks = max(0, int(as_float(s_info.get("ticks"), 0.0)))
            if eq_v > 0.0 and st_v > 0.0 and obs_ticks >= 3:
                est_h = max(24.0, float(obs_ticks) * 1.0)
                ann_realized = max(-25.0, min(45.0, ((eq_v / st_v) - 1.0) * (HOURS_PER_YEAR / est_h) * 100.0))
                hl_h = max(14.0, float(cfg.xs_expected_apr_half_life_days)) * 24.0
                w_obs = min(0.85, est_h / (est_h + hl_h))
                # Without a return series there is no dispersion estimate: trust only losses fully.
                ann_ev = ann_realized if ann_realized < res_apr else res_apr + 0.5 * (ann_realized - res_apr)
                shrunk_realized_apr = w_obs * ann_ev + (1.0 - w_obs) * res_apr
    elif len(rets) >= 3:
        if isinstance(dts_raw, list) and len(dts_raw) == len(rets):
            tot_h = sum(max(0.05, as_float(d, 1.0)) for d in dts_raw)
        else:
            tot_h = max(1.0, float(len(rets)) * 4.0)
        if tot_h >= 6.0:
            cum_ret = _compound_return(rets)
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
            and _compound_return(rets) >= -_epoch_loss_tolerance(full_rets, full_dts, n_epoch=len(rets), epoch_hours=ep_h)
        ):
            return full_rets, full_dts
    return rets, dts


def _epoch_loss_tolerance(
    full_rets: list[float], full_dts: list[float] | None, *, n_epoch: int, epoch_hours: float
) -> float:
    """Largest new-epoch loss (fraction) that still keeps the pre-upgrade track: >= 0.5%, else 2 sigma.

    Sigma comes from the pre-epoch ticks (per sqrt-hour, scaled to the epoch length), so a volatile
    basket's ordinary two-day drawdown does not erase a profitable history while a smooth carry sleeve
    keeps the flat 0.5% bar.
    """
    n_pre = len(full_rets) - max(0, n_epoch)
    if n_pre < 6:
        return _EPOCH_LOSS_TOLERANCE_MIN
    pre_rets = np.asarray(full_rets[:n_pre], dtype=float)
    pre_dts = (
        np.maximum(np.asarray(full_dts[:n_pre], dtype=float), 0.05) if full_dts is not None else np.full(n_pre, 4.0)
    )
    sigma_h = float(np.std(pre_rets / np.sqrt(pre_dts), ddof=1))
    if not math.isfinite(sigma_h):
        return _EPOCH_LOSS_TOLERANCE_MIN
    return max(_EPOCH_LOSS_TOLERANCE_MIN, _EPOCH_LOSS_TOLERANCE_SIGMA * sigma_h * math.sqrt(max(epoch_hours, 1.0)))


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
    With ``cfg.payback_mean_shrink_days`` an XS sleeve's point APR is its winsorized mean excess
    shrunk by ``days / (days + N)``, matching the allocator's view. When
    ``cfg.payback_xs_lookback_days > 0``, the daily track is sliced from ``full_returns`` (falling
    back to ``_select_payback_return_series``) so weights and payback evaluate the same history.
    """
    shrink_days = float(cfg.payback_mean_shrink_days)
    xs_lookback = int(cfg.payback_xs_lookback_days)
    from hl_quant.portfolio.xs_payback import (
        xs_aligned_shrunk_apr,
        xs_aligned_uncertainty_sleeve_view,
        xs_internal_flow_shares,
    )

    xs_internal_shares = (
        xs_internal_flow_shares(actual_weights, planned_weights, _XSEC_ALPHA_SLEEVES) if shrink_days > 0.0 else {}
    )

    def _point_apr_pair(k_name: str) -> tuple[float, float]:
        if shrink_days > 0.0 and k_name in _XSEC_ALPHA_SLEEVES:
            s_info = sleeves.get(k_name) or {}
            raw_res_apr = as_float(s_info.get("reserve_apr_pct"), 0.0)
            res_apr = raw_res_apr if raw_res_apr > 0.0 else tier0_apr_pct
            aligned = xs_aligned_shrunk_apr(
                k_name,
                s_info,
                res_apr=res_apr,
                shrink_days=shrink_days,
                xs_lookback_days=xs_lookback,
                vol_floor_pct=_PORTABLE_ALPHA_VOL_FLOOR_PCT.get(k_name, 5.0),
                winsor_k=_XS_ROBUST_WINSOR_K,
                apr_floor_pct=_XS_ROBUST_APR_FLOOR_PCT,
                apr_cap_pct=_XS_ROBUST_APR_CAP_PCT,
                bucket_daily=_bucket_returns_by_day,
                fallback_series=_select_payback_return_series,
            )
            if aligned is not None:
                return aligned[0], as_float(aligned[1].get("uncapped_shrunk_apr_pct"), aligned[0])
        est = estimate_sleeve_expected_apr_pct(k_name, sleeves, cfg=cfg, tier0_apr_pct=tier0_apr_pct)
        return est, est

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
    contributions: dict[str, dict[str, float]] = {}
    breakdown: dict[str, dict[str, Any]] = {}
    for k in all_keys:
        if max(as_float(planned_weights.get(k), 0.0), as_float(actual_weights.get(k), 0.0)) > 1e-6:
            breakdown[k] = explain_sleeve_expected_apr_pct(k, sleeves, cfg=cfg, tier0_apr_pct=tier0_apr_pct)
        dw = as_float(planned_weights.get(k), 0.0) - as_float(actual_weights.get(k), 0.0)
        if abs(dw) <= 1e-12:
            continue
        capped_pt, uncapped_pt = _point_apr_pair(k)
        int_share = xs_internal_shares.get(k, 0.0)
        point_apr = (1.0 - int_share) * capped_pt + int_share * uncapped_pt
        point_delta_daily += gross_equity_usd * dw * (point_apr / 100.0) / 365.0
        is_aligned_xs_leg = shrink_days > 0.0 and k in _XSEC_ALPHA_SLEEVES
        if (
            cfg.enable_uncertainty_adjusted_payback
            and k not in _PAYBACK_EXEMPT_RESERVE_SLEEVES
            and (dw > 1e-9 or (is_aligned_xs_leg and dw < -1e-9))
        ):
            eff_sleeves = (
                {
                    **sleeves,
                    k: xs_aligned_uncertainty_sleeve_view(
                        sleeves.get(k) or {},
                        xs_lookback_days=xs_lookback,
                        fallback_series=_select_payback_return_series,
                    ),
                }
                if is_aligned_xs_leg
                else sleeves
            )
            eff_capped, diag = compute_uncertainty_adjusted_apr_pct(
                k, capped_pt, eff_sleeves, cfg=cfg, tier0_apr_pct=tier0_apr_pct
            )
            if int_share > 1e-12 and abs(uncapped_pt - capped_pt) > 1e-9:
                eff_uncapped, _ = compute_uncertainty_adjusted_apr_pct(
                    k, uncapped_pt, eff_sleeves, cfg=cfg, tier0_apr_pct=tier0_apr_pct
                )
                eff_apr = (1.0 - int_share) * eff_capped + int_share * eff_uncapped
            else:
                eff_apr = eff_capped
            if dw > 1e-9:
                adjustments[k] = diag
        else:
            eff_apr = point_apr
        contribution = gross_equity_usd * dw * eff_apr / 36_500.0
        adjusted_delta_daily += contribution
        contributions[k] = {
            "weight_delta_pct": round(dw * 100, 4),
            "net_apr_pct": round(point_apr, 4),
            "adjusted_apr_pct": round(eff_apr, 4),
            "daily_delta_usd": round(contribution, 6),
        }
    eff_delta = adjusted_delta_daily if cfg.enable_uncertainty_adjusted_payback else point_delta_daily
    return eff_delta, {
        "enabled": bool(cfg.enable_uncertainty_adjusted_payback),
        "point_delta_daily_usd": round(point_delta_daily, 4),
        "adjusted_delta_daily_usd": round(adjusted_delta_daily, 4),
        "increased_sleeve_adjustments": adjustments,
        "contributions": contributions,
        "expected_apr_breakdown": breakdown,
    }
