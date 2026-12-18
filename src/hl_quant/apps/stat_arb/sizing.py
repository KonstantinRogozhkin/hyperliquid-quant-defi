"""Model checks and sizing of one candidate pair."""

from __future__ import annotations

from typing import Any

from hl_quant.apps.stat_arb.context import Flow, StatArbCandidate, StatArbTick
from hl_quant.apps.stat_arb.execution import _effective_leg_maker_fee_bps
from hl_quant.apps.stat_arb.models import (
    compute_vol_parity_notional_usd,
    compute_vol_scaled_slot_scale,
    DEFAULT_REVERSION_PROB_MODEL,
)
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.diagnostics.telemetry.recording import record_gate_rejection


def assess_candidate(tk: StatArbTick, cand: StatArbCandidate, s: dict[str, Any]) -> Flow:
    """Half-life, stationarity / reversion probability, take-profit cost, vol-parity slot size and funding drag."""
    cfg = tk.cfg
    cur_eq = tk.cur_eq
    maker_fee_bps_by_coin = tk.maker_fee_bps_by_coin
    median_uni_vol = tk.median_uni_vol
    rates_h = tk.rates_h
    state = tk.state
    ts_ms = tk.ts_ms
    cand.hl_val = s.get("half_life_hours")
    if cfg.max_half_life_hours > 0.0:
        if cand.hl_val is None or float(cand.hl_val) > cfg.max_half_life_hours or float(cand.hl_val) < cfg.min_half_life_hours:
            hl_detail = "hl=N/A (non-stationary)" if cand.hl_val is None else f"hl={float(cand.hl_val):.2f}h"
            record_gate_rejection(state, ts_ms=ts_ms, symbol=cand.pair_id, venue="hyperliquid", apr_pct=0.0, reason="persistence", detail=hl_detail)
            return Flow.SKIP
    cand.adf_val = s.get("adf_tstat")
    cand.hurst_v = s.get("hurst")
    cand.hedge_beta = max(0.5, min(2.0, as_float(s.get("hedge_beta"), 1.0))) if cfg.use_beta_neutral_sizing else 1.0
    # z < -entry_z -> A cheap vs B -> Long A / Short B (+1); z > +entry_z -> Short A / Long B (-1)
    cand.sign_a = 1.0 if cand.z < 0.0 else -1.0
    # Compute scale-invariant net funding APR before stationarity/sizing/margin check so prob overlay can use it causally
    w_a_beta = (2.0 / (1.0 + cand.hedge_beta)) if cfg.use_beta_neutral_sizing else 1.0
    w_b_beta = ((2.0 * cand.hedge_beta) / (1.0 + cand.hedge_beta)) if cfg.use_beta_neutral_sizing else 1.0
    rate_a_ent = float(rates_h.get(s["coin_a"], 0.0)) if rates_h else 0.0
    rate_b_ent = float(rates_h.get(s["coin_b"], 0.0)) if rates_h else 0.0
    net_rate_h = (-cand.sign_a) * w_a_beta * rate_a_ent + cand.sign_a * w_b_beta * rate_b_ent
    net_fund_apr_pct = net_rate_h * 8760.0 * 100.0
    cand.entry_reversion_prob = None
    cand.entry_conf_scale = 1.0
    if cfg.enable_stationarity_filter or cfg.enable_reversion_prob_model:
        prev_z_m = opt_finite_float(s.get("prev_zscore"))
        z_acc_m = max(-3.0, min(3.0, abs(cand.z) - abs(prev_z_m))) if prev_z_m is not None else 0.0
        bza_m = float(s.get("breakout_z_a") or 0.0)
        bzb_m = float(s.get("breakout_z_b") or 0.0)
        adv_brk_m = max(-4.0, min(6.0, max(bza_m, -bzb_m) if cand.z > 0.0 else max(-bza_m, bzb_m)))
        feat_dict = {
            "z_score": min(5.0, abs(cand.z)),
            "ou_half_life": min(168.0, max(2.0, float(cand.hl_val))) if cand.hl_val is not None else 168.0,
            "half_life_change_24h": float(s.get("half_life_change_24h", 0.5)),
            "adf_tstat": max(-8.0, min(2.0, float(cand.adf_val))) if cand.adf_val is not None else 0.0,
            "hurst": max(0.0, min(1.0, float(cand.hurst_v))) if cand.hurst_v is not None else 0.55,
            "spread_vol_ratio": max(0.2, min(5.0, float(s.get("vol_jump_ratio") or 1.0))),
            "net_funding_apr": max(-100.0, min(100.0, net_fund_apr_pct)),
            "btc_vol_regime": max(0.25, min(4.0, float(s.get("btc_vol_regime") or 1.0))),
            "leg_breakout_z": adv_brk_m,
            "z_accel": z_acc_m,
            "drift_z": max(0.0, min(6.0, float(s["drift_divergence_z"]))) if s.get("drift_divergence_z") is not None else 1.0,
        }
        cand.entry_reversion_prob = DEFAULT_REVERSION_PROB_MODEL.predict_probability(feat_dict)
    if cfg.enable_stationarity_filter:
        adf_ok = cand.adf_val is not None and float(cand.adf_val) <= float(cfg.max_adf_tstat)
        prob_ok = (
            cand.entry_reversion_prob is not None
            and float(cand.entry_reversion_prob) >= float(cfg.stationarity_min_reversion_prob)
        )
        if not (adf_ok and prob_ok):
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.pair_id,
                venue="hyperliquid",
                apr_pct=net_fund_apr_pct,
                reason="persistence",
                detail=f"stationarity_fail(adf={cand.adf_val},prob={cand.entry_reversion_prob})",
            )
            return Flow.SKIP
    if s["px_a"] <= 0.0 or s["px_b"] <= 0.0:
        return Flow.SKIP
    cand.spread_vol = as_float(s.get("std_log_ratio"))
    est_rt_bps = 0.0
    exp_gross_bps = max(0.0, abs(cand.z) - cfg.exit_z) * cand.spread_vol * 1e4 if cand.spread_vol > 1e-8 else 0.0
    if cfg.min_tp_cost_mult > 0.0 and cand.spread_vol > 1e-8:
        est_ow_a = (
            _effective_leg_maker_fee_bps(s["coin_a"], cfg, maker_fee_bps_by_coin)
            if cfg.use_alo_maker
            else cfg.one_way_cost_bps
        )
        est_ow_b = (
            _effective_leg_maker_fee_bps(s["coin_b"], cfg, maker_fee_bps_by_coin)
            if cfg.use_alo_maker
            else cfg.one_way_cost_bps
        )
        # 2 legs * (entry + exit) = 2 * (one_way_a + one_way_b) per 1-leg notional, matching exit est_rt_cost
        est_rt_bps = 2.0 * (est_ow_a + est_ow_b)
        if exp_gross_bps <= cfg.min_tp_cost_mult * est_rt_bps:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.pair_id,
                venue="hyperliquid",
                apr_pct=0.0,
                reason="roe_hurdle",
                detail="edge_below_2x_rt_cost",
            )
            return Flow.SKIP
    cand.base_slot_ntl = (
        round(cur_eq * cfg.slot_equity_frac, 4)
        if cfg.slot_equity_frac > 0.0
        else cfg.slot_notional_usd
    )
    vol_for_sizing = (
        as_float(s.get("spread_vol_14d"), cand.spread_vol)
        if cfg.enable_vol_parity_sizing
        else cand.spread_vol
    )
    fallback_vol_scale = compute_vol_scaled_slot_scale(
        vol_for_sizing,
        cfg,
        median_universe_vol=median_uni_vol if cfg.enable_vol_parity_sizing else None,
    )
    # Fallback when 24h diff-vol is unavailable: ``spread_vol`` is ``std_log_ratio``
    # (168h level std), NOT 1h diff std, so never scale it by sqrt(24).
    eff_sigma_24h = as_float(s.get("sigma_spread_24h"), 0.0)
    if eff_sigma_24h <= 1e-8:
        eff_sigma_24h = cand.spread_vol
    cand.eff_slot_ntl, vol_scale = compute_vol_parity_notional_usd(
        eff_sigma_24h,
        cfg,
        base_slot_ntl=cand.base_slot_ntl,
        fallback_vol_scale=fallback_vol_scale,
        equity_usd=cur_eq,
    )
    if cand.hook_extended_entry:
        cand.eff_slot_ntl = round(cand.eff_slot_ntl * max(0.1, min(1.0, float(cfg.hook_extended_slot_scale))), 4)
    if cand.z_hook_partial_probe:
        cand.eff_slot_ntl = round(cand.eff_slot_ntl * cand.z_hook_probe_frac, 4)
    if rates_h and (
        cfg.require_non_negative_funding
        or cfg.max_funding_drag_share > 0.0
        or cfg.max_adverse_funding_apr_pct > 0.0
    ):
        if cfg.require_non_negative_funding and net_fund_apr_pct < 0.0:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.pair_id,
                venue="hyperliquid",
                apr_pct=net_fund_apr_pct,
                reason="roe_hurdle",
                detail=f"neg_fund_apr={net_fund_apr_pct:.1f}%",
            )
            return Flow.SKIP
        if cfg.max_adverse_funding_apr_pct > 0.0 and net_fund_apr_pct < -cfg.max_adverse_funding_apr_pct:
            record_gate_rejection(state, ts_ms=ts_ms, symbol=cand.pair_id, venue="hyperliquid", apr_pct=net_fund_apr_pct, reason="roe_hurdle", detail=f"fund_apr={net_fund_apr_pct:.1f}%")
            return Flow.SKIP
        if cfg.max_funding_drag_share > 0.0 and net_rate_h < 0.0:
            est_conv_bps = max(20.0, (abs(cand.z) - cfg.exit_z) * cand.spread_vol * 1e4)
            horizon_h = min(cfg.max_hold_hours, float(cand.hl_val or 24.0))
            if abs(net_rate_h) * horizon_h * 1e4 > cfg.max_funding_drag_share * est_conv_bps:
                record_gate_rejection(state, ts_ms=ts_ms, symbol=cand.pair_id, venue="hyperliquid", apr_pct=net_fund_apr_pct, reason="roe_hurdle", detail="funding_drag_share")
                return Flow.SKIP
    if (
        rates_h
        and net_rate_h < 0.0
        and cfg.min_tp_cost_mult > 0.0
        and cand.spread_vol > 1e-8
        and est_rt_bps > 0.0
    ):
        est_fund_drag_bps = abs(net_rate_h) * min(cfg.max_hold_hours, float(cand.hl_val or 24.0)) * 1e4
        if (exp_gross_bps - est_fund_drag_bps) <= cfg.min_tp_cost_mult * est_rt_bps:
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.pair_id,
                venue="hyperliquid",
                apr_pct=net_fund_apr_pct,
                reason="roe_hurdle",
                detail=f"net_edge_after_funding={exp_gross_bps - est_fund_drag_bps:.1f}bps<={cfg.min_tp_cost_mult:.1f}x_rt",
            )
            return Flow.SKIP

    # Wave-2 Pure-NumPy MeanReversionProbabilityModel overlay gate + confidence-proportional sizer
    if cfg.enable_reversion_prob_model:
        assert cand.entry_reversion_prob is not None
        if cand.entry_reversion_prob < float(cfg.reversion_prob_min_threshold):
            record_gate_rejection(
                state,
                ts_ms=ts_ms,
                symbol=cand.pair_id,
                venue="hyperliquid",
                apr_pct=net_fund_apr_pct,
                reason="persistence",
                detail=f"reversion_prob={cand.entry_reversion_prob:.3f}<{cfg.reversion_prob_min_threshold:.3f}",
            )
            return Flow.SKIP
        cand.entry_conf_scale = DEFAULT_REVERSION_PROB_MODEL.confidence_size_multiplier(
            cand.entry_reversion_prob,
            q_lo=cfg.reversion_prob_min_threshold,
            q_hi=cfg.reversion_prob_hi_threshold,
            min_scale=cfg.reversion_prob_min_scale,
            max_scale=cfg.reversion_prob_max_scale,
        )
        cand.eff_slot_ntl = cand.eff_slot_ntl * cand.entry_conf_scale
        if cfg.min_slot_notional_usd > 0.0 and not cand.hook_extended_entry and not cand.z_hook_partial_probe:
            cand.eff_slot_ntl = max(float(cfg.min_slot_notional_usd), cand.eff_slot_ntl)
    return Flow.NEXT


def size_candidate(tk: StatArbTick, cand: StatArbCandidate, s: dict[str, Any]) -> Flow:
    """Notional caps, beta-neutral legs and the free-cash margin check."""
    cfg = tk.cfg
    cur_eq = tk.cur_eq
    min_free = tk.min_free
    state = tk.state
    ts_ms = tk.ts_ms
    if cfg.max_slot_notional_usd > 0.0:
        cand.eff_slot_ntl = min(float(cfg.max_slot_notional_usd), cand.eff_slot_ntl)
    eff_gross_cap_frac = cfg.effective_max_pair_gross_equity_frac
    eff_leg_cap_frac = cfg.effective_max_leg_equity_share
    if eff_gross_cap_frac > 0.0 and cur_eq > 0.0:
        cand.eff_slot_ntl = min(cand.eff_slot_ntl, 0.5 * eff_gross_cap_frac * cur_eq)
    if eff_leg_cap_frac > 0.0 and cur_eq > 0.0:
        cand.eff_slot_ntl = min(cand.eff_slot_ntl, eff_leg_cap_frac * cur_eq)
    cand.eff_slot_ntl = round(cand.eff_slot_ntl, 4)

    cand.notional_a = round((2.0 * cand.eff_slot_ntl) / (1.0 + cand.hedge_beta), 4) if cfg.use_beta_neutral_sizing else cand.eff_slot_ntl
    cand.notional_b = round(cand.hedge_beta * cand.notional_a, 4) if cfg.use_beta_neutral_sizing else cand.eff_slot_ntl
    if cur_eq > 0.0:
        cap_ratio = 1.0
        cur_pair_gross = cand.notional_a + cand.notional_b
        cur_max_leg = max(cand.notional_a, cand.notional_b)
        if eff_gross_cap_frac > 0.0 and cur_pair_gross > eff_gross_cap_frac * cur_eq:
            cap_ratio = min(cap_ratio, (eff_gross_cap_frac * cur_eq) / cur_pair_gross)
        if eff_leg_cap_frac > 0.0 and cur_max_leg > eff_leg_cap_frac * cur_eq:
            cap_ratio = min(cap_ratio, (eff_leg_cap_frac * cur_eq) / cur_max_leg)
        if cap_ratio < 1.0:
            cand.notional_a = round(cand.notional_a * cap_ratio, 4)
            cand.notional_b = round(cand.notional_b * cap_ratio, 4)
            cand.eff_slot_ntl = round(0.5 * (cand.notional_a + cand.notional_b), 4)
    cand.vol_scale = round((0.5 * (cand.notional_a + cand.notional_b)) / max(cand.base_slot_ntl, 1.0), 4)
    cand.pair_margin = (cand.notional_a + cand.notional_b) / max(cfg.per_leg_leverage, 1.0)
    if tk.free_cash - cand.pair_margin < min_free:
        record_gate_rejection(state, ts_ms=ts_ms, symbol=cand.pair_id, venue="hyperliquid", apr_pct=0.0, reason="margin_cap", detail="free_cash_low")
        return Flow.SKIP
    return Flow.NEXT
