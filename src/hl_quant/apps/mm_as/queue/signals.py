"""Inputs of one coin's quote: spread floors, lead-lag, T-KAN, volatility, toxicity and funding."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import math
import time

from hl_quant.alpha.mm.quoting import L2BookSnapshot
from hl_quant.alpha.mm.toxicity import (
    interpolate_depth_toxicity_bps,
    is_calibration_entry_healthy,
    OrderFlowToxicityEstimator,
)
from hl_quant.apps.mm_as.lead_lag import BASIS_MAX_AGE_HALF_LIVES, compute_funding_settlement_overlay_bps, LeadLagEstimator
from hl_quant.apps.mm_as.paper_state import (
    _resolve_adverse_markout_pause_state,
    _resolve_session_vol_throttle,
    is_corporate_action_price_jump,
)
from hl_quant.apps.mm_as.queue.context import CoinQuote, Flow, QueueTick
from hl_quant.hl_lob_tkan import OnlineTKANEngine


def compute_floors(tk: QueueTick, cand: CoinQuote) -> Flow:
    """Calibration, CEX lead-lag, minimal half-spread floors and the book snapshot."""
    cal_map = tk.cal_map
    cex_mids = tk.cex_mids
    liq_cascade_biases = tk.liq_cascade_biases
    max_calibration_age_hours = tk.max_calibration_age_hours
    params = tk.params
    prev_obs_ms = tk.prev_obs_ms
    summaries = tk.summaries
    ts_ms = tk.ts_ms
    cand.book_half_sp_bps = (cand.best_ask - cand.best_bid) / cand.mid * 1e4 * 0.5
    cand.cal_coin = cal_map[cand.coin] if isinstance(cal_map.get(cand.coin), dict) else None
    cand.cal_ok = bool(cand.cal_coin and is_calibration_entry_healthy(cand.cal_coin))
    cal_min_half = float(cand.cal_coin.get("implied_min_half_spread_bps") or 0.0) if cand.cal_ok and cand.cal_coin is not None else 0.0
    raw_cal_adv = float((cand.cal_coin or {}).get("adverse_term_bps") or 0.0)
    cand.cal_adverse_cap = raw_cal_adv if (cand.cal_ok or (cand.cal_coin is not None and raw_cal_adv > 0.0)) else 1.0
    cal_obs_ms = int((cand.cal_coin or {}).get("observed_at_ms") or 0)
    if cand.cal_coin is not None and cal_obs_ms > 0 and ts_ms >= cal_obs_ms:
        cand.cal_age_min = round((ts_ms - cal_obs_ms) / 60_000.0, 2)
        cand.cal_stale = bool(cand.cal_age_min > max_calibration_age_hours * 60.0)
    else:
        cand.cal_age_min = None
        cand.cal_stale = bool(cand.cal_coin is not None)
    cand.prev_s = dict(summaries.get(cand.coin) or {})

    # 1. CEX Lead-Lag estimator (persisted rolling basis across ticks)
    raw_cex_mid = (cex_mids or {}).get(cand.coin)
    cand.lead_active = raw_cex_mid is not None and math.isfinite(float(raw_cex_mid)) and float(raw_cex_mid) > 0.0
    prev_basis_bps = cand.prev_s.get("lead_basis_bps")
    cand.prev_basis_ms = int(cand.prev_s.get("lead_basis_updated_ms") or 0)
    # The reference is re-read less often than the book. At the same price as last time its market has shown no move,
    # and the impulse would be our own mid with the sign flipped. An expired basis starts anew at any price.
    prev_ref_px = cand.prev_s.get("lead_ref_px")
    cand.lead_ref_px = float(raw_cex_mid) if cand.lead_active and raw_cex_mid is not None else prev_ref_px
    basis_expired = ts_ms - cand.prev_basis_ms > 1_000.0 * BASIS_MAX_AGE_HALF_LIVES * LeadLagEstimator().basis_half_life_sec
    cand.lead_ref_moved = cand.lead_active and (prev_basis_bps is None or basis_expired or cand.lead_ref_px != prev_ref_px)
    if cand.lead_ref_moved and raw_cex_mid is not None:
        lead_est = LeadLagEstimator()
        if prev_basis_bps is not None:
            lead_est._basis_bps = float(prev_basis_bps)
            lead_est._last_update_ms = cand.prev_basis_ms if cand.prev_basis_ms > 0 else ts_ms
        lead_est.update_cex(ts_ms, float(raw_cex_mid))
        cand.lead_impulse_bps = lead_est.impulse_bps(ts_ms, cand.mid)
        cand.new_lead_basis_bps = lead_est._basis_bps
    else:
        cand.lead_impulse_bps = 0.0
        cand.new_lead_basis_bps = float(prev_basis_bps) if prev_basis_bps is not None else None
    cand.lead_pulled = bool(cand.lead_active and params.lead_pull_bps > 0 and abs(cand.lead_impulse_bps) >= params.lead_pull_bps)

    cand.prev_fills_for_widen = int(cand.prev_s.get("fills_count") or 0)
    cand.prev_mk_for_widen = float(cand.prev_s["ewma_markout_bps"] if cand.prev_s.get("ewma_markout_bps") is not None else (cand.prev_s.get("vw_markout_5s_bps") or 0.0))
    online_adverse_widen_bps = (
        min(25.0, abs(cand.prev_mk_for_widen) * min(1.0, (cand.prev_fills_for_widen - 5) / 20.0))
        if (cand.prev_fills_for_widen >= 6 and cand.prev_mk_for_widen < 0.0)
        else 0.0
    )
    cal_recorded_fee = (
        float(cand.cal_coin["maker_fee_bps"])
        if (cand.cal_coin is not None and cand.cal_coin.get("maker_fee_bps") is not None)
        else float(cand.coin_params.maker_fee_bps)
    )
    eff_cal_min = max(0.0, cal_min_half - max(0.0, cal_recorded_fee - cand.eff_maker_fee)) if cand.cal_ok else 0.0
    eff_min_edge = (
        min(float(cand.coin_params.min_edge_bps), 0.25)
        if (cand.coin_hip3_growth and cand.coin_params.fee_scale_min_book_spread)
        else float(cand.coin_params.min_edge_bps)
    )
    min_required_half = max(cand.base_min_half, eff_cal_min + eff_min_edge) if cand.cal_ok else cand.base_min_half
    cand.eff_cal_floor = min_required_half if cand.cal_ok else 0.0
    cand.depth_tox_bps = interpolate_depth_toxicity_bps(min_required_half, (cand.cal_coin or {}).get("toxicity_by_depth_bps"))
    tox_floor_bps = (cand.eff_maker_fee + cand.depth_tox_bps) if cand.depth_tox_bps > 0.0 else 0.0
    cand.half_sp_bps = max(min_required_half, cand.book_half_sp_bps, tox_floor_bps) + online_adverse_widen_bps
    cand.coin_liq_bias = float((liq_cascade_biases or {}).get(cand.coin) or 0.0)
    bid_sz1 = float(cand.bids[0][1])
    ask_sz1 = float(cand.asks[0][1])
    denom_sz1 = max(bid_sz1 + ask_sz1, 1e-12)
    cand.micro_px = (cand.best_bid * ask_sz1 + cand.best_ask * bid_sz1) / denom_sz1
    bid_sum5 = sum(float(lv[1]) for lv in cand.bids[:5])
    ask_sum5 = sum(float(lv[1]) for lv in cand.asks[:5])
    imb5 = (bid_sum5 - ask_sum5) / max(bid_sum5 + ask_sum5, 1e-12)
    cand.l2_snap = L2BookSnapshot(
        coin=cand.coin,
        observed_ms=ts_ms,
        best_bid=cand.best_bid,
        best_ask=cand.best_ask,
        bid_sz1=bid_sz1,
        ask_sz1=ask_sz1,
        imbalance5=imb5,
        mid_px=cand.mid,
        microprice=cand.micro_px,
        book_spread_bps=cand.book_half_sp_bps * 2.0,
    )
    cand.prev_inv_usd = float(cand.prev_s.get("inventory_usd") or 0.0)
    cand.coin_prev_obs_ms = int(cand.prev_s.get("observed_at_ms") or prev_obs_ms)
    return Flow.NEXT


def update_tkan(tk: QueueTick, cand: CoinQuote) -> Flow:
    """Online T-KAN tilt with its alpha-decay monitor."""
    alpha_decay_monitors = tk.alpha_decay_monitors
    monitors_to_save = tk.monitors_to_save
    persisted_monitors = tk.persisted_monitors
    tkan_map = tk.tkan_map
    tkan_warmup_map = tk.tkan_warmup_map
    ts_ms = tk.ts_ms
    prev_tkan_state_raw = cand.prev_s.get("tkan_state")
    tkan_state_last_ms = (
        int(prev_tkan_state_raw.get("last_tick_ms") or 0)
        if isinstance(prev_tkan_state_raw, dict)
        else 0
    )
    tkan_prev_obs_ms = int(cand.prev_s.get("tkan_observed_at_ms") or tkan_state_last_ms or cand.coin_prev_obs_ms)
    tkan_gap_ms = (ts_ms - tkan_prev_obs_ms) if (tkan_prev_obs_ms > 0 and ts_ms > tkan_prev_obs_ms) else 0
    cand.tkan_fc = tkan_map.get(cand.coin)
    tkan_mon = alpha_decay_monitors.get(cand.coin) if alpha_decay_monitors else None
    cand.tkan_tilt_bps = 0.0
    cand.tkan_alpha_ic = 0.0
    cand.tkan_confidence_scale = 1.0
    cand.tkan_decayed = False
    cand.tkan_warmup_pct = 0.0
    cand.tkan_state_out = None
    raw_hist_inf = cand.prev_s.get("tkan_inference_latencies_us")
    cand.hist_inf_us = [
        float(x)
        for x in (raw_hist_inf if isinstance(raw_hist_inf, list) else [])
        if isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) > 0.0
    ]
    if not cand.is_dropped and cand.tkan_fc is not None and cand.tkan_fc.is_fitted:
        eng = OnlineTKANEngine(cand.tkan_fc, tkan_mon)
        prev_tkan_state = cand.prev_s.get("tkan_state")
        if isinstance(prev_tkan_state, dict):
            if tkan_mon is not None:
                eng.load_state_dict({k: v for k, v in prev_tkan_state.items() if k != "monitor"})
            else:
                eng.load_state_dict(prev_tkan_state)
        if tkan_mon is None and cand.coin in persisted_monitors and not eng.state_reset_for_new_model:
            p_mon = persisted_monitors[cand.coin]
            p_mon_hash = str(getattr(p_mon, "model_hash", "") or "").strip()
            p_mon_compatible = not (p_mon_hash and eng.model_hash and p_mon_hash != eng.model_hash)
            if p_mon_compatible and len(p_mon._pairs) > len(eng.monitor._pairs):
                if eng.model_hash:
                    p_mon.model_hash = eng.model_hash
                eng.monitor = p_mon
                eng._last_decay_snap = p_mon.snapshot()
        warmup_pairs = tkan_warmup_map.get(cand.coin)
        # Once per model: feeding the same holdout pairs on every tick would reach ``min_samples`` on duplicates.
        if warmup_pairs and not eng.monitor._pairs:
            for p_val, r_val in warmup_pairs:
                eng.monitor.update(p_val, r_val)
            eng._last_decay_snap = eng.monitor.snapshot()
        if eng.model_hash:
            eng.monitor.model_hash = eng.model_hash
        if tkan_gap_ms > eng.max_horizon_ms:
            # Sparse snapshot (e.g. 15m paper tick): skip +5s inference/decay update to avoid horizon mismatch.
            eng._pending.clear()
            eng._lag_buf.clear()
            eng._last_lag_bucket = -1
            eng._last_tick_ms = ts_ms
            d_snap = eng.monitor.snapshot()
            cand.tkan_tilt_bps = 0.0
            cand.tkan_alpha_ic = float(d_snap.rolling_ic)
            cand.tkan_confidence_scale = float(d_snap.confidence_scale)
            cand.tkan_decayed = bool(d_snap.decayed)
            cand.tkan_warmup_pct = round(min(100.0, len(eng.monitor._pairs) / max(1, eng.monitor.min_samples) * 100.0), 1)
            cand.tkan_state_out = eng.to_dict()
        else:
            t_inf0_ns = time.perf_counter_ns()
            cand.tkan_tilt_bps, d_snap = eng.on_tick(cand.l2_snap, ts_ms=ts_ms, mid_px=cand.mid)
            cand.hist_inf_us.append(round(max(0.01, (time.perf_counter_ns() - t_inf0_ns) / 1_000.0), 3))
            cand.hist_inf_us = cand.hist_inf_us[-64:]
            cand.tkan_alpha_ic = float(d_snap.rolling_ic)
            cand.tkan_confidence_scale = float(d_snap.confidence_scale)
            cand.tkan_decayed = bool(d_snap.decayed)
            cand.tkan_warmup_pct = round(min(100.0, len(eng.monitor._pairs) / max(1, eng.monitor.min_samples) * 100.0), 1)
            cand.tkan_state_out = eng.to_dict()
        monitors_to_save[cand.coin] = eng.monitor
    elif tkan_mon is not None:
        d_snap = tkan_mon.snapshot()
        cand.tkan_alpha_ic = float(d_snap.rolling_ic)
        cand.tkan_confidence_scale = float(d_snap.confidence_scale)
        cand.tkan_decayed = bool(d_snap.decayed)
        cand.tkan_warmup_pct = round(min(100.0, len(tkan_mon._pairs) / max(1, tkan_mon.min_samples) * 100.0), 1)
        monitors_to_save[cand.coin] = tkan_mon
    return Flow.NEXT


def assess_risk(tk: QueueTick, cand: CoinQuote) -> Flow:
    """Funding overlay, adverse-markout pause, realized volatility, session throttle and signed VPIN."""
    bus_raw_trades_by_coin = tk.bus_raw_trades_by_coin
    funding_apr_by_coin = tk.funding_apr_by_coin
    h6_stress_biases = tk.h6_stress_biases
    horizon_s = tk.horizon_s
    prev_obs_ms = tk.prev_obs_ms
    signed_vpin_by_coin = tk.signed_vpin_by_coin
    ts_ms = tk.ts_ms
    raw_fund_apr = (funding_apr_by_coin or {}).get(cand.coin, 0.0)
    try:
        cand.coin_funding_apr = float(raw_fund_apr) if raw_fund_apr is not None else 0.0
    except (TypeError, ValueError):
        cand.coin_funding_apr = 0.0
    if not math.isfinite(cand.coin_funding_apr):
        cand.coin_funding_apr = 0.0
    cand.coin_funding_1h_bps = cand.coin_funding_apr * (100.0 / 8760.0)
    cand.coin_funding_overlay_bps = compute_funding_settlement_overlay_bps(
        ts_ms,
        cand.coin_funding_apr,
        apr_threshold=cand.coin_params.funding_overlay_apr_threshold,
        skew_bps=cand.coin_params.funding_overlay_skew_bps,
    )

    cand.ref_med_half_bps = (
        0.5 * float(cand.prev_s.get("median_book_spread_bps") or 0.0)
        if float(cand.prev_s.get("median_book_spread_bps") or 0.0) > 0.0
        else cand.book_half_sp_bps
    )
    cand.eff_max_quote_half = cand.coin_params.effective_max_quoting_half_spread_bps(cand.ref_med_half_bps)

    (
        cand.adv_should_pause,
        cand.next_adv_pause_since_ms,
        cand.eff_prev_ewma_mk,
        adv_tox_mult,
        adv_size_scale,
        cand.next_adv_recovery_until,
    ) = _resolve_adverse_markout_pause_state(
        prev_s=cand.prev_s,
        ts_ms=ts_ms,
        prev_fills=cand.prev_fills_for_widen,
        prev_mk=cand.prev_mk_for_widen,
        tkan_alpha_ic=cand.tkan_alpha_ic,
        coin_params=cand.coin_params,
    )
    cal_sigma_tau = float((cand.cal_coin or {}).get("empirical_sigma_tau_bps") or cand.coin_params.default_sigma_bps)
    prev_mid_vol = float(cand.prev_s.get("last_mid_px") or cand.mid)
    raw_dt_ms_vol = (ts_ms - cand.coin_prev_obs_ms) if (cand.coin_prev_obs_ms > 0 and ts_ms > cand.coin_prev_obs_ms) else 0
    prev_ewma_sig_1s = float(cand.prev_s.get("ewma_sigma_1s_bps") or (cal_sigma_tau / math.sqrt(horizon_s)))
    # A split is a re-denomination, not volatility: keep it out of the sigma EWMA and the MTM below.
    cand.price_jump = is_corporate_action_price_jump(cand.coin, prev_mid_vol, cand.mid)
    if raw_dt_ms_vol > 0 and prev_mid_vol > 0.0 and not cand.price_jump:
        vol_dt_s = max(0.25, min(3600.0, raw_dt_ms_vol / 1000.0))
        inst_sig_1s = abs((cand.mid - prev_mid_vol) / prev_mid_vol * 1e4) / math.sqrt(vol_dt_s)
        cand.new_ewma_sig_1s = 0.75 * prev_ewma_sig_1s + 0.25 * min(50.0, inst_sig_1s)
    else:
        cand.new_ewma_sig_1s = prev_ewma_sig_1s
    cand.coin_sigma_tau = max(cal_sigma_tau, cand.new_ewma_sig_1s * math.sqrt(horizon_s))
    cand.sess_vol_mult, cand.sess_vol_pause = _resolve_session_vol_throttle(
        ts_ms,
        cand.coin_sigma_tau,
        cand.coin_params,
        baseline_sigma_tau_bps=cal_sigma_tau,
        coin=cand.coin,
    )
    cand.eff_tox_mult = max(1.0, adv_tox_mult)
    if adv_size_scale < 0.999:
        eff_order_usd = max(cand.coin_params.min_order_usd, round(cand.coin_params.base_order_usd * adv_size_scale, 2))
        cand.coin_params = replace(cand.coin_params, base_order_usd=eff_order_usd)

    cand.coin_h6_bias = float((h6_stress_biases or {}).get(cand.coin) or 0.0)
    cand.prev_inv_open_ms = (
        int(cand.prev_s.get("inventory_open_ts_ms") or cand.prev_s.get("observed_at_ms") or prev_obs_ms or 0)
        if abs(cand.prev_inv_usd) > 1e-6
        else 0
    )
    cand.inv_age_sec = (
        max(0.0, (ts_ms - cand.prev_inv_open_ms) / 1000.0)
        if (abs(cand.prev_inv_usd) > 1e-6 and cand.prev_inv_open_ms > 0 and ts_ms >= cand.prev_inv_open_ms)
        else 0.0
    )
    cand.coin_signed_vpin = 0.0
    if signed_vpin_by_coin is not None and cand.coin in signed_vpin_by_coin:
        try:
            sv_raw = float(signed_vpin_by_coin[cand.coin])
            if math.isfinite(sv_raw):
                cand.coin_signed_vpin = max(-1.0, min(1.0, sv_raw))
        except (TypeError, ValueError):
            cand.coin_signed_vpin = 0.0
    elif bus_raw_trades_by_coin:
        raw_tr_list = bus_raw_trades_by_coin.get(cand.coin)
        if raw_tr_list:
            vpin_est = OrderFlowToxicityEstimator(
                window_sec=cand.coin_params.vpin_window_sec,
                min_volume_usd=cand.coin_params.vpin_min_volume_usd,
            )
            for tr in raw_tr_list:
                if not isinstance(tr, Mapping):
                    continue
                try:
                    t_ms_v = int(tr.get("time") or tr.get("ts_ms") or 0)
                    t_px_v = float(tr.get("px") or 0.0)
                    t_sz_v = abs(float(tr.get("sz") or 0.0))
                except (TypeError, ValueError):
                    continue
                if t_ms_v > 0 and t_px_v > 0.0 and t_sz_v > 0.0:
                    vpin_est.update(t_ms_v, str(tr.get("side") or ""), t_px_v * t_sz_v)
            cand.coin_signed_vpin = vpin_est.signed_vpin(ts_ms)
    return Flow.NEXT
