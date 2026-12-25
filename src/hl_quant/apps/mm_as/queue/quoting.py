"""The coin's quotes, the reasons not to quote, and the simulated fills."""

from __future__ import annotations

import math

from hl_quant.alpha.mm.quoting import compute_as_quotes
from hl_quant.alpha.mm.toxicity import evaluate_toxic_coin_eviction
from hl_quant.apps.mm_as.paper_state import PRICE_DISCONTINUITY_REBASE_REASON
from hl_quant.apps.mm_as.passive_quote import _paper_sz_decimals
from hl_quant.apps.mm_as.queue.context import CoinQuote, Flow, QueueTick
from hl_quant.hl_testnet_executor import AssetSpec
from hl_quant.persistence_clock import settled_hours_between


def quote_coin(tk: QueueTick, cand: CoinQuote) -> Flow:
    """Avellaneda-Stoikov quotes and their distances from mid."""
    btc_dvol = tk.btc_dvol
    btc_dvol_24h_ratio = tk.btc_dvol_24h_ratio
    tick_session_bucket = tk.tick_session_bucket
    cand.dec = compute_as_quotes(
        cand.l2_snap,
        AssetSpec(coin=cand.coin, sz_decimals=_paper_sz_decimals(cand.mid), max_leverage=25, growth_mode=cand.coin_hip3_growth),
        inventory_sz=cand.prev_inv_usd / cand.mid,
        sigma_tau_bps=cand.coin_sigma_tau,
        params=cand.coin_params,
        toxicity_mult=cand.eff_tox_mult,
        lead_impulse_bps=cand.lead_impulse_bps,
        funding_overlay_bps=cand.coin_funding_overlay_bps,
        funding_rate_1h_bps=cand.coin_funding_1h_bps,
        signed_vpin=cand.coin_signed_vpin,
        rolling_markout_5s_bps=cand.eff_prev_ewma_mk if cand.prev_s.get("ewma_markout_bps") is not None else None,
        tkan_tilt_bps=cand.tkan_tilt_bps,
        tkan_decayed=cand.tkan_decayed,
        liq_cascade_bias=cand.coin_liq_bias,
        depth_toxicity_bps=cand.depth_tox_bps,
        calibrated_min_half_spread_bps=cand.eff_cal_floor,
        rolling_median_half_spread_bps=cand.ref_med_half_bps,
        session_vol_mult=cand.sess_vol_mult,
        btc_dvol=btc_dvol,
        btc_dvol_24h_ratio=btc_dvol_24h_ratio,
        h6_stress_bias=cand.coin_h6_bias,
        ewma_sigma_1s_bps=cand.new_ewma_sig_1s,
        inventory_age_sec=cand.inv_age_sec,
        session_bucket=tick_session_bucket,
        tkan_alpha_ic=cand.tkan_alpha_ic if cand.tkan_fc is not None else None,
    )
    cand.bid_quote_dist_bps = (
        max(0.0, (cand.mid - cand.dec.bid_px) / cand.mid * 1e4) if (cand.dec.bid_px is not None and cand.mid > 0.0) else None
    )
    cand.ask_quote_dist_bps = (
        max(0.0, (cand.dec.ask_px - cand.mid) / cand.mid * 1e4) if (cand.dec.ask_px is not None and cand.mid > 0.0) else None
    )
    if cand.bid_quote_dist_bps is not None and cand.ask_quote_dist_bps is not None:
        quoted_half_sp_bps = 0.5 * (cand.bid_quote_dist_bps + cand.ask_quote_dist_bps)
    elif cand.bid_quote_dist_bps is not None:
        quoted_half_sp_bps = cand.bid_quote_dist_bps
    elif cand.ask_quote_dist_bps is not None:
        quoted_half_sp_bps = cand.ask_quote_dist_bps
    else:
        quoted_half_sp_bps = max(0.0, float(cand.dec.half_spread_bps))
    cand.floor_half_sp_bps = cand.half_sp_bps
    if quoted_half_sp_bps > cand.half_sp_bps:
        cand.half_sp_bps = quoted_half_sp_bps
    return Flow.NEXT


def resolve_pause(tk: QueueTick, cand: CoinQuote) -> Flow:
    """Toxic eviction and the pause reason of the coin."""
    max_calibration_age_hours = tk.max_calibration_age_hours
    toxic_evicted_coins = tk.toxic_evicted_coins
    toxic_eviction_enabled = tk.toxic_eviction_enabled
    non_hip3_excluded = bool(
        cand.coin_params.hip3_growth_only
        and not cand.coin_hip3_growth
        and cand.coin_params.maker_fee_bps > 0.0
    )
    if non_hip3_excluded and abs(cand.prev_inv_usd) > 1e-6:
        cand.is_dropped = True

    tox_evict_reason: str | None = None
    if toxic_eviction_enabled:
        prev_mk60_raw = cand.prev_s.get("vw_markout_60s_bps")
        if prev_mk60_raw is None:
            prev_mk60_raw = cand.prev_s.get("realized_vw_markout_60s_bps")
        tox_dec = evaluate_toxic_coin_eviction(
            cand.coin,
            vw_markout_60s_bps=float(prev_mk60_raw) if prev_mk60_raw is not None else 0.0,
            vw_markout_1s_bps=float(cand.prev_s.get("vw_markout_1s_bps") or 0.0),
            fills=int(cand.prev_s.get("fills_count") or 0),
            adverse_fills=int(cand.prev_s.get("adverse_fills_count") or 0),
        )
        if tox_dec.evicted:
            toxic_evicted_coins[cand.coin] = tox_dec.reason
            tox_evict_reason = f"toxic_coin_evicted:{tox_dec.reason}"

    cand.pause_reason = None
    if cand.is_dropped:
        cand.pause_reason = "dropped_from_universe_unwind"
    elif tox_evict_reason is not None:
        cand.pause_reason = tox_evict_reason
    elif cand.coin_params.require_fresh_calibration and (not cand.is_liquid_fallback) and (cand.cal_coin is None or cand.cal_age_min is None):
        cand.pause_reason = "missing_calibration"
    elif cand.coin_params.require_fresh_calibration and (not cand.is_liquid_fallback) and cand.cal_stale:
        cand.pause_reason = f"stale_calibration:{cand.cal_age_min:.1f}m>{max_calibration_age_hours * 60.0:.0f}m"
    elif cand.coin_params.require_fresh_calibration and (not cand.is_liquid_fallback or cand.cal_coin is not None) and not cand.cal_ok:
        cand.pause_reason = "uncalibrated_kappa_fit"
    elif cand.dec.halt_reason:
        cand.pause_reason = cand.dec.halt_reason
    elif cand.sess_vol_pause is not None:
        cand.pause_reason = cand.sess_vol_pause
    elif cand.eff_max_quote_half > 0.0 and cand.floor_half_sp_bps > cand.eff_max_quote_half:
        cand.pause_reason = "wide_spread_adverse_pause"
    elif cand.adv_should_pause:
        cand.pause_reason = f"adverse_markout_pause:{cand.prev_mk_for_widen:.2f}bps<={cand.coin_params.paper_adverse_pause_bps:.2f}bps"
    return Flow.NEXT


def _choose_fill_side(cand: CoinQuote) -> None:
    """The side a single fill hits, decided once for the inventory, the counters, the markout and the credit.

    The price move decides; at an unchanged mid the fill unloads the inventory. A non-adverse fill earns the
    distance of its own quote: with a skewed pair the average of both sides over-credits the unloading one.
    """
    cand.fill_side = None
    if cand.fills_delta != 1:
        return
    if cand.move_bps != 0.0:
        cand.fill_side = "ask" if cand.move_bps > 0.0 else "bid"
    elif cand.prev_inv_usd > 0.0 and cand.dec.ask_px is not None and cand.dec.ask_sz > 0.0:
        cand.fill_side = "ask"
    elif cand.prev_inv_usd < 0.0 and cand.dec.bid_px is not None and cand.dec.bid_sz > 0.0:
        cand.fill_side = "bid"
    else:  # flat book, unchanged mid: a round trip at the average distance, counted on the bid
        cand.fill_side = "bid"
        return
    own_dist_bps = cand.bid_quote_dist_bps if cand.fill_side == "bid" else cand.ask_quote_dist_bps
    if cand.adverse_fills_delta == 0 and own_dist_bps is not None:
        cand.fill_half_sp_bps = own_dist_bps


def simulate_fills(tk: QueueTick, cand: CoinQuote) -> Flow:
    """Price move since the last tick, simulated fills, their markout and funding."""
    horizon_s = tk.horizon_s
    params = tk.params
    strict_adverse_fills = tk.strict_adverse_fills
    ts_ms = tk.ts_ms
    prev_mid = float(cand.prev_s.get("last_mid_px") or cand.mid)
    if cand.price_jump:
        # Re-denominated mark (split): rebase without MTM and sit out this tick.
        prev_mid = cand.mid
        if cand.pause_reason is None:
            cand.pause_reason = PRICE_DISCONTINUITY_REBASE_REASON
    raw_dt_ms =(ts_ms - cand.coin_prev_obs_ms) if (cand.coin_prev_obs_ms > 0 and ts_ms > cand.coin_prev_obs_ms) else 0
    coin_dt_s = max(5.0, raw_dt_ms / 1000.0) if raw_dt_ms > 0 else horizon_s
    arrival_window_s = (
        min(horizon_s, max(0.05, raw_dt_ms / 1000.0))
        if (raw_dt_ms > 0 and (raw_dt_ms / 1000.0) < horizon_s)
        else horizon_s
    )
    cand.move_bps = ((cand.mid - prev_mid) / prev_mid * 1e4) if prev_mid > 0.0 else 0.0
    scaled_move_bps = abs(cand.move_bps) * math.sqrt(horizon_s / max(coin_dt_s, horizon_s))
    exposed_quote_dist_bps = cand.half_sp_bps
    if cand.move_bps < 0.0 and cand.bid_quote_dist_bps is not None:
        exposed_quote_dist_bps = max(cand.half_sp_bps, cand.bid_quote_dist_bps)
    elif cand.move_bps > 0.0 and cand.ask_quote_dist_bps is not None:
        exposed_quote_dist_bps = max(cand.half_sp_bps, cand.ask_quote_dist_bps)
    prev_progress = float(cand.prev_s.get("arrival_progress") or 0.0)
    cand.new_progress = prev_progress
    cand.lead_pulls_delta = 1 if cand.lead_pulled else 0
    cand.fill_half_sp_bps = max(cand.half_sp_bps, cand.eff_cal_floor) if cand.eff_cal_floor > 0.0 else cand.half_sp_bps
    if cand.pause_reason is not None:
        cand.fills_delta = 0
        cand.adverse_fills_delta = 0
        cand.non_adverse_fills_delta = 0
        cand.adverse_cost_bps = 0.0
    elif strict_adverse_fills:
        # Lalor & Swishchuk (2026): directional sweeps (>= exposed_quote_dist_bps) hit ONLY the exposed
        # quote with p=1.0 (never a fake two-sided spread round-trip), while bounded intra-spread
        # oscillations earn non-adverse Poisson arrival fills governed by (A_non_adv, kappa_non_adv)
        # without any artificial >= 1 fill floor when arrival intensity is low.
        if scaled_move_bps >= exposed_quote_dist_bps:
            if cand.lead_pulled and (cand.move_bps * cand.lead_impulse_bps > 0.0):
                cand.fills_delta = 0
                cand.adverse_fills_delta = 0
                cand.non_adverse_fills_delta = 0
                cand.adverse_cost_bps = 0.0
            else:
                cand.fills_delta = 1
                cand.adverse_fills_delta = 1
                cand.non_adverse_fills_delta = 0
                cand.fill_half_sp_bps = exposed_quote_dist_bps
                cand.adverse_cost_bps = min(50.0, max(scaled_move_bps, min(abs(cand.move_bps), cand.cal_adverse_cap)))
        else:
            cand.adverse_fills_delta = 0
            a_na = float((cand.cal_coin or {}).get("arrival_a_non_adverse_per_sec") or 0.0) if cand.cal_ok else 0.0
            k_na = float((cand.cal_coin or {}).get("kappa_non_adverse_per_bp") or 0.0) if cand.cal_ok else 0.0
            prev_ewma_k = float(cand.prev_s.get("ewma_kappa") or 0.0)
            # ``A`` and ``kappa`` are one line fitted together: the calibrated intercept with the online kappa
            # (which drifts to 1 / book spread between fills) multiplied the arrivals behind the touch up to 30x.
            if a_na > 0.0 and k_na > 0.0:
                eff_a, eff_k = a_na, k_na
            else:
                eff_a = 0.08
                eff_k = prev_ewma_k if prev_ewma_k > 0.0 else max(params.kappa, 0.05)
            exp_arrivals = 2.0 * eff_a * math.exp(-eff_k * cand.half_sp_bps) * arrival_window_s
            tot_prog = prev_progress + exp_arrivals
            max_tick_fills = 2 if (tot_prog >= 1.5 and scaled_move_bps <= 0.25 * cand.half_sp_bps) else 1
            cand.fills_delta = min(max_tick_fills, int(math.floor(tot_prog)))
            cand.new_progress = max(0.0, min(1.0, tot_prog - cand.fills_delta))
            cand.non_adverse_fills_delta = cand.fills_delta
            cand.adverse_cost_bps = (
                min(50.0, min(scaled_move_bps, cand.cal_adverse_cap) * (scaled_move_bps / max(cand.half_sp_bps, 1e-6)))
                if abs(cand.move_bps) > 0.0
                else 0.0
            )
    else:
        cand.fills_delta = 2 if scaled_move_bps >= cand.half_sp_bps * 0.5 else 1
        cand.adverse_fills_delta = 1 if scaled_move_bps >= exposed_quote_dist_bps else 0
        cand.non_adverse_fills_delta = max(0, cand.fills_delta - cand.adverse_fills_delta)
        cand.adverse_cost_bps = (
            min(50.0, max(min(scaled_move_bps, cand.cal_adverse_cap), scaled_move_bps * 0.5))
            if abs(cand.move_bps) > 0.0
            else 0.0
        )
    if (
        (cand.dec.bid_px is None and cand.dec.ask_px is None)
        or (cand.move_bps < 0.0 and cand.dec.bid_px is None)
        or (cand.move_bps > 0.0 and cand.dec.ask_px is None)
    ):
        cand.fills_delta = 0
        cand.adverse_fills_delta = 0
        cand.non_adverse_fills_delta = 0
        cand.adverse_cost_bps = 0.0
    elif (cand.dec.bid_px is None or cand.dec.ask_px is None) and cand.fills_delta > 1:
        cand.fills_delta = 1
        cand.non_adverse_fills_delta = max(0, cand.fills_delta - cand.adverse_fills_delta)
    _choose_fill_side(cand)
    cand.realized_markout_bps = cand.fill_half_sp_bps - cand.eff_maker_fee - cand.adverse_cost_bps
    cand.inv_mtm_pnl = cand.prev_inv_usd * (cand.move_bps / 1e4)
    prev_fund_wm_q = max(int(cand.prev_s.get("last_funding_accrual_ms") or 0), cand.coin_prev_obs_ms)
    settled_h = (
        settled_hours_between(prev_fund_wm_q, ts_ms, cap_hours=24.0)
        if (prev_fund_wm_q > 0 and ts_ms > prev_fund_wm_q)
        else 0.0
    )
    cand.next_fund_wm_q = max(prev_fund_wm_q, ts_ms)
    cand.funding_pnl = (
        -cand.prev_inv_usd * (cand.coin_funding_1h_bps * 1e-4) * settled_h
        if (abs(cand.prev_inv_usd) > 1e-6 and settled_h > 0.0 and cand.coin_funding_1h_bps != 0.0)
        else 0.0
    )
    return Flow.NEXT
