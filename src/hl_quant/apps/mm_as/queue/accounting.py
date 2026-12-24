"""Inventory, P&L, markout curve and quote-lifetime accounting of one coin."""

from __future__ import annotations

import math

import numpy as np

from hl_quant.alpha.mm.toxicity import evaluate_dvol_mm_guard
from hl_quant.apps.mm_as.queue.context import CoinQuote, Flow, QueueTick
from hl_quant.domain.instruments import is_crypto_dvol_sensitive_coin


def update_inventory(tk: QueueTick, cand: CoinQuote) -> Flow:
    """New inventory and the coin's P&L of this tick."""
    btc_dvol = tk.btc_dvol
    btc_dvol_24h_ratio = tk.btc_dvol_24h_ratio
    if cand.is_dropped:
        unwind_notional = abs(cand.prev_inv_usd)
        unwind_fee_bps = 0.90 if cand.coin_hip3_growth else 4.50
        cand.spread_cap_delta = -unwind_notional * (cand.book_half_sp_bps / 1e4)
        cand.adv_sel_delta = 0.0
        cand.maker_fee_delta = -unwind_notional * (unwind_fee_bps / 1e4)
        cand.new_inv_usd = 0.0
        cand.tick_coin_pnl = cand.inv_mtm_pnl + cand.spread_cap_delta + cand.maker_fee_delta + cand.funding_pnl
    else:
        _, _, dvol_inv_scale_q, _ = evaluate_dvol_mm_guard(btc_dvol, btc_dvol_24h_ratio, coin=cand.coin)
        if (
            cand.coin_params.asset_vol_warn_sigma_1s_bps > 0.0
            and not is_crypto_dvol_sensitive_coin(cand.coin)
            and cand.new_ewma_sig_1s > cand.coin_params.asset_vol_warn_sigma_1s_bps
        ):
            dvol_inv_scale_q = min(dvol_inv_scale_q, 0.25)
        eff_max_inv_q = cand.coin_params.max_inventory_usd * dvol_inv_scale_q
        bid_q_usd = (
            (float(cand.dec.bid_sz) * float(cand.dec.bid_px))
            if (cand.dec.bid_px is not None and cand.dec.bid_sz > 0.0)
            else 0.0
        )
        ask_q_usd = (
            (float(cand.dec.ask_sz) * float(cand.dec.ask_px))
            if (cand.dec.ask_px is not None and cand.dec.ask_sz > 0.0)
            else 0.0
        )
        if cand.fills_delta == 0:
            fill_ntl_total = 0.0
            inv_delta = 0.0
        elif cand.fills_delta == 2 and cand.adverse_fills_delta == 0:
            fill_ntl_total = (
                (bid_q_usd + ask_q_usd)
                if (bid_q_usd > 0.0 and ask_q_usd > 0.0)
                else (2.0 * cand.coin_params.base_order_usd)
            )
            inv_delta = (bid_q_usd - ask_q_usd) if (bid_q_usd > 0.0 and ask_q_usd > 0.0) else 0.0
        elif cand.move_bps > 0.0:
            fill_ntl_total = ask_q_usd if ask_q_usd > 0.0 else cand.coin_params.base_order_usd
            inv_delta = -fill_ntl_total
        elif cand.move_bps < 0.0:
            fill_ntl_total = bid_q_usd if bid_q_usd > 0.0 else cand.coin_params.base_order_usd
            inv_delta = fill_ntl_total
        else:
            if cand.prev_inv_usd > 0.0 and ask_q_usd > 0.0:
                inv_delta = -min(ask_q_usd, max(0.25 * cand.prev_inv_usd, cand.coin_params.min_order_usd), cand.prev_inv_usd)
                fill_ntl_total = abs(inv_delta)
            elif cand.prev_inv_usd < 0.0 and bid_q_usd > 0.0:
                inv_delta = min(bid_q_usd, max(0.25 * (-cand.prev_inv_usd), cand.coin_params.min_order_usd), -cand.prev_inv_usd)
                fill_ntl_total = abs(inv_delta)
            elif cand.dec.bid_px is not None and cand.dec.ask_px is not None:
                fill_ntl_total = min(bid_q_usd, ask_q_usd) if (bid_q_usd > 0.0 and ask_q_usd > 0.0) else cand.coin_params.base_order_usd
                inv_delta = 0.0
            else:
                fill_ntl_total = 0.0
                inv_delta = 0.0
                cand.fills_delta = 0
                cand.non_adverse_fills_delta = 0
        cand.spread_cap_delta = fill_ntl_total * (cand.fill_half_sp_bps / 1e4)
        cand.adv_sel_delta = -fill_ntl_total * (cand.adverse_cost_bps / 1e4)
        cand.maker_fee_delta = -fill_ntl_total * (cand.eff_maker_fee / 1e4)
        cand_inv_usd = cand.prev_inv_usd + inv_delta
        if eff_max_inv_q > 0.0:
            # Respect reduced DVOL inventory cap without silently teleporting pre-existing excess inventory.
            cap_pos = max(eff_max_inv_q, cand.prev_inv_usd) if cand.prev_inv_usd > eff_max_inv_q else eff_max_inv_q
            cap_neg = min(-eff_max_inv_q, cand.prev_inv_usd) if cand.prev_inv_usd < -eff_max_inv_q else -eff_max_inv_q
            cand.new_inv_usd = max(cap_neg, min(cap_pos, cand_inv_usd))
        else:
            cand.new_inv_usd = cand.prev_inv_usd
        cand.tick_coin_pnl = (
            fill_ntl_total * (cand.realized_markout_bps / 1e4)
            + cand.inv_mtm_pnl
            + cand.funding_pnl
        )
    tk.tick_pnl_total += cand.tick_coin_pnl
    return Flow.NEXT


def update_markout_curve(tk: QueueTick, cand: CoinQuote) -> Flow:
    """Fill counts, multi-horizon markouts and cumulative P&L components."""
    params = tk.params
    prev_fills = int(cand.prev_s.get("fills_count") or 0)
    cand.prev_adv_fills = int(cand.prev_s.get("adverse_fills_count") or 0)
    cand.prev_non_adv_fills = int(cand.prev_s.get("non_adverse_fills_count") or 0)
    cand.prev_mk = float(cand.prev_s.get("vw_markout_5s_bps") or 0.0) if prev_fills > 0 else 0.0
    cand.new_fills = prev_fills + cand.fills_delta
    cand.new_mk = (
        ((cand.prev_mk * prev_fills) + (cand.realized_markout_bps * cand.fills_delta)) / cand.new_fills
        if (cand.fills_delta > 0 and cand.new_fills > 0)
        else (cand.prev_mk if cand.new_fills > 0 else 0.0)
    )
    # Multi-horizon markout curve (1s, 5s, 15s, 30s, 60s): 1s captures immediate spread,
    # longer horizons reflect sqrt(T/5s) toxicity decay unless non-adverse.
    prev_half_sp = float(cand.prev_s.get("avg_half_spread_bps") or cand.half_sp_bps)
    prev_fee = float(cand.prev_s.get("maker_fee_bps") or cand.eff_maker_fee)
    hist_adv_bps = max(0.0, prev_half_sp - prev_fee - cand.prev_mk) if prev_fills > 0 else 0.0
    markouts_collapsed = prev_fills > 0 and hist_adv_bps > 0.05 and (
        cand.prev_s.get("vw_markout_1s_bps") is None
        or all(
            abs(float(cand.prev_s[k] if cand.prev_s.get(k) is not None else cand.prev_mk) - cand.prev_mk) < 1e-6
            for k in ("vw_markout_1s_bps", "vw_markout_15s_bps", "vw_markout_30s_bps", "vw_markout_60s_bps")
        )
    )
    cand.base_1s = (prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(1.0 / 5.0))) if prev_fills > 0 else 0.0
    cand.base_15s = (prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(15.0 / 5.0))) if prev_fills > 0 else 0.0
    cand.base_30s = (prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(30.0 / 5.0))) if prev_fills > 0 else 0.0
    cand.base_60s = (prev_half_sp - prev_fee - (hist_adv_bps * math.sqrt(60.0 / 5.0))) if prev_fills > 0 else 0.0

    cand.mk_1s = cand.fill_half_sp_bps - cand.eff_maker_fee - (cand.adverse_cost_bps * math.sqrt(1.0 / 5.0))
    cand.mk_15s = cand.fill_half_sp_bps - cand.eff_maker_fee - (cand.adverse_cost_bps * math.sqrt(15.0 / 5.0))
    cand.mk_30s = cand.fill_half_sp_bps - cand.eff_maker_fee - (cand.adverse_cost_bps * math.sqrt(30.0 / 5.0))
    cand.mk_60s = cand.fill_half_sp_bps - cand.eff_maker_fee - (cand.adverse_cost_bps * math.sqrt(60.0 / 5.0))

    def _upd_mk(key: str, cur_v: float, fallback_base: float | None = None) -> float:
        if cand.new_fills <= 0:
            return 0.0
        if markouts_collapsed and fallback_base is not None:
            pv = fallback_base
        elif prev_fills > 0 and cand.prev_s.get(key) is not None:
            pv = float(cand.prev_s[key])
        else:
            pv = fallback_base if fallback_base is not None else cand.prev_mk
        return round(((pv * prev_fills) + (cur_v * cand.fills_delta)) / cand.new_fills, 3) if (cand.fills_delta > 0 and cand.new_fills > 0) else round(pv, 3)
    cand._upd_mk = _upd_mk

    cand.prev_sc = float(cand.prev_s.get("cum_spread_capture_usd") or 0.0)
    cand.prev_mf = float(cand.prev_s.get("cum_maker_fees_usd") or 0.0)
    cand.prev_as = float(cand.prev_s.get("cum_adverse_selection_usd") or 0.0)
    cand.prev_im = float(cand.prev_s.get("cum_inventory_mtm_usd") or 0.0)
    cand.prev_fn = float(cand.prev_s.get("cum_funding_usd") or 0.0)
    cand.prev_net = float(cand.prev_s.get("net_pnl_usd") or 0.0)
    if prev_fills > 0 and abs(cand.prev_sc) < 1e-9 and abs(cand.prev_mf) < 1e-9 and abs(cand.prev_net) > 1e-6:
        hist_ntl = prev_fills * params.base_order_usd
        cand.prev_sc = hist_ntl * (prev_half_sp / 1e4)
        cand.prev_mf = -hist_ntl * (prev_fee / 1e4)
        cand.prev_as = -hist_ntl * (hist_adv_bps / 1e4)
        cand.prev_im = cand.prev_net - (cand.prev_sc + cand.prev_mf + cand.prev_as) - cand.prev_fn

    cand.prev_bid_q = int(cand.prev_s.get("bid_quotes_count") or 0) + (1 if cand.dec.bid_px is not None else 0)
    cand.prev_ask_q = int(cand.prev_s.get("ask_quotes_count") or 0) + (1 if cand.dec.ask_px is not None else 0)
    cand.bid_fill_d = cand.fills_delta if (cand.fills_delta > 0 and (cand.move_bps <= 0.0 or cand.fills_delta == 2)) else 0
    cand.ask_fill_d = cand.fills_delta if (cand.fills_delta > 0 and (cand.move_bps > 0.0 or cand.fills_delta == 2)) else 0
    if cand.fills_delta == 2:
        cand.bid_fill_d = 1
        cand.ask_fill_d = 1
    cand.new_bid_fills = int(cand.prev_s.get("bid_fills_count") or 0) + cand.bid_fill_d
    cand.new_ask_fills = int(cand.prev_s.get("ask_fills_count") or 0) + cand.ask_fill_d
    prev_saved = float(cand.prev_s.get("lead_pull_saved_bps") or 0.0)
    prev_pulls = int(cand.prev_s.get("lead_pulls_count") or 0)
    new_pulls = prev_pulls + cand.lead_pulls_delta
    if cand.lead_pulls_delta > 0:
        saved_this = max(0.0, abs(cand.lead_impulse_bps) - cand.half_sp_bps)
        cand.new_saved_bps = round(((prev_saved * prev_pulls) + saved_this) / max(new_pulls, 1), 3)
    else:
        cand.new_saved_bps = round(prev_saved, 3)
    return Flow.NEXT


def update_online_estimates(tk: QueueTick, cand: CoinQuote) -> Flow:
    """EWMA markout and arrival intensity."""
    params = tk.params
    alpha_ewma = 0.20
    base_ewma_mk = (
        cand.eff_prev_ewma_mk
        if (cand.prev_s.get("ewma_markout_bps") is not None or cand.eff_prev_ewma_mk != cand.prev_mk_for_widen)
        else cand.prev_mk
    )
    cand.new_ewma_mk = (
        ((1.0 - alpha_ewma) * base_ewma_mk + alpha_ewma * cand.realized_markout_bps)
        if cand.fills_delta > 0
        else base_ewma_mk
    )
    cal_k = float((cand.cal_coin or {}).get("kappa_per_bp") or params.kappa)
    base_ewma_k = float(cand.prev_s["ewma_kappa"]) if cand.prev_s.get("ewma_kappa") is not None else cal_k
    if cand.fills_delta > 0:
        obs_k = min(2.5, max(0.05, 1.0 / max(cand.half_sp_bps + (cand.adverse_cost_bps if cand.adverse_fills_delta > 0 else 0.0), 0.5)))
        cand.new_ewma_k = min(2.5, max(0.05, (1.0 - alpha_ewma) * base_ewma_k + alpha_ewma * obs_k))
    else:
        obs_k = min(2.5, max(0.05, 1.0 / max(cand.book_half_sp_bps * 2.0, 1.0)))
        cand.new_ewma_k = min(2.5, max(0.05, (1.0 - 0.05) * base_ewma_k + 0.05 * obs_k))
    return Flow.NEXT


def track_quote_lifetime(tk: QueueTick, cand: CoinQuote) -> Flow:
    """Measured quote lifetimes, uptime and T-KAN warm-up."""
    horizon_s = tk.horizon_s
    quote_refresh_ms = tk.quote_refresh_ms
    tick_fill_samples = tk.tick_fill_samples
    ts_ms = tk.ts_ms
    # Measured quote lifetime tracking: elapsed ms between quote placement and cancel/fill/requote.
    raw_hist_lt = cand.prev_s.get("quote_lifetimes_ms")
    cand.hist_lifetimes = [
        float(x)
        for x in (raw_hist_lt if isinstance(raw_hist_lt, list) else [])
        if isinstance(x, (int, float)) and math.isfinite(float(x)) and 0.0 < float(x) <= 86_400_000.0
    ]
    prev_bid_px_lt = cand.prev_s.get("last_bid_px")
    prev_ask_px_lt = cand.prev_s.get("last_ask_px")
    was_paused_prev = bool(cand.prev_s.get("paused"))
    had_resting_q = (
        not was_paused_prev
        and ((prev_bid_px_lt is not None) or (prev_ask_px_lt is not None))
    )
    prev_placed_raw = cand.prev_s.get("quote_placed_ms")
    if prev_placed_raw is None and had_resting_q:
        prev_placed_raw = cand.prev_s.get("observed_at_ms")
    try:
        prev_placed_ms = int(prev_placed_raw) if prev_placed_raw is not None else 0
    except (TypeError, ValueError):
        prev_placed_ms = 0
    bid_requoted = (
        (prev_bid_px_lt is None) != (cand.dec.bid_px is None)
        or (
            prev_bid_px_lt is not None
            and cand.dec.bid_px is not None
            and cand.mid > 0.0
            and (abs(float(cand.dec.bid_px) - float(prev_bid_px_lt)) / cand.mid) * 10_000.0 >= float(cand.coin_params.requote_threshold_bps)
        )
    )
    ask_requoted = (
        (prev_ask_px_lt is None) != (cand.dec.ask_px is None)
        or (
            prev_ask_px_lt is not None
            and cand.dec.ask_px is not None
            and cand.mid > 0.0
            and (abs(float(cand.dec.ask_px) - float(prev_ask_px_lt)) / cand.mid) * 10_000.0 >= float(cand.coin_params.requote_threshold_bps)
        )
    )
    elapsed_q_ms = (
        float(ts_ms - prev_placed_ms)
        if (had_resting_q and prev_placed_ms > 0 and ts_ms > prev_placed_ms)
        else 0.0
    )
    eff_max_age_ms = (
        float(cand.coin_params.max_quote_age_sec) * 1000.0
        if cand.coin_params.max_quote_age_sec > 0.0
        else horizon_s * 1000.0
    )
    eff_q_refresh_ms = (
        min(float(quote_refresh_ms), eff_max_age_ms)
        if (quote_refresh_ms is not None and math.isfinite(quote_refresh_ms) and quote_refresh_ms > 0.0)
        else None
    )
    aged_refresh = bool(
        had_resting_q
        and elapsed_q_ms > 0.0
        and (
            (eff_q_refresh_ms is not None and elapsed_q_ms >= eff_q_refresh_ms)
            or (cand.coin_params.max_quote_age_sec > 0.0 and elapsed_q_ms >= eff_max_age_ms)
        )
    )
    quote_lifecycle_event = bool(
        had_resting_q
        and (
            cand.fills_delta > 0
            or cand.pause_reason is not None
            or cand.lead_pulled
            or cand.is_dropped
            or bid_requoted
            or ask_requoted
            or aged_refresh
        )
    )
    has_new_quote = bool(
        cand.pause_reason is None
        and not cand.is_dropped
        and (cand.dec.bid_px is not None or cand.dec.ask_px is not None)
    )
    if quote_lifecycle_event and elapsed_q_ms > 0.0:
        tick_life_ms = min(elapsed_q_ms, 86_400_000.0)
        cand.hist_lifetimes.append(round(tick_life_ms, 1))
        cand.next_quote_placed_ms = ts_ms if has_new_quote else (prev_placed_ms if prev_placed_ms > 0 else None)
    elif had_resting_q and has_new_quote and prev_placed_ms > 0:
        cand.next_quote_placed_ms = prev_placed_ms
    else:
        cand.next_quote_placed_ms = ts_ms if has_new_quote else (prev_placed_ms if prev_placed_ms > 0 else None)
    cand.hist_lifetimes = cand.hist_lifetimes[-32:]
    cand.quote_lifetime_p50_ms = (
        round(float(np.median(cand.hist_lifetimes)), 1)
        if cand.hist_lifetimes
        else (
            round(min(max(50.0, float(cand.coin_params.quote_refresh_ms)), eff_max_age_ms), 1)
            if has_new_quote
            else 0.0
        )
    )

    cand.ticks_total_c = int(cand.prev_s.get("ticks_total") or 0) + 1
    cand.ticks_active_c = int(cand.prev_s.get("ticks_active") or 0) + (0 if cand.pause_reason is not None else 1)
    cand.uptime_pct_c = round((cand.ticks_active_c / max(cand.ticks_total_c, 1)) * 100.0, 1)
    cand.tkan_loaded_c = bool(
        (cand.tkan_fc is not None and cand.tkan_fc.is_fitted)
        or cand.tkan_state_out is not None
        or abs(cand.tkan_alpha_ic) > 0.0
        or abs(cand.tkan_tilt_bps) > 0.0
    )
    cand.tkan_warmup_pct_c = cand.tkan_warmup_pct
    if cand.tkan_warmup_pct_c is None and isinstance(cand.tkan_state_out, dict):
        mon = cand.tkan_state_out["monitor"] if isinstance(cand.tkan_state_out.get("monitor"), dict) else None
        if mon is not None:
            pairs_list = mon["pairs"] if isinstance(mon.get("pairs"), list) else []
            min_req = max(1, int(mon.get("min_samples") or 20))
            cand.tkan_warmup_pct_c = round(min(100.0, max(0.0, (len(pairs_list) / float(min_req)) * 100.0)), 1)
        elif cand.tkan_state_out.get("n_updates") is not None or cand.tkan_state_out.get("obs_count") is not None:
            n_obs = float(cand.tkan_state_out.get("n_updates") or cand.tkan_state_out.get("obs_count") or 0.0)
            min_req_f = max(1.0, float(cand.tkan_state_out.get("min_samples") or 20.0))
            cand.tkan_warmup_pct_c = round(min(100.0, max(0.0, (n_obs / min_req_f) * 100.0)), 1)

    if cand.fills_delta > 0:
        tick_fill_samples.append((cand.coin, int(cand.fills_delta), float(cand.realized_markout_bps), float(cand.mk_30s)))
    return Flow.NEXT
