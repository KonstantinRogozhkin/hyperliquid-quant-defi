"""The coin's row in ``summary.json``."""

from __future__ import annotations

import numpy as np

from hl_quant.alpha.mm.toxicity import evaluate_toxic_coin_eviction
from hl_quant.apps.mm_as.paper_markouts import (
    _build_historical_60s_price_lookup,
    _resolve_and_record_pending_60s_markouts,
    _update_model_challengers,
)
from hl_quant.apps.mm_as.paper_state import _is_recoverable_adverse_pause_reason
from hl_quant.apps.mm_as.queue.context import CoinQuote, Flow, QueueTick


def commit_coin(tk: QueueTick, cand: CoinQuote) -> Flow:
    """Mature the 60s markouts, update the challengers and write the coin's summary row."""
    bus_trades_cache = tk.bus_trades_cache
    data_root = tk.data_root
    http_client = tk.http_client
    info_url = tk.info_url
    obs_utc = tk.obs_utc
    price_history_by_coin = tk.price_history_by_coin
    summaries = tk.summaries
    toxic_evicted_coins = tk.toxic_evicted_coins
    toxic_eviction_enabled = tk.toxic_eviction_enabled
    ts_ms = tk.ts_ms
    synth_key_q = "synthetic_vw_markout_60s_bps" if cand.prev_s.get("synthetic_vw_markout_60s_bps") is not None else "vw_markout_60s_bps"
    synth_vw_60s = cand._upd_mk(synth_key_q, cand.mk_60s, cand.base_60s)
    new_pending_60s: list[tuple[str, float, float, float, int]] = []
    if not cand.is_dropped and cand.fills_delta > 0:
        prev_bid_px = float(cand.prev_s.get("last_bid_px") or cand.prev_s.get("bid_px") or 0.0)
        prev_ask_px = float(cand.prev_s.get("last_ask_px") or cand.prev_s.get("ask_px") or 0.0)
        # The job runs every 15 minutes. A quote of the previous run was cancelled long before this fill (which
        # is dated "now"): its price would book the whole 15-minute move as a 60s markout, always against us.
        # The P&L books such a fill at a half-spread from the current mid less the adverse move that caused it
        # (``adverse_cost_bps``), and so does the markout: at an unchanged mid both give the same bps.
        quote_life_ms = 1_000.0 * max(tk.horizon_s, float(cand.coin_params.max_quote_age_sec))
        if cand.coin_prev_obs_ms > 0 and ts_ms - cand.coin_prev_obs_ms > quote_life_ms:
            earned_bps = cand.fill_half_sp_bps - cand.adverse_cost_bps
            prev_bid_px = cand.mid * (1.0 - earned_bps / 1e4)
            prev_ask_px = cand.mid * (1.0 + earned_bps / 1e4)
        if cand.bid_fill_d > 0:
            f_px_b = (
                prev_bid_px
                if prev_bid_px > 0.0
                else (float(cand.dec.bid_px) if cand.dec.bid_px is not None else cand.mid * (1.0 - cand.fill_half_sp_bps / 1e4))
            )
            new_pending_60s.append(("bid", f_px_b, cand.coin_params.base_order_usd * cand.bid_fill_d, cand.eff_maker_fee, int(cand.bid_fill_d)))
        if cand.ask_fill_d > 0:
            f_px_a = (
                prev_ask_px
                if prev_ask_px > 0.0
                else (float(cand.dec.ask_px) if cand.dec.ask_px is not None else cand.mid * (1.0 + cand.fill_half_sp_bps / 1e4))
            )
            new_pending_60s.append(("ask", f_px_a, cand.coin_params.base_order_usd * cand.ask_fill_d, cand.eff_maker_fee, int(cand.ask_fill_d)))
    hist_60s_lookup = _build_historical_60s_price_lookup(
        cand.prev_s,
        coin=cand.coin,
        now_ms=ts_ms,
        data_root=data_root,
        http_client=http_client,
        info_url=info_url,
        explicit_history=(price_history_by_coin.get(cand.coin) if price_history_by_coin is not None else None),
        bus_trades_cache=bus_trades_cache,
    )
    mk60_fields = _resolve_and_record_pending_60s_markouts(
        cand.prev_s,
        now_ms=ts_ms,
        mid_px=cand.mid,
        new_fills=new_pending_60s,
        synthetic_vw_60s_bps=synth_vw_60s,
        historical_price_lookup=hist_60s_lookup,
        total_fills_count=cand.new_fills,
    )
    challengers_c = _update_model_challengers(
        cand.prev_s,
        mid_px=cand.mid,
        microprice_px=cand.micro_px,
        tkan_tilt_bps=cand.tkan_tilt_bps,
        half_sp_bps=cand.half_sp_bps,
        eff_maker_fee=cand.eff_maker_fee,
        move_bps=cand.move_bps,
        adverse_cost_bps=cand.adverse_cost_bps,
        order_usd=cand.coin_params.base_order_usd,
        non_adverse_fills_delta=cand.non_adverse_fills_delta,
        active_quoting=(cand.pause_reason is None and not cand.is_dropped),
        had_resting_quote=False if cand.is_dropped else None,
        quote_replaced=True,
    )

    if abs(cand.new_inv_usd) <= 1e-6:
        next_inv_open_ms: int | None = None
    elif abs(cand.prev_inv_usd) <= 1e-6 or (cand.prev_inv_usd * cand.new_inv_usd < 0.0):
        next_inv_open_ms = ts_ms
    else:
        next_inv_open_ms = cand.prev_inv_open_ms if cand.prev_inv_open_ms > 0 else ts_ms

    summaries[cand.coin] = {
        "coin": cand.coin,
        "fills_count": cand.new_fills,
        "adverse_fills_count": cand.prev_adv_fills + cand.adverse_fills_delta,
        "non_adverse_fills_count": cand.prev_non_adv_fills + cand.non_adverse_fills_delta,
        "vw_markout_1s_bps": cand._upd_mk("vw_markout_1s_bps", cand.mk_1s, cand.base_1s),
        "vw_markout_5s_bps": round(cand.new_mk, 3),
        "vw_markout_15s_bps": cand._upd_mk("vw_markout_15s_bps", cand.mk_15s, cand.base_15s),
        "vw_markout_30s_bps": cand._upd_mk("vw_markout_30s_bps", cand.mk_30s, cand.base_30s),
        **mk60_fields,
        "model_challengers": challengers_c,
        "ewma_markout_bps": round(cand.new_ewma_mk, 4),
        "ewma_kappa": round(cand.new_ewma_k, 4),
        "net_pnl_usd": round(cand.prev_net + cand.tick_coin_pnl, 4),
        "cum_spread_capture_usd": round(cand.prev_sc + cand.spread_cap_delta, 4),
        "cum_adverse_selection_usd": round(cand.prev_as + cand.adv_sel_delta, 4),
        "cum_inventory_mtm_usd": round(cand.prev_im + cand.inv_mtm_pnl, 4),
        "cum_maker_fees_usd": round(cand.prev_mf + cand.maker_fee_delta, 4),
        "cum_funding_usd": round(cand.prev_fn + cand.funding_pnl, 4),
        "ewma_sigma_1s_bps": round(cand.new_ewma_sig_1s, 4),
        "bid_quotes_count": cand.prev_bid_q,
        "ask_quotes_count": cand.prev_ask_q,
        "bid_fills_count": cand.new_bid_fills,
        "ask_fills_count": cand.new_ask_fills,
        "fill_ratio_bid_pct": round((cand.new_bid_fills / cand.prev_bid_q) * 100.0, 2) if cand.prev_bid_q > 0 else 0.0,
        "fill_ratio_ask_pct": round((cand.new_ask_fills / cand.prev_ask_q) * 100.0, 2) if cand.prev_ask_q > 0 else 0.0,
        "quote_lifetime_p50_ms": cand.quote_lifetime_p50_ms,
        "quote_lifetimes_ms": cand.hist_lifetimes,
        "quote_placed_ms": cand.next_quote_placed_ms,
        "lead_pull_saved_bps": cand.new_saved_bps,
        "avg_half_spread_bps": round(cand.half_sp_bps, 2),
        "bid_half_spread_bps": round(float(cand.dec.bid_half_spread_bps), 4),
        "ask_half_spread_bps": round(float(cand.dec.ask_half_spread_bps), 4),
        "signed_vpin": round(cand.coin_signed_vpin, 4),
        "median_book_spread_bps": round(cand.book_half_sp_bps * 2.0, 2),
        "inventory_usd": round(cand.new_inv_usd, 2),
        **({"inventory_open_ts_ms": next_inv_open_ms} if next_inv_open_ms is not None else {}),
        "arrival_progress": round(cand.new_progress, 4),
        "calibrated_adverse_bps": round(cand.cal_adverse_cap, 3),
        "depth_toxicity_bps": round(cand.depth_tox_bps, 4),
        "lead_active": cand.lead_active,
        "lead_basis_bps": round(cand.new_lead_basis_bps, 4) if cand.new_lead_basis_bps is not None else None,
        "lead_basis_updated_ms": ts_ms if cand.lead_ref_moved else cand.prev_basis_ms,
        "lead_ref_px": cand.lead_ref_px,
        "lead_impulse_bps": round(cand.lead_impulse_bps, 4),
        "lead_pulls_count": int(cand.prev_s.get("lead_pulls_count") or 0) + cand.lead_pulls_delta,
        "liq_cascade_bias": round(cand.coin_liq_bias, 4),
        "funding_apr_pct": round(cand.coin_funding_apr, 2),
        "funding_rate_1h_bps": round(cand.coin_funding_1h_bps, 4),
        "maker_fee_bps": round(cand.eff_maker_fee, 4),
        "hip3_growth_mode": cand.coin_hip3_growth,
        "is_growth_mode": cand.coin_hip3_growth,
        "paused": bool(cand.pause_reason is not None),
        "halt_reason": cand.pause_reason,
        "adverse_pause_since_ms": (
            (cand.next_adv_pause_since_ms if cand.next_adv_pause_since_ms is not None else (int(cand.prev_s.get("adverse_pause_since_ms") or 0) or ts_ms))
            if _is_recoverable_adverse_pause_reason(cand.pause_reason)
            else None
        ),
        "adverse_recovery_until_fills": (
            cand.next_adv_recovery_until
            if (
                cand.next_adv_recovery_until is not None
                and not _is_recoverable_adverse_pause_reason(cand.pause_reason)
                and cand.new_fills < cand.next_adv_recovery_until
            )
            else None
        ),
        "ticks_total": cand.ticks_total_c,
        "ticks_active": cand.ticks_active_c,
        "active_quoting_uptime_pct": cand.uptime_pct_c,
        "calibration_age_min": cand.cal_age_min,
        "calibration_stale": cand.cal_stale,
        "last_mid_px": round(cand.mid, 6),
        "last_fair_px": round(cand.dec.fair_px, 6),
        "last_bid_px": cand.dec.bid_px,
        "last_ask_px": cand.dec.ask_px,
        "observed_at_ms": ts_ms,
        "last_funding_accrual_ms": cand.next_fund_wm_q,
        "tkan_observed_at_ms": ts_ms,
        "updated_at_utc": obs_utc,
        "tkan_weights_loaded": cand.tkan_loaded_c,
        **({"tkan_warmup_pct": cand.tkan_warmup_pct_c} if cand.tkan_warmup_pct_c is not None else {}),
        "tkan_tilt_bps": round(cand.tkan_tilt_bps, 4),
        "tkan_alpha_ic": round(cand.tkan_alpha_ic, 4),
        "tkan_confidence_scale": round(cand.tkan_confidence_scale, 4),
        "tkan_decayed": bool(cand.tkan_decayed),
        **(
            {
                "tkan_inference_p99_us": round(float(np.percentile(cand.hist_inf_us, 99)), 2),
                "tkan_inference_p50_us": round(float(np.percentile(cand.hist_inf_us, 50)), 2),
                "tkan_inference_latencies_us": cand.hist_inf_us,
            }
            if cand.hist_inf_us
            else {}
        ),
        **({"tkan_state": cand.tkan_state_out} if cand.tkan_state_out is not None else {}),
    }
    if toxic_eviction_enabled and cand.coin not in toxic_evicted_coins:
        upd_row = summaries[cand.coin]
        upd_mk60_raw = upd_row.get("vw_markout_60s_bps")
        if upd_mk60_raw is None:
            upd_mk60_raw = upd_row.get("realized_vw_markout_60s_bps")
        post_tox = evaluate_toxic_coin_eviction(
            cand.coin,
            vw_markout_60s_bps=float(upd_mk60_raw) if upd_mk60_raw is not None else 0.0,
            vw_markout_1s_bps=float(upd_row.get("vw_markout_1s_bps") or 0.0),
            fills=int(upd_row.get("fills_count") or 0),
            adverse_fills=int(upd_row.get("adverse_fills_count") or 0),
        )
        if post_tox.evicted:
            toxic_evicted_coins[cand.coin] = post_tox.reason
            summaries[cand.coin]["paused"] = True
            summaries[cand.coin]["halt_reason"] = f"toxic_coin_evicted:{post_tox.reason}"
    return Flow.NEXT
