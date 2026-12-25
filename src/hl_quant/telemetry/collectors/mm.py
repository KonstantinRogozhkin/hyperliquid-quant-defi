"""Avellaneda-Stoikov market-making collectors: calibration, hot-path latency, paper queue row and decomposition."""

from __future__ import annotations

from hl_quant.common.io import dict_or_empty
from hl_quant.telemetry.collectors.leaderboard import leaderboard_lookups
from hl_quant.telemetry.collectors.strategies import _emit_strategy_row
from hl_quant.telemetry.core import MetricsContext, _num, _PromBuilder


def collect_mm_calibration(b: _PromBuilder, ctx: MetricsContext) -> None:
    """8. Avellaneda-Stoikov MM calibration (kappa, R^2, depth curve) and hot-path latency bench."""
    overview = ctx.overview
    mm_cal = overview.get("mm_calibration")
    if isinstance(mm_cal, dict):
        for coin, cal in mm_cal.items():
            if not isinstance(cal, dict):
                continue
            mlbl = {"coin": coin}
            b.emit("hl_mm_calibration_kappa", cal.get("kappa_per_bp"), help_text="Empirical Poisson fill-intensity kappa per bp", labels=mlbl)
            b.emit("hl_mm_calibration_r2", cal.get("r2_fit"), help_text="Empirical kappa fit R^2", labels=mlbl)
            b.emit(
                "hl_mm_calibration_min_half_spread_bps",
                cal.get("implied_min_half_spread_bps"),
                help_text="Implied Avellaneda-Stoikov minimum half-spread bps",
                labels=mlbl,
            )
            b.emit("hl_mm_calibration_sigma_1s_bps", cal.get("empirical_sigma_1s_bps"), help_text="Empirical 1s volatility bps", labels=mlbl)
            d_curve = cal.get("depth_curve")
            if isinstance(d_curve, list) and d_curve:
                nz_depths = [
                    _num(pt.get("delta_bps")) or 0.0
                    for pt in d_curve
                    if isinstance(pt, dict) and ((_num(pt.get("hits")) or 0.0) > 0.0 or (_num(pt.get("fill_prob")) or 0.0) > 0.0)
                ]
                b.emit(
                    "hl_mm_calibration_nonzero_max_depth_bps",
                    max(nz_depths) if nz_depths else 0.0,
                    help_text="Maximum depth_curve delta_bps with non-zero empirical fills (0 catches calibration failure)",
                    labels=mlbl,
                )

    lat = overview.get("latency_bench")
    if isinstance(lat, dict):
        b.emit("hl_mm_tick_to_quote_p50_us", lat.get("p50_us"), help_text="Avellaneda-Stoikov hot-path tick-to-quote p50 microseconds")
        b.emit("hl_mm_tick_to_quote_p99_us", lat.get("p99_us"), help_text="Avellaneda-Stoikov hot-path tick-to-quote p99 microseconds")
        b.emit("hl_mm_throughput_ticks_per_sec", lat.get("throughput_ticks_per_sec"), help_text="Avellaneda-Stoikov hot-path throughput ticks/sec")


def collect_mm_paper_queue_strategy_row(b: _PromBuilder, ctx: MetricsContext) -> None:
    """``mm_paper_queue`` experiments strategy row (from ``mm_paper_queue`` or legacy ``mm_session``)."""
    overview = ctx.overview
    ap_st = ctx.ap_st
    total_open_pos = ctx.total_open_pos
    exp_open_pos = ctx.exp_open_pos
    _lb_fields, _lb_current_dd, _ = leaderboard_lookups(ctx)
    mm_sess_doc = overview["mm_paper_queue"] if isinstance(overview.get("mm_paper_queue"), dict) else overview.get("mm_session")
    if isinstance(mm_sess_doc, dict) and _num(mm_sess_doc.get("equity_usd")) is not None:
        mm_q_eq = _num(mm_sess_doc.get("equity_usd")) or 0.0
        mm_q_sc = _num(mm_sess_doc.get("starting_capital_usd")) or 10_000.0
        mm_q_ret = round((mm_q_eq - mm_q_sc) / mm_q_sc * 100.0, 4) if mm_q_sc > 0 else 0.0
        mm_q_net_r, mm_q_dd, mm_q_sh, mm_q_beta = _lb_fields("mm_paper_queue", mm_q_ret)
        mm_q_sums = dict_or_empty(mm_sess_doc.get("summaries"))
        mm_q_pos = sum(1 for v in mm_q_sums.values() if isinstance(v, dict) and abs(_num(v.get("inventory_usd")) or 0.0) > 0.01)
        mm_q_inv = sum(abs(_num(v.get("inventory_usd")) or 0.0) for v in mm_q_sums.values() if isinstance(v, dict))
        mm_q_allocated = False
        if isinstance(ap_st, dict):
            ap_alloc_map = ap_st.get("sleeve_allocations_usd")
            if isinstance(ap_alloc_map, dict) and (
                (_num(ap_alloc_map.get("mm_as_sleeve")) or 0.0) > 1.0
                or (_num(ap_alloc_map.get("mm_paper_queue")) or 0.0) > 1.0
            ):
                mm_q_allocated = True
            for sl_r in ap_st.get("sleeves") or []:
                if isinstance(sl_r, dict) and sl_r.get("name") in ("mm_as_sleeve", "mm_paper_queue") and (
                    (_num(sl_r.get("allocation_usd")) or 0.0) > 1.0
                    or (_num(sl_r.get("actual_weight_pct")) or 0.0) > 0.01
                    or (_num(sl_r.get("target_weight_pct")) or 0.0) > 0.01
                ):
                    mm_q_allocated = True
        if mm_q_allocated:
            total_open_pos += mm_q_pos
        else:
            exp_open_pos += mm_q_pos
        _emit_strategy_row(
            b,
            strategy="mm_paper_queue",
            category="Experiments",
            mode="paper",
            status_ok=True,
            equity_usd=mm_q_eq,
            starting_capital_usd=mm_q_sc,
            return_pct=mm_q_ret,
            net_return_pct=mm_q_net_r,
            net_pnl_usd=round(mm_q_eq - mm_q_sc, 2),
            funding_pnl_usd=0.0,
            costs_usd=0.0,
            live_apr_pct=0.0,
            open_positions=mm_q_pos,
            leverage=round(mm_q_inv / max(mm_q_eq, 1.0), 3),
            max_dd_pct=mm_q_dd,
            current_dd_pct=_lb_current_dd("mm_paper_queue"),
            fund_weight_pct=ctx.fund_weights_pct.get("mm_as_sleeve", ctx.fund_weights_pct.get("mm_paper_queue")),
            share_price=round(mm_q_eq / mm_q_sc, 6) if mm_q_sc > 0 else 1.0,
            sharpe_90d=mm_q_sh,
            beta_btc=mm_q_beta,
        )
    ctx.mm_sess_doc = mm_sess_doc
    ctx.total_open_pos = total_open_pos
    ctx.exp_open_pos = exp_open_pos


def collect_mm_decomposition(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13c. A-S MM v3 PnL decomposition, multi-horizon markout, quote lifetime and fill ratios."""
    mm_sess_doc = ctx.mm_sess_doc
    if isinstance(mm_sess_doc, dict) and isinstance(mm_sess_doc.get("summaries"), dict):
        for coin_k, csum in mm_sess_doc["summaries"].items():
            if not isinstance(csum, dict):
                continue
            c_name = str(csum.get("coin") or coin_k)
            for comp_name, field_name in (
                ("spread_capture", "cum_spread_capture_usd"),
                ("adverse_selection", "cum_adverse_selection_usd"),
                ("inventory_mtm", "cum_inventory_mtm_usd"),
                ("maker_fees", "cum_maker_fees_usd"),
                ("funding", "cum_funding_usd"),
            ):
                if csum.get(field_name) is not None:
                    b.emit(
                        "hl_mm_pnl_component_usd",
                        csum.get(field_name),
                        help_text="Market-maker cumulative PnL decomposition USD",
                        labels={"coin": c_name, "component": comp_name},
                    )
            for hz, mk_field in (
                ("1s", "vw_markout_1s_bps"),
                ("5s", "vw_markout_5s_bps"),
                ("15s", "vw_markout_15s_bps"),
                ("30s", "vw_markout_30s_bps"),
                ("60s", "vw_markout_60s_bps"),
            ):
                if csum.get(mk_field) is not None:
                    b.emit(
                        "hl_mm_markout_bps",
                        csum.get(mk_field),
                        help_text="Volume-weighted MM post-fill markout bps by horizon",
                        labels={"coin": c_name, "horizon": hz},
                    )
            if csum.get("quote_lifetime_p50_ms") is not None:
                b.emit("hl_mm_quote_lifetime_p50_ms", csum.get("quote_lifetime_p50_ms"), help_text="MM median quote lifetime ms", labels={"coin": c_name})
            if csum.get("fill_ratio_bid_pct") is not None:
                b.emit("hl_mm_fill_ratio_pct", csum.get("fill_ratio_bid_pct"), help_text="MM quote fill ratio % by side", labels={"coin": c_name, "side": "bid"})
            if csum.get("fill_ratio_ask_pct") is not None:
                b.emit("hl_mm_fill_ratio_pct", csum.get("fill_ratio_ask_pct"), help_text="MM quote fill ratio % by side", labels={"coin": c_name, "side": "ask"})
            if csum.get("lead_pull_saved_bps") is not None:
                b.emit("hl_mm_lead_pull_saved_bps", csum.get("lead_pull_saved_bps"), help_text="Estimated markout saved on lead-lag quote pulls bps", labels={"coin": c_name})


def collect_mm_diagnostics(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13f. MM diagnostics: active T-KAN IC by coin, active quoting ratio, horizon-to-calibration ratio."""
    diag = ctx.diag
    mm_dm = dict_or_empty(diag.get("mm_diagnostics_metrics"))
    for coin_k, ic_v in (mm_dm.get("tkan_active_ic_by_coin") or {}).items():
        b.emit("hl_mm_tkan_active_ic", ic_v, help_text="Active T-KAN microprice IC by coin", labels={"coin": str(coin_k)})
    if mm_dm.get("active_quoting_ratio") is not None:
        b.emit("hl_mm_active_quoting_ratio", mm_dm.get("active_quoting_ratio"), help_text="Share of MM universe coins actively quoting (not paused)")
    if mm_dm.get("horizon_to_calib_ratio") is not None:
        b.emit("hl_mm_horizon_to_calib_ratio", mm_dm.get("horizon_to_calib_ratio"), help_text="Ratio of median quote lifetime to toxicity calibration window")
