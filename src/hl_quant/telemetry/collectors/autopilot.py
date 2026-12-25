"""Capital Autopilot master vault collectors: state, strategy row, P&L bridge, Crisis-CTA row and churn gates."""

from __future__ import annotations

from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.domain.sleeve_pnl import read_cta_pnl
from hl_quant.execution.fund_halt import fund_view
from hl_quant.hl_portfolio_dashboard import normalize_autopilot_state
from hl_quant.telemetry.collectors.leaderboard import leaderboard_lookups
from hl_quant.telemetry.collectors.strategies import _emit_strategy_row
from hl_quant.telemetry.core import MetricsContext, _nav_guard_active, _num, _PromBuilder


def collect_autopilot(b: _PromBuilder, ctx: MetricsContext) -> None:
    """9b. Global circuit breaker, Capital Autopilot master vault deep metrics and liquidity ladder."""
    overview = ctx.overview
    raw_ap_st = overview.get("autopilot")
    cb = overview.get("circuit_breaker")
    cb_tripped = 1.0 if (isinstance(cb, dict) and bool(cb.get("tripped"))) else 0.0
    b.emit("hl_global_circuit_breaker_tripped", cb_tripped, help_text="1 if Global Emergency Circuit Breaker is tripped, 0 otherwise")
    # Testnet troubles trip the shared latch without stopping the fund, so the fund has its own gauge.
    b.emit(
        "hl_fund_circuit_breaker_tripped",
        isinstance(cb, dict) and (not isinstance(cb.get("reasons") or [], list) or bool(fund_view(cb)["tripped"])),
        help_text="1 while the circuit breaker stops new risk in the paper fund and its books",
    )
    ap_st = normalize_autopilot_state(raw_ap_st) if isinstance(raw_ap_st, dict) else raw_ap_st
    ap_nav_guards = 0
    if isinstance(ap_st, dict):
        ap_nav_guards = int(ap_st.get("nav_guard_triggers", 0) or 0)
        b.emit("hl_autopilot_gross_equity_usd", ap_st.get("gross_equity_usd"), help_text="Capital Autopilot master gross equity USD")
        b.emit("hl_autopilot_net_equity_usd", ap_st.get("net_equity_usd"), help_text="Capital Autopilot master net HWM equity USD")
        b.emit("hl_autopilot_gross_return_pct", ap_st.get("gross_return_pct"), help_text="Capital Autopilot gross return %")
        b.emit("hl_autopilot_net_return_pct", ap_st.get("net_return_pct"), help_text="Capital Autopilot net HWM return %")
        b.emit("hl_autopilot_gross_share_price", ap_st.get("gross_share_price"), help_text="Capital Autopilot gross NAV share price")
        b.emit("hl_autopilot_net_share_price", ap_st.get("net_share_price"), help_text="Capital Autopilot net HWM share price")
        b.emit("hl_autopilot_hwm_share_price", ap_st.get("hwm_net_share_price"), help_text="Capital Autopilot high-water mark share price")
        b.emit("hl_autopilot_cum_mgmt_fee_usd", ap_st.get("cum_mgmt_fee_usd"), help_text="Capital Autopilot cumulative management fee USD")
        b.emit("hl_autopilot_cum_perf_fee_usd", ap_st.get("cum_perf_fee_usd"), help_text="Capital Autopilot cumulative HWM perf fee USD")
        b.emit("hl_autopilot_cum_rebalance_cost_usd", ap_st.get("cum_rebalance_cost_usd"), help_text="Capital Autopilot cumulative rebalance cost USD")
        b.emit("hl_autopilot_rebalances_total", ap_st.get("rebalances_count"), metric_type="counter", help_text="Capital Autopilot deadband rebalances executed")
        b.emit(
            "hl_autopilot_nav_guard_triggers_total",
            ap_nav_guards,
            metric_type="counter",
            help_text="Capital Autopilot bounded NAV guard triggers",
        )
        ap_rt = ap_st.get("risk_telemetry")
        if isinstance(ap_rt, dict):
            ap_sleeves_raw = ap_st.get("sleeves")
            if (
                "pre_rebalance_max_drift_pct" not in ap_rt
                and isinstance(ap_sleeves_raw, list)
                and ap_sleeves_raw
            ):
                eff_drift: Any = round(
                    max(
                        (abs(_num(s.get("drift_pct")) or 0.0) for s in ap_sleeves_raw if isinstance(s, dict)),
                        default=0.0,
                    ),
                    3,
                )
            else:
                eff_drift = ap_rt.get("max_weight_drift_pct")
            b.emit("hl_autopilot_gross_leverage", ap_rt.get("gross_leverage"), help_text="Capital Autopilot weighted gross leverage")
            b.emit("hl_autopilot_leverage_30d_max", ap_rt.get("leverage_30d_max"), help_text="Capital Autopilot 30D max weighted leverage")
            b.emit("hl_autopilot_max_drift_pct", eff_drift, help_text="Capital Autopilot max sleeve drift vs target %")
            b.emit("hl_autopilot_directional_exposure_pct", ap_rt.get("net_directional_exposure_pct"), help_text="Capital Autopilot net directional exposure %")
            b.emit("hl_autopilot_directional_sleeve_pct", ap_rt.get("directional_sleeve_pct"), help_text="Capital Autopilot Crisis-CTA sleeve weight %")
            b.emit("hl_autopilot_reserve_sleeve_pct", ap_rt.get("reserve_sleeve_pct"), help_text="Capital Autopilot total reserve (Tier-0 + HLP) weight %")
            b.emit("hl_autopilot_tier0_reserve_pct", ap_rt.get("tier0_reserve_pct"), help_text="Capital Autopilot Tier-0 HyperEVM stable lending reserve weight %")
            b.emit("hl_autopilot_hlp_reserve_pct", ap_rt.get("hlp_reserve_pct"), help_text="Capital Autopilot HLP reserve weight % (capped <= 10%)")
            if ap_rt.get("tier0_lending_apr_pct") is not None:
                b.emit("hl_autopilot_tier0_lending_apr_pct", ap_rt.get("tier0_lending_apr_pct"), help_text="Live Tier-0 stable lending reserve APR %")
            if ap_rt.get("netting_fee_savings_usd") is not None:
                b.emit("hl_portfolio_netting_savings_usd", ap_rt.get("netting_fee_savings_usd"), help_text="Estimated cross-sleeve portfolio netting fee savings USD")
            if ap_rt.get("netting_efficiency_pct") is not None:
                b.emit("hl_portfolio_netting_efficiency_pct", ap_rt.get("netting_efficiency_pct"), help_text="Cross-sleeve portfolio netting efficiency %")
        # The fund also holds a book through the overlay, which is not in the sleeve weights.
        overlay = dict_or_empty(ap_st.get("portable_alpha_overlay_usd"))
        gross_usd = _num(ap_st.get("gross_equity_usd")) or 0.0
        for sl in ap_st.get("sleeves") or []:
            if not isinstance(sl, dict) or not sl.get("name"):
                continue
            s_lbl = {"sleeve": str(sl["name"]), "category": str(sl.get("category") or "")}
            b.emit("hl_autopilot_sleeve_target_pct", sl.get("target_weight_pct"), help_text="Autopilot sleeve target weight %", labels=s_lbl)
            b.emit("hl_autopilot_sleeve_actual_pct", sl.get("actual_weight_pct"), help_text="Autopilot sleeve actual weight %", labels=s_lbl)
            b.emit("hl_autopilot_sleeve_drift_pct", sl.get("drift_pct"), help_text="Autopilot sleeve weight drift %", labels=s_lbl)
            b.emit("hl_autopilot_sleeve_allocation_usd", sl.get("allocation_usd"), help_text="Autopilot sleeve allocation USD", labels=s_lbl)
            overlay_pct = (_num(overlay.get(sl["name"])) or 0.0) / gross_usd * 100.0 if gross_usd > 0.0 else 0.0
            ctx.fund_weights_pct[str(sl["name"])] = round((_num(sl.get("actual_weight_pct")) or 0.0) + overlay_pct, 4)
        cta_assets = (ap_st.get("cta_state") or {}).get("assets") or {}
        if isinstance(cta_assets, dict):
            for coin, ainfo in cta_assets.items():
                if not isinstance(ainfo, dict):
                    continue
                clbl = {"coin": str(coin)}
                b.emit("hl_autopilot_cta_signal", ainfo.get("tsmom_signal"), help_text="Crisis-CTA multi-horizon TSMOM signal [-1..+1]", labels=clbl)
                b.emit("hl_autopilot_cta_weight", ainfo.get("weight"), help_text="Crisis-CTA asset weight inside CTA sleeve", labels=clbl)
                b.emit("hl_autopilot_cta_ann_vol_pct", ainfo.get("ann_vol_pct"), help_text="Crisis-CTA 20d realized annualized volatility %", labels=clbl)

    ap_rt_global = (ap_st.get("risk_telemetry") or {}) if isinstance(ap_st, dict) else {}
    ap_ll_global = (ap_rt_global.get("liquidity_ladder") or {}) if isinstance(ap_rt_global, dict) else {}
    b.emit(
        "hl_autopilot_liquidity_t0_pct",
        ap_ll_global["t0_instant_pct"] if ap_ll_global.get("t0_instant_pct") is not None else 0.0,
        help_text="Autopilot T+0 instant liquidity share (% of gross equity)",
    )
    b.emit(
        "hl_autopilot_liquidity_t4d_pct",
        ap_ll_global["t4d_locked_pct"] if ap_ll_global.get("t4d_locked_pct") is not None else 0.0,
        help_text="Autopilot T+4d locked liquidity share (% of gross equity)",
    )
    ctx.ap_st = ap_st
    ctx.ap_nav_guards = ap_nav_guards


def collect_autopilot_strategy_row(b: _PromBuilder, ctx: MetricsContext) -> None:
    """``neutral_autopilot`` master-vault strategy row with allocation-weighted live APR."""
    ap_st = ctx.ap_st
    sp_live_apr = ctx.sp_live_apr
    sleeve_apr_map = ctx.sleeve_apr_map
    _lb_fields, _lb_current_dd, _ = leaderboard_lookups(ctx)
    if isinstance(ap_st, dict):
        eq = _num(ap_st.get("gross_equity_usd")) or 0.0
        sc = _num(ap_st.get("starting_capital_usd")) or 250_000.0
        ret = _num(ap_st.get("gross_return_pct")) or 0.0
        net_r_st = _num(ap_st.get("net_return_pct"))
        net_r, max_dd, sh90, beta = _lb_fields("autopilot", ret)
        ap_rt = ap_st.get("risk_telemetry") or {}
        sleeves_list = [s for s in (ap_st.get("sleeves") or []) if isinstance(s, dict)]
        active_sleeves = sum(1 for s in sleeves_list if (_num(s.get("allocation_usd")) or 0.0) > 1.0)
        if sleeves_list:
            ap_live_apr = round(
                sum(
                    ((_num(s.get("actual_weight_pct")) or 0.0) / 100.0)
                    * sleeve_apr_map.get(str(s.get("name") or ""), 0.0)
                    for s in sleeves_list
                ),
                2,
            )
            b.emit(
                "hl_autopilot_live_apr_uncovered_weight_pct",
                round(
                    sum(_num(s.get("actual_weight_pct")) or 0.0 for s in sleeves_list if str(s.get("name") or "") not in sleeve_apr_map),
                    2,
                ),
                help_text="Fund weight % in sleeves without an observable carry rate (counted as 0% in its live APR)",
            )
        else:
            ap_live_apr = sp_live_apr
        _emit_strategy_row(
            b,
            strategy="neutral_autopilot",
            category="Master Vault",
            mode="paper",
            status_ok=not _nav_guard_active(ap_st),
            equity_usd=eq,
            starting_capital_usd=sc,
            return_pct=ret,
            net_return_pct=net_r_st if net_r_st is not None else net_r,
            net_pnl_usd=round(
                (net_eq if (net_eq := _num(ap_st.get("net_equity_usd"))) is not None else eq) - sc,
                2,
            ),
            funding_pnl_usd=0.0,
            costs_usd=round(
                (_num(ap_st.get("cum_mgmt_fee_usd")) or 0.0)
                + (_num(ap_st.get("cum_perf_fee_usd")) or 0.0)
                + (_num(ap_st.get("accrued_perf_fee_usd")) or 0.0)
                + (_num(ap_st.get("cum_rebalance_cost_usd")) or 0.0)
                + (_num((ap_st.get("cta_state") or {}).get("cum_cost_usd")) or 0.0),
                4,
            ),
            live_apr_pct=ap_live_apr,
            open_positions=active_sleeves,
            leverage=_num(ap_rt.get("gross_leverage")) or 0.0,
            max_dd_pct=max_dd,
            current_dd_pct=_lb_current_dd("autopilot"),
            share_price=_num(ap_st.get("gross_share_price")) or (eq / sc if sc > 0 else 1.0),
            sharpe_90d=sh90,
            beta_btc=beta,
        )


def collect_autopilot_attribution(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13b. Autopilot P&L bridge, rebalance reasons, turnover and look-through allocation."""
    diag = ctx.diag
    ap_st = ctx.ap_st
    ap_attr = dict_or_empty(diag.get("autopilot_attribution"))
    for s_row in ap_attr.get("sleeves") or []:
        if not isinstance(s_row, dict) or not s_row.get("sleeve"):
            continue
        slbl = {"sleeve": str(s_row["sleeve"])}
        b.emit("hl_autopilot_sleeve_pnl_usd", s_row.get("pnl_itd_usd"), help_text="Autopilot sleeve ITD PnL contribution USD", labels=slbl)
        b.emit("hl_autopilot_actual_weight_pct", s_row.get("actual_weight_pct"), help_text="Autopilot actual sleeve weight %", labels=slbl)
    if isinstance(ap_st, dict) and not ap_attr.get("sleeves"):
        for s_row in ap_st.get("sleeves") or []:
            if isinstance(s_row, dict) and s_row.get("name"):
                b.emit(
                    "hl_autopilot_actual_weight_pct",
                    s_row.get("actual_weight_pct"),
                    help_text="Autopilot actual sleeve weight %",
                    labels={"sleeve": str(s_row["name"])},
                )
    for r_reason, r_cnt in (ap_attr.get("rebalance_reasons") or {}).items():
        b.emit(
            "hl_autopilot_rebalance_reason_total",
            r_cnt,
            metric_type="counter",
            help_text="Autopilot rebalance count by reason",
            labels={"reason": r_reason},
        )
    if ap_attr.get("cum_turnover_usd") is not None:
        b.emit("hl_autopilot_cum_turnover_usd", ap_attr.get("cum_turnover_usd"), help_text="Autopilot cumulative rebalance turnover USD")
    lt = dict_or_empty(ap_attr.get("lookthrough"))
    if lt.get("lookthrough_idle_cash_pct") is not None:
        b.emit("hl_portfolio_lookthrough_idle_cash_pct", lt.get("lookthrough_idle_cash_pct"), help_text="Look-through portfolio idle cash at 0% yield (%)")
    if lt.get("lookthrough_hlp_pct") is not None:
        b.emit("hl_portfolio_lookthrough_hlp_pct", lt.get("lookthrough_hlp_pct"), help_text="Look-through total HLP allocation across master and child sleeves (%)")
    if lt.get("expected_blended_net_apr_pct") is not None:
        b.emit("hl_portfolio_expected_blended_net_apr_pct", lt.get("expected_blended_net_apr_pct"), help_text="Look-through weighted expected net APR %")
    if lt.get("net_btc_beta") is not None:
        b.emit("hl_portfolio_net_btc_beta", lt.get("net_btc_beta"), help_text="Portfolio look-through net BTC beta")
    ctx.ap_attr = ap_attr


def collect_crisis_cta_row(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13d. ``crisis_cta`` directional sleeve strategy row derived from the Autopilot CTA state."""
    ap_st = ctx.ap_st
    if isinstance(ap_st, dict):
        cta_st = dict_or_empty(ap_st.get("cta_state"))
        cta_alloc = _num((ap_st.get("sleeve_allocations_usd") or {}).get("crisis_cta")) or 0.0
        ledger = read_cta_pnl(cta_st)
        cta_pnl = ledger.net_usd
        if cta_alloc > 0.0 or cta_pnl != 0.0:
            cta_eq = round(cta_alloc, 2) if cta_alloc > 0.0 else round(max(0.0, cta_pnl), 2)
            cta_base = max(cta_alloc - cta_pnl, 1.0) if cta_alloc > 0.0 else max(cta_eq, 1.0)
            cta_ret = round((cta_pnl / cta_base) * 100.0, 4) if cta_alloc > 0.0 else 0.0
            cta_w = dict_or_empty(cta_st.get("weights"))
            _emit_strategy_row(
                b,
                strategy="crisis_cta",
                category="Directional CTA",
                mode="paper",
                status_ok=True,
                equity_usd=cta_eq,
                starting_capital_usd=round(cta_base, 2),
                return_pct=cta_ret,
                net_return_pct=cta_ret,
                net_pnl_usd=round(cta_pnl, 2),
                funding_pnl_usd=round(ledger.funding_usd, 2),
                costs_usd=round(ledger.fees_usd, 2),
                live_apr_pct=0.0,
                open_positions=sum(1 for v in cta_w.values() if abs(_num(v) or 0.0) > 1e-6),
                leverage=round(sum(abs(_num(v) or 0.0) for v in cta_w.values()), 3),
                max_dd_pct=0.0,
                share_price=round(1.0 + cta_ret / 100.0, 6),
            )


def collect_autopilot_churn(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13f. Autopilot target-jump turnover, unattributed PnL, max sleeve NAV move and INV-01 threshold."""
    diag = ctx.diag
    ap_st = ctx.ap_st
    ap_attr = ctx.ap_attr
    if diag.get("autopilot_target_jump_turnover_24h_pct") is not None:
        b.emit("hl_autopilot_target_jump_turnover_24h_pct", diag.get("autopilot_target_jump_turnover_24h_pct"), help_text="Autopilot 24h rebalance turnover % driven by optimizer target jumps")
    if diag.get("autopilot_unattributed_pnl_abs_usd") is not None:
        b.emit("hl_autopilot_unattributed_pnl_abs_usd", diag.get("autopilot_unattributed_pnl_abs_usd"), help_text="Absolute unattributed master vault PnL USD")

    ap_max_nav_move = _num(diag.get("autopilot_max_sleeve_nav_move_24h_pct"))
    if ap_max_nav_move is None:
        ap_max_nav_move = _num(ap_attr.get("max_sleeve_nav_move_24h_pct"))
    if ap_max_nav_move is None and isinstance(ap_st, dict):
        ap_rt_mv = dict_or_empty(ap_st.get("risk_telemetry"))
        ap_max_nav_move = _num(ap_st.get("max_sleeve_nav_move_24h_pct"))
        if ap_max_nav_move is None:
            ap_max_nav_move = _num(ap_rt_mv.get("max_sleeve_nav_move_24h_pct"))
    if ap_max_nav_move is None and (
        isinstance(ap_st, dict) or bool(ap_attr) or diag.get("autopilot_target_jump_turnover_24h_pct") is not None
    ):
        ap_max_nav_move = 0.0
    if ap_max_nav_move is not None:
        b.emit(
            "hl_autopilot_max_sleeve_nav_move_24h_pct",
            max(0.0, ap_max_nav_move),
            help_text="Maximum 24h sleeve NAV percentage move used to gate Autopilot target-jump churn alerts",
        )

    ap_unattr_thresh = _num(diag.get("autopilot_unattributed_pnl_threshold_usd"))
    if ap_unattr_thresh is None and (
        isinstance(ap_st, dict) or bool(ap_attr) or diag.get("autopilot_unattributed_pnl_abs_usd") is not None
    ):
        ap_recon = dict_or_empty(ap_attr.get("reconciliation"))
        sum_sl_pnl = _num(ap_recon.get("sum_sleeve_pnl_usd"))
        if sum_sl_pnl is None and isinstance(ap_attr.get("sleeves"), list) and ap_attr["sleeves"]:
            sum_sl_pnl = sum(
                _num(s.get("pnl_itd_usd")) or 0.0 for s in ap_attr["sleeves"] if isinstance(s, dict)
            )
        if sum_sl_pnl is None and isinstance(ap_st, dict):
            ap_ge = _num(ap_st.get("gross_equity_usd"))
            ap_sc = _num(ap_st.get("starting_capital_usd"))
            if ap_ge is not None and ap_sc is not None:
                sum_sl_pnl = ap_ge - ap_sc
        ap_unattr_thresh = round(0.02 * abs(sum_sl_pnl or 0.0) + 5.0, 2)
    if ap_unattr_thresh is not None:
        b.emit(
            "hl_autopilot_unattributed_pnl_threshold_usd",
            max(5.0, ap_unattr_thresh),
            help_text="Dynamic Doctor INV-01 tolerance threshold (0.02 * |gross_sleeve_pnl| + $5) for Autopilot unattributed PnL USD",
        )


def collect_autopilot_trial(b: _PromBuilder, ctx: MetricsContext) -> None:
    """Forward trial of Autopilot risk profiles (A-F) on one market snapshot: P&L, excess over Tier-0, evidence."""
    trial = ctx.overview.get("autopilot_trial")
    if not isinstance(trial, dict):
        return
    b.emit("hl_autopilot_trial_days", trial.get("days"), help_text="Aligned completed UTC days in the Autopilot forward trial cohort")
    b.emit("hl_autopilot_trial_review_ready", bool(trial.get("complete")), help_text="1 once the forward trial reached its pre-registered review (30 aligned days)")
    for key, row in dict_or_empty(trial.get("profiles")).items():
        if not isinstance(row, dict):
            continue
        labels = {"profile": key, "live": "1" if row.get("is_live") else "0"}
        b.emit("hl_autopilot_trial_net_pnl_usd", row.get("net_pnl_usd"), labels=labels, help_text="Forward trial profile net P&L since cohort start USD")
        b.emit("hl_autopilot_trial_excess_usd", row.get("excess_usd"), labels=labels, help_text="Forward trial profile P&L in excess of compounded Tier-0 lending USD")
        b.emit("hl_autopilot_trial_max_drawdown_pct", row.get("max_drawdown_pct"), labels=labels, help_text="Forward trial profile max drawdown from peak %")
        b.emit("hl_autopilot_trial_evidence_sufficient", bool(row.get("evidence_sufficient")), labels=labels, help_text="1 if the profile's excess over Tier-0 is statistically supported")
    for cmp in trial.get("comparisons") or []:
        if not isinstance(cmp, dict):
            continue
        labels = {"comparison": str(cmp.get("id"))}
        b.emit("hl_autopilot_trial_delta_excess_usd", cmp.get("delta_excess_usd"), labels=labels, help_text="Forward trial candidate minus baseline excess over Tier-0 USD")
        b.emit("hl_autopilot_trial_comparison_evidence_sufficient", bool(cmp.get("evidence_sufficient")), labels=labels, help_text="1 if the pre-registered paired comparison is statistically supported")


def collect_fund_portfolios(b: _PromBuilder, ctx: MetricsContext) -> None:
    """Virtual portfolios of the fund (``config/portfolios``): tick health, NAV, return and drawdown per portfolio."""
    summary = ctx.overview.get("fund_portfolios")
    if not isinstance(summary, dict):
        return
    now_ms = ctx.now.timestamp() * 1000.0
    last_run_ms = _num(summary.get("last_run_ms"))
    if last_run_ms is not None:
        b.emit("hl_fund_portfolios_last_run_age_seconds", max(0.0, (now_ms - last_run_ms) / 1000.0), help_text="Seconds since the fund's virtual portfolios last ticked")
    for pid, row in dict_or_empty(summary.get("portfolios")).items():
        if not isinstance(row, dict):
            continue
        labels = {"portfolio_id": str(pid)}
        b.emit("hl_fund_portfolio_tick_ok", str(row.get("status")) != "failed", labels=labels, help_text="1 if the virtual portfolio's last tick did not fail")
        last_tick_ms = _num(row.get("last_tick_ms"))
        if last_tick_ms is not None:
            b.emit("hl_fund_portfolio_last_tick_age_seconds", max(0.0, (now_ms - last_tick_ms) / 1000.0), labels=labels, help_text="Seconds since the virtual portfolio's last committed tick")
        b.emit("hl_fund_portfolio_net_equity_usd", row.get("net_equity_usd"), labels=labels, help_text="Virtual portfolio net (after-fee) equity USD")
        b.emit("hl_fund_portfolio_net_return_pct", row.get("net_return_pct"), labels=labels, help_text="Virtual portfolio net return since inception %")
        b.emit("hl_fund_portfolio_below_hwm_pct", row.get("below_hwm_pct"), labels=labels, help_text="Virtual portfolio net share price below its high-water mark % (0 at the peak)")
        b.emit("hl_fund_portfolio_tick_seconds", row.get("tick_seconds"), labels=labels, help_text="Wall time of the virtual portfolio's last tick seconds")
