"""Extended observability from the diagnostics bundle: signal funnel, sleeve stats, micro-alpha, doctor & ROE."""

from __future__ import annotations

from pathlib import Path

from hl_quant.common.io import dict_or_empty
from hl_quant.portfolio.issuer_peg import ISSUER_PRICE_FILE
from hl_quant.telemetry.core import MetricsContext, _num, _PromBuilder, _read_optional_json

_CHECK_LEVELS = {"OK": 0, "WARN": 1, "CRIT": 2}


def collect_strategy_funnel(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13a. Strategy gate rejections, trade exits, hold-hours histogram, cost/payback ratios and payback ETA."""
    diag = ctx.diag
    pb_doc = ctx.pb_doc
    for strat, reasons_map in (diag.get("gate_rejections") or {}).items():
        if not isinstance(reasons_map, dict):
            continue
        for reason, cnt in reasons_map.items():
            b.emit(
                "hl_strategy_gate_rejections_total",
                cnt,
                metric_type="counter",
                help_text="Total entry candidates rejected by strategy gate",
                labels={"strategy": strat, "reason": reason},
            )
    for strat, exits_map in (diag.get("trade_exits") or {}).items():
        if not isinstance(exits_map, dict):
            continue
        for reason, cnt in exits_map.items():
            b.emit(
                "hl_strategy_trade_exits_total",
                cnt,
                metric_type="counter",
                help_text="Total closed trades by exit reason",
                labels={"strategy": strat, "reason": reason},
            )
    for strat, hold_vals in (diag.get("hold_hours_by_strategy") or {}).items():
        if isinstance(hold_vals, list) and hold_vals:
            b.emit_histogram(
                "hl_strategy_hold_hours",
                hold_vals,
                (1.0, 3.0, 6.0, 12.0, 24.0, 72.0, 168.0),
                help_text="Closed trade holding duration distribution in hours",
                labels={"strategy": strat},
            )
    for strat, ratios in (diag.get("strategy_ratios") or {}).items():
        if not isinstance(ratios, dict):
            continue
        slbl = {"strategy": strat}
        if ratios.get("cost_to_alpha_ratio") is not None:
            b.emit("hl_strategy_cost_to_alpha_ratio", ratios["cost_to_alpha_ratio"], help_text="Cumulative costs to gross alpha ratio", labels=slbl)
        if ratios.get("realized_payback_rate_pct") is not None:
            b.emit("hl_strategy_realized_payback_rate_pct", ratios["realized_payback_rate_pct"], help_text="Share of closed trades that achieved fee payback %", labels=slbl)
    if isinstance(pb_doc, dict):
        for pb_st in pb_doc.get("strategies") or []:
            if isinstance(pb_st, dict) and pb_st.get("strategy_id") and pb_st.get("eta_breakeven_days") is not None:
                b.emit(
                    "hl_strategy_expected_payback_hours",
                    round((_num(pb_st.get("eta_breakeven_days")) or 0.0) * 24.0, 2),
                    help_text="Expected hours to fee payback at current carry velocity",
                    labels={"strategy": str(pb_st["strategy_id"])},
                )


def collect_sleeve_stats(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13d. Unified sleeve metrics (equity, costs, deployed notional, idle cash, win rate, profit factor)."""
    diag = ctx.diag
    for sl_name, st_vals in (diag.get("sleeve_stats") or {}).items():
        if not isinstance(st_vals, dict):
            continue
        slbl = {"sleeve": sl_name}
        b.emit("hl_sleeve_equity_usd", st_vals.get("equity_usd"), help_text="Sleeve current equity USD", labels=slbl)
        b.emit("hl_sleeve_cum_costs_usd", st_vals.get("cum_costs_usd"), help_text="Sleeve cumulative costs USD", labels=slbl)
        b.emit("hl_sleeve_deployed_notional_usd", st_vals.get("deployed_notional_usd"), help_text="Sleeve deployed notional/margin USD", labels=slbl)
        b.emit("hl_sleeve_idle_cash_usd", st_vals.get("idle_cash_usd"), help_text="Sleeve undeployed idle cash USD", labels=slbl)
        if st_vals.get("win_rate_pct") is not None:
            b.emit("hl_sleeve_win_rate_pct", st_vals.get("win_rate_pct"), help_text="Sleeve closed-trade win rate %", labels=slbl)
        if st_vals.get("profit_factor") is not None:
            b.emit("hl_sleeve_profit_factor", st_vals.get("profit_factor"), help_text="Sleeve closed-trade profit factor", labels=slbl)


def collect_micro_alpha(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13d. Micro-alpha :00 settlement slippage / net capture with overview and liq-funding fallbacks."""
    overview = ctx.overview
    diag = ctx.diag
    data_root = ctx.data_root
    ma_m = dict(diag["micro_alpha_metrics"]) if isinstance(diag.get("micro_alpha_metrics"), dict) else {}
    if any(ma_m.get(k) is None for k in ("avg_pre_slip_bps", "avg_net_capture_1m_bps", "avg_net_capture_5m_bps")):
        ma_ov = overview["micro_alpha_paper"] if isinstance(overview.get("micro_alpha_paper"), dict) else None
        if isinstance(ma_ov, dict):
            msum = ma_ov["summary"] if isinstance(ma_ov.get("summary"), dict) else ma_ov
            for k in ("avg_pre_slip_bps", "avg_net_capture_1m_bps", "avg_net_capture_5m_bps"):
                if ma_m.get(k) is None and _num(msum.get(k)) is not None:
                    ma_m[k] = _num(msum.get(k))
    if any(ma_m.get(k) is None for k in ("avg_pre_slip_bps", "avg_net_capture_1m_bps", "avg_net_capture_5m_bps")):
        liq_doc = (
            overview["liq_funding"]
            if isinstance(overview.get("liq_funding"), dict)
            else overview.get("liq_funding_alpha")
        )
        if not isinstance(liq_doc, dict) and data_root is not None:
            liq_doc = _read_optional_json(Path(data_root) / "hl_liq_funding_alpha" / "snapshot.json")
        if isinstance(liq_doc, dict):
            raw_rows = liq_doc.get("funding_micro") or liq_doc.get("hourly_funding_micro") or []
            rows = [r for r in raw_rows if isinstance(r, dict)]
            if rows:
                if ma_m.get("avg_pre_slip_bps") is None:
                    pre_vals = [
                        v
                        for r in rows
                        if (
                            v := (
                                _num(r.get("pre_slip_bps"))
                                if _num(r.get("pre_slip_bps")) is not None
                                else _num(r.get("avg_pre_5m_bps"))
                            )
                        )
                        is not None
                    ]
                    if pre_vals:
                        ma_m["avg_pre_slip_bps"] = round(sum(pre_vals) / len(pre_vals), 3)
                if ma_m.get("avg_net_capture_1m_bps") is None:
                    c1_vals = [v for r in rows if (v := _num(r.get("net_capture_1m_bps"))) is not None]
                    if c1_vals:
                        ma_m["avg_net_capture_1m_bps"] = round(sum(c1_vals) / len(c1_vals), 3)
                if ma_m.get("avg_net_capture_5m_bps") is None:
                    c5_vals = [v for r in rows if (v := _num(r.get("net_capture_5m_bps"))) is not None]
                    if c5_vals:
                        ma_m["avg_net_capture_5m_bps"] = round(sum(c5_vals) / len(c5_vals), 3)
    if ma_m.get("avg_pre_slip_bps") is not None:
        b.emit("hl_micro_alpha_avg_pre_slip_bps", ma_m.get("avg_pre_slip_bps"), help_text="Micro-alpha :00 settlement average pre-settlement slippage bps")
    if ma_m.get("avg_net_capture_1m_bps") is not None:
        b.emit("hl_micro_alpha_avg_net_capture_bps", ma_m.get("avg_net_capture_1m_bps"), help_text="Micro-alpha :00 settlement net capture bps", labels={"horizon": "1m"})
    if ma_m.get("avg_net_capture_5m_bps") is not None:
        b.emit("hl_micro_alpha_avg_net_capture_bps", ma_m.get("avg_net_capture_5m_bps"), help_text="Micro-alpha :00 settlement net capture bps", labels={"horizon": "5m"})


def collect_hlp_hedge_and_yield_stack(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13d. HLP delta-hedge metrics and HyperEVM yield-stack net deposit APRs."""
    overview = ctx.overview
    diag = ctx.diag
    hh_m = dict_or_empty(diag.get("hlp_hedge_metrics"))
    if hh_m.get("hedge_ratio_pct") is not None:
        b.emit("hl_hlp_hedge_ratio_pct", hh_m.get("hedge_ratio_pct"), help_text="HLP delta-hedge effective coverage ratio %")
    if hh_m.get("cum_cost_usd") is not None:
        b.emit("hl_hlp_hedge_cum_cost_usd", hh_m.get("cum_cost_usd"), help_text="HLP delta-hedge cumulative/estimated daily cost USD")
    if hh_m.get("residual_delta_usd") is not None:
        b.emit("hl_hlp_residual_delta_usd", hh_m.get("residual_delta_usd"), help_text="HLP delta-hedge residual directional delta USD")

    ys_doc = overview.get("yield_stack")
    if isinstance(ys_doc, dict):
        for ys_row in ys_doc.get("strategies") or []:
            if isinstance(ys_row, dict) and ys_row.get("name"):
                b.emit(
                    "hl_hyperevm_yield_stack_net_apr_pct",
                    ys_row.get("net_deposit_apr_pct"),
                    help_text="HyperEVM yield stack net deposit APR % by protocol/pool",
                    labels={"strategy": str(ys_row["name"]), "rate_type": str(ys_row.get("rate_type") or "Floating")},
                )
    issuer_doc = dict_or_empty(_read_optional_json(Path(ctx.data_root) / ISSUER_PRICE_FILE)) if ctx.data_root else {}
    if issuer_doc.get("observed_ms"):
        b.emit("hl_yield_stack_issuer_prices_observed_ms", issuer_doc["observed_ms"], help_text="Time of the last reading of the Yield Stack issuers' stablecoins")
    for issuer, row in sorted(dict_or_empty(issuer_doc.get("issuers")).items()):
        if isinstance(row, dict) and row.get("price") is not None:
            b.emit("hl_yield_stack_issuer_price_usd", row["price"], help_text="Confirmed dollar price of a Yield Stack issuer's stablecoin", labels={"issuer": str(issuer)})


def collect_doctor_and_capital_efficiency(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13f. Doctor checks, failed invariants, excess ROE vs Tier-0, idle sleeve cash and premature exits."""
    overview = ctx.overview
    diag = ctx.diag
    data_root = ctx.data_root
    doc_sum = dict_or_empty(diag.get("doctor_summary"))
    if doc_sum:
        b.emit("hl_doctor_critical_checks_total", doc_sum.get("crit", 0), help_text="Number of CRITICAL invariant checks from /diagnostics/doctor")
        b.emit("hl_doctor_warning_checks_total", doc_sum.get("warn", 0), help_text="Number of WARNING invariant checks from /diagnostics/doctor")
    for check in diag.get("doctor_checks") or []:
        if isinstance(check, dict) and check.get("check_id") and check.get("status") in _CHECK_LEVELS:
            b.emit(
                "hl_doctor_check_status",
                _CHECK_LEVELS[check["status"]],
                help_text="Status of one /diagnostics/doctor check: 0 OK, 1 WARN, 2 CRIT",
                labels={"check_id": str(check["check_id"])},
            )

    inv_sum = dict_or_empty(diag.get("invariants_summary"))
    if inv_sum or isinstance(overview.get("active_anomalies"), list):
        crit_inv = inv_sum["critical"] if inv_sum.get("critical") is not None else inv_sum.get("critical_failed")
        warn_inv = inv_sum["warning"] if inv_sum.get("warning") is not None else inv_sum.get("warning_failed")
        if crit_inv is None or warn_inv is None:
            anoms = overview.get("active_anomalies") or []
            crit_inv = sum(
                1 for a in anoms if isinstance(a, dict) and str(a.get("severity") or "").lower() == "critical"
            )
            warn_inv = sum(
                1 for a in anoms if isinstance(a, dict) and str(a.get("severity") or "").lower() == "warning"
            )
        b.emit(
            "hl_anomaly_invariants_failed_total",
            crit_inv,
            help_text="Count of failed quantitative system invariants (INV-01..INV-12) by severity",
            labels={"severity": "critical"},
        )
        b.emit(
            "hl_anomaly_invariants_failed_total",
            warn_inv,
            help_text="Count of failed quantitative system invariants (INV-01..INV-12) by severity",
            labels={"severity": "warning"},
        )

    pos_excess_roe_rows = diag.get("position_excess_roe_vs_tier0")
    if pos_excess_roe_rows is None and (
        data_root is not None
        or any(
            isinstance(overview.get(s), dict) and isinstance(overview[s].get("positions"), dict) and overview[s]["positions"]
            for s in ("spot_perp_paper", "cross_dex_paper", "cex_dex_paper", "hip3_paper", "boros_paper")
        )
    ):
        try:
            from hl_quant.hl_telemetry_diagnostics import iter_open_positions_excess_roe

            pos_excess_roe_rows = iter_open_positions_excess_roe(
                Path(data_root) if data_root is not None else Path("__no_data_root__"),
                overview=overview,
            )
        except Exception:
            pos_excess_roe_rows = []
    for roe_item in pos_excess_roe_rows or []:
        if isinstance(roe_item, dict) and roe_item.get("strategy") and roe_item.get("coin"):
            b.emit(
                "hl_position_excess_roe_vs_tier0_pct",
                roe_item.get("excess_roe_pct"),
                help_text="Open carry position ROE on locked capital minus Tier-0 lending benchmark %",
                labels={"strategy": str(roe_item["strategy"]), "coin": str(roe_item["coin"])},
            )

    for s_id, idle_u in (diag.get("sleeve_idle_uninvested_cash_usd") or {}).items():
        b.emit(
            "hl_sleeve_idle_uninvested_cash_usd",
            idle_u,
            help_text="Uninvested 0%-yield cash inside strategy sleeve USD",
            labels={"strategy": str(s_id)},
        )

    for s_id, prem_cnt in (diag.get("trade_premature_exits_24h") or {}).items():
        b.emit(
            "hl_trade_premature_exits_24h_total",
            prem_cnt,
            help_text="Closed trades in last 24h exiting before 25% of fee-payback horizon without stop-loss",
            labels={"strategy": str(s_id)},
        )


def collect_residual_delta_and_gate_pass(b: _PromBuilder, ctx: MetricsContext) -> None:
    """13f. Live unhedged residual delta and 24h strategy signal gate pass rates."""
    diag = ctx.diag
    for acct_k, delta_pct in (diag.get("live_unhedged_residual_delta_pct") or {}).items():
        b.emit(
            "hl_live_unhedged_residual_delta_pct",
            delta_pct,
            help_text="Live account net residual delta % from asymmetric ALO fills",
            labels={"account": str(acct_k)},
        )

    for s_id, pr_pct in (diag.get("gate_pass_rate_24h_pct") or {}).items():
        b.emit(
            "hl_gate_pass_rate_24h_pct",
            pr_pct,
            help_text="Strategy signal gate pass rate % over 24h",
            labels={"strategy": str(s_id)},
        )
