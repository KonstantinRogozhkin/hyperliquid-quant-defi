from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile

import yaml

from hl_quant.common.io import write_json_atomic
from hl_quant.metrics import render_prometheus_metrics
from hl_quant.portfolio import issuer_peg

ROOT = Path(__file__).resolve().parents[1]
DASH_PATH = ROOT / "docs" / "grafana" / "hyperliquid_quant_defi_dashboard.json"
PROM_ALERTS_PATH = ROOT / "docs" / "grafana" / "prometheus_alerts.yml"
GRAFANA_ALERTS_PATH = ROOT / "docs" / "grafana" / "grafana_alert_rules.yml"


def _sample_full_metrics_names() -> set[str]:
    """Render metrics with a maximally populated synthetic payload and collect every emitted metric name."""
    from datetime import datetime, timezone

    overview = {
        "build_info": {"service": "hl-backend", "sha": "cf7ab78"},
        "worker_status": {
            "heartbeat_utc": "2026-11-27 14:00:00 UTC",
            "telegram_enabled": True,
            "testnet_execution_enabled": True,
            "data_disk_free_bytes": 9_000_000_000,
            "live_stop_watch": {"last_ok_utc": "2026-11-27 13:59:50 UTC", "failed_passes": 0, "last_error": None},
            "jobs": [
                {
                    "name": "spot_perp_paper",
                    "enabled": True,
                    "state": "ok",
                    "runs_ok": 3,
                    "runs_failed": 0,
                    "last_duration_s": 5.0,
                    "last_started_at_utc": "2026-11-27 14:00:00 UTC",
                    "degradations": [{"module": "m", "op": "read", "total": 2, "since_utc": None}],
                }
            ],
        },
        "artifact_freshness": {"spot_perp_paper": {"exists": True, "age_minutes": 1.0, "expected_sla_minutes": 300}},
        "fund_portfolios": {
            "last_run_ms": 1_764_252_000_000,
            "portfolios": {
                "evidence": {"status": "ok", "last_tick_ms": 1_764_252_000_000, "net_equity_usd": 101_200.0,
                             "net_return_pct": 1.2, "below_hwm_pct": -0.3, "tick_seconds": 0.8},
            },
        },
        "autopilot_trial": {
            "days": 3,
            "complete": False,
            "profiles": {"F": {"is_live": True, "net_pnl_usd": -110.0, "excess_usd": -118.0, "max_drawdown_pct": 0.04, "evidence_sufficient": False}},
            "comparisons": [{"id": "F-B", "delta_excess_usd": -54.0, "evidence_sufficient": False}],
        },
        "attribution": {
            "equity_usd": 1004.0,
            "perps_equity_usd": 160.0,
            "net_attributed_pnl_usd": 4.8,
            "realized_price_pnl_usd": 5.0,
            "unrealized_price_pnl_usd": 0.4,
            "funding_pnl_usd": -0.3,
            "fees_usd": -0.3,
            "open_positions_count": 10,
            "total_fills": 100,
            "total_volume_usd": 2000.0,
            "maker_volume_share_pct": 93.0,
            "real_alo_fill_rate_pct": 90.0,
            "effective_fee_bps": 1.7,
            "vw_markout_bps": 26.0,
            "min_liq_distance_pct": 500.0,
            "api_reqs_per_usd_vol": 0.005,
            "liq_warnings": [],
            "adl_warnings": [],
            "per_coin": [{"coin": "BTC", "leverage_mode": "cross", "position_usd": 120.0, "net_pnl_usd": 1.2, "liq_distance_pct": 400.0, "adl_rank_score": 0.5, "maker_share_pct": 100.0}],
        },
        "testnet_audit_recent": [{"status": "ok", "high_water_mark_usd": 1006.0, "placed_count": 5, "skipped_unquoted_coins": [], "orphan_positions": {}}],
        "testnet_risk": {
            "observed_at_ms": 1795806081453,
            "equity_usd": 992.0,
            "free_margin_usd": 847.0,
            "drawdown_pct": 1.4,
            "drawdown_headroom_pct": 3.6,
            "peak_equity_usd": 1006.0,
            "drawdown_from_peak_pct": 1.4,
            "max_drawdown_pct": 5.8,
            "capital_loss_pct": 0.8,
            "capital_floor_headroom_pct": 9.2,
            "gross_leverage": 0.37,
            "open_positions": 1,
            "unrealized_pnl_mark_usd": -13.0,
            "unrealized_pnl_oracle_usd": -7.0,
            "mark_oracle_pnl_gap_pct": 0.6,
            "max_mark_oracle_dev_pct": 29.7,
            "orphan_positions": {"SKY": {"szi": -975.0}},
            "orphan_notional_usd": 45.0,
            "orphan_unrealized_pnl_usd": 0.03,
            "per_coin": [{"coin": "SKY", "book": "ask_only", "notional_usd": -45.0, "unrealized_pnl_mark_usd": 0.03,
                          "unrealized_pnl_oracle_usd": -0.1, "mark_oracle_dev_pct": -0.9, "orphan": True}],
        },
        "hip3_paper": {
            "starting_capital_usd": 50000.0,
            "equity_usd": 50010.0,
            "return_pct": 0.02,
            "margin_locked_usd": 5000.0,
            "margin_utilization_pct": 10.0,
            "cum_funding_usd": 15.0,
            "cum_basis_mtm_usd": 0.0,
            "cum_costs_usd": 5.0,
            "closed_pairs_count": 0,
            "payback_achieved_count": 0,
            "positions": {"NVDA": {"short_dex": "io", "long_dex": "xyz", "margin_mode": "cross", "leg_notional_usd": 5000.0, "live_spread_apr_pct": 40.0, "live_oracle_div_bps": 1.0, "net_pnl_usd": 5.0}},
        },
        "hip3": {"total_hip3_day_vol_usd": 2.5e9, "active_markets_count": 170},
        "frontier_history": {
            "hlp_apr_pct": 14.3,
            "best_yield_strategy": {"net_apr_pct": 9.1},
            "hip3_persistence": [{"base_symbol": "NVDA", "clean_streak": 4, "latest_apr_pct": 40.0, "median_oracle_div_bps": 1.0}],
        },
        "cross_dex_paper": {
            "starting_capital_usd": 50000.0,
            "equity_usd": 49990.0,
            "cum_funding_usd": 5.0,
            "cum_basis_mtm_usd": 0.0,
            "cum_costs_usd": 15.0,
            "closed_pairs_count": 0,
            "positions": {"BTC": {"other_dex": "extended", "leg_notional_usd": 5000.0, "live_spread_apr_pct": 30.0, "net_pnl_usd": -2.0}},
        },
        "cross_dex_all": [{"coin": "BTC", "spread_apr_pct": 35.0}],
        "paper": {"starting_capital_usd": 100000.0, "equity_usd": 99500.0, "return_pct": -0.5, "active_positions": 12, "ticks": 4},
        "settlement_meta": {"degraded": False, "collection_ratio": 1.0},
        "onchain_events": {
            "hlp_tvl_usd": 152e6,
            "hlp_mm_pnl": {"hlp_cum_pnl_usd": 141e6, "hlp_pnl_delta_usd": 200.0},
            "alerts_count": {"h2": 2},
            "total_logged": {"h2": 100},
            "h2_events": [{"coin": "BTC", "total_0_5_usd": 100e6, "total_0_10_usd": 150e6, "nearest_wall_pct": 3.0}],
        },
        "boros": {
            "active_markets_count": 39,
            "hl_and_spread_count": 17,
            "markets": [{"symbol": "HL-BTC-28D", "underlying": "BTC", "best_bid_apr_pct": 7.4, "fixed_minus_float_bid_pct": -3.5, "days_to_maturity": 28.0}],
        },
        "hyperevm": {
            "chain": {"block_number": 1800000, "usdt0_peg_discount_bps": 11.0},
            "l1_read_oracles": [{"drift_bps": 0.0}],
            "evm_arb": [{"executable": False}],
        },
        "mm_calibration": {
            "BTC": {
                "kappa_per_bp": 0.5,
                "r2_fit": 0.9,
                "implied_min_half_spread_bps": 1.8,
                "empirical_sigma_1s_bps": 1.0,
                "depth_curve": [{"delta_bps": 1.0, "hits": 5, "fill_prob": 0.2}],
            }
        },
        "mm_paper_queue": {
            "equity_usd": 10010.0,
            "starting_capital_usd": 10000.0,
            "summaries": {
                "BTC": {
                    "coin": "BTC",
                    "inventory_usd": 100.0,
                    "cum_spread_capture_usd": 12.0,
                    "cum_adverse_selection_usd": -2.0,
                    "cum_inventory_mtm_usd": 1.0,
                    "cum_maker_fees_usd": -1.0,
                    "cum_funding_usd": 0.0,
                    "vw_markout_1s_bps": 1.2,
                    "vw_markout_5s_bps": 0.8,
                    "vw_markout_15s_bps": 0.5,
                    "vw_markout_30s_bps": 0.2,
                    "vw_markout_60s_bps": 0.1,
                    "quote_lifetime_p50_ms": 5000.0,
                    "fill_ratio_bid_pct": 12.0,
                    "fill_ratio_ask_pct": 11.0,
                    "lead_pull_saved_bps": 2.0,
                }
            },
        },
        "yield_stack": {"strategies": [{"name": "Boros Fixed HYPE", "rate_type": "Fixed (Boros)", "net_deposit_apr_pct": 11.2}]},
        "boros_paper": {"equity_usd": 25100.0, "starting_capital_usd": 25000.0, "positions": {}},
        "micro_alpha_paper": {"equity_usd": 25050.0, "starting_capital_usd": 25000.0, "positions": {}},
        "latency_bench": {"p50_us": 5.5, "p99_us": 12.0, "throughput_ticks_per_sec": 170000.0},
        "spot_perp_paper": {
            "starting_capital_usd": 100000.0,
            "equity_usd": 100100.0,
            "share_price": 1.001,
            "return_pct": 0.1,
            "blended_portfolio_apr_pct": 8.5,
            "hlp_reserve_usd": 10000.0,
            "hlp_reserve_share_pct": 10.0,
            "free_cash_usd": 8000.0,
            "cum_funding_usd": 120.0,
            "cum_hlp_yield_usd": 20.0,
            "cum_basis_mtm_usd": 5.0,
            "cum_costs_usd": 45.0,
            "nav_guard_triggers": 0,
            "positions": {"BTC": {"spot_pair": "@142", "asset_tier": "Crypto - Large Cap", "perp_notional_usd": 9333.0, "live_funding_apr_pct": 10.95, "net_pnl_usd": 20.0, "effective_perp_leverage": 2.0}},
            "risk_telemetry": {"gross_leverage": 1.3, "leverage_30d_max": 1.4, "net_delta_pct": 0.01, "min_perp_liq_distance_pct": 45.0, "nav_guard_triggered": False},
        },
        "spot_perp_scan": {"opportunities": [{"base_symbol": "BTC", "eligible": True, "funding_apr_pct": 10.95}]},
        "autopilot": {
            "starting_capital_usd": 250000.0,
            "gross_equity_usd": 250200.0,
            "net_equity_usd": 250150.0,
            "gross_return_pct": 0.08,
            "net_return_pct": 0.06,
            "gross_share_price": 1.0008,
            "net_share_price": 1.0006,
            "hwm_net_share_price": 1.0006,
            "cum_mgmt_fee_usd": 10.0,
            "cum_perf_fee_usd": 40.0,
            "cum_rebalance_cost_usd": 0.0,
            "rebalances_count": 0,
            "nav_guard_triggers": 0,
            "sleeves": [{"name": "spot_perp_paper", "category": "Market Neutral", "target_weight_pct": 35.0, "actual_weight_pct": 35.0, "drift_pct": 0.0, "allocation_usd": 87500.0}],
            "cta_state": {"assets": {"BTC": {"tsmom_signal": -0.7, "weight": -0.1, "ann_vol_pct": 45.0}}},
            "risk_telemetry": {"gross_leverage": 1.2, "leverage_30d_max": 1.3, "max_weight_drift_pct": 0.2, "net_directional_exposure_pct": -1.0, "directional_sleeve_pct": 5.0, "reserve_sleeve_pct": 15.0, "nav_guard_triggered": False},
        },
        "payback": {
            "strategies": [
                {
                    "strategy_id": "autopilot",
                    "breakeven_required_usd": 40.0,
                    "net_carry_per_day_usd": 25.0,
                    "fees_recovered_pct": 60.0,
                    "reserve_notional_usd": 45000.0,
                    "eta_breakeven_days": 1.6,
                }
            ],
            "churn_detectors": [{"strategy_id": "autopilot", "fee_to_carry_ratio": 0.35}],
            "closed_summary": [{"strategy_id": "spot_perp_paper", "payback_hit_rate_pct": 75.0}],
            "go_live_gate": {"readiness_pct": 50.0},
        },
    }
    analytics = {
        "leaderboard": [
            {"id": "bench_btc", "is_benchmark": True, "spot_price_usd": 61400.0, "gross_returns": {"all_time": -22.0}, "max_dd_gross_pct": 32.0},
            {"id": "spot_perp", "is_benchmark": False, "net_returns": {"all_time": 0.08}, "max_dd_gross_pct": 0.1, "current_dd_gross_pct": 0.05, "sharpe_gross": 4.2},
        ],
        "market_exposure": {"BTC": {"rows": [{"id": "spot_perp", "beta": 0.002}]}},
    }
    diagnostics = {
        "gate_rejections": {"cex_dex_paper": {"l2_slippage": 3}},
        "trade_exits": {"cross_dex_paper": {"below_exit_threshold": 2}},
        "hold_hours_by_strategy": {"cross_dex_paper": [4.0, 12.0]},
        "strategy_ratios": {"cross_dex_paper": {"cost_to_alpha_ratio": 0.5, "realized_payback_rate_pct": 50.0}},
        "sleeve_stats": {"boros_paper": {"equity_usd": 25100.0, "cum_costs_usd": 5.0, "deployed_notional_usd": 5000.0, "idle_cash_usd": 20100.0}},
        "autopilot_attribution": {
            "sleeves": [{"sleeve": "spot_perp_paper", "actual_weight_pct": 35.0, "pnl_itd_usd": 100.0}],
            "rebalance_reasons": {"weight_drift": 1},
            "cum_turnover_usd": 12500.0,
            "lookthrough": {
                "lookthrough_idle_cash_pct": 10.0,
                "lookthrough_hlp_pct": 25.0,
                "expected_blended_net_apr_pct": 11.5,
                "net_btc_beta": 0.01,
            },
        },
        "micro_alpha_metrics": {"avg_pre_slip_bps": -1.0, "avg_net_capture_1m_bps": 3.0, "avg_net_capture_5m_bps": 5.5},
        "hlp_hedge_metrics": {"hedge_ratio_pct": 80.0, "cum_cost_usd": 10.0, "residual_delta_usd": -500.0},
        "exec_orders_total": {"hl_testnet": {"submitted": 10, "filled_full": 8}},
        "fill_latencies_ms": {"hl_testnet": [120.0]},
        "ack_latency_p95_ms": {"hl_testnet": 45.0},
        "tracking_error_components_bps": {"missed_fills": -10.0},
        "venue_margin_headroom_pct": {"hyperliquid": 80.0},
        "hyperevm_rpc_latency_p95_ms": 65.0,
        "doctor_summary": {"total_checks": 10, "ok": 9, "warn": 1, "crit": 0},
        "doctor_checks": [{"check_id": "DATA_BACKUP", "status": "WARN"}],
        "invariants_summary": {"total": 12, "pass": 11, "warn": 1, "fail": 0, "critical": 0, "warning": 1},
        "position_excess_roe_vs_tier0": [{"strategy": "spot_perp_paper", "coin": "ETH", "excess_roe_pct": 1.25}],
        "sleeve_idle_uninvested_cash_usd": {"spot_perp_paper": 8000.0},
        "trade_premature_exits_24h": {"boros_paper": 1},
        "mm_diagnostics_metrics": {
            "tkan_active_ic_by_coin": {"BTC": 0.08},
            "active_quoting_ratio": 0.85,
            "horizon_to_calib_ratio": 1.0,
        },
        "autopilot_target_jump_turnover_24h_pct": 4.2,
        "autopilot_unattributed_pnl_abs_usd": 0.5,
        "live_unhedged_residual_delta_pct": {"testnet": 0.8},
        "gate_pass_rate_24h_pct": {"cex_dex_paper": 5.0},
        "reconciliation_bridge": {
            "total_tracking_diff_bps": -4.0,
            "window_applied": True,
            "data_completeness": {"has_attribution": True, "comparable_sources": True},
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        issuers = {"observed_ms": 1_795_806_000_000, "issuers": {"axis": {"price": 0.998}}}
        write_json_atomic(Path(tmp) / issuer_peg.ISSUER_PRICE_FILE, issuers)
        now = datetime(2026, 11, 27, 14, 0, 30, tzinfo=timezone.utc)
        now_ms = int(now.timestamp() * 1000)
        budget = {"mode": "defensive", "daily_pnl_usd": -2_000.0, "day_utc": now_ms // 86_400_000}
        watch = {"ts_ms": now_ms, "base_tick_ms": now_ms - 60_000, "estimated_net_usd": 248_000.0, "budget": budget}
        write_json_atomic(Path(tmp) / "hl_autopilot" / "risk_watch.json", watch)
        write_json_atomic(Path(tmp) / "hl_autopilot" / "state.json", {"last_tick_ms": now_ms - 60_000})
        text = render_prometheus_metrics(
            overview,
            analytics=analytics,
            diagnostics=diagnostics,
            v2_architecture={"market_data_bus": {"present": True, "ts_ms": 1_795_806_000_000, "ws_connected": True}},
            data_root=tmp,
            now_utc=now,
        )
    names = {"hl_metrics_render_errors"}  # the /metrics route itself appends it to the exposition
    for ln in text.splitlines():
        if ln and not ln.startswith("#"):
            names.add(ln.split("{", 1)[0].split(" ", 1)[0])
    return names


def test_grafana_dashboard_json_valid_and_all_metrics_exist():
    dash = json.loads(DASH_PATH.read_text(encoding="utf-8"))
    assert dash["uid"] == "hl-quant-defi-overview"
    panels = dash["panels"]
    assert len(panels) >= 35

    ids = [p["id"] for p in panels]
    assert len(ids) == len(set(ids)), "Duplicate panel IDs in Grafana dashboard"

    emitted = _sample_full_metrics_names()
    metric_re = re.compile(r"\b(hl_[a-z0-9_]+)\b")

    for p in panels:
        if p.get("type") != "row":
            desc = str(p.get("description") or "").strip()
            assert desc, f"Panel '{p['title']}' must have a non-empty Russian tooltip description"
            assert re.search(r"[а-яА-ЯёЁ]", desc), f"Panel '{p['title']}' description must be in Russian: {desc!r}"
        for t in p.get("targets") or []:
            expr = str(t.get("expr") or "")
            for m in metric_re.findall(expr):
                assert m in emitted, f"Panel '{p['title']}' references unknown metric '{m}'"
            if p["type"] in ("stat", "table", "bargauge"):
                assert t.get("instant") is True, f"Panel '{p['title']}' ({p['type']}) must set instant=true"

    # Zero overlapping gridPos rectangles
    for i, a in enumerate(panels):
        ga = a["gridPos"]
        for b in panels[i + 1 :]:
            gb = b["gridPos"]
            overlap_x = ga["x"] < gb["x"] + gb["w"] and gb["x"] < ga["x"] + ga["w"]
            overlap_y = ga["y"] < gb["y"] + gb["h"] and gb["y"] < ga["y"] + ga["h"]
            assert not (overlap_x and overlap_y), f"Overlapping gridPos between '{a['title']}' and '{b['title']}'"


def test_prometheus_and_grafana_alert_rules_valid_and_reference_emitted_metrics():
    emitted = _sample_full_metrics_names()
    metric_re = re.compile(r"\b(hl_[a-z0-9_]+)\b")

    prom = yaml.safe_load(PROM_ALERTS_PATH.read_text(encoding="utf-8"))
    groups = prom["groups"]
    assert len(groups) == 2
    crit_rules = groups[0]["rules"]
    warn_rules = groups[1]["rules"]
    assert len(crit_rules) == 19
    assert len(warn_rules) == 39
    for grp in groups:
        for rule in grp["rules"]:
            assert rule.get("alert") and rule.get("expr")
            for m in metric_re.findall(str(rule["expr"])):
                assert m in emitted, f"Prometheus alert '{rule['alert']}' references unknown metric '{m}'"

    graf = yaml.safe_load(GRAFANA_ALERTS_PATH.read_text(encoding="utf-8"))
    assert len(graf["groups"][0]["rules"]) == 19
    assert len(graf["groups"][1]["rules"]) == 39
    g_rules = [r for grp in graf["groups"] for r in grp["rules"]]
    uids = [r["uid"] for r in g_rules]
    assert len(uids) == len(set(uids)), "Grafana alert rule uids must be unique"
    for required in (
        "hl-crit-testnet-drawdown",
        "hl-warn-artifact-stale",
        "hl-warn-daily-artifact-stale",
        "hl-warn-settlement-degraded",
        "hl-warn-alo-fill-low",
        "hl-warn-testnet-orphans",
        "hl-warn-coin-mark-oracle",
        "hl-warn-testnet-risk-stale",
        "hl-warn-testnet-attr-stale",
        "hl-warn-testnet-executor-stale",
        "hl-warn-onchain-events-stale",
        "hl-warn-paper-vs-live-shortfall",
        "hl-warn-signal-to-ack-latency",
        "hl-warn-alo-reject-cancel-ratio",
    ):
        assert required in uids
    prom_names = {r["alert"] for grp in groups for r in grp["rules"]}
    for required in (
        "HLTestnetDrawdownNearKillSwitch",
        "HLDailyArtifactStale",
        "HLTestnetOrphanPositions",
        "HLTestnetCoinMarkOracleDislocation",
        "HLTestnetRiskProbeStale",
        "HLTestnetAttributionStale",
        "HLTestnetExecutorStale",
        "HLOnchainEventsStale",
        "HLQuantPaperVsLiveShortfallHigh",
        "HLQuantSignalToAckLatencyHigh",
        "HLQuantAloRejectCancelRatioHigh",
    ):
        assert required in prom_names
    # Freshness alerts must also fire when the artifact was never written (no age sample at all).
    by_uid = {r["uid"]: r for r in g_rules}
    by_alert = {r["alert"]: r for grp in groups for r in grp["rules"]}
    for uid, alert in (
        ("hl-warn-testnet-risk-stale", "HLTestnetRiskProbeStale"),
        ("hl-warn-testnet-attr-stale", "HLTestnetAttributionStale"),
        ("hl-warn-testnet-executor-stale", "HLTestnetExecutorStale"),
    ):
        assert "hl_artifact_exists" in by_uid[uid]["data"][0]["model"]["expr"]
        assert "hl_worker_job_enabled" in by_uid[uid]["data"][0]["model"]["expr"]
        assert "hl_artifact_exists" in by_alert[alert]["expr"]
        assert "hl_worker_job_enabled" in by_alert[alert]["expr"]
    # Parity checks: Autopilot HLP reserve cap, signed phase lag abs(), and enabled-gated artifact staleness.
    ap_prom = by_alert["HLAutopilotRiskLimitBreach"]["expr"]
    ap_graf = by_uid["hl-crit-autopilot-breach"]["data"][0]["model"]["expr"]
    for metric in (
        "hl_autopilot_directional_sleeve_pct",
        "hl_autopilot_max_drift_pct",
        "hl_autopilot_hlp_reserve_pct",
    ):
        assert metric in ap_prom
        assert metric in ap_graf
    assert "abs(hl_worker_job_phase_lag_seconds)" in by_alert["HLWorkerJobPhaseLagViolated"]["expr"]
    assert "abs(hl_worker_job_phase_lag_seconds)" in by_uid["hl-warn-worker-phase-lag"]["data"][0]["model"]["expr"]
    watch_alert = by_alert["HLAutopilotWatchStale"]
    watch_grafana = by_uid["hl-warn-autopilot-watch-stale"]
    assert watch_alert["for"] == watch_grafana["for"] == "1m"
    for expr in (watch_alert["expr"], watch_grafana["data"][0]["model"]["expr"]):
        assert 'hl_artifact_age_minutes{artifact="autopilot_watch"} >= 5' in expr.replace("bool ", "")
        assert 'hl_artifact_exists{artifact="autopilot_watch"} == 0' in expr.replace("bool ", "")
        assert 'hl_artifact_enabled{artifact="autopilot_watch"} == 1' in expr
    assert "hl_artifact_enabled" in by_alert["HLArtifactStale"]["expr"]
    assert "hl_artifact_enabled" in by_uid["hl-warn-artifact-stale"]["data"][0]["model"]["expr"]
    for rule in g_rules:
        expr = str(rule["data"][0]["model"]["expr"])
        assert "bool(" not in expr, f"Invalid PromQL bool(...) function in '{rule['title']}'; use '< bool' / '> bool'"
        for m in metric_re.findall(expr):
            assert m in emitted, f"Grafana alert '{rule['title']}' references unknown metric '{m}'"


def test_issuer_price_alerts_use_the_funds_own_thresholds():
    prom = yaml.safe_load(PROM_ALERTS_PATH.read_text(encoding="utf-8"))
    graf = yaml.safe_load(GRAFANA_ALERTS_PATH.read_text(encoding="utf-8"))
    alerts = {r["alert"]: (grp["name"], r) for grp in prom["groups"] for r in grp["rules"]}
    rules = {r["uid"]: (grp["name"], r) for grp in graf["groups"] for r in grp["rules"]}
    stale_s = issuer_peg.READING_TTL_MS // 1000
    for alert, uid, severity, op, limit in (
        ("HLYieldStackIssuerDepegCritical", "hl-crit-issuer-depeg", "critical", "<", issuer_peg.STOP_BELOW),
        ("HLYieldStackIssuerPegWeak", "hl-warn-issuer-peg-weak", "warning", "<", issuer_peg.NO_BUY_BELOW),
        ("HLYieldStackIssuerPricesStale", "hl-warn-issuer-prices-stale", "warning", ">", stale_s),
    ):
        (prom_group, p), (graf_group, g) = alerts[alert], rules[uid]
        assert prom_group.endswith(severity) and graf_group.endswith(severity)
        assert p["labels"]["severity"] == g["labels"]["severity"] == severity
        assert p["for"] == g["for"]
        assert f"{op} {limit}" in p["expr"]
        evaluator = g["data"][1]["model"]["conditions"][0]["evaluator"]
        assert evaluator == {"type": "lt" if op == "<" else "gt", "params": [limit]}
    # A paused fund takes no readings, so an old one is not a fault then.
    for expr in (alerts["HLYieldStackIssuerPricesStale"][1]["expr"], rules["hl-warn-issuer-prices-stale"][1]["data"][0]["model"]["expr"]):
        assert expr.endswith('and on() hl_artifact_enabled{artifact="autopilot"} == 1')
        assert "or vector(0)" in expr  # a watch that never wrote a reading has no metric to be old
    # Grafana expands $NAME in the titles of provisioned rules, so "$0.97" there would lose its zero.
    assert not [r["title"] for _, r in rules.values() if re.search(r"\$\w", r["title"])]


def test_grafana_dashboard_json_is_in_sync_with_builder():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_grafana_dashboard", ROOT / "scripts" / "ops" / "build_grafana_dashboard.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected = mod.build_dashboard()
    actual = json.loads(DASH_PATH.read_text(encoding="utf-8"))
    assert actual == expected, "Run `python3 scripts/ops/build_grafana_dashboard.py` to sync dashboard JSON"
