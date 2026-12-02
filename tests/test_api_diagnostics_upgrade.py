from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd

from hl_quant.api.app import create_app


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _seed_diagnostic_fixture(root: Path) -> None:
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    t_old = now_ms - 5 * 86_400_000
    t_recent = now_ms - 3_600_000
    t_open = t_recent - 1_800_000  # 0.5h hold
    # Align micro_alpha open to :03 past the hour (180s lag)
    hour_floor = (t_recent // 3_600_000) * 3_600_000
    t_ma_open = hour_floor + 180_000

    _write_json(
        root / "hl_worker_status.json",
        {
            "build_sha": "abc1234",
            "started_at_utc": datetime.fromtimestamp((now_ms - 2 * 3_600_000) / 1000.0, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            ),
            "jobs": [
                {"name": "spot_perp_paper", "enabled": True, "state": "ok"},
                {"name": "mm_paper_queue", "enabled": True, "state": "ok"},
                {"name": "testnet_executor", "enabled": True, "state": "ok"},
            ],
        },
    )

    # Autopilot with tier0=11.24%, residual dust sleeve, and rebalances
    _write_json(
        root / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 251_000.0,
            "net_equity_usd": 250_900.0,
            "cum_rebalance_cost_usd": 45.0,
            "cum_turnover_usd": 75_000.0,
            "risk_telemetry": {"tier0_lending_apr_pct": 11.24},
            "sleeve_cum_pnl_usd": {"spot_perp_paper": 500.0, "stat_arb_paper": 446.0},
            "sleeves": [
                {
                    "name": "spot_perp_paper",
                    "target_weight_pct": 20.0,
                    "actual_weight_pct": 20.0,
                    "allocation_usd": 50_000.0,
                },
                {
                    "name": "hyperevm_yield_stack",
                    "target_weight_pct": 0.0,
                    "actual_weight_pct": 3.58,
                    "allocation_usd": 8_998.0,
                },
            ],
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": t_old, "gross_equity_usd": 250_000.0, "net_equity_usd": 250_000.0},
            {"tick_ms": t_recent, "gross_equity_usd": 251_000.0, "net_equity_usd": 250_900.0},
        ]
    ).to_parquet(root / "hl_autopilot" / "ticks.parquet", index=False)
    pd.DataFrame(
        [
            {
                "ts_ms": t_recent,
                "reason": "deadband_drift(23.11%)",
                "turnover_usd": 58_000.0,
                "gross_equity_usd": 250_000.0,
                "cost_usd": 29.0,
                "market_nav_drift_pct": 0.08,
                "optimizer_target_jump_pct": 23.03,
                "expected_7d_yield_uplift_usd": 14.5,
            }
        ]
    ).to_parquet(root / "hl_autopilot" / "rebalances.parquet", index=False)
    _write_json(
        root / "hl_autopilot" / "netting_snapshot.json",
        {"gross_order_notional_usd": 40_000.0, "netted_offset_usd": 0.0, "netting_efficiency_pct": 0.0},
    )

    # Spot+Perp: negative excess ROE (nominal 10.95%, locked 8400, notional 5944 -> 7.75% vs 11.24% -> -3.49%)
    _write_json(
        root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "free_cash_usd": 10_000.0,
            "hlp_reserve_usd": 31_600.0,
            "margin_locked_usd": 8_400.0,
            "positions": {
                "ETH": {
                    "coin": "ETH",
                    "notional_usd": 5944.0,
                    "spot_notional_usd": 5944.0,
                    "perp_margin_usd": 2456.0,
                    "live_spread_apr_pct": 10.95,
                    "entry_spread_apr_pct": 10.95,
                }
            },
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": t_old, "equity_usd": 50_000.0},
            {"tick_ms": t_recent, "equity_usd": 50_050.0},
        ]
    ).to_parquet(root / "hl_spot_perp_paper" / "ticks.parquet", index=False)

    # Boros: 3 premature churn trades + 1 sign conflict
    _write_json(
        root / "hl_boros_paper" / "state.json",
        {"equity_usd": 20_000.0, "cum_funding_usd": 5.0, "cum_costs_usd": 40.0, "positions": {}},
    )
    boros_rows = []
    for idx in range(3):
        boros_rows.append(
            {
                "action": "OPEN",
                "ts_ms": t_open + idx * 1000,
                "symbol": f"BTC-{idx}",
                "market_id": f"m{idx}",
                "notional_usd": 5000.0,
                "spread_apr_pct": 12.0,
                "cost_usd": 4.0,
            }
        )
        boros_rows.append(
            {
                "action": "CLOSE",
                "ts_ms": t_recent + idx * 1000,
                "symbol": f"BTC-{idx}",
                "market_id": f"m{idx}",
                "notional_usd": 5000.0,
                "hours_held": 0.5,
                "spread_apr_pct": -0.44 if idx == 0 else 11.5,
                "cost_usd": 8.0,
                "round_trip_cost_usd": 12.0,
                "net_pnl_usd": -11.5,
                "exit_reason": "edge_inverted" if idx == 1 else "below_exit_threshold",
            }
        )
    pd.DataFrame(boros_rows).to_parquet(root / "hl_boros_paper" / "trades.parquet", index=False)

    # Stat-arb: >5 profitable trades, but cum_funding=0 and <14d -> readiness fallback lock
    _write_json(
        root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 50_446.0,
            "cum_funding_usd": 0.0,
            "cum_pair_pnl_usd": 500.0,
            "cum_costs_usd": 54.0,
            "closed_pairs_count": 6,
            "payback_achieved_count": 5,
            "positions": {},
        },
    )
    sa_rows = []
    for idx in range(6):
        sa_rows.append(
            {
                "action": "OPEN",
                "ts_ms": t_old + idx * 10_000,
                "pair": f"P{idx}/ETH",
                "notional_usd": 4000.0,
                "spread_apr_pct": 30.0,
                "cost_usd": 4.0,
            }
        )
        sa_rows.append(
            {
                "action": "CLOSE",
                "ts_ms": t_recent + idx * 10_000,
                "pair": f"P{idx}/ETH",
                "notional_usd": 4000.0,
                "hours_held": 24.0,
                "cost_usd": 4.0,
                "round_trip_cost_usd": 8.0,
                "net_pnl_usd": 75.0,
                "paid_back": True,
                "exit_reason": "mean_reverted",
            }
        )
    pd.DataFrame(sa_rows).to_parquet(root / "hl_stat_arb_paper" / "trades.parquet", index=False)
    pd.DataFrame(
        [
            {"tick_ms": t_old, "equity_usd": 50_000.0},
            {"tick_ms": t_recent, "equity_usd": 50_446.0},
        ]
    ).to_parquet(root / "hl_stat_arb_paper" / "ticks.parquet", index=False)

    # Micro-alpha: +180s lag from :00
    _write_json(root / "hl_micro_alpha_paper" / "state.json", {"equity_usd": 20_000.0, "positions": {}})
    pd.DataFrame(
        [
            {"action": "OPEN", "ts_ms": t_ma_open, "coin": "SOL", "sleeve": "settlement_00", "notional_usd": 3000.0, "cost_usd": 1.5},
            {"action": "CLOSE", "ts_ms": t_ma_open + 300_000, "coin": "SOL", "sleeve": "settlement_00", "notional_usd": 3000.0, "hours_held": 0.08, "cost_usd": 1.5, "net_pnl_usd": 2.0, "exit_reason": "time_stop"},
        ]
    ).to_parquet(root / "hl_micro_alpha_paper" / "trades.parquet", index=False)

    # CEXxDEX: gate rejections with shadow counterfactual
    _write_json(
        root / "hl_cex_dex_paper" / "state.json",
        {
            "equity_usd": 25_000.0,
            "signals_passed_count": 2,
            "gate_rejections": {"l2_slippage": 369, "ewma_gate": 1843},
            "recent_gate_rejections": [
                {
                    "ts_ms": t_recent,
                    "symbol": "ETH",
                    "venue": "okx",
                    "apr_pct": 42.0,
                    "reason": "l2_slippage",
                    "shadow_net_pnl_24h_bps": 35.0,
                }
            ],
            "positions": {},
        },
    )

    # MM Paper Queue + Calibration (dormant T-KAN, horizon mismatch 30s vs 5s, >50% paused)
    _write_json(
        root / "hl_mm_paper_queue" / "summary.json",
        {
            "observed_at_ms": t_recent,
            "tkan_weights_loaded": False,
            "summaries": {
                "ETH": {
                    "coin": "ETH",
                    "paused": True,
                    "pause_reason": "compressed_book_spread",
                    "avg_half_spread_bps": 1.2,
                    "maker_fee_bps": 1.5,
                    "quote_lifetime_p50_ms": 30_000,
                    "tkan_tilt_bps": 0.0,
                    "tkan_ic_1s": 0.0,
                    "vw_markout_5s_bps": -0.4,
                    "vw_markout_30s_bps": -1.2,
                },
                "BTC": {
                    "coin": "BTC",
                    "paused": True,
                    "pause_reason": "compressed_book_spread",
                    "avg_half_spread_bps": 1.1,
                    "maker_fee_bps": 1.5,
                    "quote_lifetime_p50_ms": 30_000,
                    "tkan_tilt_bps": 0.0,
                    "tkan_ic_1s": 0.0,
                },
                "SOL": {
                    "coin": "SOL",
                    "paused": False,
                    "avg_half_spread_bps": 2.0,
                    "maker_fee_bps": 1.5,
                    "quote_lifetime_p50_ms": 30_000,
                    "tkan_tilt_bps": 0.0,
                    "tkan_ic_1s": 0.0,
                },
            },
        },
    )
    _write_json(
        root / "hl_mm_calibration" / "calibration.json",
        {
            "coins": {
                "ETH": {"sample_duration_sec": 299, "sample_count": 59.8, "calibration_ok": True},
                "BTC": {"sample_duration_sec": 299, "sample_count": 59.8, "calibration_ok": True},
                "SOL": {"sample_duration_sec": 299, "sample_count": 59.8, "calibration_ok": True},
            }
        },
    )

    # Testnet live attribution & risk (net_delta 4.2%, paper_comparison, WLFI offender)
    _write_json(root / "hl_metamodel" / "state.json", {"equity_usd": 100_000.0, "positions": {"ETH": {"hl_weight": 0.1}}})
    _write_json(
        root / "hl_testnet_risk" / "latest.json",
        {
            "observed_at_ms": t_recent,
            "equity_usd": 1000.0,
            "net_delta_pct": 4.2,
            "orphan_positions": {"SKY": {"szi": -10}},
            "orphan_unrealized_pnl_usd": -2.41,
        },
    )
    _write_json(
        root / "hl_testnet_attribution" / "attribution.json",
        {
            "observed_at_ms": t_recent,
            "equity_usd": 1000.0,
            "net_attributed_pnl_usd": -62.4,
            "fees_usd": -0.83,
            "total_fills": 20,
            "alo_rejected_cross": 4,
            "tracking_error_components_bps": {"price_slippage": -68.2, "fees": 8.3, "funding": -2.5},
            "paper_comparison": {"paper_return_pct": 0.395, "testnet_return_pct": -6.244, "tracking_diff_pct": -6.639},
            "per_coin": [
                {"coin": "WLFI", "net_pnl_usd": -35.49, "book": "ask_only"},
                {"coin": "ETH", "net_pnl_usd": 2.0, "book": "two_sided"},
            ],
        },
    )


def test_empty_data_root_new_and_upgraded_endpoints(tmp_path: Path) -> None:
    app = create_app(data_root=tmp_path, build_sha="deadbeef")
    client = TestClient(app)

    for path in (
        "/api/v1/overview?include=summary,scheduler,payback",
        "/api/v1/analytics?window=since_deploy",
        "/api/v1/trades?window=since_deploy",
        "/api/v1/diagnostics/gates?window=24h",
        "/api/v1/autopilot/attribution",
        "/api/v1/diagnostics/doctor",
        "/api/v1/live/reconciliation-bridge",
        "/api/v1/mm/diagnostics",
        "/api/v1/metrics",
    ):
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} failed: {resp.text}"


def test_diagnostics_upgrade_end_to_end(tmp_path: Path) -> None:
    _seed_diagnostic_fixture(tmp_path)
    app = create_app(data_root=tmp_path, build_sha="abc1234")
    client = TestClient(app)

    # 1. Overview ?include= lightweight vs full + system_health_flags
    ov_light = client.get("/api/v1/overview?include=summary,scheduler,payback").json()
    assert "system_health_flags" in ov_light
    assert "worker_status" in ov_light
    assert "payback" in ov_light
    assert "testnet_audit_recent" not in ov_light

    # 2. Scheduler canonical strategy_id + mode
    sched = client.get("/api/v1/scheduler/status").json()
    jobs = {j["name"]: j for j in sched["worker_status"]["jobs"]}
    assert jobs["mm_paper_queue"]["strategy_id"] == "mm_as"
    assert jobs["testnet_executor"]["strategy_id"] == "testnet_alo"
    assert jobs["testnet_executor"]["mode"] == "testnet"

    # 3. Analytics: axes_explain, binding_constraints, capital_efficiency, idle_cash_drag
    an = client.get("/api/v1/analytics").json()
    assert an["window"] == "itd"
    lb = {r["id"]: r for r in an["leaderboard"]}
    sp_row = lb["spot_perp"]
    assert sp_row["strategy_id"] == "spot_perp_paper"
    assert sp_row["capital_efficiency"]["gross_roe_on_locked_pct"] == 7.75
    assert sp_row["capital_efficiency"]["excess_roe_vs_tier0_pct"] == -3.49
    assert sp_row["idle_cash_drag"]["uninvested_cash_usd"] == 10_000.0
    sa_row = lb["stat_arb_paper"]
    assert "neutrality_warmup_fallback" in sa_row["readiness"]["binding_constraints"]
    assert sa_row["readiness"]["axes_explain"]["neutrality"]["is_fallback"] is True

    # 4. Trades: exit_diagnostics, costs_breakdown_usd, event_timing, ?window=since_deploy
    tr_all = client.get("/api/v1/trades?status=all&limit=50").json()
    boros_closed = [t for t in tr_all["trades"] if t["strategy_id"] == "boros_paper" and t["status"] == "closed"]
    assert len(boros_closed) == 3
    assert boros_closed[0]["exit_diagnostics"]["premature_exit_flag"] is True
    assert boros_closed[0]["costs_breakdown_usd"]["entry_fee"] >= 0.0
    ma_closed = [t for t in tr_all["trades"] if t["strategy_id"] == "micro_alpha_paper" and t["status"] == "closed"]
    assert ma_closed[0]["event_timing"]["opened_lag_sec"] == 180.0

    tr_since = client.get("/api/v1/trades?window=since_deploy&status=closed").json()
    assert tr_since["window"] == "since_deploy"
    assert tr_since["deploy_epoch"]["build_sha"] == "abc1234"

    # 5. Gates: 9 sleeves, what_if_unlocks, rejected_counterfactual_24h
    gates = client.get("/api/v1/diagnostics/gates?window=24h").json()
    assert "mm_paper_queue" in gates["by_strategy"]
    assert "testnet_executor" in gates["by_strategy"]
    assert "if_sliced_clip_2000_usd" in gates["by_strategy"]["cex_dex_paper"]["what_if_unlocks"]
    assert gates["rejected_counterfactual_24h"]["evaluated_count"] == 1
    assert gates["rejected_counterfactual_24h"]["false_rejection_rate_pct"] == 100.0

    # 6. Autopilot Attribution: drift_breakdown, residual_dust_sleeves, unattributed_pnl_breakdown, netting, idle_cash
    ap_attr = client.get("/api/v1/autopilot/attribution").json()
    assert ap_attr["residual_dust_sleeves"][0]["sleeve"] == "hyperevm_yield_stack"
    assert ap_attr["rebalances"][0]["drift_breakdown"]["optimizer_target_jump_pct"] == 23.03
    assert ap_attr["netting_diagnostics"]["why_zero_reason"] == "sleeves_execute_in_isolated_paper_ledgers"
    assert "timestamp_sync_skew_usd" in ap_attr["unattributed_pnl_breakdown_usd"]
    assert "unexplained_residual_usd" in ap_attr["unattributed_pnl_breakdown_usd"]
    assert ap_attr["lookthrough_idle_cash"]["benchmark_tier0_apr_pct"] == 11.24

    # 7. Doctor: all 10 invariant checks fire on the audit fixture
    doctor = client.get("/api/v1/diagnostics/doctor").json()
    checks = {c["check_id"]: c for c in doctor["checks"]}
    assert len(checks) == 10
    for cid in (
        "CARRY_NEGATIVE_EXCESS_ROE",
        "PREMATURE_EXIT_CHURN",
        "SIGNAL_EXIT_SIGN_CONFLICT",
        "ML_ALPHA_DORMANT",
        "MM_HORIZON_MISMATCH",
        "MM_UNIVERSE_STARVATION",
        "EVENT_CRON_PHASE_ERROR",
        "ALO_ASYMMETRIC_LEG_DRIFT",
        "ALLOCATOR_TARGET_CHURN",
        "READINESS_FALLBACK_LOCK",
    ):
        assert checks[cid]["status"] in {"WARN", "CRIT"}, f"{cid} did not fire: {checks[cid]}"

    # 8. Live Reconciliation Bridge: exact additive waterfall
    bridge = client.get("/api/v1/live/reconciliation-bridge").json()
    comp_sum = round(sum(bridge["bridge_components_bps"].values()), 2)
    assert comp_sum == bridge["total_tracking_diff_bps"]
    assert bridge["worst_offenders"][0]["coin"] == "WLFI"

    # 9. MM Diagnostics
    mm_diag = client.get("/api/v1/mm/diagnostics").json()
    assert mm_diag["tkan_health"]["weights_artifact_loaded"] is False
    assert mm_diag["horizon_calibration_audit"]["horizon_to_calib_ratio"] == 6.0
    assert mm_diag["paused_coins_count"] == 2

    # 10. Prometheus Metrics: all 10 new metrics emitted
    metrics_txt = client.get("/api/v1/metrics").text
    for metric_name in (
        "hl_doctor_critical_checks_total",
        "hl_doctor_warning_checks_total",
        "hl_position_excess_roe_vs_tier0_pct",
        "hl_sleeve_idle_uninvested_cash_usd",
        "hl_trade_premature_exits_24h_total",
        "hl_mm_tkan_active_ic",
        "hl_mm_active_quoting_ratio",
        "hl_mm_horizon_to_calib_ratio",
        "hl_autopilot_target_jump_turnover_24h_pct",
        "hl_autopilot_unattributed_pnl_abs_usd",
        "hl_live_unhedged_residual_delta_pct",
        "hl_gate_pass_rate_24h_pct",
    ):
        assert metric_name in metrics_txt, f"Missing metric: {metric_name}"


def test_review_findings_regressions(tmp_path: Path) -> None:
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    hour_floor = (now_ms // 3_600_000) * 3_600_000
    t_early_open = hour_floor - 30_000  # 12:59:30 -> -30.0s vs upcoming :00

    # 1. Spot+Perp using live_funding_apr_pct
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "free_cash_usd": 50_000.0,
            "positions": {
                "ETH": {
                    "coin": "ETH",
                    "notional_usd": 10_000.0,
                    "spot_notional_usd": 10_000.0,
                    "perp_margin_usd": 0.0,
                    "live_funding_apr_pct": 14.0,
                }
            },
        },
    )
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "risk_telemetry": {"tier0_lending_apr_pct": 5.0},
            "sleeves": [{"name": "spot_perp_paper", "target_weight_pct": 10.0, "actual_weight_pct": 10.0, "allocation_usd": 10_000.0}],
        },
    )

    # 2. Top-level calibration.json with horizon_sec=5.0 + active T-KAN telemetry
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "summaries": {
                "ETH": {
                    "coin": "ETH",
                    "paused": False,
                    "quote_lifetime_p50_ms": 30_000,
                    "tkan_alpha_ic": 0.12,
                    "tkan_tilt_bps": 1.4,
                }
            }
        },
    )
    _write_json(tmp_path / "hl_mm_calibration" / "calibration.json", {"ETH": {"horizon_sec": 5.0, "calibration_ok": True}})

    # 3. Testnet risk with per_coin only (no net_delta_pct)
    _write_json(
        tmp_path / "hl_testnet_risk" / "latest.json",
        {"equity_usd": 1000.0, "per_coin": [{"coin": "WLFI", "notional_usd": -60.0}]},
    )

    # 4. Micro-alpha early settlement (-30s) & Stat-arb gross alpha recovery
    (tmp_path / "hl_micro_alpha_paper").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hl_stat_arb_paper").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"action": "SETTLEMENT_OPEN", "ts_ms": t_early_open, "coin": "SOL", "sleeve": "settlement_00", "notional_usd": 2000.0, "cost_usd": 1.0},
            {"action": "SETTLEMENT_CLOSE", "ts_ms": hour_floor + 60_000, "coin": "SOL", "sleeve": "settlement_00", "notional_usd": 2000.0, "hours_held": 0.02, "cost_usd": 1.0, "net_pnl_usd": 3.0},
        ]
    ).to_parquet(tmp_path / "hl_micro_alpha_paper" / "trades.parquet", index=False)
    pd.DataFrame(
        [
            {"action": "OPEN", "ts_ms": hour_floor - 3_600_000, "pair": "ETH/BTC", "notional_usd": 5000.0, "cost_usd": 2.5},
            {"action": "CLOSE", "ts_ms": hour_floor, "pair": "ETH/BTC", "notional_usd": 5000.0, "hours_held": 1.0, "cost_usd": 2.5, "round_trip_cost_usd": 5.0, "final_net_pnl_usd": 95.0, "funding_pnl_usd": 2.0},
        ]
    ).to_parquet(tmp_path / "hl_stat_arb_paper" / "trades.parquet", index=False)

    app = create_app(data_root=tmp_path, build_sha="rev123")
    client = TestClient(app)

    # Spot+Perp APR recognized -> beats 5% Tier-0, so CARRY_NEGATIVE_EXCESS_ROE is OK; ALO drift (-6%) fires CRIT; T-KAN active -> ML_ALPHA_DORMANT OK
    doc = {c["check_id"]: c for c in client.get("/api/v1/diagnostics/doctor").json()["checks"]}
    assert doc["CARRY_NEGATIVE_EXCESS_ROE"]["status"] == "OK"
    assert doc["ALO_ASYMMETRIC_LEG_DRIFT"]["status"] == "CRIT"
    assert doc["ALO_ASYMMETRIC_LEG_DRIFT"]["metric_value"] == 6.0
    assert doc["ML_ALPHA_DORMANT"]["status"] == "OK"
    assert doc["MM_HORIZON_MISMATCH"]["metric_value"] == 6.0

    # Early settlement lag = -30.0s; Stat-arb gross_alpha = 100.0
    trades = client.get("/api/v1/trades?status=closed").json()["trades"]
    ma_t = next(t for t in trades if t["strategy_id"] == "micro_alpha_paper")
    assert ma_t["event_timing"]["opened_lag_sec"] == -30.0
    sa_t = next(t for t in trades if t["strategy_id"] == "stat_arb_paper")
    assert sa_t["gross_alpha_usd"] == 100.0
    assert sa_t["basis_or_pair_pnl_usd"] == 98.0

    # Scaled idle cash: 10,000 / 100,000 * 50,000 = 5,000.0
    ap_attr = client.get("/api/v1/autopilot/attribution").json()
    assert ap_attr["lookthrough_idle_cash"]["by_sleeve_usd"]["spot_perp_paper"] == 5000.0
    assert ap_attr["unattributed_pnl_breakdown_usd"]["timestamp_sync_skew_usd"] is None

    # Bridge window truthfulness
    br = client.get("/api/v1/live/reconciliation-bridge?window=24h").json()
    assert br["requested_window"] == "24h"
    assert br["effective_window"] == "itd"
    assert br["window_applied"] is False
