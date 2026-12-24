from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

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

    # Stat-arb: >5 profitable trades in trades.parquet, but cum_funding=0 & cum_pair_pnl=0 in state -> genuine payback fallback lock
    _write_json(
        root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 50_446.0,
            "cum_funding_usd": 0.0,
            "cum_pair_pnl_usd": 0.0,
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
    assert len(checks.keys() - {"DATA_FRESHNESS"}) == 10  # + the hour-rounded risk snapshot over 45 min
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


def test_second_round_codex_findings_and_real_schemas(tmp_path: Path) -> None:
    """Regression coverage for all 6 PR #100 second-round Codex findings + real ArrivalCalibrationResult schema."""
    from hl_quant.hl_analytics_risk import compute_strategy_readiness_and_capacity
    from hl_quant.hl_diagnostics_doctor import ensure_deploy_epoch_file, resolve_deploy_epoch

    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000.0)
    t_10d_ago = now_ms - 10 * 86_400_000
    t_36h_ago = now_ms - 36 * 3_600_000
    t_12h_ago = now_ms - 12 * 3_600_000
    t_1h_ago = now_ms - 3_600_000

    # 1. Analytics 24h return + intraday since_deploy cutoff
    ensure_deploy_epoch_file(tmp_path, build_sha="sha_v1", now_ms=t_36h_ago)
    ensure_deploy_epoch_file(tmp_path, build_sha="sha_v2", now_ms=t_12h_ago)
    # Restart of same sha_v2 must preserve cutoff_ms == t_12h_ago
    ep_same = ensure_deploy_epoch_file(tmp_path, build_sha="sha_v2", now_ms=now_ms)
    assert ep_same["cutoff_ms"] == t_12h_ago
    # Historical epoch lookup resolves sha_v1
    ep_hist = resolve_deploy_epoch(tmp_path, epoch_id="sha_v1")
    assert ep_hist["cutoff_ms"] == t_36h_ago
    assert ep_hist["source"] == "deploy_epoch_history"

    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 102_000.0,
            "free_cash_usd": 10_000.0,
            "positions": {},
            "gate_rejections": {"l2_slippage": 50},
            "recent_gate_rejections": [],
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": t_36h_ago, "equity_usd": 100_000.0},
            {"tick_ms": t_12h_ago, "equity_usd": 101_000.0},
            {"tick_ms": t_1h_ago, "equity_usd": 102_000.0},
        ]
    ).to_parquet(tmp_path / "hl_spot_perp_paper" / "ticks.parquet", index=False)

    # 2. Gate pass rate:
    # - cross_dex_paper has lifetime rejections, closed positions, NO passed counter & NO trades -> pass_rate_pct must be None (not 0.0%)
    _write_json(
        tmp_path / "hl_cross_dex_paper" / "state.json",
        {"equity_usd": 50_000.0, "positions": {}, "gate_rejections": {"ewma_gate": 25}},
    )
    # - hip3_paper has 2 OPEN rows in trades.parquet within 24h (both already closed!) + 8 recent rejections in 24h -> 20.0% regardless of 0 open positions
    _write_json(
        tmp_path / "hl_hip3_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "positions": {},
            "gate_rejections": {"l2_slippage": 500},
            "recent_gate_rejections": [
                {"ts_ms": t_1h_ago + i * 1000, "symbol": "NVDA", "reason": "l2_slippage", "apr_pct": 20.0}
                for i in range(8)
            ],
        },
    )
    pd.DataFrame(
        [
            {"action": "OPEN", "ts_ms": t_1h_ago, "base_symbol": "NVDA", "notional_usd": 5000.0, "cost_usd": 2.0},
            {"action": "CLOSE", "ts_ms": t_1h_ago + 100_000, "base_symbol": "NVDA", "notional_usd": 5000.0, "cost_usd": 2.0, "net_pnl_usd": 5.0},
            {"action": "OPEN", "ts_ms": t_1h_ago + 200_000, "base_symbol": "AAPL", "notional_usd": 5000.0, "cost_usd": 2.0},
            {"action": "CLOSE", "ts_ms": t_1h_ago + 300_000, "base_symbol": "AAPL", "notional_usd": 5000.0, "cost_usd": 2.0, "net_pnl_usd": 4.0},
        ]
    ).to_parquet(tmp_path / "hl_hip3_paper" / "trades.parquet", index=False)

    # 3. MM producer writes paused=True + halt_reason (NO pause_reason) + real ArrivalCalibrationResult schema (duration_sec=299, n_windows=59, horizon_sec=30, median_book_spread_bps=0.4)
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "observed_at_ms": t_1h_ago,
            "summaries": {
                "ETH": {
                    "coin": "ETH",
                    "paused": True,
                    "halt_reason": "compressed_book_spread:0.40bps<2.00bps",
                    "avg_half_spread_bps": 4.0,
                    "maker_fee_bps": 1.5,
                    "quote_lifetime_p50_ms": 30_000,
                    "tkan_alpha_ic": 0.05,
                    "tkan_tilt_bps": 1.1,
                },
                "BTC": {
                    "coin": "BTC",
                    "paused": True,
                    "halt_reason": "compressed_book_spread:0.20bps<2.00bps",
                    "avg_half_spread_bps": 4.0,
                    "maker_fee_bps": 1.5,
                    "quote_lifetime_p50_ms": 30_000,
                    "tkan_alpha_ic": 0.05,
                    "tkan_tilt_bps": 1.1,
                },
            },
        },
    )
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {
            "ETH": {
                "coin": "ETH",
                "duration_sec": 299.0,
                "n_windows": 59,
                "horizon_sec": 30.0,
                "adverse_horizon_sec": 0.0,
                "median_book_spread_bps": 0.4,
                "maker_fee_bps": 1.5,
                "calibration_ok": True,
            },
            "BTC": {
                "coin": "BTC",
                "duration_sec": 299.0,
                "n_windows": 59,
                "horizon_sec": 30.0,
                "adverse_horizon_sec": 0.0,
                "median_book_spread_bps": 0.2,
                "maker_fee_bps": 1.5,
                "calibration_ok": True,
            },
        },
    )

    # 4. Ten-day-old Boros sign conflict must NOT trigger Doctor 24h or /metrics hl_doctor_critical_checks_total
    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {"equity_usd": 20_000.0, "cum_funding_usd": -100.0, "cum_mtm_usd": 110.0, "cum_costs_usd": 50.0, "positions": {}},
    )
    pd.DataFrame(
        [
            {"action": "OPEN", "ts_ms": t_10d_ago, "symbol": "BTC-OLD", "market_id": "m_old", "notional_usd": 5000.0, "spread_apr_pct": 12.0, "cost_usd": 4.0},
            {"action": "CLOSE", "ts_ms": t_10d_ago + 1_800_000, "symbol": "BTC-OLD", "market_id": "m_old", "notional_usd": 5000.0, "hours_held": 0.5, "spread_apr_pct": 11.5, "cost_usd": 4.0, "round_trip_cost_usd": 8.0, "net_pnl_usd": -7.5, "exit_reason": "edge_inverted"},
        ]
    ).to_parquet(tmp_path / "hl_boros_paper" / "trades.parquet", index=False)

    # 5. Reconciliation Bridge: orphan SKY losing -$10 present in BOTH risk & attribution -> counted ONCE (-100 bps, NOT -200 bps!)
    _write_json(
        tmp_path / "hl_testnet_risk" / "latest.json",
        {
            "observed_at_ms": t_1h_ago,
            "equity_usd": 1000.0,
            "orphan_positions": {"SKY": {"szi": -100}},
            "orphan_unrealized_pnl_usd": -10.0,
            "per_coin": [{"coin": "SKY", "notional_usd": -10.0, "unrealized_pnl_mark_usd": -10.0, "orphan": True}],
        },
    )
    _write_json(
        tmp_path / "hl_testnet_attribution" / "attribution.json",
        {
            "observed_at_ms": t_1h_ago,
            "equity_usd": 1000.0,
            "net_attributed_pnl_usd": -10.0,
            "paper_comparison": {"paper_return_pct": 0.0, "testnet_return_pct": -1.0, "tracking_diff_pct": -1.0},
            "per_coin": [{"coin": "SKY", "net_pnl_usd": -10.0, "book": "ask_only"}],
        },
    )

    app = create_app(data_root=tmp_path, build_sha="sha_v2")
    client = TestClient(app)

    # Assert Finding #1: 24h return computed (not None) and intraday since_deploy matches 101k -> 102k net of 20% perf fee (~+0.79%)
    an = client.get("/api/v1/analytics").json()
    sp_row = next(r for r in an["leaderboard"] if r["id"] == "spot_perp")
    assert sp_row["metrics_by_window"]["24h"]["return_pct"] is not None
    assert sp_row["metrics_by_window"]["24h"]["return_pct"] > 0.5
    assert sp_row["metrics_by_window"]["since_deploy"]["return_pct"] is not None
    assert 0.75 <= sp_row["metrics_by_window"]["since_deploy"]["return_pct"] <= 1.05

    # Assert Findings #2 & #3: Gates pass rates
    gates = client.get("/api/v1/diagnostics/gates?window=24h").json()
    assert gates["by_strategy"]["cross_dex_paper"]["pass_rate_pct"] is None
    assert gates["by_strategy"]["hip3_paper"]["passed"] == 2
    assert gates["by_strategy"]["hip3_paper"]["rejected"] == 8
    assert gates["by_strategy"]["hip3_paper"]["pass_rate_pct"] == 20.0
    assert gates["by_strategy"]["mm_paper_queue"]["passed"] == 0
    assert gates["by_strategy"]["mm_paper_queue"]["rejected"] == 2
    assert gates["by_strategy"]["mm_paper_queue"]["pass_rate_pct"] == 0.0

    # Assert MM diagnostics real calibration schema (all coins paused -> no stale lifetime ratio, halt_reason exposed, book half-spread < fee)
    mm_d = client.get("/api/v1/mm/diagnostics").json()
    assert mm_d["paused_coins_count"] == 2
    assert mm_d["active_quoting_ratio"] == 0.0
    assert mm_d["horizon_calibration_audit"]["horizon_to_calib_ratio"] is None
    assert mm_d["venue_fee_viability"]["hypercore"]["viable"] is False
    assert all(u["pause_reason"] and "compressed_book_spread" in u["pause_reason"] for u in mm_d["universe_selector_audit"])

    # Assert Finding #4: Old 10d sign conflict does NOT fire Doctor 24h OR metrics hl_doctor_critical_checks_total
    doc = client.get("/api/v1/diagnostics/doctor?window=24h").json()
    doc_map = {c["check_id"]: c for c in doc["checks"]}
    assert doc_map["SIGNAL_EXIT_SIGN_CONFLICT"]["status"] == "OK"
    assert doc_map["MM_HORIZON_MISMATCH"]["status"] == "OK"
    assert doc_map["MM_UNIVERSE_STARVATION"]["status"] == "WARN"
    metrics_txt = client.get("/api/v1/metrics").text
    assert "hl_doctor_critical_checks_total 0" in metrics_txt

    # Assert Finding #5: Orphan PnL counted ONCE (-100 bps, partial_alo = 0 bps)
    br = client.get("/api/v1/live/reconciliation-bridge").json()
    assert br["bridge_components_bps"]["orphan_or_illiquid_book_gaps_bps"] == -100.0
    assert br["bridge_components_bps"]["partial_alo_unhedged_delta_bps"] == 0.0

    # Assert Finding #6: Boros gross_over_cost_ratio = (10 / 50) = 0.2 (NOT 2.4!) and no payback_formula_mismatch
    rd, _ = compute_strategy_readiness_and_capacity(
        tmp_path,
        {"id": "boros_paper", "equity_usd": 20_000.0, "days_tracked": 5, "share_price_net": 0.998},
    )
    assert rd["axes_explain"]["payback"]["gross_over_cost_ratio"] == 0.2
    assert "payback_formula_mismatch" not in rd["binding_constraints"]


def test_counterfactual_evaluator_and_api_wiring(tmp_path: Path) -> None:
    """Verify 4h/24h post-exit markouts and 24h rejected-gate Shadow PnL end-to-end."""
    from hl_quant.hl_counterfactual import evaluate_counterfactuals

    t0 = 1_796_000_000_000
    t_close = t0
    t_4h = t0 + 4 * 3_600_000
    t_24h = t0 + 24 * 3_600_000

    # Seed closed Spot+Perp trade + recent rejected gate signal at t0
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "positions": {},
            "gate_rejections": {"l2_slippage": 1},
            "recent_gate_rejections": [
                {"ts_ms": t0, "symbol": "ETH", "venue": "", "apr_pct": 50.0, "reason": "l2_slippage"}
            ],
        },
    )
    pd.DataFrame(
        [
            {"action": "OPEN", "ts_ms": t0 - 3_600_000, "base_symbol": "ETH", "notional_usd": 10_000.0, "spread_apr_pct": 25.0, "cost_usd": 4.0},
            {"action": "CLOSE", "ts_ms": t_close, "base_symbol": "ETH", "notional_usd": 10_000.0, "hours_held": 1.0, "spread_apr_pct": 10.0, "cost_usd": 4.0, "round_trip_cost_usd": 8.0, "net_pnl_usd": -5.0, "exit_reason": "below_exit_threshold"},
        ]
    ).to_parquet(tmp_path / "hl_spot_perp_paper" / "trades.parquet", index=False)

    # Snapshot at t0 + 2h (36.5% APR -> 10 bps/day) and t0 + 12h (73.0% APR -> 20 bps/day)
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "snapshot.json",
        {"observed_at_ms": t0 + 2 * 3_600_000, "opportunities": [{"base_symbol": "ETH", "funding_apr_pct": 36.5}]},
    )
    evaluate_counterfactuals(tmp_path, now_ms=t_4h + 60_000)

    _write_json(
        tmp_path / "hl_spot_perp_paper" / "snapshot.json",
        {"observed_at_ms": t0 + 12 * 3_600_000, "opportunities": [{"base_symbol": "ETH", "funding_apr_pct": 73.0}]},
    )
    res = evaluate_counterfactuals(tmp_path, now_ms=t_24h + 60_000)
    assert res["post_exit_trades_count"] == 1
    assert res["rejected_gates_count"] == 1

    app = create_app(data_root=tmp_path, build_sha="cf123")
    client = TestClient(app)

    tr = client.get("/api/v1/trades?status=closed").json()["trades"][0]
    # 4h: 10000 * 0.365 * (4/8760) = $1.6667
    assert tr["post_exit_counterfactual"]["would_have_earned_4h_usd"] == 1.6667
    # 24h avg APR = (36.5 + 73.0)/2 = 54.75% -> 10000 * 0.5475 * (24/8760) = $15.0
    assert tr["post_exit_counterfactual"]["would_have_earned_24h_usd"] == 15.0

    gates = client.get("/api/v1/diagnostics/gates?window=itd").json()
    cf_g = gates["rejected_counterfactual_24h"]
    assert cf_g["evaluated_count"] == 1
    # 54.75% APR -> 15.0 bps/day minus 8.0 bps RT cost = +7.0 bps
    assert cf_g["items"][0]["shadow_net_pnl_24h_bps"] == 7.0
    assert cf_g["false_rejection_rate_pct"] == 100.0


def test_producer_epoch_stamping_and_openapi_schemas(tmp_path: Path, monkeypatch) -> None:
    """Verify stamp_strategy_tick_artifacts, Autopilot rebalance drift columns, and Pydantic OpenAPI schemas."""
    from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

    monkeypatch.setenv("HL_BUILD_SHA", "deadbeef9999")
    monkeypatch.setenv("HL_ENABLE_API_DOCS", "true")
    st: dict = {"positions": {"ETH": {"notional_usd": 1000.0}}}
    rows = [{"action": "OPEN", "ts_ms": 1_796_000_000_000, "coin": "ETH", "spread_apr_pct": 22.0}]
    stamp_strategy_tick_artifacts(st, rows, cfg={"clip_usd": 2000.0}, ts_ms=1_796_000_000_000)
    assert st["build_sha"] == "deadbeef9999"
    assert len(st["config_hash"]) == 12
    assert st["positions"]["ETH"]["build_sha"] == "deadbeef9999"
    assert rows[0]["build_sha"] == "deadbeef9999"
    assert rows[0]["config_hash"] == st["config_hash"]
    assert st["signals_passed_count"] == 1
    assert len(st["recent_gate_passes"]) == 1

    # OpenAPI schema exports structured Pydantic response models for the 3 new diagnostic endpoints
    app = create_app(data_root=tmp_path, build_sha="deadbeef9999")
    client = TestClient(app)
    schema = client.get("/api/openapi.json").json()
    schemas = schema["components"]["schemas"]
    assert "DoctorDiagnosticsResponse" in schemas
    assert "ReconciliationBridgeResponse" in schemas
    assert "MmDiagnosticsResponse" in schemas


def test_pr102_codex_review_regressions(tmp_path: Path) -> None:
    """Regression coverage for all 6 PR #102 Codex review findings."""
    from hl_quant.hl_autopilot import AutopilotConfig, run_autopilot_tick
    from hl_quant.hl_counterfactual import evaluate_counterfactuals
    from hl_quant.hl_mm_avellaneda_stoikov import ASParams, run_mm_paper_queue_tick
    from hl_quant.hl_telemetry_diagnostics import (
        build_gates_diagnostics_payload,
        record_gate_pass,
        record_gate_rejection,
    )

    t0 = 1_796_000_000_000
    t_4h = t0 + 4 * 3_600_000
    t_24h = t0 + 24 * 3_600_000

    # 1. Counterfactual preserves original CEXxDEX direction: funding flips against short_hl -> NEGATIVE foregone earnings
    _write_json(tmp_path / "hl_cex_dex_paper" / "state.json", {"equity_usd": 50_000.0, "positions": {}})
    pd.DataFrame(
        [
            {"action": "OPEN", "ts_ms": t0 - 3_600_000, "coin": "ETH", "cex_venue": "okx", "direction": "Long OKX / Short HL", "short_hl": True, "notional_usd": 10_000.0, "spread_apr_pct": 30.0, "cost_usd": 4.0},
            {"action": "CLOSE", "ts_ms": t0, "coin": "ETH", "cex_venue": "okx", "direction": "Long OKX / Short HL", "short_hl": True, "notional_usd": 10_000.0, "hours_held": 1.0, "spread_apr_pct": 10.0, "cost_usd": 4.0, "round_trip_cost_usd": 8.0, "net_pnl_usd": -2.0},
        ]
    ).to_parquet(tmp_path / "hl_cex_dex_paper" / "trades.parquet", index=False)
    # After exit, funding flips strongly AGAINST original short_hl (now short_hl=False with 200% abs spread -> -200% for original leg!)
    _write_json(
        tmp_path / "hl_cex_dex_paper" / "snapshot.json",
        {
            "observed_at_ms": t0 + 2 * 3_600_000,
            "candidates": [{"coin": "ETH", "cex_venue": "okx", "short_hl": False, "spread_apr_pct": 200.0}],
        },
    )
    evaluate_counterfactuals(tmp_path, now_ms=t_4h + 60_000)
    app = create_app(data_root=tmp_path, build_sha="rev102")
    client = TestClient(app)
    tr_cx = next(t for t in client.get("/api/v1/trades?status=closed&strategy=cex_dex_paper").json()["trades"])
    assert tr_cx["post_exit_counterfactual"]["would_have_earned_4h_usd"] < 0.0

    # 2. Durable pending_gates survives >100 source ring evictions before 24h maturity
    sp_state: dict = {"equity_usd": 50_000.0, "positions": {}}
    record_gate_rejection(sp_state, ts_ms=t0, symbol="SOL", venue="", apr_pct=90.0, reason="l2_slippage")
    _write_json(tmp_path / "hl_spot_perp_paper" / "state.json", sp_state)
    # First run at t0 + 1h ingests SOL into pending_gates
    ev1 = evaluate_counterfactuals(tmp_path, now_ms=t0 + 3_600_000)
    assert ev1["pending_gates_count"] >= 1
    # Now rotate recent_gate_rejections 150 times so SOL disappears from state.json ring
    for i in range(150):
        record_gate_rejection(sp_state, ts_ms=t0 + 2 * 3_600_000 + i * 1000, symbol=f"NOISE{i}", venue="", apr_pct=10.0, reason="ewma_gate")
    _write_json(tmp_path / "hl_spot_perp_paper" / "state.json", sp_state)
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "snapshot.json",
        {"observed_at_ms": t0 + 12 * 3_600_000, "opportunities": [{"base_symbol": "SOL", "funding_apr_pct": 73.0}]},
    )
    ev2 = evaluate_counterfactuals(tmp_path, now_ms=t_24h + 60_000)
    assert ev2["rejected_gates_count"] >= 1
    gates_p = build_gates_diagnostics_payload(tmp_path, window="24h")
    assert gates_p["rejected_counterfactual_24h"]["evaluated_count"] >= 1
    assert any(it["symbol"] == "SOL" and it["shadow_net_pnl_24h_bps"] == 12.0 for it in gates_p["rejected_counterfactual_24h"]["items"])

    # 3. Untruncated hourly buckets report exact 10 / 1010 = 0.99% (not 10/110 = 9.09%), and legacy truncated ring returns None
    for i in range(849):
        record_gate_rejection(sp_state, ts_ms=t_24h - 3_600_000 + i * 10, symbol="BTC", reason="ewma_gate")
    for i in range(10):
        record_gate_pass(sp_state, ts_ms=t_24h - 1_800_000 + i * 10, symbol="BTC")
    _write_json(tmp_path / "hl_spot_perp_paper" / "state.json", sp_state)
    g_exact = build_gates_diagnostics_payload(tmp_path, window="24h")
    assert g_exact["by_strategy"]["spot_perp_paper"]["rejected"] == 1000
    assert g_exact["by_strategy"]["spot_perp_paper"]["passed"] == 10
    assert g_exact["by_strategy"]["spot_perp_paper"]["pass_rate_pct"] == 0.99

    # Legacy truncated ring (no gate_hourly_buckets, no signals_passed_count, 100 items newer than cutoff_ms) -> pass_rate_pct None
    _write_json(
        tmp_path / "hl_cross_dex_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "last_tick_ms": t_24h,
            "positions": {},
            "gate_rejections": {"ewma_gate": 1000},
            "recent_gate_rejections": [
                {"ts_ms": t_24h - 600_000 + i * 1000, "symbol": "ETH", "reason": "ewma_gate", "apr_pct": 15.0}
                for i in range(100)
            ],
        },
    )
    g_trunc = build_gates_diagnostics_payload(tmp_path, window="24h")
    assert g_trunc["by_strategy"]["cross_dex_paper"]["pass_rate_pct"] is None
    assert g_trunc["by_strategy"]["cross_dex_paper"]["pass_rate_scope"] == "truncated_ring"

    # 4 & 5. MM incremental toxicity buckets (no lifetime contamination) + OnlineTKANEngine monitor.pairs warmup
    mm_dir = tmp_path / "hl_mm_paper_queue"
    mm_dir.mkdir(parents=True, exist_ok=True)
    # Seed 100 historical fills averaging +10 bps in asia session + fully warmed monitor (20 pairs / 20 min_samples)
    _write_json(
        mm_dir / "summary.json",
        {
            "observed_at_ms": t0,
            "starting_capital_usd": 10_000.0,
            "toxicity_by_session": {"asia": {"fills": 100, "vw_markout_5s_bps": 10.0, "vw_markout_30s_bps": 9.0}},
            "summaries": {
                "ETH": {
                    "coin": "ETH",
                    "fills_count": 100,
                    "vw_markout_5s_bps": 10.0,
                    "vw_markout_30s_bps": 9.0,
                    "last_mid_px": 2000.0,
                    "observed_at_ms": t0,
                    "tkan_state": {
                        "horizon_ms": 5000,
                        "monitor": {"min_samples": 20, "pairs": [[0.5, 0.5]] * 20},
                    },
                }
            },
        },
    )
    # Tick during US open (15:00 UTC) with adverse price jump -> new us_open bucket must NOT be contaminated with +10 bps from asia
    us_open_ms = int(datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc).timestamp() * 1000.0)
    run_mm_paper_queue_tick(
        tmp_path,
        coins=("ETH",),
        params=ASParams(horizon_sec=30.0, min_book_spread_bps=0.0, max_book_spread_bps=200.0, vol_halt_sigma_bps=500.0),
        snapshots={
            "ETH": (
                [(2010.0, 10.0)],
                [(2012.0, 10.0)],
            )
        },
        now_ms=us_open_ms,
    )
    mm_diag = client.get("/api/v1/mm/diagnostics").json()
    assert mm_diag["tkan_health"]["warmup_progress_pct"] == 100.0
    us_bucket = mm_diag["fill_toxicity_matrix"]["by_session"].get("us_open")
    if us_bucket:
        assert us_bucket["vw_markout_5s_bps"] < 5.0

    # 6. Autopilot retains last_target_weights baseline across deferred ticks until rebalance executes
    ap_root = tmp_path / "ap_deferred"
    ap_cfg = AutopilotConfig(min_rebalance_interval_hours=24.0, rebalance_deadband_pct=3.0, max_rebalance_payback_days=0.0, min_rebalance_gain_to_cost_ratio=0.0)
    offline_closes = {"BTC": [90_000.0] * 40, "ETH": [3_000.0] * 40, "SOL": [150.0] * 40, "HYPE": [25.0] * 40}
    # Tick 1: initial bootstrap
    run_autopilot_tick(data_root=ap_root, cfg=ap_cfg, now_ms=t0, daily_closes=offline_closes)
    # Tick 2: trigger first non-initial rebalance so cooldown starts
    _write_json(ap_root / "hl_spot_perp_paper" / "state.json", {"equity_usd": 100_000.0, "blended_portfolio_apr_pct": 45.0, "positions": {"ETH": {"notional_usd": 50_000.0}}})
    r2 = run_autopilot_tick(data_root=ap_root, cfg=ap_cfg, now_ms=t0 + 2 * 3_600_000, daily_closes=offline_closes)
    assert r2["state"]["rebalances_count"] == 1
    baseline_targets = dict(r2["state"]["last_target_weights"])
    # Tick 3 (inside 24h cooldown): shift targets via new active sleeve; rebalance deferred -> last_target_weights stays anchored!
    _write_json(ap_root / "hl_cross_dex_paper" / "state.json", {"equity_usd": 100_000.0, "blended_portfolio_apr_pct": 60.0, "positions": {"SOL": {"leg_notional_usd": 40_000.0, "live_spread_apr_pct": 60.0}}})
    r3 = run_autopilot_tick(data_root=ap_root, cfg=ap_cfg, now_ms=t0 + 4 * 3_600_000, daily_closes=offline_closes)
    assert r3["state"]["rebalances_count"] == 1
    assert r3["state"]["last_target_weights"] == baseline_targets
    # Tick 4 (after 24h cooldown): deferred rebalance executes -> optimizer_target_jump_pct > 0 (not wiped to 0!)
    r4 = run_autopilot_tick(data_root=ap_root, cfg=ap_cfg, now_ms=t0 + 27 * 3_600_000, daily_closes=offline_closes)
    assert r4["state"]["rebalances_count"] == 2
    rebal_df = pd.read_parquet(ap_root / "hl_autopilot" / "rebalances.parquet")
    assert float(rebal_df.iloc[-1]["optimizer_target_jump_pct"]) > 0.0


def test_pr102_second_round_codex_review_regressions(tmp_path: Path) -> None:
    """Regression suite for all 3 second-round Codex review P2 findings on PR #102."""
    from datetime import datetime, timezone

    from hl_quant import cross_dex_scanner as cds
    from hl_quant.hl_cex_dex_paper import CexDexPaperConfig, run_cex_dex_paper_tick
    from hl_quant.hl_counterfactual import evaluate_counterfactuals
    from hl_quant.hl_telemetry_diagnostics import (
        build_gates_diagnostics_payload,
        record_gate_pass,
        record_gate_rejection,
    )

    # 1. Persist rejection directions in bidirectional strategies (CEXxDEX, Cross-DEX, HIP-3) so shadow PnL matures
    t0 = int(datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc).timestamp() * 1000.0)
    t_24h = t0 + 24 * 3_600_000
    dir_root = tmp_path / "dir_gates"

    # 1a. Real CEXxDEX persistence rejection (detail="streak=1<3" has no orientation; producer must persist short_hl/direction)
    cx_cfg = CexDexPaperConfig(
        min_persistence_ticks=3,
        entry_apr_pct=20.0,
        use_ewma_entry_gate=False,
        enforce_cex_settlement_clock=False,
        enable_positive_basis_fast_track=False,
    )
    hl_q = {
        "ETH": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="ETH",
            raw_symbol="ETH",
            mark_px=3000.0,
            funding_rate_h=80.0 / 100.0 / cds.HOURS_PER_YEAR,
            funding_apr_pct=80.0,
            day_vol_usd=50_000_000.0,
            oi_usd=50_000_000.0,
            spread_bps=1.0,
        )
    }
    cex_q = {
        "okx": {
            "ETH": cds.DexMarketQuote(
                dex="okx",
                coin="ETH",
                raw_symbol="ETH-USDT-SWAP",
                mark_px=3000.0,
                funding_rate_h=5.0 / 100.0 / cds.HOURS_PER_YEAR,
                funding_apr_pct=5.0,
                day_vol_usd=50_000_000.0,
                oi_usd=50_000_000.0,
                spread_bps=1.0,
            )
        }
    }
    run_cex_dex_paper_tick(
        state_dir=dir_root / "hl_cex_dex_paper",
        cfg=cx_cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={**cex_q, "bybit": {}, "binance": {}},
        book_fetcher=lambda _v, _s, _c="": ([(2999.5, 100.0)], [(3000.5, 100.0)]),
    )
    cx_state = json.loads((dir_root / "hl_cex_dex_paper" / "state.json").read_text(encoding="utf-8"))
    assert cx_state["recent_gate_rejections"], "expected persistence gate rejection from CEXxDEX"
    cx_rej = cx_state["recent_gate_rejections"][-1]
    assert cx_rej["direction"] == "short_hl"
    assert cx_rej["short_hl"] is True
    assert "streak=" in cx_rej["detail"]

    # 1b. Cross-DEX and HIP-3 rejections with persisted direction
    cd_state: dict = {"equity_usd": 50_000.0, "positions": {}}
    record_gate_rejection(
        cd_state,
        ts_ms=t0,
        symbol="SOL",
        venue="extended",
        apr_pct=85.0,
        reason="persistence",
        detail="streak=1",
        direction="Short HL / Long extended",
        short_hl=True,
    )
    _write_json(dir_root / "hl_cross_dex_paper" / "state.json", cd_state)
    h3_state: dict = {"equity_usd": 50_000.0, "positions": {}}
    record_gate_rejection(
        h3_state,
        ts_ms=t0,
        symbol="NVDA",
        venue="hip3",
        apr_pct=90.0,
        reason="payback_gate",
        detail="be=40.0h",
        direction="XYZ:NVDA/FLX:NVDA",
    )
    _write_json(dir_root / "hl_hip3_paper" / "state.json", h3_state)

    # First counterfactual tick ingests pending_gates with non-null directions
    ev_dir1 = evaluate_counterfactuals(dir_root, now_ms=t0 + 3_600_000)
    assert ev_dir1["pending_gates_count"] == 3
    for pev in ev_dir1["pending_gates"].values():
        assert pev["direction"] is not None

    # Harvest subsequent signed rate observations at t0 + 12h:
    # - CEXxDEX ETH@okx: short_hl holds at +73% APR -> +20 bps gross - 12 bps RT = +8.0 bps shadow PnL
    # - Cross-DEX SOL@extended: funding FLIPS against short_hl (now long_hl 73% -> -73% for short_hl!) -> -32.0 bps shadow PnL
    # - HIP-3 NVDA (XYZ:NVDA/FLX:NVDA): holds at +73% APR -> +20 - 10 = +10.0 bps shadow PnL
    _write_json(
        dir_root / "hl_cex_dex_paper" / "snapshot.json",
        {"observed_at_ms": t0 + 12 * 3_600_000, "candidates": [{"coin": "ETH", "cex_venue": "okx", "short_hl": True, "spread_apr_pct": 73.0}]},
    )
    _write_json(
        dir_root / "hl_cross_dex_paper" / "snapshot.json",
        {"observed_at_ms": t0 + 12 * 3_600_000, "opportunities": [{"coin": "SOL", "other_dex": "extended", "short_hl": False, "spread_apr_pct": 73.0}]},
    )
    _write_json(
        dir_root / "hl_hip3_arb" / "snapshot.json",
        {"observed_at_ms": t0 + 12 * 3_600_000, "cross_builder_opps": [{"base_symbol": "NVDA", "short_symbol": "XYZ:NVDA", "long_symbol": "FLX:NVDA", "spread_apr_pct": 73.0}]},
    )
    ev_dir2 = evaluate_counterfactuals(dir_root, now_ms=t_24h + 60_000)
    assert ev_dir2["rejected_gates_count"] == 3
    by_sym = {v["symbol"]: v for v in ev_dir2["rejected_gates"].values()}
    assert by_sym["ETH"]["shadow_net_pnl_24h_bps"] == 8.0
    assert by_sym["SOL"]["shadow_net_pnl_24h_bps"] == -32.0
    assert by_sym["NVDA"]["shadow_net_pnl_24h_bps"] == 10.0

    # 2. Exclude pre-cutoff events from mid-hour boundary bucket (10:30 deploy, 1,000 rej at 10:10, 1 pass at 10:40 -> 100%, not 0.10%)
    bnd_root = tmp_path / "boundary_gates"
    h10_10 = int(datetime(2026, 12, 1, 10, 10, tzinfo=timezone.utc).timestamp() * 1000.0)
    h10_30 = int(datetime(2026, 12, 1, 10, 30, tzinfo=timezone.utc).timestamp() * 1000.0)
    h10_40 = int(datetime(2026, 12, 1, 10, 40, tzinfo=timezone.utc).timestamp() * 1000.0)
    h10_45 = int(datetime(2026, 12, 1, 10, 45, tzinfo=timezone.utc).timestamp() * 1000.0)
    h11_20 = int(datetime(2026, 12, 1, 11, 20, tzinfo=timezone.utc).timestamp() * 1000.0)
    h12_00 = int(datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc).timestamp() * 1000.0)

    _write_json(
        bnd_root / "deploy_epoch.json",
        {"build_sha": "sha_midhour", "cutoff_ms": h10_30},
    )
    sp_bnd: dict = {"equity_usd": 50_000.0, "positions": {}, "last_tick_ms": h10_40}
    for i in range(1000):
        record_gate_rejection(sp_bnd, ts_ms=h10_10 + i, symbol="BTC", reason="ewma_gate")
    record_gate_pass(sp_bnd, ts_ms=h10_40, symbol="BTC")
    _write_json(bnd_root / "hl_spot_perp_paper" / "state.json", sp_bnd)

    g_mid = build_gates_diagnostics_payload(bnd_root, window="since_deploy")
    sp_g = g_mid["by_strategy"]["spot_perp_paper"]
    assert sp_g["rejected"] == 0
    assert sp_g["passed"] == 1
    assert sp_g["pass_rate_pct"] == 100.0
    assert sp_g["pass_rate_scope"] == "window"

    # Mixed mid-hour post-cutoff + next hour (2 rej at 10:45 + 3 rej & 4 pass at 11:20 -> exact 5/10 = 50.0%)
    for i in range(2):
        record_gate_rejection(sp_bnd, ts_ms=h10_45 + i, symbol="BTC", reason="ewma_gate")
    for i in range(3):
        record_gate_rejection(sp_bnd, ts_ms=h11_20 + i, symbol="BTC", reason="ewma_gate")
    for i in range(4):
        record_gate_pass(sp_bnd, ts_ms=h11_20 + i, symbol="BTC")
    sp_bnd["last_tick_ms"] = h11_20 + 1000
    _write_json(bnd_root / "hl_spot_perp_paper" / "state.json", sp_bnd)

    g_mix = build_gates_diagnostics_payload(bnd_root, window="since_deploy")
    sp_mix = g_mix["by_strategy"]["spot_perp_paper"]
    assert sp_mix["rejected"] == 5
    assert sp_mix["passed"] == 5
    assert sp_mix["pass_rate_pct"] == 50.0
    assert sp_mix["pass_rate_scope"] == "window"

    # Once 150 rejections in hour 12 evict hour 10 from the 100-item ring, boundary hour cannot be split -> window_hourly_approx
    for i in range(150):
        record_gate_rejection(sp_bnd, ts_ms=h12_00 + i, symbol="BTC", reason="ewma_gate")
    sp_bnd["last_tick_ms"] = h12_00 + 1000
    _write_json(bnd_root / "hl_spot_perp_paper" / "state.json", sp_bnd)

    g_approx = build_gates_diagnostics_payload(bnd_root, window="since_deploy")
    assert g_approx["by_strategy"]["spot_perp_paper"]["pass_rate_scope"] == "window_hourly_approx"

    # 3. Boros post-exit counterfactual preserves locked entry_fixed_apr_pct instead of using current fixed bid
    bo_root = tmp_path / "boros_cf"
    _write_json(bo_root / "hl_boros_paper" / "state.json", {"equity_usd": 50_000.0, "positions": {}})
    pd.DataFrame(
        [
            {
                "action": "OPEN",
                "ts_ms": t0 - 3_600_000,
                "market_id": "boros-eth-dec",
                "symbol": "ETH",
                "side": "short_yu",
                "notional_usd": 10_000.0,
                "entry_fixed_apr_pct": 20.0,
                "days_to_maturity": 20.0,
                "cost_usd": 5.0,
            },
            {
                "action": "CLOSE",
                "ts_ms": t0,
                "market_id": "boros-eth-dec",
                "symbol": "ETH",
                "side": "short_yu",
                "notional_usd": 10_000.0,
                "entry_fixed_apr_pct": 20.0,
                "exit_mark_apr_pct": 30.0,
                "days_to_maturity": 20.0,
                "hours_held": 1.0,
                "cost_usd": 5.0,
                "final_net_pnl_usd": -12.0,
                "reason": "edge_inverted(-10.00%)",
            },
            {
                "action": "CLOSE",
                "ts_ms": t0,
                "market_id": "boros-btc-gate",
                "symbol": "BTC-GATE",
                "side": "long_yu",
                "notional_usd": 10_000.0,
                "entry_fixed_apr_pct": 20.0,
                "exit_mark_apr_pct": 25.0,
                "days_to_maturity": 15.0,
                "hours_held": 1.0,
                "cost_usd": 5.0,
                "final_net_pnl_usd": 3.0,
                "reason": "near_maturity_exit",
            },
        ]
    ).to_parquet(bo_root / "hl_boros_paper" / "trades.parquet", index=False)
    # Floating funding = 30%, current fixed bid = 50% (fixed_minus_float_bid_pct = +20%)!
    # For short_yu locked at 20%: carry = -1 * (30 - 20) = -10% APR -> NEGATIVE post-exit earnings (NOT +20%!)
    # For long_yu spread market locked at 20% with spread_floating_apr_pct=30% (and decoy floating_apr_pct=5%): carry = +10% APR -> POSITIVE!
    for snap_ts in (t0 + 2 * 3_600_000, t0 + 12 * 3_600_000):
        _write_json(
            bo_root / "hl_boros" / "snapshot.json",
            {
                "observed_at_ms": snap_ts,
                "markets": [
                    {
                        "market_id": "boros-eth-dec",
                        "symbol": "ETH",
                        "name": "ETH-HL-DEC",
                        "floating_apr_pct": 30.0,
                        "fixed_minus_float_bid_pct": 20.0,
                    },
                    {
                        "market_id": "boros-btc-gate",
                        "symbol": "BTC-GATE",
                        "name": "BTC-GATE-DEC",
                        "is_spread_market": True,
                        "floating_apr_pct": 5.0,
                        "spread_floating_apr_pct": 30.0,
                        "fixed_minus_float_bid_pct": -20.0,
                    },
                ],
            },
        )
        evaluate_counterfactuals(bo_root, now_ms=snap_ts)

    evaluate_counterfactuals(bo_root, now_ms=t_24h + 60_000)
    bo_client = TestClient(create_app(data_root=bo_root, build_sha="rev102b"))
    bo_trades = {t["pair"]: t for t in bo_client.get("/api/v1/trades?status=closed&strategy=boros_paper").json()["trades"]}

    eth_cf = bo_trades["ETH"]["post_exit_counterfactual"]
    assert eth_cf["would_have_earned_4h_usd"] == pytest.approx(-10_000.0 * 0.10 * (4.0 / 8760.0), abs=1e-3)
    assert eth_cf["would_have_earned_24h_usd"] == pytest.approx(-10_000.0 * 0.10 * (24.0 / 8760.0), abs=1e-3)
    assert eth_cf["would_have_earned_4h_usd"] < 0.0
    assert eth_cf["would_have_earned_24h_usd"] < 0.0

    btc_cf = bo_trades["BTC-GATE"]["post_exit_counterfactual"]
    assert btc_cf["would_have_earned_4h_usd"] == pytest.approx(10_000.0 * 0.10 * (4.0 / 8760.0), abs=1e-3)
    assert btc_cf["would_have_earned_24h_usd"] == pytest.approx(10_000.0 * 0.10 * (24.0 / 8760.0), abs=1e-3)
    assert btc_cf["would_have_earned_4h_usd"] > 0.0
    assert btc_cf["would_have_earned_24h_usd"] > 0.0


def test_pr102_third_round_codex_review_regressions(tmp_path: Path) -> None:
    """Regression suite for all 3 third-round Codex review P2 findings on PR #102."""
    from datetime import datetime, timezone

    from hl_quant.hl_counterfactual import evaluate_counterfactuals
    from hl_quant.hl_telemetry_diagnostics import (
        build_gates_diagnostics_payload,
        record_gate_pass,
        record_gate_rejection,
    )

    t0 = int(datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc).timestamp() * 1000.0)
    t_24h = t0 + 24 * 3_600_000

    # 1. Reverse Spot+Perp orientation & borrow cost preserved for both closed trades and rejected gates
    rev_root = tmp_path / "spot_perp_reverse"
    sp_st: dict = {"equity_usd": 50_000.0, "positions": {}}
    record_gate_rejection(
        sp_st,
        ts_ms=t0,
        symbol="DOGE",
        venue="hyperliquid",
        apr_pct=68.0,
        reason="persistence",
        detail="streak=1",
        direction="reverse",
        borrow_apr_pct=5.0,
    )
    _write_json(rev_root / "hl_spot_perp_paper" / "state.json", sp_st)
    pd.DataFrame(
        [
            {
                "action": "OPEN",
                "tick_ms": t0 - 3_600_000,
                "base_symbol": "DOGE",
                "direction": "reverse",
                "borrow_apr_pct": 5.0,
                "notional_usd": 10_000.0,
                "funding_apr_pct": -73.0,
                "cost_usd": 4.0,
            },
            {
                "action": "CLOSE",
                "tick_ms": t0,
                "base_symbol": "DOGE",
                "direction": "reverse",
                "borrow_apr_pct": 5.0,
                "notional_usd": 10_000.0,
                "funding_apr_pct": -73.0,
                "hours_held": 1.0,
                "cost_usd": 4.0,
                "round_trip_cost_usd": 8.0,
                "final_net_pnl_usd": 1.0,
                "reason": "test_exit",
            },
            {
                "action": "CLOSE",
                "tick_ms": t0,
                "base_symbol": "FWD",
                "direction": "forward",
                "borrow_apr_pct": 0.0,
                "notional_usd": 10_000.0,
                "funding_apr_pct": -73.0,
                "hours_held": 1.0,
                "cost_usd": 4.0,
                "round_trip_cost_usd": 8.0,
                "final_net_pnl_usd": -5.0,
                "reason": "funding_flip",
            },
        ]
    ).to_parquet(rev_root / "hl_spot_perp_paper" / "trades.parquet", index=False)

    # First tick ingests reverse gate rejection with direction="long_perp" and borrow_apr_pct=5.0
    ev_r1 = evaluate_counterfactuals(rev_root, now_ms=t0 + 3_600_000)
    assert ev_r1["pending_gates_count"] == 1
    pev_doge = next(iter(ev_r1["pending_gates"].values()))
    assert pev_doge["direction"] == "long_perp"
    assert pev_doge["borrow_apr_pct"] == 5.0

    # Raw funding remains -73% -> reverse earns +73% - 5% borrow = +68% APR; forward loses -73% APR
    for snap_ts in (t0 + 2 * 3_600_000, t0 + 12 * 3_600_000):
        _write_json(
            rev_root / "hl_spot_perp_paper" / "snapshot.json",
            {
                "observed_at_ms": snap_ts,
                "opportunities": [
                    {"base_symbol": "DOGE", "funding_apr_pct": -73.0},
                    {"base_symbol": "FWD", "funding_apr_pct": -73.0},
                ],
            },
        )
        evaluate_counterfactuals(rev_root, now_ms=snap_ts)

    ev_r2 = evaluate_counterfactuals(rev_root, now_ms=t_24h + 60_000)
    assert ev_r2["rejected_gates_count"] == 1
    rg_doge = next(iter(ev_r2["rejected_gates"].values()))
    assert rg_doge["avg_apr_24h_pct"] == 68.0
    assert rg_doge["shadow_net_pnl_24h_bps"] == round((68.0 * 100.0) / 365.0 - 8.0, 2)

    rev_client = TestClient(create_app(data_root=rev_root, build_sha="rev102c"))
    rev_trades = {t["pair"]: t for t in rev_client.get("/api/v1/trades?status=closed&strategy=spot_perp_paper").json()["trades"]}
    assert rev_trades["DOGE"]["post_exit_counterfactual"]["would_have_earned_4h_usd"] == pytest.approx(
        10_000.0 * 0.68 * (4.0 / 8760.0), abs=1e-3
    )
    assert rev_trades["DOGE"]["post_exit_counterfactual"]["would_have_earned_24h_usd"] == pytest.approx(
        10_000.0 * 0.68 * (24.0 / 8760.0), abs=1e-3
    )
    assert rev_trades["FWD"]["post_exit_counterfactual"]["would_have_earned_4h_usd"] < 0.0

    # 2. Legacy state upgrade: 99 pre-upgrade rejections + 1 new pass must return 1.0% (NOT 100%!)
    upg_root = tmp_path / "legacy_upgrade_buckets"
    t_upg = int(datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc).timestamp() * 1000.0)
    legacy_state: dict = {
        "equity_usd": 50_000.0,
        "last_tick_ms": t_upg,
        "positions": {},
        "gate_rejections": {"ewma_gate": 99},
        "recent_gate_rejections": [
            {"ts_ms": t_upg - 2 * 3_600_000 + i * 1000, "symbol": "BTC", "reason": "ewma_gate", "apr_pct": 12.0}
            for i in range(99)
        ],
    }
    record_gate_pass(legacy_state, ts_ms=t_upg, symbol="BTC")
    assert legacy_state["gate_hourly_buckets_since_ms"] == t_upg
    _write_json(upg_root / "hl_spot_perp_paper" / "state.json", legacy_state)

    g_upg = build_gates_diagnostics_payload(upg_root, window="24h")
    sp_upg = g_upg["by_strategy"]["spot_perp_paper"]
    assert sp_upg["rejected"] == 99
    assert sp_upg["passed"] == 1
    assert sp_upg["pass_rate_pct"] == 1.0
    assert sp_upg["pass_rate_scope"] == "window"

    # Once 150 post-upgrade rejections evict the 99 pre-upgrade rejections from the ring while 24h window still spans pre-upgrade -> incomplete_coverage
    for i in range(150):
        record_gate_rejection(legacy_state, ts_ms=t_upg + 3_600_000 + i * 10, symbol="BTC", reason="ewma_gate")
    legacy_state["last_tick_ms"] = t_upg + 3_600_000 + 2000
    _write_json(upg_root / "hl_spot_perp_paper" / "state.json", legacy_state)

    g_inc = build_gates_diagnostics_payload(upg_root, window="24h")
    assert g_inc["by_strategy"]["spot_perp_paper"]["pass_rate_pct"] is None
    assert g_inc["by_strategy"]["spot_perp_paper"]["pass_rate_scope"] == "incomplete_coverage"

    # After 24h have elapsed past upgrade (cutoff_ms >= t_upg), hourly buckets cleanly cover the full 24h window
    legacy_state["last_tick_ms"] = t_upg + 25 * 3_600_000
    _write_json(upg_root / "hl_spot_perp_paper" / "state.json", legacy_state)
    g_cov = build_gates_diagnostics_payload(upg_root, window="24h")
    assert g_cov["by_strategy"]["spot_perp_paper"]["rejected"] == 150
    assert g_cov["by_strategy"]["spot_perp_paper"]["pass_rate_scope"] == "window"

    # 3. Venue-scoped counterfactual lookups: ETH@okx must NOT substitute ETH@binance when OKX observations are missing
    ven_root = tmp_path / "venue_scoped_cf"
    cx_ven_state: dict = {"equity_usd": 50_000.0, "positions": {}}
    record_gate_rejection(
        cx_ven_state,
        ts_ms=t0,
        symbol="ETH",
        venue="okx",
        apr_pct=50.0,
        reason="persistence",
        detail="streak=1<3",
        direction="short_hl",
        short_hl=True,
    )
    _write_json(ven_root / "hl_cex_dex_paper" / "state.json", cx_ven_state)
    pd.DataFrame(
        [
            {"action": "OPEN", "ts_ms": t0 - 3_600_000, "coin": "ETH", "cex_venue": "okx", "direction": "short_hl", "short_hl": True, "notional_usd": 10_000.0, "spread_apr_pct": 30.0, "cost_usd": 4.0},
            {"action": "CLOSE", "ts_ms": t0, "coin": "ETH", "cex_venue": "okx", "direction": "short_hl", "short_hl": True, "notional_usd": 10_000.0, "hours_held": 1.0, "spread_apr_pct": 10.0, "cost_usd": 4.0, "round_trip_cost_usd": 8.0, "net_pnl_usd": -2.0},
        ]
    ).to_parquet(ven_root / "hl_cex_dex_paper" / "trades.parquet", index=False)

    # Only Binance ETH observations exist (120% APR) — OKX is absent!
    for snap_ts in (t0 + 2 * 3_600_000, t0 + 12 * 3_600_000):
        _write_json(
            ven_root / "hl_cex_dex_paper" / "snapshot.json",
            {"observed_at_ms": snap_ts, "candidates": [{"coin": "ETH", "cex_venue": "binance", "short_hl": True, "spread_apr_pct": 120.0}]},
        )
        evaluate_counterfactuals(ven_root, now_ms=snap_ts)

    ev_v1 = evaluate_counterfactuals(ven_root, now_ms=t_24h + 60_000)
    assert ev_v1["post_exit_trades_count"] == 0
    assert ev_v1["rejected_gates_count"] == 0
    assert ev_v1["pending_gates_count"] == 1

    # Now OKX observation arrives inside (t0, t0 + 24h] with 36.5% APR -> evaluates strictly from OKX!
    _write_json(
        ven_root / "hl_cex_dex_paper" / "snapshot.json",
        {"observed_at_ms": t0 + 18 * 3_600_000, "candidates": [{"coin": "ETH", "cex_venue": "okx", "short_hl": True, "spread_apr_pct": 36.5}]},
    )
    ev_v2 = evaluate_counterfactuals(ven_root, now_ms=t_24h + 120_000)
    assert ev_v2["post_exit_trades_count"] == 1
    assert ev_v2["rejected_gates_count"] == 1
    okx_rg = next(iter(ev_v2["rejected_gates"].values()))
    assert okx_rg["venue"] == "okx"
    assert okx_rg["avg_apr_24h_pct"] == 36.5
    assert okx_rg["shadow_net_pnl_24h_bps"] == round((36.5 * 100.0) / 365.0 - 12.0, 2)







def test_fund_window_return_matches_attribution_between_ticks(tmp_path: Path) -> None:
    from hl_quant.diagnostics.telemetry.attribution import build_autopilot_attribution_payload
    from hl_quant.hl_analytics_risk import build_desk_analytics_payload

    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    fund = tmp_path / "hl_autopilot"
    _write_json(fund / "state.json", {"starting_capital_usd": 100, "net_equity_usd": 110, "equity_usd": 112})
    # The latest tick lags by two hours. Both the daily close and the tick-relative
    # cutoff can select a different opening NAV than the time of the request.
    pd.DataFrame({
        "tick_ms": [now - h * 3_600_000 for h in (180, 169, 167, 27, 25, 23, 2)],
        "net_equity_usd": [91, 100, 108, 104, 105, 109, 110],
        "equity_usd": [93, 100, 110, 106, 108, 111, 112],
    }).to_parquet(fund / "ticks.parquet", index=False)
    analytics = build_desk_analytics_payload(tmp_path)
    row = next(r for r in analytics["leaderboard"] if r["id"] == "autopilot")
    for period, opening in (("24h", 105), ("7d", 100)):
        attr = build_autopilot_attribution_payload(tmp_path, window=period, now_ms=now)
        assert attr["window_pnl_usd"] == 110 - opening
        assert row["metrics_by_window"][period]["return_pct"] == round(attr["window_pnl_usd"] * 100 / opening, 4)
    assert row["net_returns"]["7d"] == 10
    assert row["gross_returns"]["7d"] == 12
