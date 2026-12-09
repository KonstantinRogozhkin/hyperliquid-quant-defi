"""Tests for observability blind-spot Prometheus metrics and diagnostic JSON endpoints."""

from __future__ import annotations

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from hl_quant.api.app import create_app
from hl_quant.hl_telemetry_diagnostics import (
    build_autopilot_attribution_payload,
    build_trades_payload,
    normalize_exit_reason,
    normalize_gate_reason,
    normalize_rebalance_reason,
    record_gate_rejection,
    update_position_excursion,
)
from hl_quant.metrics import render_prometheus_metrics


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_reason_normalizers_and_excursion_helpers() -> None:
    assert normalize_gate_reason("l2_slip=6.2") == "l2_slippage"
    assert normalize_gate_reason("lvr_gate") == "lvr_gate"
    assert normalize_gate_reason("streak=1") == "persistence"
    assert normalize_gate_reason("unknown_custom_thing") == "other"

    assert normalize_exit_reason("hard_flip(-12.3%)") == "spread_inverted"
    assert normalize_exit_reason("carry_decay(+2.1%)") == "below_exit_threshold"
    assert normalize_exit_reason("stop_z(+3.5)") == "stop_loss"
    assert normalize_exit_reason("time_stop(24h>2.0x10h)") == "time_stop"

    assert normalize_rebalance_reason("hard_limit_breach") == "cap_breach"
    assert normalize_rebalance_reason("deadband_drift(3.2%)") == "weight_drift"

    state: dict = {}
    record_gate_rejection(
        state,
        ts_ms=1_700_000_000_000,
        symbol="XMR",
        venue="binance",
        apr_pct=150.15,
        reason="l2_slippage",
        detail="6.2 bps > max 5.0 bps",
    )
    assert state["gate_rejections"] == {"l2_slippage": 1}
    assert len(state["recent_gate_rejections"]) == 1

    pos: dict = {}
    update_position_excursion(pos, notional_usd=10_000.0, pnl_usd=-25.0)
    update_position_excursion(pos, notional_usd=10_000.0, pnl_usd=60.0)
    assert pos["mae_bps"] == -25.0
    assert pos["mfe_bps"] == 60.0


def test_four_new_endpoints_and_prometheus_metrics(tmp_path: Path) -> None:
    ts0 = 1_796_000_000_000
    ts1 = ts0 + 86_400_000

    # 1. CEX-DEX paper with gate rejections & closed trade
    _write_json(
        tmp_path / "hl_cex_dex_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_120.0,
            "free_cash_usd": 40_000.0,
            "cum_funding_usd": 200.0,
            "cum_costs_usd": 80.0,
            "last_tick_ms": ts1,
            "positions": {
                "ETH": {
                    "coin": "ETH",
                    "cex_venue": "bybit",
                    "margin_locked_usd": 5_000.0,
                    "notional_usd": 10_000.0,
                    "opened_ms": ts0,
                    "hours_held": 24.0,
                    "entry_spread_apr_pct": 25.0,
                    "live_spread_apr_pct": 22.0,
                    "cum_funding_usd": 50.0,
                    "cum_basis_mtm_usd": 5.0,
                    "cum_cost_usd": 15.0,
                    "net_pnl_usd": 40.0,
                    "payback_achieved": True,
                }
            },
            "gate_rejections": {"l2_slippage": 4, "persistence": 2},
            "recent_gate_rejections": [
                {
                    "ts_ms": ts1 - 3_600_000,
                    "symbol": "XMR",
                    "venue": "binance",
                    "apr_pct": 150.15,
                    "reason": "l2_slippage",
                    "detail": "6.2 bps > max 5.0 bps",
                },
                {
                    "ts_ms": ts1 - 7_200_000,
                    "symbol": "LIT",
                    "venue": "bybit",
                    "apr_pct": 31.0,
                    "reason": "persistence",
                    "detail": "streak=1<2",
                },
            ],
        },
    )
    _write_parquet(
        tmp_path / "hl_cex_dex_paper" / "trades.parquet",
        [
            {
                "tick_ms": ts0,
                "action": "OPEN",
                "coin": "BTC",
                "cex_venue": "binance",
                "notional_usd": 10_000.0,
                "cost_usd": 5.0,
                "spread_apr_pct": 18.0,
            },
            {
                "tick_ms": ts0 + 6 * 3_600_000,
                "action": "CLOSE",
                "coin": "BTC",
                "cex_venue": "binance",
                "notional_usd": 10_000.0,
                "cost_usd": 5.0,
                "round_trip_cost_usd": 10.0,
                "hours_held": 6.0,
                "final_net_pnl_usd": 14.0,
                "funding_pnl_usd": 20.0,
                "basis_pnl_usd": 4.0,
                "entry_spread_apr_pct": 18.0,
                "spread_apr_pct": 4.0,
                "mae_bps": -3.5,
                "mfe_bps": 22.0,
                "paid_back": True,
                "reason": "carry_decay(+4.0%)",
            },
        ],
    )
    _write_parquet(
        tmp_path / "hl_cex_dex_paper" / "ticks.parquet",
        [
            {"tick_ms": ts0, "equity_usd": 50_000.0},
            {"tick_ms": ts1, "equity_usd": 50_120.0},
            {"tick_ms": ts1 + 86_400_000, "equity_usd": 50_240.0},
        ],
    )

    # 2. Spot+Perp with internal HLP reserve
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "hlp_reserve_usd": 45_000.0,
            "hlp_apr_pct": 24.0,
            "free_cash_usd": 20_000.0,
            "blended_portfolio_apr_pct": 14.5,
            "cum_funding_usd": 900.0,
            "cum_costs_usd": 100.0,
            "positions": {"HYPE": {"margin_locked_usd": 36_000.0, "live_spread_apr_pct": 18.0}},
            "last_tick_ms": ts1,
        },
    )
    _write_parquet(
        tmp_path / "hl_spot_perp_paper" / "ticks.parquet",
        [
            {"tick_ms": ts0, "equity_usd": 100_000.0},
            {"tick_ms": ts1, "equity_usd": 100_500.0},
            {"tick_ms": ts1 + 86_400_000, "equity_usd": 101_000.0},
        ],
    )

    # 3. Boros, MicroAlpha & HyperEVM yield stack & HLP hedge
    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 25_300.0,
            "cum_funding_usd": 320.0,
            "cum_costs_usd": 20.0,
            "positions": {"HYPE": {"margin_locked_usd": 5_000.0}},
            "last_tick_ms": ts1,
        },
    )
    _write_parquet(
        tmp_path / "hl_boros_paper" / "ticks.parquet",
        [
            {"tick_ms": ts0, "equity_usd": 25_000.0},
            {"tick_ms": ts1, "equity_usd": 25_150.0},
            {"tick_ms": ts1 + 86_400_000, "equity_usd": 25_300.0},
        ],
    )
    _write_json(
        tmp_path / "hl_micro_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 25_150.0,
            "cum_funding_usd": 180.0,
            "cum_costs_usd": 30.0,
            "positions": {},
            "summary": {
                "equity_usd": 25_150.0,
                "starting_capital_usd": 25_000.0,
                "avg_pre_slip_bps": -1.2,
                "avg_net_capture_1m_bps": 3.4,
                "avg_net_capture_5m_bps": 6.1,
            },
            "last_tick_ms": ts1,
        },
    )
    _write_parquet(
        tmp_path / "hl_micro_alpha_paper" / "ticks.parquet",
        [
            {"tick_ms": ts0, "equity_usd": 25_000.0},
            {"tick_ms": ts1, "equity_usd": 25_075.0},
            {"tick_ms": ts1 + 86_400_000, "equity_usd": 25_150.0},
        ],
    )
    _write_json(
        tmp_path / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "strategies": [
                {"name": "kHYPE + Short HYPE", "rate_type": "Floating", "net_deposit_apr_pct": 9.46},
                {"name": "Boros Fixed HYPE", "rate_type": "Fixed (Boros)", "net_deposit_apr_pct": 11.2},
            ]
        },
    )
    _write_json(
        tmp_path / "hl_hlp_hedge" / "snapshot.json",
        {
            "hedge_ratio_pct": 85.0,
            "cum_cost_usd": 12.5,
            "residual_delta_usd": -1_250.0,
        },
    )

    # 4. Autopilot with CTA, sleeve PnL bridge, rebalances
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 251_000.0,
            "net_equity_usd": 250_800.0,
            "last_tick_ms": ts1,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 100_000.0,
                "cex_dex_paper": 50_000.0,
                "crisis_cta": 12_500.0,
                "tier0_lending_reserve": 57_500.0,
                "hyperevm_yield_stack": 30_000.0,
            },
            "sleeve_cum_pnl_usd": {
                "spot_perp_paper": 900.0,
                "cex_dex_paper": 120.0,
                "crisis_cta": -150.0,
            },
            "rebalance_reasons": {"weight_drift": 3, "cap_breach": 1},
            "cum_turnover_usd": 42_500.0,
            "cum_rebalance_cost_usd": 43.83,
            "cta_state": {
                "weights": {"BTC": -0.5, "ETH": -0.25},
                "cum_pnl_usd": -150.0,
                "cum_cost_usd": 6.25,
            },
            "sleeves": [
                {"name": "spot_perp_paper", "label": "Spot+Perp", "target_weight_pct": 40.0, "actual_weight_pct": 40.0, "allocation_usd": 100_000.0},
                {"name": "cex_dex_paper", "label": "CEX-DEX", "target_weight_pct": 20.0, "actual_weight_pct": 20.0, "allocation_usd": 50_000.0},
                {"name": "crisis_cta", "label": "Crisis CTA", "target_weight_pct": 5.0, "actual_weight_pct": 5.0, "allocation_usd": 12_500.0},
                {"name": "tier0_lending_reserve", "label": "Tier-0", "target_weight_pct": 23.0, "actual_weight_pct": 23.0, "allocation_usd": 57_500.0},
                {"name": "hyperevm_yield_stack", "label": "HyperEVM", "target_weight_pct": 12.0, "actual_weight_pct": 12.0, "allocation_usd": 30_000.0},
            ],
        },
    )
    _write_parquet(
        tmp_path / "hl_autopilot" / "rebalances.parquet",
        [
            {
                "tick_ms": ts1,
                "observed_at_utc": "2026-12-01 00:00 UTC",
                "reason": "weight_drift(2.40%)",
                "turnover_pct": 5.0,
                "turnover_usd": 12_500.0,
                "cost_usd": 12.5,
                "gross_equity_usd": 250_000.0,
                "before_weights_json": json.dumps({"spot_perp_paper": 0.42}),
                "after_weights_json": json.dumps({"spot_perp_paper": 0.40}),
            }
        ],
    )

    # 5. MM v3 PnL bridge & calibration zero-depth check
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "equity_usd": 9_980.93,
            "starting_capital_usd": 10_000.0,
            "summaries": {
                "BTC": {
                    "coin": "BTC",
                    "fills_count": 12,
                    "net_pnl_usd": -19.07,
                    "cum_spread_capture_usd": 18.0,
                    "cum_adverse_selection_usd": -22.0,
                    "cum_inventory_mtm_usd": -6.07,
                    "cum_maker_fees_usd": -9.0,
                    "cum_funding_usd": 0.0,
                    "vw_markout_1s_bps": 1.4,
                    "vw_markout_5s_bps": -0.8,
                    "vw_markout_15s_bps": -1.5,
                    "vw_markout_30s_bps": -2.1,
                    "vw_markout_60s_bps": -2.8,
                    "quote_lifetime_p50_ms": 5000.0,
                    "fill_ratio_bid_pct": 14.5,
                    "fill_ratio_ask_pct": 12.0,
                    "lead_pull_saved_bps": 3.2,
                    "inventory_usd": 500.0,
                }
            },
        },
    )
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {
            "BTC": {"kappa_per_bp": 0.5, "depth_curve": [{"delta_bps": 1.0, "hits": 5, "fill_prob": 0.2}, {"delta_bps": 5.0, "hits": 0, "fill_prob": 0.0}]},
            "HYPE": {"kappa_per_bp": 0.0, "depth_curve": [{"delta_bps": 1.0, "hits": 0, "fill_prob": 0.0}]},
        },
    )

    # 6. Testnet audit + attribution + HyperEVM RPC
    (tmp_path / "hl_testnet_audit.jsonl").write_text(
        json.dumps(
            {
                "ts_ms": ts1,
                "status": "ok",
                "placed_count": 10,
                "rejected_count": 2,
                "cancelled_count": 1,
                "filled_count": 7,
                "ack_latency_ms": 42.0,
                "time_to_fill_ms": 350.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    _write_json(
        tmp_path / "hl_testnet_attribution" / "attribution.json",
        {
            "tracking_error_components_bps": {
                "missed_fills": -120.0,
                "price_slippage": -45.0,
                "fees": -18.0,
                "funding": 15.0,
            }
        },
    )
    _write_json(tmp_path / "hl_hyperevm_defi" / "snapshot.json", {"rpc_latency_p95_ms": 88.5})

    app = create_app(data_root=tmp_path)
    client = TestClient(app)

    # Test /api/v1/trades
    r_trades = client.get("/api/v1/trades?strategy=cex_dex&status=closed&limit=50")
    assert r_trades.status_code == 200
    d_trades = r_trades.json()
    assert d_trades["count"] == 1
    tr0 = d_trades["trades"][0]
    assert tr0["exit_reason"] == "below_exit_threshold"
    assert tr0["max_adverse_excursion_bps"] == -3.5
    assert tr0["max_favorable_excursion_bps"] == 22.0
    assert tr0["payback_achieved"] is True

    # Test /api/v1/diagnostics/gates (strictly windowed on 24h, lifetime on itd)
    r_gates = client.get("/api/v1/diagnostics/gates?window=24h")
    assert r_gates.status_code == 200
    d_gates = r_gates.json()
    assert d_gates["total_rejections"] == 2
    assert d_gates["top_rejected"][0]["symbol"] == "XMR"
    assert d_gates["top_rejected"][0]["reason"] == "l2_slippage"
    r_gates_itd = client.get("/api/v1/diagnostics/gates?window=itd")
    assert r_gates_itd.status_code == 200
    assert r_gates_itd.json()["total_rejections"] == 6

    # Test /api/v1/autopilot/attribution
    r_attr = client.get("/api/v1/autopilot/attribution")
    assert r_attr.status_code == 200
    d_attr = r_attr.json()
    assert d_attr["cum_turnover_usd"] == 42_500.0
    assert d_attr["lookthrough"]["lookthrough_hlp_pct"] > 0.0
    assert "boros_paper" in d_attr["correlation_matrix"]

    # Test /api/v1/risk/stress
    r_stress = client.get("/api/v1/risk/stress")
    assert r_stress.status_code == 200
    d_stress = r_stress.json()
    assert len(d_stress["scenarios"]) == 6
    assert "hyperliquid" in d_stress["venue_margin_headroom_pct"]

    # Test /api/v1/analytics includes boros_paper, micro_alpha_paper, crisis_cta
    r_an = client.get("/api/v1/analytics")
    assert r_an.status_code == 200
    lb_ids = {row["id"] for row in r_an.json()["leaderboard"]}
    assert {"boros_paper", "micro_alpha_paper", "crisis_cta"}.issubset(lb_ids)

    # Test /api/v1/metrics contains all 5 metric groups and valid histogram syntax
    r_met = client.get("/api/v1/metrics")
    assert r_met.status_code == 200
    text = r_met.text
    for expected in (
        "hl_strategy_gate_rejections_total{strategy=\"cex_dex_paper\",reason=\"l2_slippage\"} 4",
        "hl_strategy_trade_exits_total{strategy=\"cex_dex_paper\",reason=\"below_exit_threshold\"} 1",
        "# TYPE hl_strategy_hold_hours histogram",
        "hl_strategy_hold_hours_bucket{strategy=\"cex_dex_paper\",le=\"6\"} 1",
        "hl_autopilot_sleeve_pnl_usd{sleeve=\"crisis_cta\"} -150",
        "hl_autopilot_rebalance_reason_total{reason=\"weight_drift\"} 3",
        "hl_portfolio_lookthrough_hlp_pct ",
        "hl_mm_pnl_component_usd{coin=\"BTC\",component=\"spread_capture\"} 18",
        "hl_mm_markout_bps{coin=\"BTC\",horizon=\"60s\"} -2.8",
        "hl_mm_calibration_nonzero_max_depth_bps{coin=\"HYPE\"} 0",
        "hl_mm_calibration_nonzero_max_depth_bps{coin=\"BTC\"} 1",
        "hl_sleeve_equity_usd{sleeve=\"boros_paper\"} 25300",
        "hl_micro_alpha_avg_net_capture_bps{horizon=\"5m\"} 6.1",
        "hl_hlp_hedge_ratio_pct 85",
        "hl_hyperevm_yield_stack_net_apr_pct{strategy=\"Boros Fixed HYPE\",rate_type=\"Fixed (Boros)\"} 11.2",
        "hl_exec_orders_total{venue=\"hl_testnet\",status=\"alo_rejected_cross\"} 2",
        "# TYPE hl_exec_time_to_fill_ms histogram",
        "hl_exec_tracking_error_component_bps{component=\"missed_fills\"} -120",
        "hl_venue_margin_headroom_pct{venue=\"bybit\"} ",
        "hl_hyperevm_rpc_latency_p95_ms 88.5",
    ):
        assert expected in text, f"Missing expected metric line: {expected}"

    # Verify MM 5-component sum equals net_pnl_usd
    mm_sum = 18.0 - 22.0 - 6.07 - 9.0 + 0.0
    assert math.isclose(mm_sum, -19.07, abs_tol=1e-6)


def test_empty_data_root_diagnostics_and_metrics_safe(tmp_path: Path) -> None:
    app = create_app(data_root=tmp_path)
    client = TestClient(app)
    for ep in ("/api/v1/trades", "/api/v1/diagnostics/gates", "/api/v1/autopilot/attribution", "/api/v1/risk/stress"):
        res = client.get(ep)
        assert res.status_code == 200
    assert client.get("/api/v1/metrics").status_code == 200
    assert render_prometheus_metrics({}) != ""


def test_review_regression_fixes(tmp_path: Path) -> None:
    from hl_quant.hl_telemetry_diagnostics import (
        build_autopilot_attribution_payload,
        build_metrics_diagnostics_bundle,
        build_risk_stress_payload,
        build_trades_payload,
    )

    ts0 = 1_796_000_000_000
    # 1. CTA equity is already marked in sleeve_allocations_usd ($11k = $10k + $1k PnL -> not $12k)
    # 2. Autopilot equity below $250k ($100k) is preserved in stress test
    # 3. Spot-perp with $80k deployed + $10k HLP + $10k free_cash -> 10% idle cash (not 90%)
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "last_tick_ms": ts0,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 89_000.0,
                "crisis_cta": 11_000.0,
            },
            "cta_state": {"weights": {"BTC": 0.0}, "cum_pnl_usd": 1_000.0, "cum_cost_usd": 10.0},
            "sleeves": [
                {"name": "spot_perp_paper", "actual_weight_pct": 89.0, "allocation_usd": 89_000.0},
                {"name": "crisis_cta", "actual_weight_pct": 11.0, "allocation_usd": 11_000.0},
            ],
        },
    )
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "hlp_reserve_usd": 10_000.0,
            "free_cash_usd": 10_000.0,
            "positions": {"BTC": {"spot_notional_usd": 60_000.0, "perp_margin_usd": 20_000.0}},
        },
    )
    # 4. Multiple Bybit positions in cex_dex_paper credit Bybit equity once (same headroom as HL)
    _write_json(
        tmp_path / "hl_cex_dex_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "positions": {
                "BTC": {"cex_venue": "bybit", "margin_locked_usd": 20_000.0},
                "ETH": {"cex_venue": "bybit", "margin_locked_usd": 20_000.0},
            },
        },
    )
    # 5. Micro-alpha overlapping H2 + settlement on BTC
    _write_parquet(
        tmp_path / "hl_micro_alpha_paper" / "trades.parquet",
        [
            {"ts_ms": ts0, "sleeve": "h2_bounce", "action": "FILL", "coin": "BTC", "notional_usd": 3_500.0, "cost_usd": 0.5},
            {"ts_ms": ts0 + 600_000, "sleeve": "settlement_00", "action": "SETTLEMENT_OPEN", "coin": "BTC", "notional_usd": 4_000.0, "cost_usd": 0.6},
            {"ts_ms": ts0 + 3_600_000, "sleeve": "settlement_00", "action": "SETTLEMENT_CLOSE", "coin": "BTC", "notional_usd": 4_000.0, "cost_usd": 0.6, "net_pnl_usd": 3.0},
            {"ts_ms": ts0 + 7_200_000, "sleeve": "h2_bounce", "action": "CLOSE", "coin": "BTC", "notional_usd": 3_500.0, "cost_usd": 0.5, "net_pnl_usd": 12.0},
        ],
    )
    # 6. Producer analyze_hlp_vault_delta() schema
    _write_json(
        tmp_path / "hl_hlp_hedge" / "snapshot.json",
        {
            "hlp_equity_usd": 100_000_000.0,
            "hlp_net_delta_usd": -2_000_000.0,
            "autopilot_hlp_alloc_usd": 50_000.0,
            "est_hedge_funding_drag_apr_pct": 10.0,
            "recommended_hedges": [
                {"coin": "BTC", "recommended_hedge_usd": 800.0, "executable": True},
                {"coin": "ETH", "recommended_hedge_usd": 100.0, "executable": False},
            ],
        },
    )
    # 7. Real testnet audit without filled_count must NOT emit filled_full=0
    (tmp_path / "hl_testnet_audit.jsonl").write_text(
        json.dumps({"ts_ms": ts0, "status": "ok", "placed_count": 5, "rejected_count": 1, "cancelled_count": 2}) + "\n",
        encoding="utf-8",
    )

    analytics_mock = {
        "market_exposure": {
            "BTC": {"rows": [{"id": "spot_perp", "beta": 0.25}]},
        }
    }
    attr = build_autopilot_attribution_payload(tmp_path, analytics=analytics_mock)
    # 89% * 10% (spot_perp) + 11% * 100% (flat CTA) = 19.9% look-through idle cash
    assert attr["lookthrough"]["lookthrough_idle_cash_pct"] == 19.9
    # 89% * 0.25 = 0.2225 net BTC beta from market_exposure["BTC"]["rows"]
    assert attr["lookthrough"]["net_btc_beta"] == 0.2225

    stress = build_risk_stress_payload(tmp_path, analytics=analytics_mock)
    assert stress["master_equity_usd"] == 100_000.0
    # Unallocated cex_dex_paper (0% in Autopilot) must not add phantom Bybit venue equity;
    # allocated spot_perp_paper (89% * ($60k spot + $20k perp) = $71.2k locked on $89k) + $11k flat CTA = 28.8% HL headroom.
    assert "bybit" not in stress["venue_margin_headroom_pct"]
    assert stress["venue_margin_headroom_pct"]["hyperliquid"] == pytest.approx(28.8, abs=0.05)
    assert stress["lookthrough"]["net_btc_beta"] == 0.2225
    # Verify multiple Bybit positions credit Bybit equity once when cex_dex_paper is allocated
    ap_with_cxd = json.loads((tmp_path / "hl_autopilot" / "state.json").read_text(encoding="utf-8"))
    ap_with_cxd["sleeve_allocations_usd"]["cex_dex_paper"] = 100_000.0
    _write_json(tmp_path / "hl_autopilot" / "state.json", ap_with_cxd)
    stress_cxd = build_risk_stress_payload(tmp_path, analytics=analytics_mock)
    assert stress_cxd["venue_margin_headroom_pct"]["bybit"] == 60.0

    tr_ma = build_trades_payload(tmp_path, strategy="micro_alpha_paper", status="closed")
    assert tr_ma["count"] == 2
    by_legs = {tuple(t["legs"]): t for t in tr_ma["trades"]}
    assert by_legs[("BTC:h2_bounce",)]["hold_hours"] == 2.0
    assert by_legs[("BTC:settlement_00",)]["hold_hours"] == 0.83
    assert by_legs[("BTC:settlement_00",)]["net_pnl_usd"] == 2.4

    _write_parquet(
        tmp_path / "hl_boros_paper" / "trades.parquet",
        [
            {"ts_ms": ts0, "action": "OPEN", "market_id": "mkt-1", "symbol": "HYPE", "side": "long", "notional_usd": 5_000.0, "entry_fixed_apr_pct": 12.0, "cost_usd": 5.0},
            {"ts_ms": ts0 + 1_000, "action": "OPEN", "market_id": "mkt-2", "symbol": "HYPE", "side": "short", "notional_usd": 5_000.0, "entry_fixed_apr_pct": 18.0, "cost_usd": 5.0},
            {"ts_ms": ts0 + 3_600_000, "action": "CLOSE", "market_id": "mkt-1", "symbol": "HYPE", "side": "long", "notional_usd": 5_000.0, "cost_usd": 5.0, "final_net_pnl_usd": 15.0, "hours_held": 1.0},
        ],
    )
    tr_bo = build_trades_payload(tmp_path, strategy="boros_paper", status="closed")
    assert tr_bo["count"] == 1
    assert tr_bo["trades"][0]["entry_spread_apr"] == 12.0

    _write_json(
        tmp_path / "hl_micro_alpha_paper" / "state.json",
        {
            "equity_usd": 25_000.0,
            "positions": {},
            "settlement_positions": {"ETH": {"coin": "ETH", "notional_usd": 4_000.0, "settle_hour_ms": ts0}},
        },
    )
    tr_ma_open = build_trades_payload(tmp_path, strategy="micro_alpha_paper", status="open")
    assert tr_ma_open["count"] == 1
    assert tr_ma_open["trades"][0]["legs"] == ["ETH:settlement_00"]

    _write_json(
        tmp_path / "hl_stat_arb_paper" / "state.json",
        {"equity_usd": 50_975.0, "cum_pair_pnl_usd": 1_000.0, "cum_funding_usd": 0.0, "cum_costs_usd": 25.0},
    )
    bundle = build_metrics_diagnostics_bundle(tmp_path, analytics=analytics_mock)
    assert bundle["strategy_ratios"]["stat_arb_paper"]["cost_to_alpha_ratio"] == 0.025
    assert bundle["sleeve_stats"]["crisis_cta"]["equity_usd"] == 11_000.0
    assert bundle["hlp_hedge_metrics"]["hedge_ratio_pct"] == 80.0
    assert bundle["hlp_hedge_metrics"]["residual_delta_usd"] == -200.0
    assert "filled_full" not in bundle["exec_orders_total"]["hl_testnet"]

    app = create_app(data_root=tmp_path)
    lb = {r["id"]: r for r in TestClient(app).get("/api/v1/analytics").json()["leaderboard"]}
    assert lb["crisis_cta"]["equity_usd"] == 11_000.0
    assert lb["crisis_cta"]["gross_returns"]["all_time"] == 10.0
    for req_key in ("gross_apy", "net_apy", "monthly_gross", "monthly_net"):
        assert req_key in lb["crisis_cta"]


def test_quick_wins_1_and_3_autopilot_backfill_and_nan_exit_reason(tmp_path: Path) -> None:
    ts0 = 1_796_000_000_000
    ts1 = ts0 + 24 * 3_600_000

    # Bug 1: legacy autopilot state with cum_turnover_usd=0.0 and empty sleeve_cum_pnl_usd
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_500.0,
            "net_equity_usd": 250_400.0,
            "cum_rebalance_cost_usd": 25.0,
            "cum_mgmt_fee_usd": 50.0,
            "cum_perf_fee_usd": 25.0,
            "cum_turnover_usd": 0.0,
            "last_tick_ms": ts1,
            "sleeve_cum_pnl_usd": {},
            "sleeves": [
                {"name": "stat_arb_paper", "label": "Stat-Arb", "target_weight_pct": 20.0, "actual_weight_pct": 20.0, "allocation_usd": 50_000.0},
                {"name": "hyperevm_yield_stack", "label": "HyperEVM Yield", "target_weight_pct": 12.0, "actual_weight_pct": 12.0, "allocation_usd": 30_000.0},
            ],
            "risk_telemetry": {"yield_stack_apr_pct": 10.0},
        },
    )
    _write_parquet(
        tmp_path / "hl_autopilot" / "ticks.parquet",
        [
            {"tick_ms": ts0, "equity_usd": 250_000.0},
            {"tick_ms": ts1, "equity_usd": 250_500.0},
        ],
    )
    _write_parquet(
        tmp_path / "hl_autopilot" / "rebalances.parquet",
        [
            {
                "tick_ms": ts0 + 12 * 3_600_000,
                "reason": "weight_drift",
                "gross_equity_usd": 250_000.0,
                "turnover_usd": 125_000.0,
                "cost_usd": 12.5,
                "before_weights_json": json.dumps({"stat_arb_paper": 0.20, "hyperevm_yield_stack": 0.12}),
                "after_weights_json": json.dumps({"stat_arb_paper": 0.20, "hyperevm_yield_stack": 0.12}),
            },
            {
                "tick_ms": ts1 - 3_600_000,
                "reason": "weight_drift",
                "gross_equity_usd": 250_200.0,
                "turnover_usd": 139_414.58,
                "cost_usd": 12.5,
                "before_weights_json": json.dumps({"stat_arb_paper": 0.20, "hyperevm_yield_stack": 0.12}),
                "after_weights_json": json.dumps({"stat_arb_paper": 0.20, "hyperevm_yield_stack": 0.12}),
            },
        ],
    )
    _write_parquet(
        tmp_path / "hl_stat_arb_paper" / "ticks.parquet",
        [
            {"tick_ms": ts0, "equity_usd": 100_000.0},
            {"tick_ms": ts1, "equity_usd": 101_000.0},
        ],
    )
    attr = build_autopilot_attribution_payload(tmp_path)
    assert attr["cum_turnover_usd"] == pytest.approx(264_414.58)
    assert attr["cum_fees_usd"] == pytest.approx(92.5)
    by_sleeve = {r["sleeve"]: r["pnl_itd_usd"] for r in attr["sleeves"]}
    assert by_sleeve["stat_arb_paper"] > 0.0
    assert by_sleeve["hyperevm_yield_stack"] > 0.0
    assert "unattributed_pnl_usd" in attr

    # Bug 3: float("nan") in exit_reason must fall back to reason
    _write_parquet(
        tmp_path / "hl_cross_dex_paper" / "trades.parquet",
        [
            {
                "ts_ms": ts0,
                "action": "OPEN",
                "coin": "ETH",
                "other_dex": "lighter",
                "direction": "Short HL / Long Lighter",
                "notional_usd": 5_000.0,
                "cost_usd": 2.5,
            },
            {
                "ts_ms": ts1,
                "action": "CLOSE",
                "coin": "ETH",
                "other_dex": "lighter",
                "direction": "Short HL / Long Lighter",
                "notional_usd": 5_000.0,
                "cost_usd": 2.5,
                "final_net_pnl_usd": -1.2,
                "exit_reason": float("nan"),
                "reason": "spread_below_exit_threshold",
            },
        ],
    )
    tr = build_trades_payload(tmp_path, strategy="cross_dex_paper", status="closed")
    assert tr["count"] == 1
    assert tr["trades"][0]["exit_reason"] == "below_exit_threshold"
    assert tr["trades"][0]["exit_reason_raw"] == "spread_below_exit_threshold"


def test_quick_win_2_mm_legacy_markout_and_pnl_bridge_heal(tmp_path: Path) -> None:
    import httpx
    from hl_quant.hl_mm_avellaneda_stoikov import ASParams, run_mm_paper_queue_tick

    mm_dir = tmp_path / "hl_mm_paper_queue"
    mm_dir.mkdir(parents=True, exist_ok=True)
    ts0 = 1_796_153_166_428
    _write_json(
        mm_dir / "summary.json",
        {
            "mode": "paper_queue",
            "starting_capital_usd": 10_000.0,
            "equity_usd": 9_997.93,
            "net_pnl_usd": -2.0679,
            "observed_at_ms": ts0,
            "summaries": {
                "BTC": {
                    "coin": "BTC",
                    "fills_count": 243,
                    "adverse_fills_count": 22,
                    "non_adverse_fills_count": 36,
                    "vw_markout_1s_bps": -2.743,
                    "vw_markout_5s_bps": -2.743,
                    "vw_markout_15s_bps": -2.743,
                    "vw_markout_30s_bps": -2.743,
                    "vw_markout_60s_bps": -2.743,
                    "net_pnl_usd": -2.0679,
                    "cum_spread_capture_usd": 0.0,
                    "cum_adverse_selection_usd": 0.0,
                    "cum_inventory_mtm_usd": -0.0097,
                    "cum_maker_fees_usd": 0.0,
                    "cum_funding_usd": 0.0,
                    "avg_half_spread_bps": 6.37,
                    "maker_fee_bps": 1.5,
                    "inventory_usd": -10.0,
                    "last_mid_px": 90_000.0,
                }
            },
        },
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/info":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("type") == "allMids":
                return httpx.Response(200, json={"BTC": "90000.0"})
            if body.get("type") == "l2Book":
                return httpx.Response(
                    200,
                    json={
                        "levels": [
                            [{"px": "89995.0", "sz": "2.0"}],
                            [{"px": "90005.0", "sz": "2.0"}],
                        ]
                    },
                )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        res = run_mm_paper_queue_tick(
            tmp_path,
            coins=("BTC",),
            params=ASParams(base_order_usd=100.0, maker_fee_bps=1.5),
            client=client,
            now_ms=ts0 + 60_000,
            out_subdir="hl_mm_paper_queue",
        )
    btc = res["summaries"]["BTC"]
    assert btc["vw_markout_1s_bps"] > btc["vw_markout_5s_bps"] > btc["vw_markout_15s_bps"] > btc["vw_markout_30s_bps"] > btc["vw_markout_60s_bps"]
    assert btc["cum_spread_capture_usd"] > 0.0
    assert btc["cum_maker_fees_usd"] < 0.0
    bridge_sum = (
        btc["cum_spread_capture_usd"]
        + btc["cum_adverse_selection_usd"]
        + btc["cum_inventory_mtm_usd"]
        + btc["cum_maker_fees_usd"]
        + btc["cum_funding_usd"]
    )
    assert bridge_sum == pytest.approx(btc["net_pnl_usd"], abs=0.01)


def test_quick_win_4_hip3_capacity_uses_autopilot_allocation(tmp_path: Path) -> None:
    from hl_quant import hl_analytics_risk as ar

    h3_arb = tmp_path / "hl_hip3_arb"
    h3_arb.mkdir(parents=True, exist_ok=True)
    _write_json(h3_arb / "snapshot.json", {"cross_builder_opps": [{"l2_slip_5k_bps": 2.0, "oracle_risk_warning": False}]})

    row = {"id": "hip3_paper", "equity_usd": 49_973.0, "days_tracked": 5, "sharpe_net": 1.2, "max_dd_net_pct": 0.5}
    _, cap_standalone = ar.compute_strategy_readiness_and_capacity(tmp_path, row)
    assert cap_standalone["capacity_cap_usd"] == pytest.approx(25_000.0)
    assert cap_standalone["allocated_usd"] == pytest.approx(49_973.0)

    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {"sleeve_allocations_usd": {"hip3_paper": 7_800.0}},
    )
    _, cap_ap = ar.compute_strategy_readiness_and_capacity(tmp_path, row)
    assert cap_ap["allocated_usd"] == pytest.approx(7_800.0)
    assert cap_ap["utilization_pct"] == pytest.approx(31.2)


def test_quick_win_5_portfolio_netting_micro_alpha_and_overlap_diag(tmp_path: Path) -> None:
    from hl_quant.hl_portfolio_netting import build_autopilot_netting_snapshot

    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {"equity_usd": 10_000.0, "positions": {"HYPE": {"perp_notional_usd": 5_000.0}, "BTC": {"perp_notional_usd": 4_000.0}}},
    )
    _write_json(
        tmp_path / "hl_micro_alpha_paper" / "state.json",
        {
            "equity_usd": 10_000.0,
            "positions": {
                "BTC": {"coin": "BTC", "status": "filled", "side": "long", "notional_usd": 3_000.0},
                "ETH": {"coin": "ETH", "status": "resting_alo", "side": "long", "notional_usd": 5_000.0},
            },
        },
    )
    ap_state = {
        "sleeve_allocations_usd": {"spot_perp_paper": 10_000.0, "micro_alpha_paper": 10_000.0, "crisis_cta": 5_000.0},
        "cta_state": {"weights": {"HYPE": -0.5}},
    }
    snap = build_autopilot_netting_snapshot(tmp_path, ap_state)
    assert "ETH" not in {r["coin"] for r in snap["per_coin"]}
    assert "BTC" in snap["opposite_sign_overlap_coins"]
    assert "HYPE" in snap["same_sign_overlap_coins"]
    assert snap["netted_offset_usd"] == pytest.approx(6_000.0)
    assert snap["multi_sleeve_coins_count"] == 2


def test_codex_review_closing_weights_net_deposit_apr_backfill_and_overlap(tmp_path: Path) -> None:
    from hl_quant.hl_autopilot import AutopilotConfig, run_autopilot_tick
    from hl_quant.hl_portfolio_netting import build_autopilot_netting_snapshot

    ts0 = 1_796_000_000_000
    ts1 = ts0 + 10 * 24 * 3_600_000
    ts2 = ts1 + 3_600_000

    # 1. Closing-weight exactness: $100 portfolio ($50 cash + $50 sleeve doubling -> $150, closing weight = 2/3 -> PnL == $50.00)
    # 2. HyperEVM yield snapshot uses net_deposit_apr_pct (no risk_telemetry.yield_stack_apr_pct override)
    d1 = tmp_path / "case1"
    _write_json(
        d1 / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 100.0,
            "gross_equity_usd": 150.0,
            "net_equity_usd": 150.0,
            "last_tick_ms": ts1,
            "sleeve_cum_pnl_usd": {},
            "sleeves": [
                {"name": "stat_arb_paper", "label": "Stat-Arb", "target_weight_pct": 50.0, "actual_weight_pct": 66.6667, "allocation_usd": 100.0},
                {"name": "hyperevm_yield_stack", "label": "HyperEVM Yield", "target_weight_pct": 10.0, "actual_weight_pct": 10.0, "allocation_usd": 15.0},
            ],
        },
    )
    _write_parquet(d1 / "hl_autopilot" / "ticks.parquet", [{"tick_ms": ts0, "equity_usd": 100.0}, {"tick_ms": ts1, "equity_usd": 150.0}])
    _write_parquet(
        d1 / "hl_autopilot" / "rebalances.parquet",
        [
            {
                "tick_ms": ts1,
                "reason": "weight_drift",
                "gross_equity_usd": 150.0,
                "turnover_usd": 50.0,
                "cost_usd": 0.0,
                "before_weights_json": json.dumps({"stat_arb_paper": 2.0 / 3.0, "hyperevm_yield_stack": 0.10}),
                "after_weights_json": json.dumps({"stat_arb_paper": 0.50, "hyperevm_yield_stack": 0.10}),
            }
        ],
    )
    _write_parquet(
        d1 / "hl_stat_arb_paper" / "ticks.parquet",
        [{"tick_ms": ts0, "equity_usd": 100.0}, {"tick_ms": ts1, "equity_usd": 200.0}],
    )
    _write_json(
        d1 / "hl_hyperevm_yield_stack" / "snapshot.json",
        {"strategies": [{"name": "Felix USDC", "rate_type": "Supply", "net_deposit_apr_pct": 12.0}]},
    )
    attr1 = build_autopilot_attribution_payload(d1)
    by_sl1 = {r["sleeve"]: r["pnl_itd_usd"] for r in attr1["sleeves"]}
    assert by_sl1["stat_arb_paper"] == pytest.approx(50.0, abs=0.01)
    assert by_sl1["hyperevm_yield_stack"] > 0.0

    # 3. Migration flag sleeve_pnl_backfill_v1 preserves historical backfill across subsequent ticks
    _write_json(d1 / "hl_stat_arb_paper" / "state.json", {"equity_usd": 202.0, "last_tick_ms": ts2})
    _write_parquet(
        d1 / "hl_stat_arb_paper" / "ticks.parquet",
        [{"tick_ms": ts0, "equity_usd": 100.0}, {"tick_ms": ts1, "equity_usd": 200.0}, {"tick_ms": ts2, "equity_usd": 202.0}],
    )
    res_tick = run_autopilot_tick(
        data_root=d1,
        cfg=AutopilotConfig(
            starting_capital_usd=100.0,
            min_tick_spacing_min=1,
            enforce_readiness_caps=False,
            default_hlp_apr_pct=0.0,
            default_tier0_lending_apr_pct=0.0,
        ),
        now_ms=ts2,
        daily_closes={},
    )
    assert res_tick["state"]["sleeve_pnl_backfill_v1"] is True
    assert res_tick["state"]["sleeve_cum_pnl_usd"]["stat_arb_paper"] >= 50.0
    attr2 = build_autopilot_attribution_payload(d1)
    by_sl2 = {r["sleeve"]: r["pnl_itd_usd"] for r in attr2["sleeves"]}
    assert by_sl2["stat_arb_paper"] >= 50.0

    # 4. Stat-Arb intra-sleeve offset (+5000/-3000 -> net +2000) + CTA (+1000) => same_sign_overlap_coins
    d2 = tmp_path / "case2"
    _write_json(
        d2 / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 10_000.0,
            "positions": {
                "ETH_BTC": {"coin_a": "ETH", "coin_b": "BTC", "sign_a": 1.0, "notional_a_usd": 5_000.0, "notional_b_usd": 5_000.0},
                "SOL_ETH": {"coin_a": "SOL", "coin_b": "ETH", "sign_a": 1.0, "notional_a_usd": 3_000.0, "notional_b_usd": 3_000.0},
            },
        },
    )
    snap2 = build_autopilot_netting_snapshot(
        d2,
        {
            "sleeve_allocations_usd": {"stat_arb_paper": 10_000.0, "crisis_cta": 5_000.0},
            "cta_state": {"weights": {"ETH": 0.2}},
        },
    )
    assert "ETH" in snap2["same_sign_overlap_coins"]
    assert "ETH" not in snap2["opposite_sign_overlap_coins"]

    # 5. Accrued performance fee included in cum_fees_usd and unattributed_pnl_usd
    d3 = tmp_path / "case3"
    _write_json(
        d3 / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 100.0,
            "gross_equity_usd": 200.0,
            "net_equity_usd": 190.0,
            "cum_mgmt_fee_usd": 0.0,
            "cum_perf_fee_usd": 0.0,
            "accrued_perf_fee_usd": 10.0,
            "sleeve_pnl_backfill_v1": True,
            "sleeve_cum_pnl_usd": {"stat_arb_paper": 100.0},
            "sleeves": [{"name": "stat_arb_paper", "label": "Stat-Arb", "target_weight_pct": 100.0, "actual_weight_pct": 100.0, "allocation_usd": 200.0}],
        },
    )
    attr3 = build_autopilot_attribution_payload(d3)
    assert attr3["cum_fees_usd"] == pytest.approx(10.0)
    assert attr3["unattributed_pnl_usd"] == pytest.approx(0.0)

    # 6. Micro-Alpha gross exposure & intra-sleeve offset preserved across bounce + settlement books
    d4 = tmp_path / "case4"
    _write_json(
        d4 / "hl_micro_alpha_paper" / "state.json",
        {
            "equity_usd": 10_000.0,
            "positions": {"ETH": {"coin": "ETH", "status": "filled", "side": "long", "notional_usd": 3_500.0}},
            "settlement_positions": {"ETH": {"coin": "ETH", "status": "open", "side": "short", "notional_usd": 4_000.0}},
        },
    )
    snap4 = build_autopilot_netting_snapshot(d4, {"sleeve_allocations_usd": {"micro_alpha_paper": 10_000.0}})
    assert snap4["gross_order_notional_usd"] == pytest.approx(7_500.0)
    assert snap4["netted_offset_usd"] == pytest.approx(7_000.0)
    assert snap4["net_order_notional_usd"] == pytest.approx(500.0)



