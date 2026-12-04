from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.hl_analytics_risk import build_desk_analytics_payload
from hl_quant.hl_counterfactual import evaluate_counterfactuals
from hl_quant.hl_diagnostics_doctor import (
    build_live_reconciliation_bridge_payload,
    build_mm_diagnostics_payload,
)
from hl_quant.hl_payback import _build_go_live_gate, build_payback_payload
from hl_quant.hl_post_trade_attribution import compute_post_trade_attribution
from hl_quant.hl_telemetry_diagnostics import (
    build_trade_timeline_payload,
    build_trades_payload,
    finalize_closed_position_timeline,
    make_trade_id,
    record_gate_rejection,
)
from hl_quant.metrics import render_prometheus_metrics


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_boros_trade_id_uniqueness_and_nan_build_sha_sanitization(tmp_path: Path) -> None:
    t_open = 1_764_860_000_000
    t_close = t_open + 3_600_000
    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {"equity_usd": 25_000.0, "positions": {}, "build_sha": "abc1234", "config_hash": "cfg987654321"},
    )
    # Two distinct Boros market_ids sharing identical symbol & timestamps + legacy NaN build_sha/config_hash
    df = pd.DataFrame(
        [
            {"ts_ms": t_open, "action": "OPEN", "market_id": "241", "symbol": "HYPERLIQUID-BTC-25DEC2026", "notional_usd": 5000.0, "cost_usd": 4.0, "build_sha": float("nan"), "config_hash": float("nan")},
            {"ts_ms": t_open, "action": "OPEN", "market_id": "229", "symbol": "HYPERLIQUID-BTC-25DEC2026", "notional_usd": 5000.0, "cost_usd": 4.0, "build_sha": float("nan"), "config_hash": float("nan")},
            {"ts_ms": t_close, "action": "CLOSE", "market_id": "241", "symbol": "HYPERLIQUID-BTC-25DEC2026", "notional_usd": 5000.0, "cost_usd": 4.0, "round_trip_cost_usd": 8.0, "final_net_pnl_usd": -7.5, "hours_held": 1.0, "build_sha": float("nan"), "config_hash": float("nan")},
            {"ts_ms": t_close, "action": "CLOSE", "market_id": "229", "symbol": "HYPERLIQUID-BTC-25DEC2026", "notional_usd": 5000.0, "cost_usd": 4.0, "round_trip_cost_usd": 8.0, "final_net_pnl_usd": -6.5, "hours_held": 1.0, "build_sha": float("nan"), "config_hash": float("nan")},
        ]
    )
    df.to_parquet(tmp_path / "hl_boros_paper" / "trades.parquet", index=False)

    payload = build_trades_payload(tmp_path, strategy="boros_paper", status="closed", window="itd")
    trades = payload["trades"]
    assert len(trades) == 2
    tids = [t["trade_id"] for t in trades]
    assert len(set(tids)) == 2
    assert any("~241:" in tid for tid in tids)
    assert any("~229:" in tid for tid in tids)
    # Never emit literal "nan" for build_sha or config_hash
    for tr in trades:
        assert tr["build_sha"] != "nan"
        assert tr["config_hash"] != "nan"
        assert tr["build_sha"] == "abc1234"
        assert tr["config_hash"] == "cfg987654321"
    # Same symbol == qualifier keeps exact legacy format
    assert make_trade_id("boros_paper", "SYM-1", t_open, qualifier="SYM-1") == make_trade_id("boros_paper", "SYM-1", t_open)


def test_stat_arb_legacy_attribution_partial_close_and_prometheus_funding(tmp_path: Path) -> None:
    t_open = 1_764_800_000_000
    t_partial = t_open + 3_600_000
    t_close = t_open + 7_200_000
    _write_json(
        tmp_path / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_400.0,
            "cum_pair_pnl_usd": 450.0,
            "cum_funding_usd": -7.86,
            "cum_costs_usd": 50.0,
            "positions": {
                "ETH/SOL": {
                    "pair": "ETH/SOL",
                    "opened_ms": t_open,
                    "notional_a_usd": 6000.0,
                    "notional_b_usd": 6000.0,
                    "cum_pair_pnl_usd": 120.0,
                    "cum_funding_usd": -2.5,
                    "cum_cost_usd": 5.0,
                    "net_pnl_usd": 115.0,
                }
            },
        },
    )
    # Row 1: legacy pre-PR-#90 Stat-Arb trade without funding_pnl_usd
    # Row 2: post-PR-#118 Stat-Arb trade with PARTIAL_CLOSE + CLOSE
    df = pd.DataFrame(
        [
            {"ts_ms": t_open, "action": "OPEN", "pair": "AAVE/UNI", "notional_usd": 10_000.0, "cost_usd": 4.0},
            {"ts_ms": t_close, "action": "CLOSE", "pair": "AAVE/UNI", "notional_usd": 10_000.0, "cost_usd": 4.0, "round_trip_cost_usd": 8.0, "final_net_pnl_usd": 100.0, "hours_held": 2.0},
            {"ts_ms": t_open + 10_000, "action": "OPEN", "pair": "ARB/OP", "notional_usd": 10_000.0, "cost_usd": 4.0},
            {"ts_ms": t_partial, "action": "PARTIAL_CLOSE", "pair": "ARB/OP", "notional_usd": 5_000.0, "cost_usd": 2.0, "round_trip_cost_usd": 4.0, "funding_pnl_usd": -1.0, "final_net_pnl_usd": 45.0, "hours_held": 1.0},
            {"ts_ms": t_close + 10_000, "action": "CLOSE", "pair": "ARB/OP", "notional_usd": 5_000.0, "cost_usd": 2.0, "round_trip_cost_usd": 4.0, "funding_pnl_usd": -1.5, "final_net_pnl_usd": 55.0, "hours_held": 2.0},
        ]
    )
    df.to_parquet(tmp_path / "hl_stat_arb_paper" / "trades.parquet", index=False)

    payload = build_trades_payload(tmp_path, strategy="stat_arb_paper", status="all", window="itd")
    by_pair_status = {(t["pair"], t["status"]): t for t in payload["trades"]}

    # Legacy trade puts gross spread PnL into basis_pnl_usd, NOT funding_pnl_usd
    leg = by_pair_status[("AAVE/UNI", "closed")]
    assert leg["funding_pnl_usd"] == 0.0
    assert leg["basis_pnl_usd"] == 108.0

    # PARTIAL_CLOSE folded into final CLOSE
    part = by_pair_status[("ARB/OP", "closed")]
    assert part["net_pnl_usd"] == 100.0
    assert part["funding_pnl_usd"] == -2.5
    assert part["round_trip_cost_usd"] == 8.0
    assert part["basis_pnl_usd"] == 110.5

    # Open position separates basis vs funding properly
    op = by_pair_status[("ETH/SOL", "open")]
    assert op["funding_pnl_usd"] == -2.5
    assert op["basis_pnl_usd"] == 122.5

    # Prometheus exports cum_funding_usd (-7.86), NOT cum_pair_pnl_usd (450.0)
    prom_text = render_prometheus_metrics(
        overview={
            "stat_arb_paper": {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_400.0,
                "return_pct": 0.4,
                "cum_pair_pnl_usd": 450.0,
                "cum_funding_usd": -7.86,
                "cum_costs_usd": 50.0,
                "positions": {},
            }
        }
    )
    assert 'hl_strategy_funding_pnl_usd{strategy="stat_arb_paper",category="Market Neutral",mode="paper"} -7.86' in prom_text


def test_mm_fee_telemetry_separates_hypercore_from_hip3_growth(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "active_universe": ["xyz:NVDA", "xyz:TSLA"],
            "summaries": {
                "xyz:NVDA": {
                    "coin": "xyz:NVDA",
                    "paused": False,
                    "maker_fee_bps": 0.30,
                    "hip3_growth_mode": True,
                    "median_book_spread_bps": 4.0,
                    "quote_lifetime_p50_ms": 5000,
                },
                "xyz:TSLA": {
                    "coin": "xyz:TSLA",
                    "paused": False,
                    "maker_fee_bps": 0.30,
                    "hip3_growth_mode": True,
                    "median_book_spread_bps": 5.0,
                    "quote_lifetime_p50_ms": 5000,
                },
            },
        },
    )
    mm_doc = build_mm_diagnostics_payload(tmp_path)
    assert mm_doc["venue_fee_viability"]["hypercore"]["maker_fee_bps"] == 1.5
    assert mm_doc["venue_fee_viability"]["hypercore"]["active_coins_count"] == 0
    assert mm_doc["venue_fee_viability"]["hip3_growth"]["maker_fee_bps"] == 0.3
    assert mm_doc["venue_fee_viability"]["hip3_growth"]["active_coins_count"] == 2


def test_post_trade_attribution_markout_outliers_and_reconciliation_window_and_source(tmp_path: Path) -> None:
    now_ms = int(datetime(2026, 12, 4, 16, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    old_ms = now_ms - 12 * 86_400_000
    rec_ms = now_ms - 2 * 86_400_000

    # Paper Stat-Arb ticks & state
    sa_dir = tmp_path / "hl_stat_arb_paper"
    _write_json(
        sa_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "positions": {"ETH/SOL": {"coin_a": "ETH", "coin_b": "SOL"}},
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": old_ms, "equity_usd": 100_000.0},
            {"tick_ms": rec_ms - 3_600_000, "equity_usd": 100_500.0},
            {"tick_ms": now_ms, "equity_usd": 101_000.0},
        ]
    ).to_parquet(sa_dir / "ticks.parquet", index=False)

    # Empty metamodel (to prove bridge no longer misclassifies Stat-Arb coins via hardcoded metamodel)
    _write_json(tmp_path / "hl_metamodel" / "state.json", {"equity_usd": 100_000.0, "positions": {}})

    # Fill 1 (12 days ago): huge multi-day drift vs today's mid (+500 bps), small 60s markout (+2 bps) -> NOT an outlier!
    # Fill 2 (2 days ago): genuine 60s markout outlier (-150 bps) -> counted as 1 outlier!
    snapshot = {
        "account_address": "0x1111111111111111111111111111111111111111",
        "observed_at_ms": now_ms,
        "mids": {"ETH": 3150.0, "SOL": 180.0},
        "clearinghouse": {"marginSummary": {"accountValue": 1000.0}, "assetPositions": []},
        "spot": {"balances": []},
        "open_orders": [],
        "fills": [
            {"coin": "ETH", "px": 3000.0, "sz": 0.1, "side": "B", "fee": 0.05, "closedPnl": -20.0, "time": old_ms, "tid": 1, "oid": 101, "crossed": False},
            {"coin": "SOL", "px": 180.0, "sz": 1.0, "side": "B", "fee": 0.03, "closedPnl": 2.0, "time": rec_ms, "tid": 2, "oid": 102, "crossed": False},
        ],
        "funding": [],
        "markout_series": {
            "ETH": [(old_ms + 60_000, 3000.6)],
            "SOL": [(rec_ms + 60_000, 177.3)],
        },
        "ledger_updates": [{"time": old_ms - 1000, "delta": {"type": "deposit", "usdc": "1000"}}],
        "equity_history": [
            {"ts_ms": now_ms - 7 * 86_400_000, "equity_usd": 995.0, "net_external_flow_usd": 1000.0},
            {"ts_ms": now_ms, "equity_usd": 1000.0, "net_external_flow_usd": 1000.0},
        ],
    }
    attr = compute_post_trade_attribution(snapshot, paper_dir=sa_dir)
    assert attr.illiquid_fills_gt_100bps_drift_count == 1
    assert attr.paper_comparison is not None
    assert attr.paper_comparison["paper_source"] == "hl_stat_arb_paper"
    assert "7d" in attr.windowed_attribution
    assert attr.windowed_attribution["7d"]["fills_count"] == 1
    assert attr.windowed_attribution["7d"]["mtm_boundary_available"] is True
    assert abs(attr.windowed_attribution["7d"]["testnet_return_pct"] - ((1000.0 - 995.0) / 995.0 * 100.0)) < 1e-3

    # Without equity_history boundary + pre-cutoff fills, windowed MTM return must be None (no realized-only vs MTM mismatch)
    snap_no_hist = {k: v for k, v in snapshot.items() if k != "equity_history"}
    attr_no_hist = compute_post_trade_attribution(snap_no_hist, paper_dir=sa_dir)
    assert attr_no_hist.windowed_attribution["7d"]["testnet_return_pct"] is None
    assert attr_no_hist.windowed_attribution["7d"]["mtm_boundary_available"] is False

    _write_json(tmp_path / "hl_testnet_attribution" / "attribution.json", attr.to_dict())
    _write_json(tmp_path / "hl_testnet_risk" / "latest.json", {"equity_usd": 1000.0, "orphan_positions": {}})

    bridge_7d = build_live_reconciliation_bridge_payload(tmp_path, window="7d")
    assert bridge_7d["window_applied"] is True
    assert bridge_7d["effective_window"] == "7d"
    assert bridge_7d["paper_source"] == "stat_arb_paper"
    assert bridge_7d["bridge_components_bps"]["universe_mismatch_bps"] == 0.0

    # 24h has <2 paper ticks -> paper_return_pct is None -> bridge must fall back BOTH sides to ITD
    bridge_24h = build_live_reconciliation_bridge_payload(tmp_path, window="24h")
    assert bridge_24h["window_applied"] is False
    assert bridge_24h["effective_window"] == "itd"


def test_inv05_inv06_inv07_since_deploy_cohort_isolation(tmp_path: Path) -> None:
    now_ms = int(datetime(2026, 12, 4, 17, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    deploy_ms = now_ms - 30 * 60_000
    legacy_ms = now_ms - 6 * 3_600_000
    deploy_utc = datetime.fromtimestamp(deploy_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Legacy Boros breaches (pre-deploy) + 5 legacy premature closes + legacy late Micro-Alpha
    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {
            "equity_usd": 24_800.0,
            "positions": {
                "OLD-MKT": {
                    "symbol": "OLD-MKT",
                    "opened_ms": legacy_ms,
                    "hours_to_maturity": 200.0,
                    "min_payback_hours_at_entry": 400.0,
                }
            },
        },
    )
    bo_rows = []
    for i in range(5):
        bo_rows.append({"ts_ms": legacy_ms - (10 - i) * 60_000, "action": "OPEN", "market_id": f"m{i}", "symbol": f"SYM-{i}", "notional_usd": 5000.0, "cost_usd": 5.0})
        bo_rows.append({"ts_ms": legacy_ms - (5 - i) * 60_000, "action": "CLOSE", "market_id": f"m{i}", "symbol": f"SYM-{i}", "notional_usd": 5000.0, "hours_held": 0.5, "cost_usd": 5.0, "round_trip_cost_usd": 10.0, "final_net_pnl_usd": -9.9, "paid_back": False, "exit_reason": "below_exit_threshold"})
    pd.DataFrame(bo_rows).to_parquet(tmp_path / "hl_boros_paper" / "trades.parquet", index=False)

    _write_json(tmp_path / "hl_micro_alpha_paper" / "state.json", {"equity_usd": 25_000.0, "positions": {}, "settlement_positions": {}})
    pd.DataFrame(
        [
            {"ts_ms": legacy_ms, "action": "SETTLEMENT_OPEN", "coin": "XMR", "sleeve": "settlement_00", "opened_lag_sec": 420.0, "notional_usd": 4000.0, "cost_usd": 1.0},
            {"ts_ms": legacy_ms + 600_000, "action": "SETTLEMENT_CLOSE", "coin": "XMR", "sleeve": "settlement_00", "opened_lag_sec": 420.0, "notional_usd": 4000.0, "cost_usd": 1.0, "net_pnl_usd": -2.0},
        ]
    ).to_parquet(tmp_path / "hl_micro_alpha_paper" / "trades.parquet", index=False)

    # ITD catches all legacy violations
    invs_itd, _, _ = evaluate_system_invariants(tmp_path, window="itd", now_ms=now_ms, build_sha="newsha", built_at=deploy_utc)
    map_itd = {i["id"]: i for i in invs_itd}
    assert map_itd["INV-05"]["status"] == "FAIL"
    assert map_itd["INV-06"]["status"] == "FAIL"
    assert map_itd["INV-07"]["status"] == "FAIL"

    # since_deploy cleanly isolates post-deploy cohort from legacy violations
    invs_dep, _, _ = evaluate_system_invariants(tmp_path, window="since_deploy", now_ms=now_ms, build_sha="newsha", built_at=deploy_utc)
    map_dep = {i["id"]: i for i in invs_dep}
    assert map_dep["INV-05"]["status"] == "PASS"
    assert map_dep["INV-05"]["evidence"]["legacy_open_breaches_excluded"] == 1
    assert map_dep["INV-06"]["status"] == "PASS"
    assert map_dep["INV-07"]["status"] == "PASS"


def test_counterfactual_penalizes_real_l2_slip_and_adverse_basis(tmp_path: Path) -> None:
    now_ms = int(datetime(2026, 12, 4, 17, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ev_ts = now_ms - 25 * 3_600_000
    cx_state: dict = {"equity_usd": 100_000.0, "positions": {}}
    record_gate_rejection(
        cx_state,
        ts_ms=ev_ts,
        symbol="APE",
        venue="binance",
        apr_pct=120.0,
        reason="l2_slippage",
        detail="l2_slip=25bps,basis=-15bps",
        direction="Short HL / Long binance",
        short_hl=True,
        l2_slip_bps=25.0,
        exec_basis_bps=-15.0,
    )
    _write_json(tmp_path / "hl_cex_dex_paper" / "state.json", cx_state)
    # Seed rate_observations with 100% APR over 24h -> gross = 27.4 bps.
    # Flat 12 bps would falsely call it +15.4 bps "true_missed_alpha";
    # real cost = 12 + 25 + 15 = 52 bps -> -24.6 bps "saved_from_funding_mirage"!
    _write_json(
        tmp_path / "hl_counterfactual" / "rate_observations.json",
        {
            "series": {
                "cex_dex_paper|APE|binance|dir:short_hl": [
                    [ev_ts + 2 * 3_600_000, 100.0],
                    [ev_ts + 12 * 3_600_000, 100.0],
                ]
            }
        },
    )
    res = evaluate_counterfactuals(tmp_path, now_ms=now_ms)
    scored = next(iter(res["rejected_gates"].values()))
    assert scored["modeled_rt_cost_bps"] == 52.0
    assert scored["shadow_net_pnl_24h_bps"] < 0.0
    assert scored["verdict"] == "saved_from_funding_mirage"
    assert scored["samples_24h"] == 2
    assert scored["coverage_quality"] == "sparse"


def test_spot_perp_mixed_legacy_payback_and_tier0_benchmark_analytics(tmp_path: Path) -> None:
    now_ms = int(datetime(2026, 12, 4, 17, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t0_ms = now_ms - 7 * 86_400_000

    # Spot+Perp: 1 legacy CLOSE without final_net_pnl_usd + 1 newer CLOSE with final_net_pnl_usd
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 99_970.0,
            "free_cash_usd": 99_970.0,
            "cum_funding_usd": 10.0,
            "cum_basis_mtm_usd": 0.0,
            "cum_costs_usd": 40.0,
            "positions": {},
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": t0_ms, "equity_usd": 100_000.0},
            {"tick_ms": now_ms, "equity_usd": 99_970.0},
        ]
    ).to_parquet(tmp_path / "hl_spot_perp_paper" / "ticks.parquet", index=False)
    pd.DataFrame(
        [
            {"tick_ms": t0_ms + 3_600_000, "action": "CLOSE", "base_symbol": "ETH", "notional_usd": 10_000.0, "cost_usd": 10.0, "final_net_pnl_usd": float("nan")},
            {"tick_ms": t0_ms + 7_200_000, "action": "CLOSE", "base_symbol": "BTC", "notional_usd": 10_000.0, "cost_usd": 10.0, "final_net_pnl_usd": -5.0, "paid_back": False},
        ]
    ).to_parquet(tmp_path / "hl_spot_perp_paper" / "trades.parquet", index=False)

    # Autopilot: 7 days at 10% Tier-0 -> benchmark ~$479.45; Autopilot net +$700 -> beats Tier-0!
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_750.0,
            "net_equity_usd": 250_700.0,
            "risk_telemetry": {"tier0_lending_apr_pct": 10.0, "mgmt_fee_base_mult": 0.2},
            "sleeves": [
                {"name": "tier0_lending_reserve", "actual_weight_pct": 80.0, "allocation_usd": 200_560.0},
                {"name": "stat_arb_paper", "actual_weight_pct": 20.0, "allocation_usd": 50_140.0},
            ],
        },
    )
    pd.DataFrame(
        [
            {"tick_ms": t0_ms + d * 86_400_000, "equity_usd": 250_000.0 + d * 100.0, "gross_equity_usd": 250_000.0 + d * 107.14, "net_equity_usd": 250_000.0 + d * 100.0, "tier0_lending_apr_pct": 10.0}
            for d in range(8)
        ]
    ).to_parquet(tmp_path / "hl_autopilot" / "ticks.parquet", index=False)

    pb = build_payback_payload(tmp_path, overview={})
    sp_sum = next(c for c in pb["closed_summary"] if c["strategy_id"] == "spot_perp_paper")
    # State residual (-30.0) recovered instead of dropping legacy row and showing -5.0
    assert sp_sum["realized_net_pnl_usd"] == -30.0

    # Mgmt fee daily uses passive-excluded multiplier 0.2 (~$1.37/day, NOT $6.87/day)
    ap_row = next(s for s in pb["strategies"] if s["strategy_id"] == "autopilot")
    assert ap_row["mgmt_fee_per_day_usd"] < 2.0

    # Go-Live Gate cohort cutoff filters out pre-deploy deals
    gl = _build_go_live_gate(
        pb["strategies"],
        pb["closed_summary"],
        pb["churn_detectors"],
        {},
        rolling_paper_deals=[
            {"_ts_ms": t0_ms, "strategy_id": "stat_arb_paper", "paid_back": False},
            {"_ts_ms": now_ms, "strategy_id": "stat_arb_paper", "paid_back": True},
        ],
        cohort_cutoff_ms=now_ms - 60_000,
    )
    c2 = next(c for c in gl["criteria"] if c["id"] == "closed_hit_rate")
    assert c2["window_closed"] == 1
    assert c2["window_paid"] == 1

    # Desk analytics exposes historical compounding Tier-0 benchmark & excess alpha
    an = build_desk_analytics_payload(tmp_path)
    t0b = an["tier0_benchmark"]
    assert t0b is not None
    assert t0b["benchmark_id"] == "bench_tier0"
    assert t0b["rate_source"] == "historical_ticks"
    assert t0b["historical_rate_coverage_pct"] == 100.0
    assert t0b["beats_tier0_benchmark"] is True
    assert t0b["excess_return_vs_tier0_pct"] > 0.0
    assert t0b["excess_alpha_vs_tier0_apr_pct"] > 0.0


def test_pr120_codex_fixes_micro_timeline_empty_cohort_and_yield_stack_filter(tmp_path: Path) -> None:
    t_open = 1_764_860_000_000
    t_close = t_open + 900_000
    ma_dir = tmp_path / "hl_micro_alpha_paper"
    ma_dir.mkdir(parents=True, exist_ok=True)
    # 1. Micro-Alpha closed timeline persists with sleeve qualifier matching journal trade_id
    pos = {
        "opened_ms": t_open,
        "settlement_hour_ms": t_open + 210_000,
        "timeline_snapshots": [{"t_plus_h": 0.0, "ts_ms": t_open, "net_pnl_usd": 0.0, "event": "open"}],
    }
    finalize_closed_position_timeline(
        ma_dir,
        strategy_id="micro_alpha_paper",
        pair="SOL",
        pos=pos,
        ts_ms=t_close,
        exit_reason="settlement_exit",
        net_pnl_usd=5.0,
        qualifier="settlement_00",
    )
    tid = make_trade_id("micro_alpha_paper", "SOL", t_open, qualifier="settlement_00")
    tl = build_trade_timeline_payload(tmp_path, tid)
    assert tl is not None
    assert tl["source"] == "ring_buffer"
    assert len(tl["snapshots"]) == 2

    # 2. Empty post-deploy cohort must NOT fall back to pre-deploy ITD deals
    gl_empty = _build_go_live_gate(
        strategies=[{"strategy_id": "autopilot", "starting_capital_usd": 250_000.0, "current_equity_usd": 250_500.0}],
        closed_summary=[{"strategy_id": "stat_arb_paper", "closed_count": 10, "paid_back_count": 10}],
        churn_detectors=[],
        ov={},
        rolling_paper_deals=[
            {"_ts_ms": t_open - 3_600_000, "strategy_id": "stat_arb_paper", "paid_back": True}
            for _ in range(10)
        ],
        cohort_cutoff_ms=t_close,
    )
    c2_empty = next(c for c in gl_empty["criteria"] if c["id"] == "closed_hit_rate")
    assert c2_empty["window_closed"] == 0
    assert c2_empty["window_paid"] == 0
    assert c2_empty["passed"] is False

    # 3. Payback hyperevm_yield_stack ignores rate_type="Benchmark" and low liq_buffer_pct < 20%
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "risk_telemetry": {"mgmt_fee_base_mult": 0.0},
            "sleeves": [{"name": "hyperevm_yield_stack", "actual_weight_pct": 100.0, "allocation_usd": 250_000.0}],
        },
    )
    pb_ys = build_payback_payload(
        tmp_path,
        overview={
            "yield_stack": {
                "strategies": [
                    {"name": "HLP Benchmark", "rate_type": "Benchmark", "net_deposit_apr_pct": 45.0, "liq_buffer_pct": 100.0},
                    {"name": "Unsafe Loop", "rate_type": "Composable Loop", "net_deposit_apr_pct": 30.0, "liq_buffer_pct": 10.0},
                    {"name": "Safe Stack", "rate_type": "Delta-Neutral", "net_deposit_apr_pct": 12.0, "liq_buffer_pct": 42.9},
                ]
            }
        },
    )
    ap_ys = next(s for s in pb_ys["strategies"] if s["strategy_id"] == "autopilot")
    assert abs(ap_ys["gross_carry_per_day_usd"] - (250_000.0 * 0.12 / 365.0)) < 0.25
