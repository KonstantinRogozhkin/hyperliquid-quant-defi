from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_payback as pb


def test_payback_wires_cex_dex_and_stat_arb_and_preserves_legacy_six_when_absent(tmp_path: Path):
    """cex_dex_paper and stat_arb_paper appear in payback & Autopilot when present, and stay omitted when absent."""
    now = datetime(2026, 11, 29, 22, 50, tzinfo=timezone.utc)
    now_ms = int(now.timestamp() * 1000)

    # 1. Legacy behavior when cex_dex_paper and stat_arb_paper are absent
    p_legacy = pb.build_payback_payload(tmp_path, overview={}, now_utc=now)
    assert [s["strategy_id"] for s in p_legacy["strategies"]] == [
        "autopilot",
        "spot_perp_paper",
        "cross_dex_paper",
        "hip3_paper",
        "metamodel_paper",
        "testnet_alo_live",
    ]

    # 2. With cex_dex_paper & stat_arb_paper present
    ov: dict[str, Any] = {
        "autopilot": {
            "starting_capital_usd": 250_000.0,
            "net_equity_usd": 250_010.0,
            "sleeves": [
                {"name": "cex_dex_paper", "allocation_usd": 15_000.0, "actual_weight_pct": 6.0},
                {"name": "stat_arb_paper", "allocation_usd": 30_000.0, "actual_weight_pct": 12.0},
            ],
        },
        "cex_dex_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "cum_funding_usd": 0.0,
            "cum_basis_mtm_usd": 0.0,
            "cum_costs_usd": 0.0,
            "positions": {},
        },
        "stat_arb_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_054.36,
            "cum_pair_pnl_usd": 78.36,
            "cum_costs_usd": 24.0,
            "positions": {
                "HYPE/SOL": {
                    "pair": "HYPE/SOL",
                    "direction": "Short HYPE / Long SOL",
                    "notional_a_usd": 9_638.13,
                    "notional_b_usd": 9_707.57,
                    "cum_cost_usd": 8.0,
                    "cum_pair_pnl_usd": 69.44,
                    "net_pnl_usd": 61.44,
                    "opened_ms": now_ms - int(3.6 * 3_600_000),
                }
            },
        },
    }
    p_full = pb.build_payback_payload(tmp_path, overview=ov, now_utc=now)
    ids = [s["strategy_id"] for s in p_full["strategies"]]
    assert "cex_dex_paper" in ids
    assert "stat_arb_paper" in ids

    sa_row = next(s for s in p_full["strategies"] if s["strategy_id"] == "stat_arb_paper")
    assert sa_row["current_equity_usd"] == pytest.approx(100_054.36, abs=0.01)
    assert sa_row["open_positions_count"] == 1
    assert sa_row["net_carry_per_day_usd"] == 0.0
    assert sa_row["alpha_price_pnl_usd"] == 78.36

    hype_sol = next(d for d in p_full["open_positions"] if d["strategy_id"] == "stat_arb_paper" and d["symbol"] == "HYPE/SOL")
    assert hype_sol["payback_pct"] == 100.0
    assert hype_sol["status_code"] == "in_profit"
    assert hype_sol["hours_held"] == pytest.approx(3.6, abs=0.2)

    ap_row = next(s for s in p_full["strategies"] if s["strategy_id"] == "autopilot")
    assert ap_row["active_notional_usd"] > 0.0
    assert ap_row["open_positions_count"] >= 1

    ch_ids = [c["strategy_id"] for c in p_full["churn_detectors"]]
    assert "cex_dex_paper" in ch_ids
    assert "stat_arb_paper" in ch_ids

    cs_ids = [c["strategy_id"] for c in p_full["closed_summary"]]
    assert "cex_dex_paper" in cs_ids
    assert "stat_arb_paper" in cs_ids


def test_forecast_bounds_spikes_and_keeps_losses_and_current_capital(tmp_path):
    overview = {
        "autopilot": {
            "starting_capital_usd": 100000, "net_equity_usd": 110000,
            "risk_telemetry": {"mgmt_fee_base_mult": 0},
            "sleeves": [{"name": "cex_dex_paper", "allocation_usd": 50000}],
        },
        "cex_dex_paper": {
            "starting_capital_usd": 100000, "equity_usd": 100000,
            "positions": {
                "XMR": {"leg_notional_usd": 36500, "live_spread_apr_pct": 200, "ewma_12h_apr_pct": 90},
                "SOL": {"leg_notional_usd": 36500, "live_spread_apr_pct": -10, "ewma_12h_apr_pct": 20},
            },
        },
    }
    rows = {r["strategy_id"]: r for r in pb.build_payback_payload(tmp_path, overview=overview)["strategies"]}
    ap = rows["autopilot"]
    assert rows["cex_dex_paper"]["gross_carry_per_day_usd"] == 190
    assert ap["spot_net_carry_per_day_usd"] == 95
    assert ap["net_carry_per_day_usd"] == 40
    assert ap["current_net_apr_pct"] == round(40 * 36500 / 110000, 2)
    assert ap["largest_cex_dex_coin"] == "XMR"
    assert ap["net_carry_without_top_cex_dex_per_day_usd"] == -5
    assert ap["observed_net_apr_pct"] is None


def test_paused_reserves_earn_no_direct_stack_or_recycled_yield(tmp_path):
    ap = {
        "starting_capital_usd": 100000, "net_equity_usd": 100000,
        "risk_telemetry": {
            "reserve_guard": {"blocked": True}, "tier0_lending_apr_pct": 12,
            "capital_efficiency": {"standing_margin_netting_recycle_enabled": True, "recycled_hc_margin_usd": 10000},
        },
        "yield_stack_apr_pct": 15,
        "sleeves": [
            {"name": "tier0_lending_reserve", "allocation_usd": 40000},
            {"name": "hyperevm_yield_stack", "allocation_usd": 50000},
            {"name": "uninvested_cash", "allocation_usd": 10000},
        ],
    }
    row = pb.build_payback_payload(tmp_path, overview={"autopilot": ap})["strategies"][0]
    assert row["gross_carry_per_day_usd"] == row["net_carry_per_day_usd"] == 0
    assert row["reference_tier0_apr_pct"] is None
