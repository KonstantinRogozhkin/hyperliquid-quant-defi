"""PR 2 tests: 6-axis Strategy Readiness Score, L2 Capacity Cap, Autopilot caps, and Prometheus metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import metrics as met


def test_readiness_tiers_and_six_axes(tmp_path: Path):
    # Curated Core: strong Sharpe, low DD, neutral BTC beta, >= 14 days, healthy carry/cost
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    (sp_dir / "state.json").write_text(
        json.dumps({"equity_usd": 105_000.0, "cum_funding_usd": 6_000.0, "cum_costs_usd": 1_000.0}),
        encoding="utf-8",
    )
    (sp_dir / "snapshot.json").write_text(
        json.dumps(
            {
                "opportunities": [
                    {
                        "base_symbol": "ETH",
                        "eligible": True,
                        "spot_day_vol_usd": 20_000_000.0,
                        "perp_day_vol_usd": 40_000_000.0,
                        "entry_l2_slip_bps": 2.5,
                    },
                    {
                        "base_symbol": "HYPE",
                        "eligible": True,
                        "spot_day_vol_usd": 10_000_000.0,
                        "perp_day_vol_usd": 15_000_000.0,
                        "entry_l2_slip_bps": 4.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    row_core = {
        "id": "spot_perp",
        "name": "HyperCore Spot+Perp",
        "equity_usd": 105_000.0,
        "days_tracked": 21,
        "sharpe_net": 2.4,
        "max_dd_net_pct": 1.2,
        "share_price_net": 1.05,
    }
    rd_core, cap_core = ar.compute_strategy_readiness_and_capacity(
        tmp_path,
        row_core,
        btc_exposure={"beta": 0.02, "r2_pct": 1.5},
        nav_guard_triggers=0,
    )
    assert rd_core["tier"] == "Curated Core"
    assert rd_core["score_pct"] >= 70.0
    assert rd_core["recommended_cap_weight_pct"] == 35.0
    assert set(rd_core["axes"]) == {"sharpe", "drawdown", "neutrality", "execution", "payback", "track_record"}
    assert cap_core["capacity_cap_usd"] == pytest.approx(450_000.0, abs=1.0)
    assert cap_core["utilization_pct"] == pytest.approx(23.3, abs=0.2)

    # Young (<14d) high-score strategy stays in Sandbox
    row_young = {**row_core, "days_tracked": 5}
    rd_young, _ = ar.compute_strategy_readiness_and_capacity(
        tmp_path, row_young, btc_exposure={"beta": 0.02, "r2_pct": 1.5}, nav_guard_triggers=0
    )
    assert rd_young["tier"] == "Sandbox"
    assert rd_young["recommended_cap_weight_pct"] == 10.0

    # Metamodel stays Observation even with decent stats unless live Sharpe >= 0.50
    row_obs = {
        "id": "metamodel",
        "name": "6-Family Metamodel (Obs)",
        "equity_usd": 99_500.0,
        "days_tracked": 20,
        "sharpe_net": -0.2,
        "max_dd_net_pct": 8.0,
        "share_price_net": 0.995,
    }
    rd_obs, _ = ar.compute_strategy_readiness_and_capacity(
        tmp_path, row_obs, btc_exposure={"beta": 0.05, "r2_pct": 4.0}, nav_guard_triggers=0
    )
    assert rd_obs["tier"] == "Observation"
    assert rd_obs["recommended_cap_weight_pct"] == 0.0


def test_build_desk_analytics_payload_and_prometheus_emit_readiness(tmp_path: Path):
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    t0 = 1_795_000_000_000
    eqs = [100_000.0 + i * 50.0 for i in range(18)]
    (sp_dir / "state.json").write_text(
        json.dumps({"equity_usd": eqs[-1], "starting_capital_usd": 100_000.0, "positions": {}}),
        encoding="utf-8",
    )
    pd.DataFrame(
        {"tick_ms": [t0 + i * 86_400_000 for i in range(len(eqs))], "equity_usd": eqs}
    ).to_parquet(sp_dir / "ticks.parquet", index=False)

    analytics = ar.build_desk_analytics_payload(tmp_path)
    assert "strategy_readiness" in analytics
    sp_rows = [r for r in analytics["leaderboard"] if r["id"] == "spot_perp"]
    assert len(sp_rows) == 1
    assert "readiness" in sp_rows[0] and "capacity" in sp_rows[0]

    prom = met.render_prometheus_metrics({"artifacts": {}}, analytics=analytics)
    assert 'hl_strategy_readiness_score_pct{strategy="spot_perp"' in prom
    assert 'hl_strategy_capacity_utilization_pct{strategy="spot_perp"' in prom


def test_autopilot_enforce_readiness_caps():
    sleeves = {
        "spot_perp_paper": {"active": True, "deployed_frac": 0.8, "positions_count": 2, "returns": [0.001] * 8, "readiness_cap_weight": 0.35},
        "cross_dex_paper": {"active": True, "deployed_frac": 0.8, "positions_count": 2, "returns": [0.001] * 8, "readiness_cap_weight": 0.10},
        "hip3_paper": {"active": True, "deployed_frac": 0.8, "positions_count": 2, "returns": [0.001] * 8, "readiness_cap_weight": 0.00},
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.0, "deployed_frac": 1.0, "returns": []},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0, "deployed_frac": 1.0, "returns": []},
    }
    w = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=True,
        cfg=ap.AutopilotConfig(enforce_readiness_caps=True),
    )
    assert w["cross_dex_paper"] <= 0.10 + 1e-6
    assert w["hip3_paper"] == 0.0
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)
