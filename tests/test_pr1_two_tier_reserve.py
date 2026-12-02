"""PR 1 tests: Hybrid two-tier Autopilot reserve (Tier-0 HyperEVM Lending >=10% + HLP <=10%)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from hl_quant import hl_payback as pb
from hl_quant import hl_portfolio_dashboard as pdash
from hl_quant import metrics as met


def _write_basic_sleeves(root: Path, *, hlp_apr: float = 14.5, morpho_apy: float = 6.2, morpho_tvl: float = 4_500_000.0) -> None:
    for folder, eq in [
        ("hl_spot_perp_paper", 100_000.0),
        ("hl_cross_dex_paper", 80_000.0),
        ("hl_hip3_paper", 50_000.0),
    ]:
        d = root / folder
        d.mkdir(parents=True, exist_ok=True)
        payload = {"equity_usd": eq, "starting_capital_usd": eq, "positions": {}}
        if folder == "hl_spot_perp_paper":
            payload["hlp_apr_pct"] = hlp_apr
        (d / "state.json").write_text(json.dumps(payload), encoding="utf-8")

    ys_dir = root / "hl_hyperevm_yield_stack"
    ys_dir.mkdir(parents=True, exist_ok=True)
    (ys_dir / "snapshot.json").write_text(
        json.dumps(
            {
                "inputs": {
                    "hlp_apr_pct": hlp_apr,
                    "morpho_feusd_apy_pct": morpho_apy,
                    "morpho_feusd_tvl_usd": morpho_tvl,
                }
            }
        ),
        encoding="utf-8",
    )


def test_two_tier_reserve_weights_and_idle_sweep_routing(tmp_path: Path):
    _write_basic_sleeves(tmp_path, hlp_apr=13.8, morpho_apy=6.4, morpho_tvl=5_000_000.0)
    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    assert sleeves["tier0_lending_reserve"]["apr_pct"] == pytest.approx(6.4, abs=1e-2)
    assert sleeves["hlp_savings_reserve"]["apr_pct"] == pytest.approx(13.8, abs=1e-2)

    cfg = ap.AutopilotConfig(enable_idle_sleeve_lending_sweep=True)
    # Mark hip3_paper as flat (deployed_frac=0) so idle sweep activates
    sleeves["hip3_paper"]["deployed_frac"] = 0.0
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)

    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)
    assert w["tier0_lending_reserve"] >= cfg.min_tier0_reserve_weight - 1e-6
    assert w["hlp_savings_reserve"] <= cfg.max_hlp_reserve_weight + 1e-6
    assert w["tier0_lending_reserve"] > 0.10  # idle sweep routed into Tier-0 Lending, not HLP
    assert w["hlp_savings_reserve"] == pytest.approx(0.09, abs=1e-4)


def test_legacy_autopilot_state_migration_preserves_nav_and_caps_hlp(tmp_path: Path):
    _write_basic_sleeves(tmp_path)
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    t0 = 1_795_700_000_000
    legacy_state = {
        "starting_capital_usd": 250_000.0,
        "gross_equity_usd": 250_000.0,
        "net_equity_usd": 250_000.0,
        "gross_share_price": 1.0,
        "net_share_price": 1.0,
        "hwm_net_share_price": 1.0,
        "last_tick_ms": t0,
        "sleeve_allocations_usd": {
            "spot_perp_paper": 87_500.0,
            "cross_dex_paper": 62_500.0,
            "hip3_paper": 25_000.0,
            "hlp_savings_reserve": 62_500.0,  # 25% legacy HLP
            "crisis_cta": 12_500.0,
        },
        "last_sleeve_equities": {
            "spot_perp_paper": 100_000.0,
            "cross_dex_paper": 80_000.0,
            "hip3_paper": 50_000.0,
        },
        "cta_state": {"weights": {"BTC": 0.5}, "last_closes": {"BTC": 90_000.0}, "cum_pnl_usd": 0.0, "cum_cost_usd": 0.0},
    }
    (ap_dir / "state.json").write_text(json.dumps(legacy_state), encoding="utf-8")

    cfg = ap.AutopilotConfig(starting_capital_usd=250_000.0, rebalance_deadband_pct=50.0)
    res = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        daily_closes={c: [90_000.0 if c == "BTC" else 100.0] * 50 for c in ap.CTA_UNIVERSE},
    )
    st = res["state"]
    alloc = st["sleeve_allocations_usd"]
    assert "tier0_lending_reserve" in alloc
    # HLP capped at <=10% on migration, excess moved to tier0_lending_reserve at 0 bps
    assert st["risk_telemetry"]["hlp_reserve_pct"] <= 10.1
    assert st["risk_telemetry"]["tier0_reserve_pct"] >= 14.5
    assert st["cum_rebalance_cost_usd"] == pytest.approx(0.0, abs=1e-6)
    assert abs(st["gross_equity_usd"] - 250_000.0) < 10.0


def test_tier0_tvl_filter_fallback_and_downstream_telemetry(tmp_path: Path):
    # Morpho TVL below 1M -> falls back to default_tier0_lending_apr_pct (5.0%)
    _write_basic_sleeves(tmp_path, hlp_apr=11.0, morpho_apy=19.9, morpho_tvl=250_000.0)
    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    assert sleeves["tier0_lending_reserve"]["apr_pct"] == pytest.approx(5.0, abs=1e-2)

    t0 = 1_795_700_000_000
    res = ap.run_autopilot_tick(
        data_root=tmp_path,
        cfg=ap.AutopilotConfig(),
        now_ms=t0,
        daily_closes={c: [90_000.0 if c == "BTC" else 100.0] * 50 for c in ap.CTA_UNIVERSE},
    )
    ap_st = res["state"]
    norm = pdash.normalize_autopilot_state(ap_st)
    assert norm is not None
    assert norm["risk_telemetry"]["tier0_reserve_pct"] >= 9.9
    assert 8.0 <= norm["risk_telemetry"]["hlp_reserve_pct"] <= 10.0

    risk_exp = ar.build_consolidated_risk_exposure(tmp_path)
    venue_labels = {r["label"] for r in risk_exp["venue_concentration"]}
    tier_labels = {r["label"] for r in risk_exp["asset_tier_concentration"]}
    assert ar.VENUE_LENDING in venue_labels
    assert ar.TIER_LENDING in tier_labels

    pb_payload = pb.build_payback_payload(tmp_path)
    symbols = [r["symbol"] for r in pb_payload["open_positions"]]
    assert any(s.startswith("Tier-0 Lending") for s in symbols)

    prom = met.render_prometheus_metrics({"autopilot": ap_st, "artifacts": {}})
    assert "hl_autopilot_tier0_reserve_pct" in prom
    assert "hl_autopilot_hlp_reserve_pct" in prom
    assert "hl_autopilot_tier0_lending_apr_pct" in prom
