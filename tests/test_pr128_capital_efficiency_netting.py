"""Regression and portfolio audit tests for PR #131: Yield-Bearing Margin Collateral & Master Pre-Trade Netting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_capital_efficiency as ce
from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant.scheduler import build_job_specs


# ---------------------------------------------------------------------------
# 1. Yield-Bearing Perp Margin Collateral & Liquidation Buffer Stress Guard
# ---------------------------------------------------------------------------


def test_yield_collateral_layer_caps_susde_never_double_counts_reserves_or_flat_cta() -> None:
    alloc = {
        "stat_arb_paper": 100_000.0,
        "xsec_alpha_paper": 50_000.0,
        "cex_dex_paper": 40_000.0,
        "spot_perp_paper": 20_000.0,  # excluded from perp-margin layer (has own PM/collateral logic)
        "crisis_cta": 12_500.0,
        "hlp_savings_reserve": 20_000.0,
        "tier0_lending_reserve": 7_500.0,
    }
    sleeves = {
        "stat_arb_paper": {"deployed_frac": 0.60, "leverage": 1.8},
        "xsec_alpha_paper": {"deployed_frac": 0.60, "leverage": 1.5},
        "cex_dex_paper": {"deployed_frac": 0.50, "leverage": 1.0},
        "spot_perp_paper": {"deployed_frac": 0.50, "leverage": 1.5},
    }
    # HyperCore locked = 60k + 30k = 90k (36% of 250k NAV); 50% target sUSDe = 45k > 15% NAV cap (37.5k) -> capped at 37.5k!
    # Flat CTA (cta_gross_leverage = 0.0, idle = 1.0) -> 0 locked margin & 0 incremental yield!
    res = ce.compute_yield_collateral_layer(
        alloc,
        sleeves,
        portfolio_nav_usd=250_000.0,
        cta_idle_collateral_share=1.0,
        cta_gross_leverage=0.0,
        cfg=ce.YieldCollateralConfig(max_susde_nav_share=0.15),
    )
    assert res.susde_usd == pytest.approx(37_500.0, abs=1e-2)
    assert res.usdh_tbill_usd == pytest.approx(52_500.0, abs=1e-2)
    assert res.cex_yield_margin_usd == pytest.approx(10_000.0, abs=1e-2)  # 50% of 20k CEXxDEX locked margin
    assert "spot_perp_paper" not in res.per_sleeve_incremental_apr_pct
    assert "tier0_lending_reserve" not in res.per_sleeve_incremental_apr_pct
    assert "hlp_savings_reserve" not in res.per_sleeve_incremental_apr_pct
    assert "crisis_cta" not in res.per_sleeve_incremental_apr_pct
    assert res.per_sleeve_incremental_apr_pct["stat_arb_paper"] > 0.0
    assert res.per_sleeve_incremental_apr_pct["cex_dex_paper"] > 0.0
    assert res.liquidation_guard_active is False
    assert res.stressed_mmr_coverage_x >= 4.0

    # Hard 15% ceiling cannot be bypassed by setting max_susde_nav_share > 0.15
    res_override = ce.compute_yield_collateral_layer(
        {"stat_arb_paper": 100_000.0},
        {"stat_arb_paper": {"deployed_frac": 0.50, "leverage": 1.5}},
        portfolio_nav_usd=100_000.0,
        cfg=ce.YieldCollateralConfig(max_susde_nav_share=0.80),
    )
    assert res_override.susde_usd == pytest.approx(15_000.0, abs=1e-2)
    assert res_override.usdh_tbill_usd == pytest.approx(35_000.0, abs=1e-2)

    # Recycled HyperCore margin is strictly deducted from yield-bearing collateral principal (zero double-counting)
    res_recycled = ce.compute_yield_collateral_layer(
        alloc,
        sleeves,
        portfolio_nav_usd=250_000.0,
        cta_idle_collateral_share=1.0,
        cta_gross_leverage=0.0,
        freed_hc_margin_usd=20_000.0,
        cfg=ce.YieldCollateralConfig(max_susde_nav_share=0.15),
    )
    assert res_recycled.recycled_hc_margin_usd == pytest.approx(20_000.0, abs=1e-2)
    assert res_recycled.net_hc_collateral_margin_usd == pytest.approx(res_recycled.hc_locked_margin_usd - 20_000.0, abs=1e-2)
    assert res_recycled.usdh_tbill_usd + res_recycled.susde_usd == pytest.approx(res_recycled.net_hc_collateral_margin_usd, abs=1e-2)
    assert res_recycled.per_sleeve_incremental_apr_pct["stat_arb_paper"] < res.per_sleeve_incremental_apr_pct["stat_arb_paper"]


def test_yield_collateral_liquidation_stress_guard_derisks_susde_when_over_utilized() -> None:
    # Over 55% margin utilization triggers automatic sUSDe -> USDH de-risking
    alloc = {"stat_arb_paper": 160_000.0, "tier0_lending_reserve": 40_000.0}
    sleeves = {"stat_arb_paper": {"deployed_frac": 0.90, "leverage": 3.5}}
    res = ce.compute_yield_collateral_layer(
        alloc,
        sleeves,
        portfolio_nav_usd=200_000.0,
        cfg=ce.YieldCollateralConfig(soft_margin_util_cap=0.55, hard_margin_util_cap=0.70),
    )
    assert res.liquidation_guard_active is True
    assert res.hard_margin_cap_breached is True
    assert res.susde_usd == 0.0
    assert res.usdh_tbill_usd == pytest.approx(144_000.0, abs=1e-2)


# ---------------------------------------------------------------------------
# 2. Pre-Trade Cross-Sleeve Order Bus & Standing Margin Netting
# ---------------------------------------------------------------------------


def test_execute_pretrade_netted_batch_internal_cross_and_venue_isolation() -> None:
    intents = [
        pn.SleeveOrderIntent(
            intent_id="sa:1:ETH",
            sleeve_id="stat_arb_paper",
            venue="hypercore",
            coin="ETH",
            target_signed_notional_usd=10_000.0,
            current_signed_notional_usd=0.0,
            delta_usd=10_000.0,
            ts_ms=1_796_000_000_000,
        ),
        pn.SleeveOrderIntent(
            intent_id="xs:1:ETH",
            sleeve_id="xsec_alpha_paper",
            venue="hypercore",
            coin="ETH-PERP",
            target_signed_notional_usd=-6_000.0,
            current_signed_notional_usd=0.0,
            delta_usd=-6_000.0,
            ts_ms=1_796_000_000_000,
        ),
        pn.SleeveOrderIntent(
            intent_id="cta:1:ETH",
            sleeve_id="crisis_cta",
            venue="hypercore",
            coin="ETH",
            target_signed_notional_usd=2_000.0,
            current_signed_notional_usd=0.0,
            delta_usd=2_000.0,
            ts_ms=1_796_000_000_000,
        ),
        # Distinct venue ("binance") MUST NOT net against "hypercore"
        pn.SleeveOrderIntent(
            intent_id="cxd:1:ETH",
            sleeve_id="cex_dex_paper",
            venue="binance",
            coin="ETH",
            target_signed_notional_usd=-6_000.0,
            current_signed_notional_usd=0.0,
            delta_usd=-6_000.0,
            ts_ms=1_796_000_000_000,
        ),
    ]
    out = pn.execute_pretrade_netted_batch(
        intents,
        mid_prices={"ETH": 3_000.0},
        external_fee_bps=2.5,
        batch_id="batch-1",
    )
    by_venue = {a["venue"]: a for a in out["allocations"]}
    assert set(by_venue.keys()) == {"hypercore", "binance"}

    hc = by_venue["hypercore"]
    assert hc["gross_buy_usd"] == pytest.approx(12_000.0)
    assert hc["gross_sell_usd"] == pytest.approx(6_000.0)
    assert hc["internal_matched_usd"] == pytest.approx(6_000.0)
    assert hc["external_net_delta_usd"] == pytest.approx(6_000.0)
    assert hc["external_fee_usd"] == pytest.approx(6_000.0 * 2.5e-4)

    # Zero double-counting invariants:
    fills = hc["per_sleeve_fills"]
    assert sum(v["filled_usd"] for v in fills.values()) == pytest.approx(hc["external_net_delta_usd"])
    assert sum(v["fee_usd"] for v in fills.values()) == pytest.approx(hc["external_fee_usd"])
    # Liquidity-providing offsetting sleeve pays 0 bps!
    assert fills["xsec_alpha_paper"]["fee_usd"] == pytest.approx(0.0)
    assert fills["xsec_alpha_paper"]["netted_saved_usd"] == pytest.approx(6_000.0 * 2.5e-4)
    # Dominant buy sleeves split external fee pro-rata (10k/12k and 2k/12k)
    assert fills["stat_arb_paper"]["fee_usd"] == pytest.approx(hc["external_fee_usd"] * (10.0 / 12.0))
    assert fills["crisis_cta"]["fee_usd"] == pytest.approx(hc["external_fee_usd"] * (2.0 / 12.0))
    # Binance leg stays completely un-netted
    assert by_venue["binance"]["internal_matched_usd"] == pytest.approx(0.0)
    assert by_venue["binance"]["external_net_delta_usd"] == pytest.approx(-6_000.0)


def test_build_autopilot_netting_snapshot_pretrade_and_standing_margin_recycle(tmp_path: Path) -> None:
    # Stat-Arb long ETH / short SOL; XSec short ETH / long SOL -> strong cross-sleeve internal netting!
    sa_dir = tmp_path / "hl_stat_arb_paper"
    xs_dir = tmp_path / "hl_xsec_alpha_paper"
    sa_dir.mkdir(parents=True)
    xs_dir.mkdir(parents=True)
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "ETH/SOL": {
                        "coin_a": "ETH",
                        "coin_b": "SOL",
                        "sign_a": 1.0,
                        "notional_a_usd": 40_000.0,
                        "notional_b_usd": 40_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (xs_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "ETH": {"coin": "ETH", "signed_notional_usd": -30_000.0},
                    "SOL": {"coin": "SOL", "signed_notional_usd": 30_000.0},
                },
            }
        ),
        encoding="utf-8",
    )
    ap_state = {
        "gross_equity_usd": 250_000.0,
        "sleeve_allocations_usd": {
            "stat_arb_paper": 100_000.0,
            "xsec_alpha_paper": 100_000.0,
            "tier0_lending_reserve": 50_000.0,
        },
        "cta_state": {"weights": {}},
    }
    snap = pn.build_autopilot_netting_snapshot(
        tmp_path,
        ap_state,
        now_ms=1_796_000_000_000,
        est_fee_bps=2.5,
        tier0_apr_pct=6.0,
        avg_perp_leverage=2.5,
    )
    assert snap["netting_efficiency_pct"] > 50.0
    assert snap["pretrade_netting_efficiency_pct"] > 50.0
    assert snap["pretrade_estimated_fee_savings_usd"] > 0.0
    # Separate isolated margin = (A + B)/L, unified cross-margin = |A - B|/L => freed = 2*min(A,B)/L = netted_offset/L
    assert snap["matched_internal_volume_usd"] == pytest.approx(60_000.0)
    assert snap["standing_freed_margin_usd"] == pytest.approx(48_000.0)
    assert snap["standing_margin_recycle_apr_usd_yr"] == pytest.approx(2_880.0)
    assert snap["standing_margin_recycle_apr_pct"] == pytest.approx(1.152, abs=1e-3)

    # Repeating snapshot with UNCHANGED holdings must report $0 pretrade fee savings (no phantom flow netting!)
    snap_unchanged = pn.build_autopilot_netting_snapshot(
        tmp_path,
        ap_state,
        now_ms=1_796_003_600_000,
        est_fee_bps=2.5,
        tier0_apr_pct=6.0,
        avg_perp_leverage=2.5,
    )
    assert snap_unchanged["pretrade_netting_efficiency_pct"] == 0.0
    assert snap_unchanged["pretrade_estimated_fee_savings_usd"] == 0.0
    assert snap_unchanged["pretrade_net_deltas"]["total_net_order_usd"] == 0.0
    # Standing margin netting remains intact on held offsetting exposures
    assert snap_unchanged["standing_freed_margin_usd"] == pytest.approx(48_000.0)

    # Actual opposing order deltas (Stat-Arb adds +10k ETH, XSec sells -6k ETH) produce exact flow savings
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "ETH/SOL": {
                        "coin_a": "ETH",
                        "coin_b": "SOL",
                        "sign_a": 1.0,
                        "notional_a_usd": 50_000.0,
                        "notional_b_usd": 40_000.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (xs_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 100_000.0,
                "positions": {
                    "ETH": {"coin": "ETH", "signed_notional_usd": -36_000.0},
                    "SOL": {"coin": "SOL", "signed_notional_usd": 30_000.0},
                },
            }
        ),
        encoding="utf-8",
    )
    snap_delta = pn.build_autopilot_netting_snapshot(
        tmp_path,
        ap_state,
        now_ms=1_796_007_200_000,
        est_fee_bps=2.5,
        tier0_apr_pct=6.0,
        avg_perp_leverage=2.5,
    )
    assert snap_delta["pretrade_net_deltas"]["gross_target_notional_usd"] == pytest.approx(16_000.0)
    assert snap_delta["pretrade_net_deltas"]["net_target_notional_usd"] == pytest.approx(4_000.0)
    assert snap_delta["pretrade_netting_efficiency_pct"] == pytest.approx(75.0)
    assert snap_delta["pretrade_estimated_fee_savings_usd"] == pytest.approx(12_000.0 * 2.5e-4, abs=1e-4)


# ---------------------------------------------------------------------------
# 3. End-to-End Autopilot Integration, Exact Reconciliation & Scheduler Wiring
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_autopilot_yield_collateral_and_margin_netting_reconcile_to_zero_residual(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    t0 = 1_796_000_000_000
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 102_000.0,
            "gross_notional_usd": 80_000.0,
            "margin_locked_usd": 40_000.0,
            "gross_leverage": 0.8,
            "positions": {
                "ETH/SOL": {
                    "coin_a": "ETH",
                    "coin_b": "SOL",
                    "sign_a": 1.0,
                    "notional_a_usd": 40_000.0,
                    "notional_b_usd": 40_000.0,
                }
            },
        },
    )
    _write_json(
        data_root / "hl_xsec_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "gross_notional_usd": 60_000.0,
            "margin_locked_usd": 30_000.0,
            "gross_leverage": 0.6,
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": -30_000.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": 30_000.0},
            },
        },
    )
    _write_json(
        data_root / "hl_hyperevm_defi" / "snapshot.json",
        {
            "observed_at_ms": t0,
            "tier0_best_lending_apr_pct": 6.0,
            "lending_pools": [{"protocol": "Morpho", "symbol": "USDC", "apy_pct": 6.0, "tvl_usd": 10_000_000.0}],
        },
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        enable_yield_bearing_margin_collateral=True,
        enable_standing_margin_netting_recycle=True,
        yield_collateral_max_susde_nav_share=0.15,
        perf_fee_hurdle_tier0=True,
        charge_mgmt_fee_on_passive_reserves=False,
    )
    ap_dir = data_root / "hl_autopilot"
    # Tick 1: bootstrap (offline client=None so zero network I/O)
    r1 = ap.run_autopilot_tick(
        None,
        data_root=data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t0,
        daily_closes={},
    )
    assert r1.get("status") != "duplicate_tick_skipped"
    assert r1["state"]["risk_telemetry"]["standing_freed_margin_usd"] > 0.0
    assert r1["state"]["risk_telemetry"]["capital_efficiency"]["yield_bearing_margin_enabled"] is True

    # Tick 2 (+24h): accrues BOTH yield-bearing margin collateral AND causal standing margin netting recycle
    r2 = ap.run_autopilot_tick(
        None,
        data_root=data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t0 + 24 * 3_600_000,
        daily_closes={},
    )
    st2 = r2["state"]
    assert st2["cum_yield_collateral_usd"] > 0.0
    assert st2["cum_margin_netting_recycle_usd"] > 0.0
    assert st2["risk_telemetry"]["capital_efficiency"]["susde_usd"] <= 250_000.0 * 0.15 + 1.0

    # Verify Autopilot diagnostics attribution has ~$0.00 unexplained residual AND exposes new netting metrics!
    audit = td.build_autopilot_attribution_payload(data_root, window="all")
    assert abs(audit["unattributed_pnl_breakdown_usd"]["unexplained_residual_usd"]) <= 0.05
    nd = audit["netting_diagnostics"]
    assert nd["netting_efficiency_pct"] > 0.0
    # Holdings did not change between tick 1 and tick 2 -> zero phantom pretrade flow savings on tick 2!
    assert nd["pretrade_netting_efficiency_pct"] == 0.0
    assert nd["pretrade_estimated_fee_savings_usd"] == 0.0
    assert nd["standing_freed_margin_usd"] > 0.0
    assert nd["standing_margin_recycle_apr_pct"] > 0.0


def test_autopilot_collateral_yield_is_strictly_causal_on_prior_interval_deployment(tmp_path: Path) -> None:
    """A sleeve that was flat at tick 1 and opens right before tick 2 earns $0 retroactive collateral yield."""
    data_root = tmp_path / "paper"
    t0 = 1_796_000_000_000
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "gross_notional_usd": 0.0,
            "margin_locked_usd": 0.0,
            "positions": {},
        },
    )
    _write_json(
        data_root / "hl_hyperevm_defi" / "snapshot.json",
        {
            "observed_at_ms": t0,
            "tier0_best_lending_apr_pct": 6.0,
            "lending_pools": [{"protocol": "Morpho", "symbol": "USDC", "apy_pct": 6.0, "tvl_usd": 10_000_000.0}],
        },
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        min_stat_arb_weight=0.30,
        enable_yield_bearing_margin_collateral=True,
        enable_standing_margin_netting_recycle=False,
    )
    ap_dir = data_root / "hl_autopilot"
    ap.run_autopilot_tick(None, data_root=data_root, state_dir=ap_dir, cfg=cfg, now_ms=t0, daily_closes={})

    # Open a large Stat-Arb position immediately BEFORE tick 2
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "gross_notional_usd": 80_000.0,
            "margin_locked_usd": 40_000.0,
            "positions": {"ETH/SOL": {"coin_a": "ETH", "coin_b": "SOL", "sign_a": 1.0, "notional_a_usd": 40_000.0, "notional_b_usd": 40_000.0}},
        },
    )
    r2 = ap.run_autopilot_tick(
        None, data_root=data_root, state_dir=ap_dir, cfg=cfg, now_ms=t0 + 24 * 3_600_000, daily_closes={}
    )
    # Tick 1->2 interval had 0% prior deployment -> $0 retroactive collateral yield!
    assert r2["state"]["cum_yield_collateral_usd"] == pytest.approx(0.0)
    assert r2["state"]["last_sleeve_deployed_fracs"]["stat_arb_paper"] > 0.0

    # Tick 2->3 interval NOW has prior deployment > 0% -> earns collateral yield cleanly!
    r3 = ap.run_autopilot_tick(
        None, data_root=data_root, state_dir=ap_dir, cfg=cfg, now_ms=t0 + 48 * 3_600_000, daily_closes={}
    )
    assert r3["state"]["cum_yield_collateral_usd"] > 0.0


def test_scheduler_wires_capital_efficiency_and_netting_flags(tmp_path: Path) -> None:
    jobs = {j.name: j for j in build_job_specs()}
    ap_cmd = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)
    assert "--enable-yield-bearing-margin-collateral" in ap_cmd
    assert "--enable-standing-margin-netting-recycle" in ap_cmd
    assert "--yield-collateral-max-susde-nav-share" in ap_cmd and "0.15" in ap_cmd


# ---------------------------------------------------------------------------
# 4. 3-Regime Portfolio & 4-Stress Verification Audit (20%+ Net APR Target)
# ---------------------------------------------------------------------------


def test_portfolio_3_regime_and_4_stress_audit_reaches_20pct_net_apr_safely() -> None:
    audit = ce.run_portfolio_regime_and_stress_audit(nav_usd=250_000.0)
    assert audit["susde_nav_share_capped"] <= 0.15
    assert audit["live_alpha_haircut"] == pytest.approx(0.72)

    reg = audit["regimes"]
    # Base regime exceeds 20% Net APR ($136.99/day on $250k) even after 0.72x live haircut & all fees!
    assert reg["base"]["net_apr_pct"] >= 20.0
    assert reg["base"]["daily_net_usd"] >= 137.0
    assert reg["base"]["fee_drag_share_of_gross_pct"] <= 15.0
    # Positive excess over Tier-0 lending benchmark in Bear, Base, and Bull regimes
    assert reg["bear"]["excess_over_tier0_apr_pct"] > 8.0
    assert reg["base"]["excess_over_tier0_apr_pct"] > 14.0
    assert reg["bull"]["net_apr_pct"] > reg["base"]["net_apr_pct"] > reg["bear"]["net_apr_pct"]

    # All 4 adversarial stress scenarios survive comfortably within 10% NAV drawdown & >= 4.0x MMR coverage
    assert audit["all_stresses_passed"] is True
    assert audit["stress_tests"]["S1_flash_crash_35pct"]["nav_impact_pct"] > -6.0
    assert audit["stress_tests"]["S2_hlp_toxic_flow_5pct"]["nav_impact_pct"] > -3.0
    assert audit["stress_tests"]["S3_susde_depeg_5pct"]["stressed_mmr_coverage_x"] >= 4.0
    assert audit["stress_tests"]["S4_quant_quake_4pct"]["nav_impact_pct"] > -6.0
