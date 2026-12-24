"""Wave 13 Track 1 tests: Autopilot capped-simplex projection, HLP inflow cap, CTA regime gate, and Treasury Sweep parity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_autopilot as ap
from tests.autopilot_patching import patch_autopilot
from hl_quant import hl_payback as pb
from hl_quant import hl_spot_perp_arb as sp


def _base_sleeves(*, sp_closed: int = 0, sp_funding: float = 0.0, sp_basis: float = 0.0, sp_costs: float = 0.0) -> dict[str, dict]:
    rets = [0.0008, 0.0006, 0.0007, 0.0005, 0.0009, 0.0006, 0.0007, 0.0008]
    return {
        "spot_perp_paper": {
            "active": True,
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "apr_pct": 14.0,
            "deployed_frac": 0.90,
            "internal_hlp_share": 0.0,
            "closed_pairs_count": sp_closed,
            "cum_funding_usd": sp_funding,
            "cum_basis_mtm_usd": sp_basis,
            "cum_costs_usd": sp_costs,
            "returns": rets,
            "returns_dt_hours": [4.0] * len(rets),
        },
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 105_000.0,
            "starting_capital_usd": 100_000.0,
            "apr_pct": 18.0,
            "deployed_frac": 0.90,
            "positions_count": 2,
            "returns": rets,
            "returns_dt_hours": [4.0] * len(rets),
        },
        "tier0_lending_reserve": {
            "active": True,
            "apr_pct": 8.0,
            "yield_stack_healthy": True,
            "yield_stack_apr_pct": 10.5,
        },
        "hlp_savings_reserve": {
            "active": True,
            "apr_pct": 11.0,
        },
    }


def test_project_capped_simplex_weights_preserves_hlp_floor_and_cta_cap() -> None:
    weights = {
        "crisis_cta": 0.08,  # above 0.05 cap
        "hlp_savings_reserve": 0.06,  # below 0.14 locked floor
        "stat_arb_paper": 0.30,
        "tier0_lending_reserve": 0.12,
        "hyperevm_yield_stack": 0.10,
    }
    caps = {
        "crisis_cta": 0.05,
        "stat_arb_paper": 0.30,
        "hyperevm_yield_stack": 0.15,
    }
    proj = ap._project_capped_simplex_weights(
        weights,
        caps=caps,
        floors={"hlp_savings_reserve": 0.14},
    )
    assert sum(proj.values()) == pytest.approx(1.0, abs=1e-4)
    assert proj["hlp_savings_reserve"] >= 0.14 - 1e-4
    assert proj["crisis_cta"] <= 0.05 + 1e-9

    # Surplus case (pinned HLP pushes sum > 1.0): trim reserves/sleeves without inflating crisis_cta
    proj_surplus = ap._project_capped_simplex_weights(
        {
            "crisis_cta": 0.05,
            "hlp_savings_reserve": 0.45,
            "stat_arb_paper": 0.35,
            "tier0_lending_reserve": 0.25,
        },
        caps={"crisis_cta": 0.05, "stat_arb_paper": 0.35},
        floors={"hlp_savings_reserve": 0.45},
        fixed_keys={"hlp_savings_reserve"},
    )
    assert sum(proj_surplus.values()) == pytest.approx(1.0, abs=1e-4)
    assert proj_surplus["hlp_savings_reserve"] == pytest.approx(0.45, abs=1e-4)
    assert proj_surplus["crisis_cta"] <= 0.05 + 1e-9


def test_idle_sleeve_sweep_respects_target_hlp_reserve_weight() -> None:
    cfg = ap.AutopilotConfig(
        target_reserve_weight=0.19,
        min_tier0_reserve_weight=0.10,
        target_hlp_reserve_weight=0.0,
        max_hlp_reserve_weight=0.05,
        unhedged_hlp_reserve_cap=0.05,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        idle_sleeve_sweep_fraction=0.95,
        idle_sleeve_max_deployed_frac=1.0,
        sweep_all_idle_cash=True,
        max_idle_reserve_weight=0.80,
    )
    sleeves = _base_sleeves()
    sleeves["spot_perp_paper"]["deployed_frac"] = 0.0
    sleeves["stat_arb_paper"]["deployed_frac"] = 0.0
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert w["hlp_savings_reserve"] <= cfg.target_hlp_reserve_weight + 1e-4
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-4)


def test_daily_hlp_inflow_cap_limits_24h_deposits_and_preserves_lockup(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    state_dir.mkdir(parents=True)
    # Seed state with an existing locked HLP tranche 12h ago (4% of $250k = $10,000)
    t0_ms = 1_770_000_000_000
    t_recent_ms = t0_ms - 12 * 3_600_000
    seed_state = {
        "starting_capital_usd": 250_000.0,
        "gross_equity_usd": 250_000.0,
        "net_equity_usd": 250_000.0,
        "hwm_net_equity_usd": 250_000.0,
        "last_tick_ms": t0_ms - 25 * 3_600_000,
        "last_rebalance_ms": t0_ms - 100 * 3_600_000,
        "hlp_last_deposit_ts_ms": t_recent_ms,
        "hlp_tranches": [{"ts_ms": t_recent_ms, "amount_usd": 10_000.0}],
        "sleeve_allocations_usd": {
            "tier0_lending_reserve": 140_000.0,
            "hlp_savings_reserve": 10_000.0,
            "spot_perp_paper": 50_000.0,
            "stat_arb_paper": 50_000.0,
        },
        "actual_weights": {
            "tier0_lending_reserve": 0.56,
            "hlp_savings_reserve": 0.04,
            "spot_perp_paper": 0.20,
            "stat_arb_paper": 0.20,
        },
        "last_sleeve_equities": {},
        "cta_state": {"weights": {}, "last_closes": {}},
    }
    (state_dir / "state.json").write_text(json.dumps(seed_state), encoding="utf-8")
    (data_root / "hl_onchain_events").mkdir(parents=True)
    (data_root / "hl_onchain_events" / "latest_snapshot.json").write_text(
        json.dumps({"hlp_apr_pct": 15.0}), encoding="utf-8"
    )
    (data_root / "hl_hyperevm_defi").mkdir(parents=True)
    (data_root / "hl_hyperevm_defi" / "snapshot.json").write_text(
        json.dumps({"tier0_lending_apr_pct": 5.0}), encoding="utf-8"
    )

    # Cap 24h rolling HLP inflow at 6% NAV: 4% was deposited 12h ago, so at most +2% new deposit allowed (<= 6% total)
    cfg = ap.AutopilotConfig(
        target_reserve_weight=0.25,
        target_hlp_reserve_weight=0.19,
        max_hlp_reserve_weight=0.20,
        unhedged_hlp_reserve_cap=0.20,
        max_daily_hlp_inflow_weight=0.06,
        min_rebalance_interval_hours=24.0,
        rebalance_deadband_pct=1.0,
        min_tick_spacing_min=1.0,
    )
    res = ap.run_autopilot_tick(
        None,
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0_ms,
        daily_closes={"BTC": [100_000.0] * 45},
    )
    new_hlp_w = res["state"]["actual_weights"]["hlp_savings_reserve"]
    assert new_hlp_w >= 0.04 - 1e-4  # never forces redemption of locked tranche
    assert new_hlp_w <= 0.06 + 1e-4  # 4% existing + 2% max remaining 24h inflow


def test_cta_regime_gate_alt_long_disable_and_spot_perp_negative_alpha() -> None:
    sleeves = _base_sleeves(sp_closed=6, sp_funding=10.0, sp_basis=-5.0, sp_costs=12.0)

    # 1. BTC uptrend (close > 20d EMA) + low DVOL (55 <= 75) -> CTA gated to 0.0
    btc_uptrend = [100.0 + i * 1.5 for i in range(30)]
    cfg_gate = ap.AutopilotConfig(
        enable_cta_regime_gate=True,
        cta_regime_min_btc_dvol=75.0,
        cta_regime_ema_days=20,
        exclude_negative_active_alpha_spot_perp=True,
    )
    w_gated = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=True,
        cfg=cfg_gate,
        btc_dvol=55.0,
        daily_closes={"BTC": btc_uptrend},
    )
    assert w_gated["crisis_cta"] == pytest.approx(0.0)
    assert w_gated["spot_perp_paper"] == pytest.approx(0.0)
    assert sum(w_gated.values()) == pytest.approx(1.0, abs=1e-4)

    # 2. High DVOL (82 > 75) activates CTA even in uptrend; positive spot_perp stays allocated
    sleeves_pos = _base_sleeves(sp_closed=6, sp_funding=30.0, sp_basis=2.0, sp_costs=10.0)
    w_active = ap.compute_autopilot_target_weights(
        sleeves_pos,
        cta_active=True,
        cfg=cfg_gate,
        btc_dvol=82.0,
        daily_closes={"BTC": btc_uptrend},
    )
    assert w_active["crisis_cta"] == pytest.approx(cfg_gate.max_directional_weight)
    assert w_active["spot_perp_paper"] > 0.0

    # 3. BTC close < 20d EMA also activates CTA even when DVOL is low
    btc_downtrend = [140.0] * 25 + [90.0]
    w_ema = ap.compute_autopilot_target_weights(
        sleeves_pos,
        cta_active=True,
        cfg=cfg_gate,
        btc_dvol=50.0,
        daily_closes={"BTC": btc_downtrend},
    )
    assert w_ema["crisis_cta"] == pytest.approx(cfg_gate.max_directional_weight)

    # 4. cta_disable_alt_longs clamps alt longs <= 0 while keeping BTC long & alt shorts
    closes_mix = {
        "BTC": [100.0 + i * 1.2 for i in range(45)],
        "DOGE": [1.0 + i * 0.02 for i in range(45)],
        "LINK": [10.0 + i * 0.2 for i in range(45)],
        "SOL": [200.0 - i * 2.0 for i in range(45)],
        "AVAX": [50.0 - i * 0.5 for i in range(45)],
    }
    cta_out = ap.compute_crisis_cta_weights(
        closes_mix,
        cfg=ap.AutopilotConfig(cta_disable_alt_longs=True),
    )
    assert cta_out["weights"]["BTC"] > 0.0
    assert cta_out["weights"].get("DOGE", 0.0) <= 0.0
    assert cta_out["weights"].get("LINK", 0.0) <= 0.0
    assert cta_out["weights"]["AVAX"] < 0.0  # alt shorts remain allowed


def test_master_treasury_sweep_parity_7_pools_and_cross_chain_top3(tmp_path: Path) -> None:
    ys_dir = tmp_path / "hl_hyperevm_yield_stack"
    ys_dir.mkdir(parents=True)
    snap = {
        "inputs": {
            "morpho_feusd_apy_pct": 5.0,
            "morpho_feusd_tvl_usd": 2_000_000.0,
            "hyperlend_usdc_apy_pct": 18.0,  # filtered out by high utilization
            "hyperlend_usdc_tvl_usd": 5_000_000.0,
            "hyperlend_usdc_utilization_pct": 95.0,
            "felix_feusd_stability_apy_pct": 11.0,
            "felix_feusd_stability_tvl_usd": 3_000_000.0,
            "hyperliquid_earn_usdc_apy_pct": 8.0,
            "hyperliquid_earn_usdc_tvl_usd": 4_000_000.0,
            "arb_morpho_gtusdgp_apy_pct": 9.0,
            "arb_morpho_gtusdgp_tvl_usd": 6_000_000.0,
            "eth_fluid_lite_usdc_apy_pct": 7.0,
            "eth_fluid_lite_usdc_tvl_usd": 10_000_000.0,
        },
        "strategies": [
            {
                "name": "Safe Stack",
                "rate_type": "Floating",
                "allocatable": True,
                "net_deposit_apr_pct": 12.5,
                "liq_buffer_pct": 35.0,
            }
        ],
    }
    (ys_dir / "snapshot.json").write_text(json.dumps(snap), encoding="utf-8")

    # Top-3 average excluding strategy vault eth_fluid_lite_usdc: [hevm_best=11.0, arb=9.0] = 10.0
    expected_t0 = (11.0 + 9.0) / 2.0
    t0_pb, _, _ = pb.resolve_live_reserve_benchmark_apr(tmp_path, default_tier0_apr_pct=3.0)
    sp_t0, sp_ys, _ = sp._load_yield_benchmarks(tmp_path, sp.SpotPerpPaperConfig(tier0_lending_apr_pct=3.0))
    sleeves = ap.collect_desk_sleeve_metrics(tmp_path, default_tier0_lending_apr_pct=3.0)

    assert t0_pb == pytest.approx(expected_t0)
    assert sp_t0 == pytest.approx(expected_t0)
    assert sleeves["tier0_lending_reserve"]["apr_pct"] == pytest.approx(expected_t0)
    assert sp_ys == pytest.approx(12.5)


def test_cta_regime_gate_reads_snapshot_btc_dvol_when_arg_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When enable_cta_regime_gate=True and btc_dvol=None, run_autopilot_tick loads btc_dvol from MM/XS snapshots."""
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    (data_root / "hl_mm_paper_queue").mkdir(parents=True, exist_ok=True)
    (data_root / "hl_mm_paper_queue" / "summary.json").write_text(json.dumps({"btc_dvol": 82.0, "observed_at_ms": 1_799_999_000_000}), encoding="utf-8")
    patch_autopilot(
        monkeypatch,
        "collect_desk_sleeve_metrics",
        lambda *_a, **_kw: {
            "tier0_lending_reserve": {"active": True, "apr_pct": 6.8, "deployed_frac": 1.0, "returns": []},
        },
    )
    patch_autopilot(
        monkeypatch,
        "compute_crisis_cta_weights",
        lambda *_a, **_kw: {"weights": {"BTC": 0.5}, "assets": {"BTC": {"last_close": 114.5, "mark_px": 114.5}}, "turnover": 0.0, "gross_leverage": 0.5, "net_exposure": 0.5, "carry_tilt_active": False, "vol_regime": "normal"},
    )
    cfg = ap.AutopilotConfig(
        enable_cta_regime_gate=True,
        cta_regime_min_btc_dvol=75.0,
        cta_tsmom_horizons=(5, 10),
        max_directional_weight=0.05,
        target_hlp_reserve_weight=0.0,
        max_hlp_reserve_weight=0.05,
        unhedged_hlp_reserve_cap=0.05,
        min_tick_spacing_min=0.0,
    )
    # BTC is above 20d EMA (trending up), so CTA activates ONLY if snapshot btc_dvol=82.0 > 75.0 is loaded
    closes = {"BTC": [100.0 + i * 0.5 for i in range(30)], "ETH": [100.0 + i * 0.5 for i in range(30)]}
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=1_800_000_000_000,
        daily_closes=closes,
        btc_dvol=None,
    )
    assert res["state"]["target_weights"]["crisis_cta"] > 0.0


def test_collect_desk_sleeve_metrics_reads_spot_perp_closed_positions_count(tmp_path: Path) -> None:
    """collect_desk_sleeve_metrics must read hl_spot_perp_paper's closed_positions_count key."""
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    sp_state = {
        "equity_usd": 100_000.0,
        "starting_capital_usd": 100_000.0,
        "positions": {},
        "closed_positions_count": 7,
        "cum_funding_usd": 120.0,
        "cum_costs_usd": 15.0,
    }
    (sp_dir / "state.json").write_text(json.dumps(sp_state), encoding="utf-8")

    sleeves = ap.collect_desk_sleeve_metrics(tmp_path, default_tier0_lending_apr_pct=3.0)
    assert sleeves["spot_perp_paper"]["closed_pairs_count"] == 7

