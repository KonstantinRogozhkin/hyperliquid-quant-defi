from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_analytics_risk as risk
from hl_quant import hl_autopilot as ap
from hl_quant import hl_portfolio_netting as netting


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _flat_closes(px: float = 100.0, n: int = 60) -> dict[str, list[float]]:
    return {c: [px] * n for c in ("BTC", "ETH", "SOL", "HYPE", "PAXG")}


def _bear_closes(n: int = 60) -> dict[str, list[float]]:
    down = [100.0 * (0.985 ** i) for i in range(n)]
    return {"BTC": down, "ETH": down, "SOL": down, "HYPE": down, "PAXG": [100.0] * n}


def _seed_base_sleeves(data_root: Path) -> None:
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "hlp_reserve_usd": 0.0,
            "free_cash_usd": 0.0,
            "positions": {
                "ETH": {
                    "base_symbol": "ETH",
                    "direction": "forward",
                    "perp_notional_usd": 50_000.0,
                    "spot_notional_usd": 50_000.0,
                    "live_spread_apr_pct": 14.0,
                }
            },
        },
    )
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 102_000.0,
            "free_cash_usd": 20_000.0,
            "positions": {
                "BTC_ETH": {
                    "coin_a": "BTC",
                    "coin_b": "ETH",
                    "sign_a": 1.0,
                    "notional_a_usd": 40_000.0,
                    "notional_b_usd": 40_000.0,
                }
            },
            "risk_telemetry": {"swept_treasury_usd": 20_000.0, "idle_cash_usd": 0.0},
        },
    )


def test_lever1_asymmetric_cooldown_allows_reserve_to_alpha_but_blocks_active_ping_pong(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    _seed_base_sleeves(data_root)
    t0 = 1_796_200_000_000

    # 1. Pure reserve -> alpha deployment at +5h (past 4h reserve->alpha cooldown, inside 72h active<->active)
    state_r2a = data_root / "hl_autopilot_r2a"
    _write_json(
        state_r2a / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "last_rebalance_ts_ms": t0,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 25_000.0,
                "stat_arb_paper": 25_000.0,
                "tier0_lending_reserve": 200_000.0,
            },
            "actual_weights": {
                "spot_perp_paper": 0.10,
                "stat_arb_paper": 0.10,
                "tier0_lending_reserve": 0.80,
            },
            "target_weights": {
                "spot_perp_paper": 0.10,
                "stat_arb_paper": 0.25,
                "tier0_lending_reserve": 0.65,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        min_rebalance_interval_hours=72.0,
        reserve_to_alpha_cooldown_hours=4.0,
        reserve_to_alpha_deadband_pct=3.0,
        rebalance_deadband_pct=8.0,
        min_stat_arb_weight=0.25,
        target_weight_ewma_alpha=1.0,
        min_rebalance_gain_to_cost_ratio=0.0,
        min_tick_spacing_min=0.0,
    )
    r_r2a = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_r2a,
        cfg=cfg,
        now_ms=t0 + 5 * 3_600_000,
        daily_closes=_flat_closes(),
    )
    assert r_r2a["state"]["risk_telemetry"]["rebalanced_this_tick"] is True

    # 2. Active <-> active ping-pong (spot_perp decreasing while stat_arb increases) at +12h -> blocked by 72h cooldown
    state_ping = data_root / "hl_autopilot_ping"
    _write_json(
        state_ping / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "last_rebalance_ts_ms": t0,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 95_000.0,
                "stat_arb_paper": 55_000.0,
                "tier0_lending_reserve": 100_000.0,
            },
            "actual_weights": {
                "spot_perp_paper": 0.38,
                "stat_arb_paper": 0.22,
                "tier0_lending_reserve": 0.40,
            },
            "target_weights": {
                "spot_perp_paper": 0.38,
                "stat_arb_paper": 0.22,
                "tier0_lending_reserve": 0.40,
            },
            "cta_state": {},
        },
    )
    cfg_ping = ap.AutopilotConfig(
        min_rebalance_interval_hours=72.0,
        reserve_to_alpha_cooldown_hours=4.0,
        reserve_to_alpha_deadband_pct=3.0,
        rebalance_deadband_pct=8.0,
        min_stat_arb_weight=0.38,
        min_tier0_reserve_weight=0.25,
        target_weight_ewma_alpha=1.0,
        min_rebalance_gain_to_cost_ratio=0.0,
        min_tick_spacing_min=0.0,
    )
    r_ping = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_ping,
        cfg=cfg_ping,
        now_ms=t0 + 12 * 3_600_000,
        daily_closes=_flat_closes(),
    )
    assert r_ping["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r_ping["state"]["risk_telemetry"]["rebalance_skip_reason"] == "cooldown_active"
    wc = r_ping["state"]["weight_constraints_active"]
    assert any(w["clamp_reason"] == "cooldown_active" for w in wc)


def test_lever1_payback_formula_mismatch_fixed_for_cex_dex_and_hip3(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    for sid, folder in (("cex_dex_paper", "hl_cex_dex_paper"), ("hip3_paper", "hl_hip3_paper")):
        _write_json(
            data_root / folder / "state.json",
            {
                "equity_usd": 100_040.0,
                "starting_capital_usd": 100_000.0,
                "cum_funding_usd": -5.0,
                "cum_basis_mtm_usd": 65.0,
                "cum_costs_usd": 20.0,
                "closed_pairs_count": 4,
                "payback_achieved_count": 3,
            },
        )
        rd, _ = risk.compute_strategy_readiness_and_capacity(
            data_root,
            {"id": sid, "equity_usd": 100_040.0, "days_tracked": 7, "sharpe_net": 1.4, "max_dd_net_pct": 0.5},
        )
        assert rd["axes"]["payback"] > 0.0
        assert rd["axes_explain"]["payback"]["formula"] == "funding_plus_basis_mtm_over_costs"
        assert "payback_formula_mismatch" not in rd["binding_constraints"]


def test_lever1_crisis_cta_preserves_4_5_pct_floor_and_squeeze_guard(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _seed_base_sleeves(data_root)
    t0 = 1_796_200_000_000
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 100_000.0,
                "stat_arb_paper": 84_375.0,
                "tier0_lending_reserve": 62_500.0,
                "crisis_cta": 3_125.0,
            },
            "actual_weights": {
                "spot_perp_paper": 0.40,
                "stat_arb_paper": 0.3375,
                "tier0_lending_reserve": 0.25,
                "crisis_cta": 0.0125,
            },
            "target_weights": {
                "spot_perp_paper": 0.40,
                "stat_arb_paper": 0.3375,
                "tier0_lending_reserve": 0.25,
                "crisis_cta": 0.0125,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        target_weight_ewma_alpha=0.3,
        min_tier0_reserve_weight=0.25,
        min_crisis_cta_floor_weight=0.04,
        max_directional_weight=0.05,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 4 * 3_600_000,
        daily_closes=_bear_closes(),
    )
    cta_w = res["state"]["target_weights"]["crisis_cta"]
    assert 0.04 <= cta_w <= 0.05

    # Verify -3.0sigma squeeze guard remains intact
    crash = [100.0] * 40 + [100.0 * (0.94 ** i) for i in range(1, 21)]
    cta_sq = ap.compute_crisis_cta_weights(
        {"BTC": crash},
        cfg=cfg,
        funding_apr_by_coin={"BTC": -35.0},
    )
    assert cta_sq["assets"]["BTC"]["squeeze_guard_active"] is True
    assert abs(cta_sq["weights"]["BTC"]) <= cfg.cta_max_asset_weight * (1.0 - cfg.cta_squeeze_short_haircut) + 1e-6


def test_lever2_treasury_defaults_and_hlp_yield_stack_allocation(tmp_path: Path) -> None:
    cfg = ap.AutopilotConfig(
        min_reserve_weight=0.25,
        min_tier0_reserve_weight=0.25,
        max_hlp_reserve_weight=0.40,
        target_hlp_reserve_weight=0.35,
        max_yield_stack_weight=0.20,
    )
    assert cfg.max_hlp_reserve_weight == pytest.approx(0.40)
    assert cfg.target_hlp_reserve_weight == pytest.approx(0.35)
    assert cfg.min_tier0_reserve_weight == pytest.approx(0.25)
    assert cfg.max_yield_stack_weight == pytest.approx(0.20)

    data_root = tmp_path / "paper"
    _write_json(data_root / "hl_hlp_hedge" / "snapshot.json", {"hlp_net_directional_pct": 1.2})
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "yield_stack_healthy": True,
            "blended_apr_pct": 11.5,
            "inputs": {"hlp_apr_pct": 12.5, "morpho_feusd_apy_pct": 5.5},
        },
    )
    sleeves = {
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.5, "yield_stack_healthy": True, "yield_stack_apr_pct": 11.5},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.5},
        "spot_perp_paper": {"active": True, "equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "positions_count": 1, "deployed_frac": 1.0},
    }
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert w["tier0_lending_reserve"] >= 0.25 - 1e-4
    assert w["hlp_savings_reserve"] <= 0.40 + 1e-4
    assert w["hlp_savings_reserve"] >= 0.15
    assert w.get("hyperevm_yield_stack", 0.0) <= 0.20 + 1e-4
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-3)


def test_lever7_ewma_deadband_payback_gate_and_cross_sleeve_netting(tmp_path: Path) -> None:
    cfg_default = ap.AutopilotConfig(
        target_weight_ewma_alpha=0.3,
        rebalance_deadband_pct=8.0,
        rebalance_l1_deadband_pct=10.0,
        min_rebalance_gain_to_cost_ratio=3.0,
        rebalance_gain_horizon_days=7.0,
    )
    assert cfg_default.target_weight_ewma_alpha == pytest.approx(0.3)
    assert cfg_default.rebalance_deadband_pct == pytest.approx(8.0)
    assert cfg_default.min_rebalance_gain_to_cost_ratio == pytest.approx(3.0)
    assert cfg_default.rebalance_gain_horizon_days == pytest.approx(7.0)

    # Payback gate blocks active<->active churn when 7d uplift < 3.0 * cost
    data_root = tmp_path / "paper"
    _seed_base_sleeves(data_root)
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 102_000.0,
            "free_cash_usd": 20_000.0,
            "positions": {
                "BTC_ETH": {
                    "coin_a": "BTC",
                    "coin_b": "ETH",
                    "sign_a": -1.0,
                    "notional_a_usd": 40_000.0,
                    "notional_b_usd": 40_000.0,
                }
            },
            "risk_telemetry": {"swept_treasury_usd": 20_000.0, "idle_cash_usd": 0.0},
        },
    )
    state_dir = data_root / "hl_autopilot"
    t0 = 1_796_200_000_000
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 100_000.0,
                "stat_arb_paper": 77_500.0,
                "tier0_lending_reserve": 62_500.0,
                "crisis_cta": 10_000.0,
            },
            "actual_weights": {
                "spot_perp_paper": 0.40,
                "stat_arb_paper": 0.31,
                "tier0_lending_reserve": 0.25,
                "crisis_cta": 0.04,
            },
            "target_weights": {
                "spot_perp_paper": 0.25,
                "stat_arb_paper": 0.46,
                "tier0_lending_reserve": 0.25,
                "crisis_cta": 0.04,
            },
            "cta_state": {"weights": {"ETH": 0.5}},
        },
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=ap.AutopilotConfig(
            min_rebalance_interval_hours=1.0,
            rebalance_deadband_pct=8.0,
            min_rebalance_gain_to_cost_ratio=3.0,
            rebalance_gain_horizon_days=7.0,
            rebalance_cost_bps=25.0,
            min_stat_arb_weight=0.45,
            max_single_sleeve_weight=0.50,
            max_hlp_reserve_weight=0.40,
            target_hlp_reserve_weight=0.35,
            min_tier0_reserve_weight=0.25,
            min_reserve_weight=0.25,
            target_weight_ewma_alpha=1.0,
            min_tick_spacing_min=0.0,
        ),
        now_ms=t0 + 4 * 3_600_000,
        daily_closes=_flat_closes(),
    )
    rt = res["state"]["risk_telemetry"]
    assert rt["rebalanced_this_tick"] is False
    assert rt["rebalance_skip_reason"] == "payback_hurdle_failed"

    # Cross-sleeve master netting populates net_delta_vector, netting_efficiency_pct, matched_internal_volume_usd
    assert rt["netting_efficiency_pct"] > 0.0
    assert rt["matched_internal_volume_usd"] > 0.0
    assert isinstance(rt["net_delta_vector"], dict)
    snap = json.loads((state_dir / "netting_snapshot.json").read_text(encoding="utf-8"))
    assert snap["matched_internal_volume_usd"] > 0.0
    assert "ETH" in snap["net_delta_vector"]

    # Direct netting unit check
    pre = netting.compute_pretrade_net_deltas(
        {"spot_perp_paper": {"ETH": -10_000.0}, "crisis_cta": {"ETH": 4_000.0}},
        current_positions_by_coin={"ETH": 0.0},
    )
    assert pre["net_targets_by_coin"]["ETH"] == pytest.approx(-6_000.0)
    assert pre["netted_offset_usd"] == pytest.approx(8_000.0)


def test_lever8_micro_alpha_capped_at_5pct_until_100_trades_and_positive_ex_outlier_sharpe() -> None:
    base_sleeves: dict[str, dict[str, Any]] = {
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.5},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
        "stat_arb_paper": {"active": True, "equity_usd": 101_000.0, "starting_capital_usd": 100_000.0, "positions_count": 1, "deployed_frac": 1.0},
        "micro_alpha_paper": {
            "active": True,
            "equity_usd": 25_200.0,
            "starting_capital_usd": 25_000.0,
            "positions_count": 0,
            "deployed_frac": 0.0,
            "closed_trades": 42,
            "ex_outlier_sharpe": 1.2,
            "days_tracked": 20,
        },
    }
    # Even with legacy scheduler-like 14% floor / 16% cap, unproven micro_alpha (<100 trades) stays <= 5% when cap is enabled
    cfg = ap.AutopilotConfig(
        min_micro_alpha_weight=0.14,
        micro_alpha_pre_gate_cap_weight=0.16,
        micro_alpha_post_gate_target_weight=0.16,
        micro_alpha_post_gate_cap_weight=0.18,
        micro_alpha_unproven_cap_weight=0.05,
    )
    w_lt100 = ap.compute_autopilot_target_weights(base_sleeves, cta_active=False, cfg=cfg)
    assert w_lt100["micro_alpha_paper"] <= 0.05 + 1e-6

    # >=100 trades but negative/zero ex-outlier Sharpe -> still capped <= 5%
    bad_sharpe_sleeves = {
        **base_sleeves,
        "micro_alpha_paper": {
            **base_sleeves["micro_alpha_paper"],
            "closed_trades": 120,
            "ex_outlier_sharpe": 0.1,
        },
    }
    w_bad_sh = ap.compute_autopilot_target_weights(bad_sharpe_sleeves, cta_active=False, cfg=cfg)
    assert w_bad_sh["micro_alpha_paper"] <= 0.05 + 1e-6

    # >=100 trades AND positive ex-outlier Sharpe -> allowed above 5%
    proven_sleeves = {
        **base_sleeves,
        "micro_alpha_paper": {
            **base_sleeves["micro_alpha_paper"],
            "closed_trades": 120,
            "ex_outlier_sharpe": 1.1,
        },
    }
    w_proven = ap.compute_autopilot_target_weights(proven_sleeves, cta_active=False, cfg=cfg)
    assert w_proven["micro_alpha_paper"] > 0.05


def test_scheduler_wires_all_9_lever_production_flags(tmp_path: Path) -> None:
    from hl_quant.scheduler import build_job_specs

    jobs = {j.name: j for j in build_job_specs()}
    ap_cmd = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)
    cx_cmd = jobs["cex_dex_paper"].build_command(Path("/app"), tmp_path, False)
    hp_cmd = jobs["hip3_paper"].build_command(Path("/app"), tmp_path, False)
    br_cmd = jobs["boros_paper"].build_command(Path("/app"), tmp_path, False)
    sa_cmd = jobs["stat_arb_paper"].build_command(Path("/app"), tmp_path, False)
    ma_cmd = jobs["micro_alpha_paper"].build_command(Path("/app"), tmp_path, False)

    assert "--target-hlp-reserve-weight" in ap_cmd and "0.08" in ap_cmd
    assert "--max-hlp-reserve-weight" in ap_cmd and "0.15" in ap_cmd
    assert "--max-yield-stack-weight" in ap_cmd and ap_cmd[ap_cmd.index("--max-yield-stack-weight") + 1] == "0.50"
    assert "--reserve-to-alpha-cooldown-hours" in ap_cmd and "4.0" in ap_cmd
    assert "--min-crisis-cta-floor-weight" in ap_cmd and "0.08" in ap_cmd
    assert "--micro-alpha-unproven-cap-weight" in ap_cmd and "0.0" in ap_cmd
    assert "--child-clip-usd" in cx_cmd and "2500" in cx_cmd
    assert "--allow-calendar-normalized-squeeze" in cx_cmd
    assert "--margin-buffer-share" in cx_cmd and "0.0075" in cx_cmd
    assert "--min-leg-oi-usd" in hp_cmd and "150000" in hp_cmd
    assert "--child-clip-usd" in hp_cmd and "2000" in hp_cmd
    assert "--max-leg-oi-share" in hp_cmd and "0.025" in hp_cmd
    assert "--max-payback-ttm-share" in br_cmd and "0.35" in br_cmd
    assert "--no-enable-hip3-growth-pairs" in sa_cmd
    assert "--target-risk-usd" in sa_cmd and "1900" in sa_cmd
    assert "--entry-z" in sa_cmd and "2.2" in sa_cmd
    assert "--allow-negative-funding" in sa_cmd
    assert "--per-leg-leverage" in sa_cmd and "3.0" in sa_cmd
    assert "--enable-vol-normalized-drift-filter" in sa_cmd
    assert "--no-enforce-readiness-caps" in ap_cmd
    assert "--perf-fee-hurdle-tier0" in ap_cmd
    assert "--reserve-to-alpha-gain-horizon-days" in ap_cmd and "14.0" in ap_cmd
    assert "--settlement-alo-rt-cost-bps" in ma_cmd and "3.0" in ma_cmd


def test_lever8_collect_desk_sleeve_metrics_propagates_sharpe_ex_outliers(tmp_path: Path) -> None:
    """collect_desk_sleeve_metrics propagates closed_trades_count & sharpe_ex_outliers from hl_micro_alpha_paper/state.json."""
    data_root = tmp_path / "paper"
    _seed_base_sleeves(data_root)
    _write_json(
        data_root / "hl_micro_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 26_000.0,
            "closed_trades_count": 120,
            "sharpe_ex_outliers": 0.1,
        },
    )
    sleeves = ap.collect_desk_sleeve_metrics(data_root)
    assert sleeves["micro_alpha_paper"]["closed_trades_count"] == 120
    assert sleeves["micro_alpha_paper"]["sharpe_ex_outliers"] == pytest.approx(0.1)

    cfg = ap.AutopilotConfig(
        min_micro_alpha_weight=0.14,
        micro_alpha_pre_gate_cap_weight=0.16,
        micro_alpha_post_gate_target_weight=0.16,
        micro_alpha_post_gate_cap_weight=0.18,
        micro_alpha_unproven_cap_weight=0.05,
    )
    w_bad = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert w_bad["micro_alpha_paper"] <= 0.05 + 1e-6

    _write_json(
        data_root / "hl_micro_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 26_000.0,
            "closed_trades_count": 120,
            "sharpe_ex_outliers": 1.2,
        },
    )
    sleeves_ok = ap.collect_desk_sleeve_metrics(data_root)
    w_ok = ap.compute_autopilot_target_weights(sleeves_ok, cta_active=False, cfg=cfg)
    assert w_ok["micro_alpha_paper"] > 0.05
