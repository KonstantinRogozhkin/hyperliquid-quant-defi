"""Integration tests for Smart Autopilot coordinator, Unified Portfolio tick, API summary, and Autopilot idle-floor release."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest
import yaml

from hl_quant import hl_autopilot as ap
from hl_quant.api.app import create_app
from hl_quant.common.config_loader import load_strategy_config
from hl_quant.domain.contracts import TargetIntent
from hl_quant.portfolio import (
    CapacityShortfallConfig,
    CounterfactualCalibratorConfig,
    CusumDecayConfig,
    EmpiricalBayesConfig,
    PortfolioOptimizerConfig,
    RegimeFeatures,
    SmartAutopilotConfig,
    map_strategy_to_sleeve_family,
    transform_intents_with_smart_autopilot,
)
from scripts.analytics import run_hl_unified_portfolio_tick as unified_cli

ROOT = Path(__file__).resolve().parents[1]


def _make_intent(
    strategy_id: str,
    symbol: str,
    signed_notional_usd: float,
    *,
    alpha_bps: float = 20.0,
    horizon_hours: float = 24.0,
) -> TargetIntent:
    side = "long" if signed_notional_usd >= 0.0 else "short"
    signed_alpha = abs(alpha_bps) if signed_notional_usd >= 0.0 else -abs(alpha_bps)
    return TargetIntent(
        strategy_id=strategy_id,
        symbol=symbol,
        side=side,
        alpha_bps=signed_alpha,
        horizon_hours=horizon_hours,
        risk_budget_usd=abs(signed_notional_usd),
        target_signed_notional_usd=signed_notional_usd,
        confidence=1.0,
        urgency="batch_hourly",
        max_slip_bps=8.0,
        ts_ms=1_796_700_000_000,
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


# =========================================================================== 1. Smart Coordinator Pure Integration


class TestSmartCoordinator:
    def test_calm_carry_vs_vol_shock_regimes_and_psd_cov_blending(self) -> None:
        assert map_strategy_to_sleeve_family("hl_spot_perp_paper") == "carry"
        assert map_strategy_to_sleeve_family("hl_xsec_alpha_paper") == "xs"
        assert map_strategy_to_sleeve_family("hl_stat_arb_paper") == "xs"
        assert map_strategy_to_sleeve_family("hl_micro_alpha_paper") == "mm"
        assert map_strategy_to_sleeve_family("crisis_cta") == "crisis_cta"
        assert map_strategy_to_sleeve_family("tier0_lending_reserve") == "yield_reserve"

        intents = [
            _make_intent("hl_spot_perp_paper", "ETH", 15_000.0, alpha_bps=25.0),
            _make_intent("hl_xsec_alpha_paper", "SOL", -12_000.0, alpha_bps=25.0),
            _make_intent("hl_micro_alpha_paper", "BTC", 10_000.0, alpha_bps=25.0),
            _make_intent("crisis_cta", "BTC", 8_000.0, alpha_bps=25.0),
        ]
        base_cov = np.array(
            [
                [0.04, 0.008, -0.004],
                [0.008, 0.09, 0.005],
                [-0.004, 0.005, 0.0225],
            ],
            dtype=float,
        )
        base_cov_snapshot = base_cov.copy()

        calm_feats = RegimeFeatures(
            btc_dvol=48.0,
            median_funding_apr_pct=18.0,
            funding_dispersion_apr_pct=16.0,
            cross_sectional_vol_pct=40.0,
            liquidation_impulse_z=0.0,
        )
        shock_feats = RegimeFeatures(
            btc_dvol=102.0,
            median_funding_apr_pct=-12.0,
            funding_dispersion_apr_pct=26.0,
            cross_sectional_vol_pct=90.0,
            liquidation_impulse_z=3.4,
        )

        calm_intents, calm_cov, calm_eval = transform_intents_with_smart_autopilot(
            intents,
            regime_features=calm_feats,
            base_cov=base_cov,
        )
        shock_intents, shock_cov, shock_eval = transform_intents_with_smart_autopilot(
            intents,
            regime_features=shock_feats,
            base_cov=base_cov,
        )

        # Caller inputs must never be mutated
        assert np.array_equal(base_cov, base_cov_snapshot)
        assert intents[0].alpha_bps == 25.0
        assert intents[1].alpha_bps == -25.0

        assert calm_eval.regime.dominant_regime == "calm_positive_carry"
        assert shock_eval.regime.dominant_regime == "vol_shock_deleveraging"
        assert shock_eval.regime.cov_stress_multiplier > calm_eval.regime.cov_stress_multiplier

        # Carry and XS alphas shrink under vol shock; MM and Crisis-CTA rise
        assert abs(shock_intents[0].alpha_bps) < abs(calm_intents[0].alpha_bps)
        assert abs(shock_intents[1].alpha_bps) < abs(calm_intents[1].alpha_bps)
        assert abs(shock_intents[2].alpha_bps) > abs(calm_intents[2].alpha_bps)
        assert abs(shock_intents[3].alpha_bps) > abs(calm_intents[3].alpha_bps)
        # Signs preserved
        assert shock_intents[1].alpha_bps < 0.0

        assert calm_cov is not None and shock_cov is not None
        assert np.allclose(shock_cov, shock_cov.T, atol=1e-12)
        assert float(np.min(np.linalg.eigvalsh(shock_cov))) >= -1e-12
        assert np.all(np.diag(shock_cov) > np.diag(calm_cov))

    def test_cusum_quarantine_shortfall_rosm_idle_release_and_counterfactual(self) -> None:
        cfg = SmartAutopilotConfig(
            empirical_bayes=EmpiricalBayesConfig(prior_sharpe=0.6, prior_strength_n_eff=20.0),
            cusum=CusumDecayConfig(
                reference_drift_k=0.25,
                warn_threshold_h=2.5,
                quarantine_threshold_h=4.5,
                warn_cap_scale=0.50,
                quarantine_cap_scale=0.10,
                min_observations=8,
            ),
            capacity_shortfall=CapacityShortfallConfig(
                isolated_margin_multiplier=2.0,
                shortfall_haircut_weight=1.0,
                max_shortfall_haircut_bps=50.0,
                idle_floor_release_threshold_deployed_frac=0.05,
                min_retained_floor_frac=0.15,
            ),
            counterfactual=CounterfactualCalibratorConfig(min_window_periods=7),
            idle_collateral_apr_pct=6.0,
            default_leverage=3.0,
            enable_regime_blending=False,
        )

        intents = [
            _make_intent("hl_stat_arb_paper", "ETH", 20_000.0, alpha_bps=30.0),
            _make_intent("hl_spot_perp_paper", "BTC", 10_000.0, alpha_bps=20.0),
            _make_intent("hl_hip3_paper", "xyz:NVDA", 10_000.0, alpha_bps=20.0),
            _make_intent("hl_xsec_alpha_paper", "SOL", 10_000.0, alpha_bps=20.0),
        ]
        sleeve_metrics = {
            # Severe CUSUM decay -> quarantine (budget_scale = 0.10)
            "hl_stat_arb_paper": {
                "raw_sharpe": 0.6,
                "n_eff_trades": 20.0,
                "standardized_returns": [-1.2] * 10,
            },
            # Moderate CUSUM decay -> warn (9 * 0.35 = 3.15 in [2.5, 4.5))
            "hl_xsec_alpha_paper": {
                "raw_sharpe": 0.6,
                "n_eff_trades": 20.0,
                "standardized_returns": [-0.60] * 9,
            },
            # Healthy mature sleeves at prior Sharpe -> EB scale = 1.0, CUSUM scale = 1.0
            "hl_spot_perp_paper": {
                "raw_sharpe": 0.6,
                "n_eff_trades": 40.0,
                "standardized_returns": [0.3] * 10,
            },
            "hl_hip3_paper": {
                "raw_sharpe": 0.6,
                "n_eff_trades": 40.0,
                "standardized_returns": [0.3] * 10,
            },
        }
        shortfall_map = {"hl_spot_perp_paper": 5.0}
        cf_series = {
            "active_net_returns_bps": [0.5] * 8,
            "no_trade_returns_bps": [3.0] * 8,
            "equal_weight_returns_bps": [2.0] * 8,
            "tier0_hlp_returns_bps": [1.5] * 8,
        }

        adj, cov_out, ev = transform_intents_with_smart_autopilot(
            intents,
            base_cov=None,
            sleeve_metrics=sleeve_metrics,
            shortfall_bps_by_sleeve=shortfall_map,
            base_floors={"hl_stat_arb_paper": 0.18, "hl_spot_perp_paper": 0.20},
            deployed_frac_by_sleeve={"hl_stat_arb_paper": 0.0, "hl_spot_perp_paper": 0.80},
            open_positions_by_sleeve={"hl_stat_arb_paper": 0, "hl_spot_perp_paper": 3},
            counterfactual_series=cf_series,
            current_gamma=1.0,
            current_deadband_pct=8.0,
            isolated_coins=frozenset({"SOL"}),
            config=cfg,
        )

        assert cov_out is None
        assert ev.quarantined_sleeves == ["hl_stat_arb_paper"]
        assert ev.warn_sleeves == ["hl_xsec_alpha_paper"]

        # 1. CUSUM quarantine compresses risk_budget_usd & target_signed_notional_usd by 0.10
        assert adj[0].risk_budget_usd == pytest.approx(2_000.0, abs=1e-6)
        assert adj[0].target_signed_notional_usd == pytest.approx(2_000.0, abs=1e-6)
        assert adj[0].alpha_bps < 3.5

        # 2. Healthy sleeve keeps exact risk_budget_usd & notional; shortfall haircut of 5 bps applied
        assert adj[1].risk_budget_usd == pytest.approx(10_000.0, abs=1e-6)
        assert adj[1].target_signed_notional_usd == pytest.approx(10_000.0, abs=1e-6)
        assert ev.shortfall_haircut_bps_applied["hl_spot_perp_paper"] == pytest.approx(5.0, abs=1e-6)

        # 3. 2x RoSM isolated penalty counted for xyz:NVDA (colon) AND SOL (isolated_coins set)
        assert ev.rosm_isolated_penalty_applied_count == 2
        # Compare isolated xyz:NVDA hurdle vs cross-margin BTC (after removing 5 bps shortfall from BTC)
        cross_hurdle = 15.0 - adj[1].alpha_bps
        iso_hurdle = 20.0 - adj[2].alpha_bps
        assert cross_hurdle > 0.0
        assert math.isclose(iso_hurdle, 2.0 * cross_hurdle, rel_tol=1e-9)

        # 4. CUSUM warn sleeve compressed between quarantine_cap_scale and warn_cap_scale
        warn_scale = ev.cusum_decay["hl_xsec_alpha_paper"].budget_scale
        assert 0.10 < warn_scale < 0.50
        assert adj[3].risk_budget_usd == pytest.approx(10_000.0 * warn_scale, abs=1e-6)
        assert adj[3].target_signed_notional_usd == pytest.approx(10_000.0 * warn_scale, abs=1e-6)

        # 5. Idle-floor release freed 85% of empty 18% stat_arb floor
        assert ev.idle_floor_release["adjusted_floors"]["hl_stat_arb_paper"] == pytest.approx(0.18 * 0.15)
        assert ev.idle_floor_release["released_total_weight"] == pytest.approx(0.18 * 0.85)

        # 6. Counterfactual auto-gamma raised gamma from 1.0 -> 1.25
        assert ev.counterfactual.action == "increase_turnover_penalty"
        assert ev.counterfactual.recommended_tc_aversion_gamma == pytest.approx(1.25)

        # 7. Serialization contract
        d = ev.to_dict()
        for key in (
            "regime",
            "empirical_bayes",
            "cusum_decay",
            "quarantined_sleeves",
            "warn_sleeves",
            "idle_floor_release",
            "counterfactual",
            "shortfall_haircut_bps_applied",
            "rosm_isolated_penalty_applied_count",
        ):
            assert key in d


# =========================================================================== 2. Unified Portfolio Tick & API


def test_unified_portfolio_yaml_config_and_tick_persists_and_surfaces_in_v2_api(
    tmp_path: Path,
) -> None:
    yaml_doc = load_strategy_config("unified_portfolio")
    assert "smart_autopilot" in yaml_doc
    sa_cfg = SmartAutopilotConfig.from_mapping(yaml_doc["smart_autopilot"])
    assert sa_cfg.enable_regime_blending is True
    assert sa_cfg.capacity_shortfall.isolated_margin_multiplier == pytest.approx(2.0)

    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_700_000_000

    # Seed legacy strategy states & live regime/shortfall/counterfactual artifacts
    _write_json(
        data_root / "hl_xsec_alpha_paper" / "state.json",
        {
            "equity_usd": 80_000.0,
            "sharpe": 1.8,
            "closed_trades": 35,
            "deployed_frac": 0.65,
            "betas": {"ETH": 1.05, "SOL": 1.30, "BTC": 1.0},
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 18_000.0, "alpha_bps": 24.0, "btc_beta": 1.05},
                "SOL": {"coin": "SOL", "signed_notional_usd": -16_000.0, "alpha_bps": -22.0, "btc_beta": 1.30},
            },
        },
    )
    _write_json(
        data_root / "hl_hip3_paper" / "state.json",
        {
            "equity_usd": 30_000.0,
            "sharpe": 1.2,
            "closed_trades": 15,
            "deployed_frac": 0.50,
            "positions": {
                "NVDA": {
                    "long_symbol": "xyz:NVDA",
                    "short_symbol": "lighter:NVDA",
                    "long_notional_usd": 6_000.0,
                    "short_notional_usd": 6_000.0,
                }
            },
        },
    )
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 45_000.0,
            "sharpe": -0.5,
            "closed_trades": 25,
            "deployed_frac": 0.0,
            "positions_count": 0,
            "standardized_returns": [-1.1] * 10,
            "positions": {},
        },
    )
    _write_json(
        data_root / "hl_mm_paper_queue" / "state.json",
        {"btc_dvol": 96.0},
    )
    _write_json(
        data_root / "hl_liq_funding_alpha" / "snapshot.json",
        {"liquidation_impulse_z": 3.2},
    )
    _write_json(
        data_root / "hl_spot_perp_paper" / "snapshot.json",
        {
            "opportunities": [
                {"base_symbol": "BTC", "funding_apr_pct": -12.0},
                {"base_symbol": "ETH", "funding_apr_pct": -8.0},
                {"base_symbol": "SOL", "funding_apr_pct": 18.0},
            ]
        },
    )
    _write_json(
        data_root / "hl_autopilot" / "state.json",
        {"config": {"min_stat_arb_weight": 0.18}},
    )
    _write_json(
        data_root / "hl_reconciliation" / "latest.json",
        {"shortfall_bps_by_sleeve": {"hl_xsec_alpha_paper": 3.5}},
    )
    _write_json(
        data_root / "hl_counterfactual" / "latest.json",
        {
            "active_net_returns_bps": [0.2] * 8,
            "no_trade_returns_bps": [2.5] * 8,
            "equal_weight_returns_bps": [1.5] * 8,
            "tier0_hlp_returns_bps": [1.0] * 8,
        },
    )

    state = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=250_000.0,
        now_ms=now_ms,
        optimizer_cfg=PortfolioOptimizerConfig(
            max_coin_weight=0.15,
            max_gross_leverage=1.50,
            max_net_dollar_frac=0.02,
            max_net_beta=0.03,
            min_trade_notional_usd=25.0,
        ),
    )

    assert "smart_autopilot" in state
    sa = state["smart_autopilot"]
    assert sa["regime"]["dominant_regime"] == "vol_shock_deleveraging"
    assert sa["quarantined_sleeves"] == ["hl_stat_arb_paper"]
    assert sa["shortfall_haircut_bps_applied"]["hl_xsec_alpha_paper"] > 0.0
    assert sa["rosm_isolated_penalty_applied_count"] >= 1
    assert sa["idle_floor_release"]["released_total_weight"] == pytest.approx(0.18 * 0.85, abs=1e-6)
    assert sa["counterfactual"]["action"] == "increase_turnover_penalty"
    assert sa["counterfactual"]["recommended_tc_aversion_gamma"] == pytest.approx(1.25)

    # Verify /api/v1/v2/architecture surfaces compact smart_autopilot summary cleanly
    api_app = create_app(data_root=data_root, build_sha="smart-dev", warmup=False)
    client = TestClient(api_app)
    resp = client.get("/api/v1/v2/architecture")
    assert resp.status_code == 200
    up_block = resp.json()["unified_portfolio"]
    assert "smart_autopilot" in up_block
    sa_api = up_block["smart_autopilot"]
    assert set(sa_api.keys()) == {
        "dominant_regime",
        "probabilities",
        "cov_stress_multiplier",
        "quarantined_sleeves",
        "idle_floor_released_weight",
        "counterfactual_action",
        "recommended_tc_aversion_gamma",
    }
    assert sa_api["dominant_regime"] == "vol_shock_deleveraging"
    assert sa_api["cov_stress_multiplier"] > 1.8
    assert sa_api["quarantined_sleeves"] == ["hl_stat_arb_paper"]
    assert sa_api["idle_floor_released_weight"] == pytest.approx(0.18 * 0.85, abs=1e-6)
    assert sa_api["counterfactual_action"] == "increase_turnover_penalty"
    assert sa_api["recommended_tc_aversion_gamma"] == pytest.approx(1.25)


# =========================================================================== 3. Autopilot Dynamic Idle-Floor Release


def _build_autopilot_sleeves(*, stat_arb_positions: int, stat_arb_deployed: float) -> dict[str, dict[str, Any]]:
    return {
        "spot_perp_paper": {
            "active": True,
            "equity_usd": 102_000.0,
            "starting_capital_usd": 100_000.0,
            "deployed_frac": 0.85,
            "positions_count": 4,
            "trailing_dd_pct": 0.2,
            "apr_pct": 18.0,
            "returns": [],
        },
        "cross_dex_paper": {
            "active": True,
            "equity_usd": 101_500.0,
            "starting_capital_usd": 100_000.0,
            "deployed_frac": 0.70,
            "positions_count": 3,
            "trailing_dd_pct": 0.3,
            "apr_pct": 15.0,
            "returns": [],
        },
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "deployed_frac": stat_arb_deployed,
            "positions_count": stat_arb_positions,
            "trailing_dd_pct": 0.1,
            "apr_pct": 12.0,
            "returns": [],
        },
        "tier0_lending_reserve": {
            "active": True,
            "apr_pct": 5.2,
        },
        "hlp_savings_reserve": {
            "active": True,
            "apr_pct": 11.0,
        },
    }


def test_hl_autopilot_dynamic_idle_floor_release_frees_empty_stat_arb_and_preserves_default_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_AP_ENABLE_DYNAMIC_IDLE_FLOOR_RELEASE", raising=False)
    cfg = ap.AutopilotConfig(
        min_stat_arb_weight=0.18,
        stat_arb_pre_gate_cap_weight=0.18,
        stat_arb_post_gate_cap_weight=0.18,
        enable_go_live_gate_scaling=False,
        max_single_sleeve_weight=0.45,
        min_tier0_reserve_weight=0.10,
        target_reserve_weight=0.19,
    )
    sleeves_empty_sa = _build_autopilot_sleeves(stat_arb_positions=0, stat_arb_deployed=0.0)

    # 1. Default (disabled): stat_arb_paper keeps >= 18% floor
    telem_off: dict[str, Any] = {}
    w_default = ap.compute_autopilot_target_weights(
        sleeves_empty_sa,
        cta_active=False,
        cfg=cfg,
        idle_floor_release_telemetry_out=telem_off,
    )
    assert w_default["stat_arb_paper"] >= 0.18 - 1e-4
    assert sum(w_default.values()) == pytest.approx(1.0, abs=1e-4)
    assert telem_off["enabled"] is False
    assert telem_off["released_total_weight"] == 0.0

    # 2. Opt-in via explicit kwarg: empty stat_arb_paper releases 85% of 18% floor (retains ~2.7%)
    telem_on: dict[str, Any] = {}
    w_released = ap.compute_autopilot_target_weights(
        sleeves_empty_sa,
        cta_active=False,
        cfg=cfg,
        enable_dynamic_idle_floor_release=True,
        idle_floor_release_telemetry_out=telem_on,
    )
    assert w_released["stat_arb_paper"] == pytest.approx(0.18 * 0.15, abs=0.002)
    assert sum(w_released.values()) == pytest.approx(1.0, abs=1e-4)
    assert telem_on["enabled"] is True
    assert telem_on["released_by_sleeve"]["stat_arb_paper"] == pytest.approx(0.18 * 0.85, abs=1e-5)
    assert telem_on["reallocated_weight"] > 0.14
    # Active carry / yield-collateral absorbs the released slack
    active_plus_res_default = (
        w_default["spot_perp_paper"] + w_default["cross_dex_paper"] + w_default["tier0_lending_reserve"]
    )
    active_plus_res_released = (
        w_released["spot_perp_paper"] + w_released["cross_dex_paper"] + w_released["tier0_lending_reserve"]
    )
    assert active_plus_res_released > active_plus_res_default + 0.14

    # 3. Opt-in via env var HL_AP_ENABLE_DYNAMIC_IDLE_FLOOR_RELEASE=true
    monkeypatch.setenv("HL_AP_ENABLE_DYNAMIC_IDLE_FLOOR_RELEASE", "true")
    w_env = ap.compute_autopilot_target_weights(sleeves_empty_sa, cta_active=False, cfg=cfg)
    assert w_env == w_released

    # Explicit False overrides env var cleanly
    w_override_false = ap.compute_autopilot_target_weights(
        sleeves_empty_sa,
        cta_active=False,
        cfg=cfg,
        enable_dynamic_idle_floor_release=False,
    )
    assert w_override_false == w_default

    # 4. Active stat_arb_paper (positions_count > 0) retains full 18% floor even when enabled
    sleeves_active_sa = _build_autopilot_sleeves(stat_arb_positions=2, stat_arb_deployed=0.45)
    telem_active: dict[str, Any] = {}
    w_active = ap.compute_autopilot_target_weights(
        sleeves_active_sa,
        cta_active=False,
        cfg=cfg,
        enable_dynamic_idle_floor_release=True,
        idle_floor_release_telemetry_out=telem_active,
    )
    assert w_active["stat_arb_paper"] >= 0.18 - 1e-4
    assert telem_active["released_total_weight"] == 0.0


def test_run_autopilot_tick_records_dynamic_idle_floor_release_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_AP_ENABLE_DYNAMIC_IDLE_FLOOR_RELEASE", raising=False)
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_700_000_000

    # Minimal local paper sleeve states: active spot_perp + empty idle stat_arb
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 102_000.0,
            "starting_capital_usd": 100_000.0,
            "locked_capital_usd": 80_000.0,
            "positions": {
                "ETH": {"base_symbol": "ETH", "direction": "forward", "perp_notional_usd": 40_000.0, "funding_apr_pct": 18.0}
            },
        },
    )
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "locked_capital_usd": 0.0,
            "positions": {},
        },
    )

    cfg = ap.AutopilotConfig(
        min_stat_arb_weight=0.18,
        stat_arb_pre_gate_cap_weight=0.18,
        stat_arb_post_gate_cap_weight=0.18,
        enable_go_live_gate_scaling=False,
        max_single_sleeve_weight=0.50,
    )
    res = ap.run_autopilot_tick(
        client=None,
        data_root=data_root,
        cfg=cfg,
        now_ms=now_ms,
        daily_closes={},
        enable_dynamic_idle_floor_release=True,
    )
    rt = res["state"]["risk_telemetry"]
    assert "dynamic_idle_floor_release" in rt
    dif = rt["dynamic_idle_floor_release"]
    assert dif["enabled"] is True
    assert dif["released_by_sleeve"]["stat_arb_paper"] == pytest.approx(0.18 * 0.85, abs=1e-5)
    assert res["state"]["target_weights"]["stat_arb_paper"] == pytest.approx(0.18 * 0.15, abs=0.002)


def test_docker_compose_v2_dev_enables_dynamic_idle_floor_release_safely() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.v2-dev.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    for svc_name in ("worker-exec", "worker-batch"):
        env = services[svc_name]["environment"]
        assert env["HL_AP_ENABLE_DYNAMIC_IDLE_FLOOR_RELEASE"] == "true"
        assert env["HL_ENABLE_TESTNET_EXECUTION"] == "false"
        assert env["HL_TELEGRAM_ENABLED"] == "false"

    backend_vols = services["backend"]["volumes"]
    assert any(str(v).endswith(":ro") for v in backend_vols)


def test_unified_tick_counts_registry_isolation_without_venue_prefix(tmp_path: Path) -> None:
    from hl_quant.domain.instruments import InstrumentRegistry, InstrumentSpec

    registry = InstrumentRegistry()
    registry.register(InstrumentSpec(symbol="SOL", only_isolated=True))
    registry.register(InstrumentSpec(symbol="ETH", only_isolated=False))
    _write_json(
        tmp_path / "hl_xsec_alpha_paper" / "state.json",
        {
            "equity_usd": 80_000.0,
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 18_000.0, "alpha_bps": 24.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": -16_000.0, "alpha_bps": -22.0},
            },
        },
    )
    state = unified_cli.run_unified_portfolio_tick(
        tmp_path, registry=registry, equity_usd=250_000.0, now_ms=1_796_700_000_000
    )
    assert state["smart_autopilot"]["rosm_isolated_penalty_applied_count"] == 1
