"""Regression tests for Autopilot drawdown guards, CUSUM prod wiring, flat underwater stat-arb sweep, and Portable Alpha caps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import hl_autopilot as ap
from hl_quant.common import build_autopilot_cli_args_from_config, load_strategy_config
from scripts.analytics import run_hl_autopilot_tick as autopilot_cli


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def test_prod_autopilot_yaml_and_cli_roundtrip_cusum_idle_release_and_tight_caps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """YAML defaults enable CUSUM + dynamic idle-floor release and tighten XSec + Portable Alpha caps end-to-end."""
    doc = load_strategy_config("autopilot")
    vf = doc["value_flags"]
    bf = doc["bool_flags"]

    assert vf["min-xsec-alpha-weight"]["default"] == "0.0"
    assert vf["max-xsec-alpha-weight"]["default"] == "0.0"
    assert vf["min-xs-funding-vr-weight"]["default"] == "0.06"
    assert vf["max-xs-funding-vr-weight"]["default"] == "0.20"
    assert vf["max-xs-session-vol-weight"]["default"] == "0.0"
    assert vf["max-xs-clv-pressure-weight"]["default"] == "0.0"
    assert vf["max-xs-cluster-weight"]["default"] == "0.15"
    assert vf["max-portable-alpha-overlay-weight"]["default"] == "0.12"
    assert vf["portable-alpha-target-port-vol-pct"]["default"] == "4.5"
    assert vf["portable-alpha-max-single-sleeve-weight"]["default"] == "0.06"
    assert vf["portable-alpha-max-phys-ratio"]["default"] == "0.40"
    assert bf["enable_cusum_alpha_brake"]["default"] is True
    assert bf["enable_dynamic_idle_floor_release"]["default"] is True

    captured: list[ap.AutopilotConfig] = []

    def _fake_tick(*_args: Any, cfg: ap.AutopilotConfig, **_kwargs: Any) -> dict[str, Any]:
        captured.append(cfg)
        return {"status": "duplicate_tick_skipped", "state": {"last_tick_ms": 1}}

    monkeypatch.setattr(autopilot_cli.ap, "run_autopilot_tick", _fake_tick)
    runner = CliRunner()

    # 1. Production YAML defaults flow straight into AutopilotConfig
    prod_args = ["--data-root", str(tmp_path), *build_autopilot_cli_args_from_config(environ={})]
    res_prod = runner.invoke(autopilot_cli.app, prod_args)
    assert res_prod.exit_code == 0, res_prod.output
    cfg_prod = captured[-1]
    assert cfg_prod.enable_cusum_alpha_brake is True
    assert cfg_prod.enable_dynamic_idle_floor_release is True
    assert cfg_prod.min_xsec_alpha_weight == pytest.approx(0.0)
    assert cfg_prod.max_xsec_alpha_weight == pytest.approx(0.0)
    assert cfg_prod.max_xs_session_vol_weight == pytest.approx(0.0)
    assert cfg_prod.max_xs_clv_pressure_weight == pytest.approx(0.0)
    assert cfg_prod.max_xs_cluster_weight == pytest.approx(0.15)
    assert cfg_prod.enable_robust_xs_expected_apr is True
    assert cfg_prod.xs_expected_apr_z == pytest.approx(1.0)
    assert cfg_prod.xs_expected_apr_half_life_days == pytest.approx(14.0)
    assert cfg_prod.xs_young_sleeve_min_days == pytest.approx(14.0)
    assert cfg_prod.xs_young_sleeve_weight_cap == pytest.approx(0.10)
    assert cfg_prod.max_portable_alpha_overlay_weight == pytest.approx(0.12)
    assert cfg_prod.portable_alpha_target_port_vol_pct == pytest.approx(4.5)
    assert cfg_prod.portable_alpha_max_single_sleeve_weight == pytest.approx(0.06)
    assert cfg_prod.portable_alpha_max_phys_ratio == pytest.approx(0.40)

    # 2. Explicit env disable overrides cleanly flip both flags back to False
    off_args = [
        "--data-root",
        str(tmp_path),
        *build_autopilot_cli_args_from_config(
            environ={
                "HL_AP_ENABLE_CUSUM_BRAKE": "false",
                "HL_AP_ENABLE_DYNAMIC_IDLE_FLOOR_RELEASE": "false",
            }
        ),
    ]
    res_off = runner.invoke(autopilot_cli.app, off_args)
    assert res_off.exit_code == 0, res_off.output
    cfg_off = captured[-1]
    assert cfg_off.enable_cusum_alpha_brake is False
    assert cfg_off.enable_dynamic_idle_floor_release is False


def test_flat_underwater_stat_arb_sweeps_to_zero_while_active_profitable_retains_weight() -> None:
    """Flat underwater stat_arb (0 positions, 0% deployed, equity < start, 0% floor) sweeps to 0.0 instead of 1% stub."""
    base_sleeves: dict[str, dict[str, Any]] = {
        "cex_dex_paper": {
            "active": True,
            "positions_count": 4,
            "deployed_frac": 0.90,
            "equity_usd": 100_120.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 0.0,
            "apr_pct": 14.0,
            "returns": [0.0005] * 24,
            "returns_dt_hours": [4.0] * 24,
        },
        "stat_arb_paper": {
            "active": True,
            "positions_count": 0,
            "deployed_frac": 0.0,
            "equity_usd": 97_538.0,
            "starting_capital_usd": 100_000.0,
            "trailing_dd_pct": 2.46,
            "returns": [-0.0008] * 12 + [0.0] * 12,
            "returns_dt_hours": [4.0] * 24,
        },
        "tier0_lending_reserve": {
            "active": True,
            "apr_pct": 4.2,
            "yield_stack_healthy": True,
            "yield_stack_apr_pct": 10.5,
            "yield_stack_protocol_aprs": {
                "felix": 10.2,
                "hyperlend": 10.4,
                "liminal": 10.8,
                "morpho": 10.5,
                "pendle": 10.6,
            },
        },
        "hlp_savings_reserve": {"active": True, "apr_pct": 4.0},
    }
    cfg = ap.AutopilotConfig(
        min_stat_arb_weight=0.0,
        min_healthy_cex_dex_weight=0.18,
        max_yield_stack_weight=0.50,
        max_single_protocol_yield_stack_weight=0.10,
        enable_yield_stack_priority_sweep=True,
        enable_go_live_gate_scaling=False,
    )
    w_dead = ap.compute_autopilot_target_weights(base_sleeves, cta_active=False, cfg=cfg)
    assert w_dead["stat_arb_paper"] == pytest.approx(0.0, abs=1e-6)
    assert sum(w_dead.values()) == pytest.approx(1.0, abs=1e-4)

    # Once stat_arb is profitable & actively positioned, it receives normal allocation again
    live_sleeves = {
        **base_sleeves,
        "stat_arb_paper": {
            **base_sleeves["stat_arb_paper"],
            "positions_count": 2,
            "deployed_frac": 0.65,
            "equity_usd": 101_500.0,
            "trailing_dd_pct": 0.2,
            "returns": [0.001] * 24,
        },
    }
    w_live = ap.compute_autopilot_target_weights(live_sleeves, cta_active=False, cfg=cfg)
    assert w_live["stat_arb_paper"] >= 0.05
    assert sum(w_live.values()) == pytest.approx(1.0, abs=1e-4)


def test_bleeding_scaleup_guard_blocks_cold_entry_and_scaleup_while_allowing_trims(
    tmp_path: Path,
) -> None:
    """Non-initial Autopilot ticks never cold-enter or scale up bleeding sleeves, while trimming works cleanly."""
    t0 = 1_796_800_000_000
    t1 = t0 + 4 * 3_600_000
    data_root = tmp_path / "paper"

    # Healthy CEXxDEX carry
    _write_json(
        data_root / "hl_cex_dex_paper" / "state.json",
        {
            "equity_usd": 100_350.0,
            "starting_capital_usd": 100_000.0,
            "locked_capital_usd": 75_000.0,
            "apr_pct": 14.0,
            "positions": {"NEAR": {"leg_notional_usd": 25_000.0, "live_spread_apr_pct": 14.0}},
            "trailing_dd_pct": 0.0,
        },
    )
    # Underwater -3.5% xsec_alpha_paper at 0% actual weight (sideways recent ticks so CUSUM alone might not stop it)
    _write_json(
        data_root / "hl_xsec_alpha_paper" / "state.json",
        {
            "equity_usd": 48_246.0,
            "starting_capital_usd": 50_000.0,
            "locked_capital_usd": 25_000.0,
            "positions": {"ETH": {"signed_notional_usd": 15_000.0}, "SOL": {"signed_notional_usd": -15_000.0}},
            "trailing_dd_pct": 3.51,
        },
    )
    pd.DataFrame(
        [{"ts_ms": t0 - (10 - i) * 3_600_000, "equity_usd": 50_000.0 if i == 0 else 48_246.0} for i in range(11)]
    ).to_parquet(data_root / "hl_xsec_alpha_paper" / "ticks.parquet", index=False)

    # Bleeding xs_clv_pressure_paper currently at 4.4% actual with declining ticks (CUSUM warn/quarantine)
    _write_json(
        data_root / "hl_xs_clv_pressure_paper" / "state.json",
        {
            "equity_usd": 49_050.0,
            "starting_capital_usd": 50_000.0,
            "locked_capital_usd": 25_000.0,
            "positions": {"BTC": {"signed_notional_usd": 15_000.0}, "ETH": {"signed_notional_usd": -15_000.0}},
            "trailing_dd_pct": 1.90,
        },
    )
    pd.DataFrame(
        [{"ts_ms": t0 - (19 - i) * 3_600_000, "equity_usd": 50_000.0 - i * 50.0} for i in range(20)]
    ).to_parquet(data_root / "hl_xs_clv_pressure_paper" / "ticks.parquet", index=False)

    # Healthy HyperEVM Yield Stack snapshot
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "blended_apr_pct": 10.6,
            "inputs": {"hyperlend_usdc_apy_pct": 4.2, "hlp_apr_pct": 4.0},
            "strategies": [
                {"name": "Liminal", "rate_type": "Floating", "net_deposit_apr_pct": 10.6, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "liminal"},
                {"name": "Felix", "rate_type": "Floating", "net_deposit_apr_pct": 10.4, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "felix"},
                {"name": "HyperLend", "rate_type": "Floating", "net_deposit_apr_pct": 10.5, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "hyperlend"},
                {"name": "Morpho", "rate_type": "Floating", "net_deposit_apr_pct": 10.7, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "morpho"},
                {"name": "Pendle", "rate_type": "Fixed", "net_deposit_apr_pct": 10.8, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "pendle"},
            ],
        },
    )

    ap_dir = data_root / "hl_autopilot"
    _write_json(
        ap_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "equity_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "rebalances_count": 1,
            "actual_weights": {
                "cex_dex_paper": 0.25,
                "xsec_alpha_paper": 0.0,
                "xs_clv_pressure_paper": 0.044,
                "hyperevm_yield_stack": 0.37,
                "tier0_lending_reserve": 0.336,
            },
            "target_weights": {
                "cex_dex_paper": 0.25,
                "xsec_alpha_paper": 0.0,
                "xs_clv_pressure_paper": 0.044,
                "hyperevm_yield_stack": 0.37,
                "tier0_lending_reserve": 0.336,
            },
            "sleeve_allocations_usd": {
                "cex_dex_paper": 62_500.0,
                "xsec_alpha_paper": 0.0,
                "xs_clv_pressure_paper": 11_000.0,
                "hyperevm_yield_stack": 92_500.0,
                "tier0_lending_reserve": 84_000.0,
            },
        },
    )

    cfg = ap.AutopilotConfig(
        min_xsec_alpha_weight=0.0,
        max_xsec_alpha_weight=0.12,
        max_xs_clv_pressure_weight=0.04,
        max_xs_cluster_weight=0.32,
        max_yield_stack_weight=0.50,
        max_single_protocol_yield_stack_weight=0.10,
        enable_yield_stack_priority_sweep=True,
        enable_cusum_alpha_brake=True,
        enable_dynamic_idle_floor_release=True,
        enable_scoped_cap_remediation=True,
        enable_go_live_gate_scaling=False,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=ap_dir,
        cfg=cfg,
        now_ms=t1,
        daily_closes={"BTC": [90_000.0 + i * 50.0 for i in range(45)]},
    )
    st = res["state"]
    tgt = st["target_weights"]
    rt = st["risk_telemetry"]

    # xsec_alpha_paper is -3.5% underwater at 0% actual -> strictly blocked at 0.0%
    assert tgt["xsec_alpha_paper"] == pytest.approx(0.0, abs=1e-6)
    assert st["actual_weights"].get("xsec_alpha_paper", 0.0) == pytest.approx(0.0, abs=1e-6)
    assert "xsec_alpha_paper" in rt["bleeding_scaleup_blocks"]

    # xs_clv_pressure_paper is bleeding -> never scaled UP above 4.4%, and CUSUM trims it down
    assert tgt["xs_clv_pressure_paper"] <= 0.044 + 1e-6
    assert sum(tgt.values()) == pytest.approx(1.0, abs=1e-4)
    assert rt["cusum_decay_brake"]["enabled"] is True


def test_tightened_portable_alpha_overlay_caps_and_cusum_exclusion() -> None:
    """Tightened prod Portable Alpha caps (<=12% total, <=6% single, <=0.40x physical) and CUSUM exclusion hold."""
    sleeves = {
        "xs_funding_vr_paper": {
            "active": True,
            "equity_usd": 52_000.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.4,
            "apr_pct": 24.0,
            "deployed_frac": 0.90,
            "positions_count": 6,
            "ann_vol_pct": 10.0,
        },
        "xs_funding_shock_paper": {
            "active": True,
            "equity_usd": 51_000.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.3,
            "apr_pct": 20.0,
            "deployed_frac": 0.85,
            "positions_count": 4,
            "ann_vol_pct": 10.0,
        },
        "xs_clv_pressure_paper": {
            "active": True,
            "equity_usd": 50_200.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.5,
            "apr_pct": 16.0,
            "deployed_frac": 0.80,
            "positions_count": 4,
            "ann_vol_pct": 10.0,
        },
    }
    physical_weights = {
        "xs_funding_vr_paper": 0.20,
        "xs_funding_shock_paper": 0.15,
        "xs_clv_pressure_paper": 0.10,
        "hyperevm_yield_stack": 0.35,
        "tier0_lending_reserve": 0.20,
    }
    cfg = ap.AutopilotConfig(
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.12,
        portable_alpha_target_port_vol_pct=4.5,
        portable_alpha_max_single_sleeve_weight=0.06,
        portable_alpha_max_phys_ratio=0.40,
    )
    physical_alloc_usd = {k: w * 250_000.0 for k, w in physical_weights.items()}
    pa = ap.compute_portable_alpha_overlay(
        physical_alloc_usd,
        sleeves,
        portfolio_nav_usd=250_000.0,
        portfolio_dd_pct=0.0,
        cfg=cfg,
        tier0_apr_pct=4.2,
        cusum_budget_scales={"xs_clv_pressure_paper": 0.50},
    )
    ov_w = pa["overlay_weights"]
    assert pa["active"] is True
    assert pa["overlay_total_weight_pct"] <= 12.0 + 1e-4
    assert ov_w.get("xs_clv_pressure_paper", 0.0) == pytest.approx(0.0, abs=1e-6)
    assert sum(ov_w.values()) > 0.0
    for sk, w in ov_w.items():
        assert w <= 0.06 + 1e-6
        assert w <= 0.40 * physical_weights[sk] + 1e-6
