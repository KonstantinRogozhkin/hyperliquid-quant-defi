"""Regression tests for Wave 11 system audit fixes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_autopilot as ap
from tests.autopilot_patching import patch_autopilot
from hl_quant import hl_diagnostics_doctor as doc_legacy
from hl_quant import hl_payback as pb
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant import hl_xs_clv_pressure_paper as xs_clv
from hl_quant.diagnostics.doctor import build_mm_feature_health


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_doctor_overall_status_reflects_failed_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """overall_status must escalate to CRIT/WARN when invariants fail even if checks are OK."""
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {"starting_capital_usd": 100_000.0, "gross_equity_usd": 100_000.0, "risk_telemetry": {"tier0_lending_apr_pct": 5.0}},
    )
    _write_json(tmp_path / "hl_spot_perp_paper" / "state.json", {"equity_usd": 50_000.0, "positions": {}})

    # 1) Critical invariant failure -> overall_status == "CRIT"
    monkeypatch.setattr(
        "hl_quant.diagnostics.doctor.evaluate_system_invariants",
        lambda *a, **kw: (
            [{"id": "INV-08", "status": "FAIL", "severity": "critical"}],
            {"total": 1, "pass": 0, "warn": 0, "fail": 1, "critical": 1, "warning": 0},
            [{"id": "INV-08", "severity": "critical"}],
        ),
    )
    res_crit = doc_legacy.build_doctor_diagnostics_payload(tmp_path, window="24h")
    assert res_crit["summary"]["crit"] == 0
    assert res_crit["overall_status"] == "CRIT"

    # 2) Warning-only invariant failure -> overall_status == "WARN"
    monkeypatch.setattr(
        "hl_quant.diagnostics.doctor.evaluate_system_invariants",
        lambda *a, **kw: (
            [{"id": "INV-12", "status": "WARN", "severity": "warning"}],
            {"total": 1, "pass": 0, "warn": 1, "fail": 0, "critical": 0, "warning": 1},
            [{"id": "INV-12", "severity": "warning"}],
        ),
    )
    res_warn = doc_legacy.build_doctor_diagnostics_payload(tmp_path, window="24h")
    assert res_warn["summary"]["warn"] == 0
    assert res_warn["overall_status"] == "WARN"


def test_carry_negative_excess_roe_matches_inv04_ewma_logic(tmp_path: Path) -> None:
    """CARRY_NEGATIVE_EXCESS_ROE and INV-04 must agree on >=6h positions using EWMA APR."""
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "risk_telemetry": {"tier0_lending_apr_pct": 7.19},
        },
    )
    _write_json(
        tmp_path / "hl_cex_dex_paper" / "state.json",
        {
            "positions": {
                "MEGA": {
                    "coin": "MEGA",
                    "notional_usd": 2000.0,
                    "margin_locked_usd": 2006.26,
                    "hours_held": 12.0,
                    "live_spread_apr_pct": 0.24,
                    "ewma_spread_apr_pct": 14.5,
                }
            }
        },
    )
    res = doc_legacy.build_doctor_diagnostics_payload(tmp_path, window="24h")
    checks = {c["check_id"]: c for c in res["checks"]}
    invs = {i["id"]: i for i in res["invariants"]}
    assert checks["CARRY_NEGATIVE_EXCESS_ROE"]["status"] == "OK"
    assert invs["INV-04"]["status"] == "PASS"


def test_payback_extracts_nested_bridge_universe_mismatch_bps() -> None:
    """go_live_gate.reconciliation_clean must read universe_mismatch_bps from bridge_components_bps."""
    bridge = {
        "total_tracking_diff_bps": -673.07,
        "bridge_components_bps": {"universe_mismatch_bps": -553.86},
    }
    gate = pb._build_go_live_gate(
        strategies=[],
        closed_summary=[],
        churn_detectors=[],
        ov={"reconciliation": {"ok": True}},
        reconciliation_bridge=bridge,
    )
    criteria = {c["id"]: c for c in gate["criteria"]}
    recon = criteria["reconciliation_clean"]
    assert recon["passed"] is False
    assert recon["bridge_tracking_diff_bps"] == -673.07
    assert recon["bridge_universe_mismatch_bps"] == -553.86


def test_mm_feature_health_excludes_uncalibrated_kappa_fit_from_calibrated_but_halted() -> None:
    """A coin paused for uncalibrated_kappa_fit (calibration_ok=False) must not appear in calibrated_but_halted."""
    sess = {
        "summaries": {
            "io:NBIS": {
                "coin": "io:NBIS",
                "paused": False,
                "calibration_age_min": 5.0,
                "calibration_ok": True,
                "tkan_alpha_ic": 0.05,
            },
            "xyz:JPY": {
                "coin": "xyz:JPY",
                "paused": True,
                "pause_reason": "uncalibrated_kappa_fit",
                "calibration_age_min": 5.0,
                "calibration_ok": False,
            },
            "ETH": {
                "coin": "ETH",
                "paused": True,
                "pause_reason": "adverse_markout_pause",
                "calibration_age_min": 5.0,
                "calibration_ok": True,
            },
        }
    }
    cal = {
        "coins": {
            "io:NBIS": {"calibration_ok": True, "calibration_age_min": 5.0},
            "xyz:JPY": {"calibration_ok": False, "calibration_age_min": 5.0},
            "ETH": {"calibration_ok": True, "calibration_age_min": 5.0},
        }
    }
    fh = build_mm_feature_health(sess, calibration=cal, now_ms=1_800_000_000_000)
    assert "xyz:JPY" not in fh["calibrated_but_halted"]
    assert fh["calibrated_but_halted"] == ["ETH"]


def test_autopilot_dd_stop_breach_scoped_cooldown_and_normal_rebal_exempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dd_stop_breach cuts only the stopped sleeve during cooldown AND bypasses unwind/step clamps when normal_rebal_due."""
    t_now = 1_796_950_000_000
    flat_closes = {
        "BTC": [100.0] * 30,
        "ETH": [100.0] * 30,
        "SOL": [100.0] * 30,
        "HYPE": [100.0] * 30,
    }

    def _seed_case(case_dir: Path, *, hours_since_rebal: float) -> tuple[Path, Path]:
        data_root = case_dir / "paper"
        state_dir = data_root / "hl_autopilot"
        _write_json(
            data_root / "hl_xsec_alpha_paper" / "state.json",
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 47_000.0,
                "positions": {"BTC": {"notional_usd": 10_000.0}},
                "apr_pct": 5.0,
                "trailing_dd_pct": 6.5,
            },
        )
        _write_json(
            data_root / "hl_stat_arb_paper" / "state.json",
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 101_000.0,
                "positions": {"A/B": {"notional_a_usd": 40_000.0, "notional_b_usd": 40_000.0}},
                "apr_pct": 25.0,
                "trailing_dd_pct": 0.1,
            },
        )
        _write_json(
            state_dir / "state.json",
            {
                "starting_capital_usd": 100_000.0,
                "gross_equity_usd": 100_000.0,
                "net_equity_usd": 100_000.0,
                "pre_perf_net_equity_usd": 100_000.0,
                "hwm_net_share_price": 1.0,
                "last_tick_ms": t_now - 3_600_000,
                "last_rebalance_ms": t_now - int(hours_since_rebal * 3_600_000),
                "rebalances_count": 1,
                "sleeve_allocations_usd": {
                    "xsec_alpha_paper": 15_000.0,
                    "stat_arb_paper": 10_000.0,
                    "tier0_lending_reserve": 75_000.0,
                },
                "actual_weights": {
                    "xsec_alpha_paper": 0.15,
                    "stat_arb_paper": 0.10,
                    "tier0_lending_reserve": 0.75,
                },
                "target_weights": {
                    "xsec_alpha_paper": 0.15,
                    "stat_arb_paper": 0.10,
                    "tier0_lending_reserve": 0.75,
                },
                "cta_state": {},
            },
        )
        return data_root, state_dir

    patch_autopilot(
        monkeypatch,
        "estimate_sleeve_expected_apr_pct",
        lambda k_name, *_a, **_kw: {
            "xsec_alpha_paper": 0.0,
            "stat_arb_paper": 35.0,
            "tier0_lending_reserve": 7.0,
        }.get(k_name, 7.0),
    )
    patch_autopilot(
        monkeypatch,
        "compute_autopilot_target_weights",
        lambda *_a, **_kw: {
            "xsec_alpha_paper": 0.0,
            "stat_arb_paper": 0.25,
            "tier0_lending_reserve": 0.75,
        },
    )
    cfg = ap.AutopilotConfig(
        enable_sleeve_dd_brake=True,
        sleeve_dd_stop_pct=5.0,
        enable_scoped_cap_remediation=True,
        max_single_step_unwind_frac=0.70,
        max_rebalance_step_weight=0.05,
        min_rebalance_interval_hours=24.0,
        rebalance_deadband_pct=5.0,
        min_rebalance_gain_to_cost_ratio=2.0,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=0.0,
    )

    # 1) Inside cooldown (2h < 24h): xsec_alpha_paper is cut to 0.0, stat_arb_paper stays at 0.10
    dr_cool, sd_cool = _seed_case(tmp_path / "cool", hours_since_rebal=2.0)
    res_cool = ap.run_autopilot_tick(
        data_root=dr_cool,
        state_dir=sd_cool,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=flat_closes,
    )
    st_cool = res_cool["state"]
    assert st_cool["risk_telemetry"]["rebalanced_this_tick"] is True
    assert st_cool["actual_weights"]["xsec_alpha_paper"] == pytest.approx(0.0, abs=1e-4)
    assert st_cool["actual_weights"]["stat_arb_paper"] == pytest.approx(0.10, abs=1e-4)

    # 2) Normal rebalance due (72h >= 24h): xsec_alpha_paper is STILL cut to 0.0 (exempt from 0.70 unwind / 0.05 step clamps),
    #    while stat_arb_paper steps up by at most +0.05 (0.10 -> 0.15).
    dr_norm, sd_norm = _seed_case(tmp_path / "norm", hours_since_rebal=72.0)
    res_norm = ap.run_autopilot_tick(
        data_root=dr_norm,
        state_dir=sd_norm,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=flat_closes,
    )
    st_norm = res_norm["state"]
    assert st_norm["risk_telemetry"]["rebalanced_this_tick"] is True
    assert st_norm["actual_weights"]["xsec_alpha_paper"] == pytest.approx(0.0, abs=1e-4)
    assert st_norm["actual_weights"]["stat_arb_paper"] == pytest.approx(0.15, abs=0.002)


def test_xsec_and_xs_clv_defaults_tightened_against_inv06_and_inv08() -> None:
    """Verify tightened single-coin cap (0.15), xs_clv deadband (0.06), and 2.5% drift recenter."""
    xcfg = xsec.XSecAlphaConfig()
    assert xcfg.max_single_coin_weight == pytest.approx(0.15)

    clv_cfg = xs_clv.default_xs_clv_pressure_config()
    assert clv_cfg.max_single_coin_weight == pytest.approx(0.15)
    assert clv_cfg.rebalance_deadband_frac == pytest.approx(0.06)


    from hl_quant.apps.xsec.rebalance import requires_drift_recenter

    # Keep the absolute 2.5% ceiling even if a profile loosens the configurable trigger.
    relaxed = xsec.XSecAlphaConfig(drift_recenter_net_delta_frac=0.10)
    for exposure, expected in [(249, False), (250, False), (260, True), (-260, True)]:
        assert requires_drift_recenter(
            cfg=relaxed, mid_equity=10_000, pre_net_dollar=exposure, pre_net_beta_usd=0
        ) is expected
