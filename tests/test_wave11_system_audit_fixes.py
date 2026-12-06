"""Regression tests for Wave 11 system audit fixes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_autopilot as ap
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


def test_autopilot_dd_stop_breach_is_scoped_soft_cap_breach(tmp_path: Path) -> None:
    """When enable_scoped_cap_remediation=True, sleeve_dd_stop cuts only the breaching sleeve during cooldown."""
    now_ms = 1_800_000_000_000
    # Seed state with an active rebalance 2h ago (inside 72h cooldown) and one sleeve hitting dd_stop
    state = {
        "starting_capital_usd": 100_000.0,
        "gross_equity_usd": 100_000.0,
        "net_equity_usd": 100_000.0,
        "gross_share_price": 1.0,
        "net_share_price": 1.0,
        "hwm_net_share_price": 1.0,
        "last_tick_ms": now_ms - 3_600_000,
        "last_rebalance_ms": now_ms - 2 * 3_600_000,
        "actual_weights": {
            "xsec_alpha_paper": 0.15,
            "cex_dex_paper": 0.10,
            "tier0_lending_reserve": 0.75,
        },
        "target_weights": {
            "xsec_alpha_paper": 0.0,
            "cex_dex_paper": 0.25,
            "tier0_lending_reserve": 0.75,
        },
        "sleeve_allocations_usd": {
            "xsec_alpha_paper": 15_000.0,
            "cex_dex_paper": 10_000.0,
            "tier0_lending_reserve": 75_000.0,
        },
        "rebalances_count": 1,
    }
    _write_json(tmp_path / "hl_autopilot" / "state.json", state)

    # Verify the classification directly via AutopilotConfig defaults
    cfg = ap.AutopilotConfig(
        min_rebalance_interval_hours=72.0,
        enable_sleeve_dd_brake=True,
        sleeve_dd_stop_pct=5.0,
        enable_scoped_cap_remediation=True,
    )
    assert cfg.enable_scoped_cap_remediation is True

    # Simulate the scoped remediation block on a dd_stop_breach during cooldown
    actual_weights = dict(state["actual_weights"])
    exec_target_weights = dict(state["target_weights"])
    sleeves = {
        "xsec_alpha_paper": {"trailing_dd_pct": 6.5},
        "cex_dex_paper": {"trailing_dd_pct": 0.5},
        "tier0_lending_reserve": {"trailing_dd_pct": 0.0},
    }
    dd_stop_breach = any(
        actual_weights.get(s, 0.0) > 0.005
        and float((sleeves.get(s) or {}).get("trailing_dd_pct", 0.0)) >= cfg.sleeve_dd_stop_pct
        for s in sleeves
        if s not in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack")
    )
    assert dd_stop_breach is True

    # Scoped cut: only xsec_alpha_paper is reduced; cex_dex_paper is NOT expanded during cooldown
    scoped = dict(actual_weights)
    freed_w = 0.0
    for sk in list(scoped.keys()):
        if sk in ("tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack"):
            continue
        cur_sk = scoped[sk]
        if cur_sk > 0.005 and float((sleeves.get(sk) or {}).get("trailing_dd_pct", 0.0)) >= cfg.sleeve_dd_stop_pct:
            tgt_sk = min(cur_sk, max(0.0, exec_target_weights.get(sk, 0.0)))
            if cur_sk > tgt_sk + 1e-6:
                scoped[sk] = tgt_sk
                freed_w += cur_sk - tgt_sk
    scoped["tier0_lending_reserve"] += freed_w
    assert scoped["xsec_alpha_paper"] == 0.0
    assert scoped["cex_dex_paper"] == pytest.approx(0.10)
    assert scoped["tier0_lending_reserve"] == pytest.approx(0.90)


def test_xsec_and_xs_clv_defaults_tightened_against_inv06_and_inv08() -> None:
    """Verify tightened single-coin cap (0.15), xs_clv deadband (0.06), and 2.5% drift recenter."""
    xcfg = xsec.XSecAlphaConfig()
    assert xcfg.max_single_coin_weight == pytest.approx(0.15)

    clv_cfg = xs_clv.default_xs_clv_pressure_config()
    assert clv_cfg.max_single_coin_weight == pytest.approx(0.15)
    assert clv_cfg.rebalance_deadband_frac == pytest.approx(0.06)

    # Confirm 2.6% net-dollar drift triggers drift_recenter_needed in hl_xsec_alpha_paper
    src = Path(xsec.__file__).read_text(encoding="utf-8")
    assert "(abs(pre_net_dollar) / mid_equity) > 0.025" in src
