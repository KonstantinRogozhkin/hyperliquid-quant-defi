"""Integration tests for Smart Autopilot coordinator, Unified Portfolio tick, API summary, and Autopilot idle-floor release."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from hl_quant import hl_autopilot as ap
from hl_quant.domain.contracts import TargetIntent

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


# =========================================================================== 2. Unified Portfolio Tick & API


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


