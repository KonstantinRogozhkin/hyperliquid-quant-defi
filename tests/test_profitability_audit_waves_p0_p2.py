"""Focused regression tests for Profitability Audit Waves P0, P1, and P2.

Covers:
- P0-A: carry_risk_monitor flag parity with scheduler (prevents hip3_paper venue_disabled_policy churn)
- P0-B: Regime classifier outlier immunity (_extract_regime_features + regimes.py disp_z cap + two-sided spread carry)
- P0-C: Autopilot cross_dex floor, xs_funding_vr cap, and Portable Alpha CUSUM / sub-Tier-0 exclusion
- P1: CEXxDEX/Cross-DEX scaling flags, Boros spread-market toggle, Spot+Perp HLP toggle, Listing Short idle sweep, hourly cadences
- P2: MM weekend HIP-3 TradFi pause, deterministic compute_config_hash across live rates, and docker-compose.v2-dev.yml parity
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from hl_quant import hl_autopilot as ap
from hl_quant import hl_listing_short_paper as lsp
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.common.config_loader import build_autopilot_cli_args_from_config
from hl_quant.diagnostics.standards import compute_config_hash
from hl_quant.domain.contracts import TargetIntent
from hl_quant.portfolio.regimes import RegimeFeatures, classify_market_regime
from hl_quant.portfolio.smart_coordinator import (
    SmartAutopilotConfig,
    transform_intents_with_smart_autopilot,
)
from hl_quant.scheduler import build_job_specs

ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, mod_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- P0-A: carry_risk_monitor parity


def test_p0a_carry_risk_monitor_forwards_lighter_rwa_and_venue_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    crm = _load_script("scripts/analytics/run_hl_carry_risk_monitor.py", "crm_p0a_test")
    monkeypatch.delenv("HL_HIP3_ENABLE_LIGHTER_RWA", raising=False)
    monkeypatch.delenv("HL_HIP3_ENABLE_VARIATIONAL_RWA", raising=False)

    cmds = dict(crm.build_sleeve_commands(ROOT, tmp_path / "paper"))

    hp_cmd = cmds["hip3_paper"]
    assert "--lighter-rwa" in hp_cmd
    assert "--variational-rwa" in hp_cmd
    assert "--allowed-dexes" in hp_cmd
    assert "--payback-funding-only" in hp_cmd
    assert "--exit-only" in hp_cmd

    cd_cmd = cmds["cross_dex_paper"]
    assert "--enable-aster" in cd_cmd
    assert "--enable-variational" in cd_cmd
    assert "--enable-grvt" in cd_cmd
    assert "--adaptive-book-mark-div" in cd_cmd
    assert "--exit-only" in cd_cmd

    cx_cmd = cmds["cex_dex_paper"]
    assert "--enabled-cex-venues" in cx_cmd
    assert "--allow-calendar-normalized-squeeze" in cx_cmd
    assert "--exit-only" in cx_cmd

    monkeypatch.setenv("HL_HIP3_ENABLE_LIGHTER_RWA", "false")
    monkeypatch.setenv("HL_SPOT_PERP_HLP_RESERVE_SHARE", "0.0")
    monkeypatch.setenv("HL_SPOT_PERP_MAX_HLP_RESERVE_SHARE", "0.05")
    monkeypatch.setenv("HL_SPOT_PERP_IDLE_SWEEP_MAX_HLP_SHARE", "0.0")
    monkeypatch.setenv("HL_CEX_DEX_MAX_SLOTS", "12")
    monkeypatch.setenv("HL_CEX_DEX_PER_LEG_LEVERAGE", "2.5")
    monkeypatch.setenv("HL_CROSS_DEX_MAX_SLOTS", "12")
    monkeypatch.setenv("HL_CROSS_DEX_PER_LEG_LEVERAGE", "2.5")
    cmds_env = dict(crm.build_sleeve_commands(ROOT, tmp_path / "paper"))
    hp_disabled = cmds_env["hip3_paper"]
    assert "--no-lighter-rwa" in hp_disabled
    assert "--lighter-rwa" not in hp_disabled
    assert cmds_env["spot_perp_paper"][cmds_env["spot_perp_paper"].index("--hlp-reserve-share") + 1] == "0.0"
    assert cmds_env["spot_perp_paper"][cmds_env["spot_perp_paper"].index("--idle-sweep-max-hlp-share") + 1] == "0.0"
    assert cmds_env["cex_dex_paper"][cmds_env["cex_dex_paper"].index("--max-slots") + 1] == "12"
    assert cmds_env["cex_dex_paper"][cmds_env["cex_dex_paper"].index("--per-leg-leverage") + 1] == "2.5"
    assert cmds_env["cross_dex_paper"][cmds_env["cross_dex_paper"].index("--max-slots") + 1] == "12"
    assert cmds_env["cross_dex_paper"][cmds_env["cross_dex_paper"].index("--per-leg-leverage") + 1] == "2.5"


# --------------------------------------------------------------------------- P0-B: Regime outlier immunity & spread carry


def test_p0b_regime_classifier_resists_extreme_dispersion_when_crypto_funding_positive() -> None:
    posterior = classify_market_regime(
        RegimeFeatures(
            btc_dvol=52.0,
            median_funding_apr_pct=10.95,
            funding_dispersion_apr_pct=270.0,
            cross_sectional_vol_pct=42.0,
            liquidation_impulse_z=0.0,
        )
    )
    assert posterior.dominant_regime == "calm_positive_carry"
    assert posterior.probabilities["negative_funding_squeeze"] < 0.35
    assert posterior.cov_stress_multiplier < 1.30


def test_p0b_extract_regime_features_excludes_hip3_tradfi_when_crypto_rates_present(tmp_path: Path) -> None:
    unified_cli = _load_script("scripts/analytics/run_hl_unified_portfolio_tick.py", "unified_p0b_test")
    (tmp_path / "hl_spot_perp_paper").mkdir(parents=True)
    (tmp_path / "hl_hip3_arb").mkdir(parents=True)
    (tmp_path / "hl_spot_perp_paper" / "snapshot.json").write_text(
        json.dumps(
            {
                "opportunities": [
                    {"base_symbol": "BTC", "funding_apr_pct": 10.95},
                    {"base_symbol": "ETH", "funding_apr_pct": 14.20},
                    {"base_symbol": "HYPE", "funding_apr_pct": 18.50},
                    {"base_symbol": "NEAR", "funding_apr_pct": 8.40},
                    {"base_symbol": "ZEC", "funding_apr_pct": 5.20},
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_hip3_arb" / "snapshot.json").write_text(
        json.dumps(
            {
                "top_tradfi_markets": [
                    {"full_symbol": "xyz:NATGAS", "funding_apr_pct": -1249.56},
                    {"full_symbol": "xyz:KIOXIA", "funding_apr_pct": -455.42},
                    {"full_symbol": "xyz:BRENTOIL", "funding_apr_pct": -201.48},
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_mm_paper_queue").mkdir(parents=True)
    (tmp_path / "hl_mm_paper_queue" / "summary.json").write_text(
        json.dumps({"btc_dvol": 52.0}),
        encoding="utf-8",
    )
    (tmp_path / "hl_mm_calibration").mkdir(parents=True)
    (tmp_path / "hl_mm_calibration" / "calibration.json").write_text(
        json.dumps({"xyz:SOXL": {"empirical_sigma_1s_bps": 4.2}}),
        encoding="utf-8",
    )
    (tmp_path / "hl_autopilot").mkdir(parents=True)
    (tmp_path / "hl_autopilot" / "state.json").write_text(
        json.dumps(
            {
                "cta_state": {
                    "assets": {
                        "BTC": {"ann_vol_pct": 44.0},
                        "ETH": {"ann_vol_pct": 48.0},
                        "SOL": {"ann_vol_pct": 52.0},
                        "xyz:SOXL": {"ann_vol_pct": 210.0},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    feats = unified_cli._extract_regime_features(tmp_path, snap=None)
    assert feats.btc_dvol == pytest.approx(52.0, abs=0.1)
    assert feats.cross_sectional_vol_pct == pytest.approx(48.0, abs=0.1)
    assert feats.median_funding_apr_pct == pytest.approx(10.95, abs=0.05)
    assert feats.funding_dispersion_apr_pct < 10.0
    posterior = classify_market_regime(feats)
    assert posterior.dominant_regime == "calm_positive_carry"


def test_p0b_smart_coordinator_protects_two_sided_spread_carry_in_neg_funding_squeeze() -> None:
    squeeze_feats = RegimeFeatures(
        btc_dvol=56.0,
        median_funding_apr_pct=-30.0,
        funding_dispersion_apr_pct=22.0,
        cross_sectional_vol_pct=48.0,
        liquidation_impulse_z=0.5,
    )
    intents = [
        TargetIntent(
            strategy_id="cex_dex_paper",
            symbol="ETH",
            side="long",
            alpha_bps=10.0,
            horizon_hours=24.0,
            risk_budget_usd=10_000.0,
            target_signed_notional_usd=10_000.0,
            confidence=0.9,
            urgency="batch_hourly",
            max_slip_bps=5.0,
            ts_ms=1_796_740_000_000,
        ),
        TargetIntent(
            strategy_id="spot_perp_paper",
            symbol="BTC",
            side="long",
            alpha_bps=10.0,
            horizon_hours=24.0,
            risk_budget_usd=10_000.0,
            target_signed_notional_usd=10_000.0,
            confidence=0.9,
            urgency="batch_hourly",
            max_slip_bps=5.0,
            ts_ms=1_796_740_000_000,
        ),
    ]
    cfg = SmartAutopilotConfig(
        enable_regime_blending=True,
        enable_empirical_bayes=False,
        enable_cusum_brake=False,
        enable_shortfall_haircut=False,
        enable_rosm_hurdle=False,
    )
    adj, _, _ = transform_intents_with_smart_autopilot(intents, regime_features=squeeze_feats, config=cfg)
    by_sid = {i.strategy_id: i.alpha_bps for i in adj}
    assert by_sid["cex_dex_paper"] >= 9.5  # Two-sided spread arb stays constructive
    assert by_sid["spot_perp_paper"] <= 6.0  # One-sided spot+perp still penalized in negative squeeze


# --------------------------------------------------------------------------- P0-C: Autopilot floors & portable alpha


def test_p0c_autopilot_yaml_and_portable_alpha_cusum_filter() -> None:
    args = build_autopilot_cli_args_from_config(
        environ={
            "HL_AP_MIN_CROSS_DEX_WEIGHT": "0.14",
            "HL_AP_MAX_XS_FUNDING_VR_WEIGHT": "0.04",
        }
    )
    assert args[args.index("--min-healthy-cross-dex-weight") + 1] == "0.14"
    assert args[args.index("--max-xs-funding-vr-weight") + 1] == "0.04"

    cfg = ap.AutopilotConfig(
        enable_portable_alpha_overlay=True,
        max_portable_alpha_overlay_weight=0.25,
        portable_alpha_target_port_vol_pct=8.0,
    )
    alloc_usd = {
        "xs_funding_shock_paper": 40_000.0,
        "xs_funding_vr_paper": 30_000.0,
        "xs_clv_pressure_paper": 20_000.0,
        "tier0_lending_reserve": 160_000.0,
    }
    sleeves = {
        "xs_funding_shock_paper": {
            "active": True,
            "equity_usd": 51_500.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 0.2,
            "apr_pct": 25.0,
            "swept_share": 0.55,
            "closed_trades_count": 20,
            "obs_days": 2.0,
        },
        "xs_funding_vr_paper": {
            "active": True,
            "equity_usd": 49_400.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 1.2,
            "apr_pct": 3.4,
            "swept_share": 0.55,
            "closed_trades_count": 20,
            "obs_days": 2.0,
        },
        "xs_clv_pressure_paper": {
            "active": True,
            "equity_usd": 49_450.0,
            "starting_capital_usd": 50_000.0,
            "trailing_dd_pct": 1.1,
            "apr_pct": 3.4,
            "swept_share": 0.55,
            "closed_trades_count": 17,
            "obs_days": 2.0,
        },
    }
    pa = ap.compute_portable_alpha_overlay(
        alloc_usd,
        sleeves,
        portfolio_nav_usd=250_000.0,
        cfg=cfg,
        cusum_budget_scales={"xs_funding_vr_paper": 0.19, "xs_funding_shock_paper": 1.0},
        tier0_apr_pct=7.0,
    )
    ov = pa["overlay_usd"]
    assert ov.get("xs_funding_shock_paper", 0.0) > 0.0
    assert ov.get("xs_funding_vr_paper", 0.0) == 0.0  # Blocked by CUSUM scale < 0.75 and sub-Tier-0 APR
    assert ov.get("xs_clv_pressure_paper", 0.0) == 0.0  # Blocked by sub-Tier-0 APR


# --------------------------------------------------------------------------- P1: Scheduler scaling + Listing Short sweep


def test_p1_scheduler_forwards_utilization_boros_spot_perp_and_hourly_env_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HL_CEX_DEX_MAX_SLOTS", "12")
    monkeypatch.setenv("HL_CEX_DEX_SLOT_NOTIONAL_USD", "9000")
    monkeypatch.setenv("HL_CEX_DEX_PER_LEG_LEVERAGE", "2.5")
    monkeypatch.setenv("HL_CROSS_DEX_MAX_SLOTS", "12")
    monkeypatch.setenv("HL_CROSS_DEX_PER_LEG_LEVERAGE", "2.5")
    monkeypatch.setenv("HL_BOROS_ALLOW_SPREAD_MARKETS", "true")
    monkeypatch.setenv("HL_SPOT_PERP_HLP_RESERVE_SHARE", "0.0")
    monkeypatch.setenv("HL_LISTING_SHORT_IDLE_SWEEP", "true")
    monkeypatch.setenv("HL_AUTOPILOT_HOURLY", "true")
    monkeypatch.setenv("HL_STRESS_SCANNERS_HOURLY", "true")
    monkeypatch.setenv("HL_MM_PAUSE_WEEKEND_EQUITIES", "true")

    jobs = {j.name: j for j in build_job_specs()}

    cx_cmd = jobs["cex_dex_paper"].build_command(ROOT, tmp_path, False)
    assert cx_cmd[cx_cmd.index("--max-slots") + 1] == "12"
    assert cx_cmd[cx_cmd.index("--slot-notional-usd") + 1] == "9000"
    assert cx_cmd[cx_cmd.index("--per-leg-leverage") + 1] == "2.5"

    cd_cmd = jobs["cross_dex_paper"].build_command(ROOT, tmp_path, False)
    assert cd_cmd[cd_cmd.index("--max-slots") + 1] == "12"
    assert cd_cmd[cd_cmd.index("--per-leg-leverage") + 1] == "2.5"

    boros_cmd = jobs["boros_paper"].build_command(ROOT, tmp_path, False)
    assert "--allow-spread-markets" in boros_cmd
    assert "--no-allow-spread-markets" not in boros_cmd

    sp_cmd = jobs["spot_perp_paper"].build_command(ROOT, tmp_path, False)
    assert sp_cmd[sp_cmd.index("--hlp-reserve-share") + 1] == "0.0"

    ls_cmd = jobs["listing_short_paper"].build_command(ROOT, tmp_path, False)
    assert "--enable-idle-cash-sweep" in ls_cmd

    mm_cmd = jobs["mm_paper_queue"].build_command(ROOT, tmp_path, False)
    assert "--pause-on-weekend-equities" in mm_cmd

    # Hourly cadence opt-in runs on odd hours as well as even 4h boundaries
    assert jobs["autopilot_allocator"].should_run_at(datetime(2026, 12, 8, 9, 40, tzinfo=timezone.utc))
    assert jobs["hyperevm_defi_scan"].should_run_at(datetime(2026, 12, 8, 9, 32, tzinfo=timezone.utc))
    assert jobs["liq_funding_alpha"].should_run_at(datetime(2026, 12, 8, 9, 35, tzinfo=timezone.utc))


def test_p1_listing_short_idle_cash_sweep_accrues_tier0_yield(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        lsp,
        "_fetch_universe_and_marks",
        lambda client, info_url: ([{"name": "BTC"}, {"name": "ETH"}], {"BTC": 50_000.0, "ETH": 2_000.0}),
    )
    cfg = lsp.default_listing_short_config(
        starting_capital_usd=50_000.0,
        enable_idle_cash_sweep=True,
        idle_cash_lending_apr_pct=7.3,
    )
    t0 = 1_796_700_000_000
    r1 = lsp.run_listing_short_paper_tick(None, state_dir=tmp_path, cfg=cfg, now_ms=t0, force=True)  # type: ignore[arg-type]
    assert r1["skipped"] is False
    assert r1["summary"]["equity_usd"] == pytest.approx(50_000.0, abs=0.01)

    r2 = lsp.run_listing_short_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path,
        cfg=cfg,
        now_ms=t0 + 24 * 3_600_000,
        force=True,
    )
    assert r2["skipped"] is False
    # 50_000 * 7.3% / 365 = $10.00/day
    assert r2["summary"]["idle_yield_usd"] == pytest.approx(10.0, abs=0.15)
    assert r2["summary"]["equity_usd"] == pytest.approx(50_010.0, abs=0.15)


# --------------------------------------------------------------------------- P2: MM weekend pause, config_hash, compose


def test_p2_mm_pauses_hip3_tradfi_on_weekend_but_not_24x7_crypto() -> None:
    # Saturday 2026-12-05 15:00 UTC (Saturday 10:00 America/New_York)
    sat_ms = int(datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    params = mm.ASParams(pause_on_weekend_equities=True, weekend_spread_mult=1.5)

    _, pause_tsla = mm._resolve_session_vol_throttle(sat_ms, 2.0, params, coin="xyz:TSLA")
    _, pause_silver = mm._resolve_session_vol_throttle(sat_ms, 2.0, params, coin="xyz:SILVER")
    _, pause_btc = mm._resolve_session_vol_throttle(sat_ms, 2.0, params, coin="BTC")
    _, pause_hip3_btc = mm._resolve_session_vol_throttle(sat_ms, 2.0, params, coin="xyz:BTC")

    assert pause_tsla == "weekend_hip3_session_pause"
    assert pause_silver == "weekend_hip3_session_pause"
    assert pause_btc is None
    assert pause_hip3_btc is None


def test_p2_compute_config_hash_ignores_ephemeral_live_rates() -> None:
    @dataclass(frozen=True)
    class _DummyCfg:
        entry_z: float
        idle_cash_lending_apr_pct: float
        reserve_benchmark_apr_pct: float

    h1 = compute_config_hash(_DummyCfg(entry_z=2.2, idle_cash_lending_apr_pct=7.01, reserve_benchmark_apr_pct=6.95))
    h2 = compute_config_hash(_DummyCfg(entry_z=2.2, idle_cash_lending_apr_pct=7.48, reserve_benchmark_apr_pct=7.12))
    h3 = compute_config_hash(_DummyCfg(entry_z=2.5, idle_cash_lending_apr_pct=7.01, reserve_benchmark_apr_pct=6.95))

    assert h1 == h2
    assert h1 != h3


def test_p2_docker_compose_v2_dev_wires_profitability_waves_and_safety_pins() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.v2-dev.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    expected = {
        "HL_AP_MIN_CEX_DEX_WEIGHT": "0.28",
        "HL_AP_MIN_CROSS_DEX_WEIGHT": "0.14",
        "HL_AP_MIN_XS_FUNDING_SHOCK_WEIGHT": "0.14",
        "HL_AP_MIN_XSEC_ALPHA_WEIGHT": "0.08",
        "HL_AP_MIN_XS_FUNDING_VR_WEIGHT": "0.0",
        "HL_AP_MAX_XS_FUNDING_VR_WEIGHT": "0.04",
        "HL_CEX_DEX_MAX_SLOTS": "12",
        "HL_CEX_DEX_PER_LEG_LEVERAGE": "2.5",
        "HL_CROSS_DEX_MAX_SLOTS": "12",
        "HL_CROSS_DEX_PER_LEG_LEVERAGE": "2.5",
        "HL_BOROS_ALLOW_SPREAD_MARKETS": "true",
        "HL_SPOT_PERP_HLP_RESERVE_SHARE": "0.0",
        "HL_LISTING_SHORT_IDLE_SWEEP": "true",
        "HL_AUTOPILOT_HOURLY": "true",
        "HL_STRESS_SCANNERS_HOURLY": "true",
        "HL_MM_PAUSE_WEEKEND_EQUITIES": "true",
        "HL_ENABLE_TESTNET_EXECUTION": "false",
        "HL_TELEGRAM_ENABLED": "false",
    }
    for svc in ("worker-exec", "worker-batch"):
        env = services[svc]["environment"]
        for k, v in expected.items():
            assert env[k] == v, f"{svc}: {k} expected {v!r}, got {env.get(k)!r}"
    assert "./data-v2-dev:/app/data:ro" in services["backend"]["volumes"]
