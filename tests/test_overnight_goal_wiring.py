"""Integration tests for H1/H2/H5/H6 overnight wiring across Unified Portfolio tick, v2 API, and dev compose."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest
import yaml

from hl_quant.api.app import create_app
from hl_quant.portfolio_optimizer import PortfolioOptimizerConfig
from scripts.analytics import run_hl_unified_portfolio_tick as unified_cli

ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _seed_overnight_workspace(data_root: Path, now_ms: int) -> dict[Path, str]:
    """Seed legacy sleeves, idle floor, and live stress-alpha snapshots."""
    files: dict[Path, dict[str, Any]] = {
        data_root / "hl_spot_perp_paper" / "state.json": {
            "equity_usd": 100_000.0,
            "apr_pct": 10.95,
            "deployed_frac": 0.80,
            "positions": {
                "BTC": {
                    "base_symbol": "BTC",
                    "direction": "forward",
                    "perp_notional_usd": 50_000.0,
                    "funding_apr_pct": 10.95,
                }
            },
        },
        data_root / "hl_xsec_alpha_paper" / "state.json": {
            "equity_usd": 80_000.0,
            "apr_pct": 16.0,
            "deployed_frac": 0.70,
            "betas": {"BTC": 1.0, "ETH": 1.05, "SOL": 1.25},
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 25_000.0, "alpha_bps": 24.0, "btc_beta": 1.05},
                "SOL": {"coin": "SOL", "signed_notional_usd": -25_000.0, "alpha_bps": -22.0, "btc_beta": 1.25},
            },
        },
        data_root / "hl_xs_funding_shock_paper" / "state.json": {
            "equity_usd": 60_000.0,
            "apr_pct": 14.0,
            "deployed_frac": 0.60,
            "positions": {
                # Opposes xsec_alpha on ETH and SOL -> produces structural netting savings
                "ETH": {"coin": "ETH", "side": "short", "notional_usd": 18_000.0, "alpha_bps": 16.0},
                "SOL": {"coin": "SOL", "side": "long", "notional_usd": 18_000.0, "alpha_bps": 16.0},
            },
        },
        data_root / "hl_stat_arb_paper" / "state.json": {
            "equity_usd": 50_000.0,
            "deployed_frac": 0.0,
            "positions_count": 0,
            "positions": {},
        },
        data_root / "hl_autopilot" / "state.json": {
            "config": {"min_stat_arb_weight": 0.18},
            "sleeves": {
                "spot_perp_paper": {"apr_pct": 10.95, "deployed_frac": 0.80, "positions_count": 1},
                "xsec_alpha_paper": {"apr_pct": 16.0, "deployed_frac": 0.70, "positions_count": 2},
                "xs_funding_shock_paper": {"apr_pct": 14.0, "deployed_frac": 0.60, "positions_count": 2},
            },
        },
        data_root / "hl_liq_funding_alpha" / "snapshot.json": {
            "observed_at_ms": now_ms,
            "liquidation_impulse_z": 1.2,
            "funding_micro": [
                {
                    "coin": "kPEPE",
                    "settlements_measured": 12,
                    "open_interest_usd": 28_000_000.0,
                    "net_capture_5m_bps": 32.0,
                    "receiver_side": "short",
                }
            ],
            "clusters": [
                {
                    "coin": "BTC",
                    "short_liq_0_2_usd": 2_500_000.0,
                    "long_liq_0_2_usd": 250_000.0,
                    "cascade_bias": "upside_squeeze",
                }
            ],
        },
        data_root / "hl_hyperevm_defi" / "snapshot.json": {
            "observed_at_ms": now_ms,
            "stable_peg_arb": [
                {
                    "pool_label": "PRJX V3 USDC/USDT0",
                    "direction": "USDC -> USDT0",
                    "net_peg_arb_bps": 7.5,
                    "slippage_5k_bps": 0.4,
                    "virtual_depth_usd": 14_000_000.0,
                }
            ],
            "lst_depeg_arb": [
                {
                    "pool_label": "Nest kHYPE/WHYPE",
                    "base_symbol": "kHYPE",
                    "nav_discount_bps": 11.0,
                    "pool_fee_bps": 1.0,
                    "slippage_25k_bps": 2.0,
                    "onchain_tvl_usd": 2_000_000.0,
                }
            ],
        },
    }

    originals: dict[Path, str] = {}
    for path, doc in files.items():
        _write_json(path, doc)
        originals[path] = path.read_text(encoding="utf-8")
    return originals


def test_unified_portfolio_tick_wires_stress_alpha_intents_and_honest_30pct_yield_bridge(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_800_000_000
    equity_usd = 250_000.0
    originals = _seed_overnight_workspace(data_root, now_ms)

    legacy_intents = unified_cli.collect_strategy_target_intents(data_root, now_ms=now_ms)
    state = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=equity_usd,
        now_ms=now_ms,
        optimizer_cfg=PortfolioOptimizerConfig(
            max_coin_weight=0.20,
            max_gross_leverage=1.50,
            max_net_dollar_frac=0.02,
            max_net_beta=0.03,
            min_trade_notional_usd=25.0,
        ),
    )

    # 1. Stress-alpha intents participated in unified optimization and persisted cleanly
    assert "stress_alpha" in state
    sa = state["stress_alpha"]
    assert sa["liq_funding_count"] == 2
    assert sa["defi_arb_count"] == 2
    assert len(sa["intents"]) == 4
    assert 0.0 < sa["total_notional_usd"] <= equity_usd * 0.08 + 1e-6
    assert sa["expected_weighted_alpha_bps"] > 0.0

    assert state["intents_count"] == len(legacy_intents) + len(sa["intents"])
    assert "liq_funding_alpha" in state["strategies_contributing"]
    assert "hyperevm_defi_arb" in state["strategies_contributing"]

    # 2. Honest strictly-additive 20% primary APY yield bridge persisted cleanly
    assert "yield_target" in state
    yt = state["yield_target"]
    assert yt["target_net_apy_pct"] == pytest.approx(20.0)
    assert yt["baseline_sleeve_apy_pct"] > 0.0
    assert yt["yield_stack_contribution_apy_pct"] > 0.0
    assert yt["idle_floor_reallocation_gain_apy_pct"] > 0.0
    assert yt["cross_sleeve_netting_savings_apy_pct"] > 0.0
    assert yt["stress_alpha_gain_apy_pct"] > 0.0

    additive_sum = (
        yt["baseline_sleeve_apy_pct"]
        + yt["yield_stack_contribution_apy_pct"]
        + yt["idle_floor_reallocation_gain_apy_pct"]
        + yt["cross_sleeve_netting_savings_apy_pct"]
        + yt["stress_alpha_gain_apy_pct"]
    )
    assert yt["current_expected_net_apy_pct"] == pytest.approx(additive_sum, abs=1e-3)
    assert yt["gap_to_target_apy_pct"] == pytest.approx(
        max(0.0, 20.0 - yt["current_expected_net_apy_pct"]), abs=1e-3
    )
    expected_progress = min(100.0, (yt["current_expected_net_apy_pct"] / 20.0) * 100.0)
    assert yt["progress_pct"] == pytest.approx(expected_progress, abs=0.02)
    assert yt["on_track_for_target"] is (yt["current_expected_net_apy_pct"] >= 20.0 - 1e-9)
    assert isinstance(yt["top_levers"], list) and len(yt["top_levers"]) >= 5

    # 3. Persisted state.json matches returned state and never mutates any legacy input files
    state_path = data_root / "hl_unified_portfolio" / "state.json"
    assert json.loads(state_path.read_text(encoding="utf-8")) == state
    for path, orig_txt in originals.items():
        assert path.read_text(encoding="utf-8") == orig_txt


def test_v2_architecture_surfaces_compact_stress_alpha_and_yield_target_additively(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_800_000_000

    # 1. Legacy state.json without stress_alpha / yield_target -> omitted cleanly for 100% backward compat
    legacy_state = {
        "observed_at_ms": now_ms,
        "equity_usd": 250_000.0,
        "intents_count": 4,
        "pretrade_netting_efficiency_pct": 25.0,
        "estimated_fee_savings_usd": 12.0,
        "net_dollar_frac": 0.002,
        "net_btc_beta": 0.005,
        "gross_leverage": 1.1,
        "solve_ms": 2.4,
        "converged": True,
        "treasury": {
            "hlp_weight": 0.03,
            "unswept_cash_pct": 0.0,
            "blended_idle_apr_pct": 6.5,
            "free_collateral_usd": 180_000.0,
        },
    }
    _write_json(data_root / "hl_unified_portfolio" / "state.json", legacy_state)

    app = create_app(data_root=data_root, build_sha="overnight-dev", warmup=False)
    client = TestClient(app)

    r_legacy = client.get("/api/v1/v2/architecture")
    assert r_legacy.status_code == 200
    up_legacy = r_legacy.json()["unified_portfolio"]
    assert up_legacy["present"] is True
    assert "stress_alpha" not in up_legacy
    assert "yield_target" not in up_legacy

    # 2. Full tick state with stress_alpha & yield_target -> surfaced compactly (no raw intents array)
    _seed_overnight_workspace(data_root, now_ms)
    tick_state = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=250_000.0,
        now_ms=now_ms + 1_000,
    )

    r_full = client.get("/api/v1/v2/architecture")
    assert r_full.status_code == 200
    up_full = r_full.json()["unified_portfolio"]

    assert "stress_alpha" in up_full
    sa_api = up_full["stress_alpha"]
    assert set(sa_api.keys()) == {
        "intents_count",
        "liq_funding_count",
        "defi_arb_count",
        "total_notional_usd",
        "expected_weighted_alpha_bps",
    }
    assert "intents" not in sa_api
    assert sa_api["intents_count"] == 4
    assert sa_api["liq_funding_count"] == 2
    assert sa_api["defi_arb_count"] == 2
    assert sa_api["total_notional_usd"] == pytest.approx(tick_state["stress_alpha"]["total_notional_usd"])
    assert sa_api["expected_weighted_alpha_bps"] == pytest.approx(
        tick_state["stress_alpha"]["expected_weighted_alpha_bps"]
    )

    assert "yield_target" in up_full
    yt_api = up_full["yield_target"]
    assert set(yt_api.keys()) == {
        "target_net_apy_pct",
        "current_expected_net_apy_pct",
        "gap_to_target_apy_pct",
        "progress_pct",
        "cross_sleeve_netting_savings_apy_pct",
        "idle_floor_reallocation_gain_apy_pct",
        "stress_alpha_gain_apy_pct",
        "on_track_for_target",
        "top_levers",
    }
    assert yt_api["target_net_apy_pct"] == pytest.approx(20.0)
    assert yt_api["current_expected_net_apy_pct"] == pytest.approx(
        tick_state["yield_target"]["current_expected_net_apy_pct"]
    )
    assert yt_api["gap_to_target_apy_pct"] == pytest.approx(
        tick_state["yield_target"]["gap_to_target_apy_pct"]
    )
    assert yt_api["progress_pct"] == pytest.approx(tick_state["yield_target"]["progress_pct"])
    assert yt_api["cross_sleeve_netting_savings_apy_pct"] == pytest.approx(
        tick_state["yield_target"]["cross_sleeve_netting_savings_apy_pct"]
    )
    assert yt_api["idle_floor_reallocation_gain_apy_pct"] == pytest.approx(
        tick_state["yield_target"]["idle_floor_reallocation_gain_apy_pct"]
    )
    assert yt_api["stress_alpha_gain_apy_pct"] == pytest.approx(
        tick_state["yield_target"]["stress_alpha_gain_apy_pct"]
    )
    assert yt_api["on_track_for_target"] is tick_state["yield_target"]["on_track_for_target"]
    assert len(yt_api["top_levers"]) == len(tick_state["yield_target"]["top_levers"])


def test_docker_compose_v2_dev_activates_optimization_flags_and_preserves_all_safety_invariants() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.v2-dev.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    expected_worker_flags = {
        "HL_SPOT_PERP_ALLOW_BASELINE_CARRY": "true",
        "HL_ENABLE_SOFT_PERSISTENCE_ENTRY": "true",
        "HL_MICRO_ALPHA_ADAPTIVE_L2_CLIP": "true",
        "HL_MM_TOXIC_EVICTION_ENABLED": "true",
        "HL_MM_FAST_SCRATCH_SEC": "12.0",
        "HL_XSEC_USE_RL_ENSEMBLE": "true",
        "HL_AP_MAX_YIELD_STACK_WEIGHT": "0.50",
    }
    for svc_name in ("worker-exec", "worker-batch"):
        env = services[svc_name]["environment"]
        for key, expected in expected_worker_flags.items():
            assert env[key] == expected, f"{svc_name}: {key} mismatch"
        assert env["HL_ENABLE_TESTNET_EXECUTION"] == "false"
        assert env["HL_TELEGRAM_ENABLED"] == "false"

    ll_svc = services["low-latency-runner"]
    ll_env = ll_svc["environment"]
    assert ll_env["HL_MM_FAST_SCRATCH_SEC"] == "12.0"
    assert ll_env["HL_MM_UNIFIED_UNIVERSE"] == "true"
    assert ll_env["HL_LL_RECORD_SHADOW_LEDGER"] == "true"
    assert ll_env["HL_ENABLE_TESTNET_EXECUTION"] == "false"
    assert "--dry-run" in ll_svc["command"]

    backend_vols = [str(v) for v in services["backend"]["volumes"]]
    assert "./data-v2-dev:/app/data:ro" in backend_vols
    assert not any(v.endswith(":rw") for v in backend_vols)
