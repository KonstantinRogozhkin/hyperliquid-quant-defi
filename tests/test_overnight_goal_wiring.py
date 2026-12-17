"""Integration tests for H1/H2/H5/H6 overnight wiring across Unified Portfolio tick, v2 API, and dev compose."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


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
