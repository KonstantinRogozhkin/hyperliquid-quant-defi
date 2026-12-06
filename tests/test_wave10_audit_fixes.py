"""Wave-10 regression tests: INV-09 vacuous truth, INV-12 CB halt, MM viability/toxicity, readiness neutrality, gates dedup/sign, epoch jitter."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_diagnostics_doctor as dd
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant.diagnostics.doctor import evaluate_system_invariants


def test_inv09_fails_when_all_mm_coins_paused_missing_calibration(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    mm_dir = tmp_path / "hl_mm_paper_queue"
    mm_dir.mkdir(parents=True, exist_ok=True)
    (mm_dir / "summary.json").write_text(
        json.dumps(
            {
                "active_universe": ["io:SNDK"],
                "summaries": {
                    "io:SNDK": {
                        "coin": "io:SNDK",
                        "paused": True,
                        "pause_reason": "missing_calibration",
                        "fills_count": 0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    invs, _, _ = evaluate_system_invariants(tmp_path, now_ms=now_ms)
    inv09 = next(x for x in invs if x["id"] == "INV-09")
    assert inv09["status"] == "FAIL"
    assert inv09["metric_value"] == 0.0


def test_inv09_passes_when_all_mm_coins_paused_by_protective_guard_with_fresh_cal(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    mm_dir = tmp_path / "hl_mm_paper_queue"
    mm_dir.mkdir(parents=True, exist_ok=True)
    (mm_dir / "summary.json").write_text(
        json.dumps(
            {
                "active_universe": ["BTC"],
                "summaries": {
                    "BTC": {
                        "coin": "BTC",
                        "paused": True,
                        "pause_reason": "wide_spread_adverse_pause",
                        "calibration_age_min": 1.0,
                        "fills_count": 0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    invs, _, _ = evaluate_system_invariants(tmp_path, now_ms=now_ms)
    inv09 = next(x for x in invs if x["id"] == "INV-09")
    assert inv09["status"] == "PASS"


def test_inv12_warns_when_halted_by_circuit_breaker_24h(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    (tmp_path / "hl_testnet_risk").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"equity_usd": 937.55, "perps_equity_usd": 937.55, "spot_usdc_usd": 0.0}),
        encoding="utf-8",
    )
    (tmp_path / "hl_testnet_audit.jsonl").write_text(
        json.dumps(
            {
                "ts_ms": now_ms - 60_000,
                "status": "halted_cb",
                "violations": ["circuit_breaker_halted"],
                "orders_placed": 0,
                "target_positions_count": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    invs, _, _ = evaluate_system_invariants(
        tmp_path,
        overview={"worker_status": {"testnet_execution_enabled": True}},
        now_ms=now_ms,
    )
    inv12 = next(x for x in invs if x["id"] == "INV-12")
    assert inv12["status"] == "WARN"
    assert "circuit breaker" in inv12["message"].lower()


def test_mm_diagnostics_viability_and_toxicity_exclude_zero_fill_coins(tmp_path: Path) -> None:
    mm_dir = tmp_path / "hl_mm_paper_queue"
    mm_dir.mkdir(parents=True, exist_ok=True)
    (mm_dir / "summary.json").write_text(
        json.dumps(
            {
                "active_universe": ["io:SNDK", "xyz:XYZ100"],
                "summaries": {
                    "io:SNDK": {
                        "coin": "io:SNDK",
                        "hip3_growth_mode": True,
                        "maker_fee_bps": 0.3,
                        "median_book_spread_bps": 0.94,  # half_spread = 0.47 < min_profitable 0.80
                        "fills_count": 10,
                        "vw_markout_5s_bps": -2.0,
                        "vw_markout_30s_bps": -5.0,
                    },
                    "xyz:XYZ100": {
                        "coin": "xyz:XYZ100",
                        "hip3_growth_mode": True,
                        "maker_fee_bps": 0.3,
                        "fills_count": 0,
                        "vw_markout_5s_bps": 99.0,  # synthetic fallback that must be excluded
                        "vw_markout_30s_bps": 99.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    diag = dd.build_mm_diagnostics_payload(tmp_path)
    assert diag["venue_fee_viability"]["hypercore"]["viable"] is False
    assert diag["venue_fee_viability"]["hip3_growth"]["viable"] is False
    assert diag["fill_toxicity_matrix"]["overall"]["coins_sampled"] == 1
    assert diag["fill_toxicity_matrix"]["overall"]["vw_markout_5s_bps"] == pytest.approx(-2.0)


def test_readiness_neutrality_uses_24h_peak_drift(tmp_path: Path) -> None:
    row = {
        "id": "xsec_alpha_paper",
        "days_tracked": 2,
        "net_delta_pct": 0.19,
        "neutrality_audit": {"max_net_directional_pct_nav": 7.22},
        "max_dd_net_pct": 1.0,
    }
    rd, _ = ar.compute_strategy_readiness_and_capacity(
        tmp_path,
        row,
        btc_exposure=None,
    )
    assert rd["axes"]["neutrality"] == pytest.approx(85.6, abs=0.2)


def test_gates_top_missed_excludes_non_positive_and_dedups_counterfactual(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    ma_dir = tmp_path / "hl_micro_alpha_paper"
    ma_dir.mkdir(parents=True, exist_ok=True)
    (ma_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 25_000.0,
                "last_tick_ms": now_ms,
                "gate_rejections": {"neg_funding_blocked": 1, "spread_gate": 2},
                "recent_gate_rejections": [
                    {
                        "ts_ms": now_ms - 10_000,
                        "symbol": "WLFI",
                        "venue": "hyperliquid",
                        "apr_pct": -934.07,
                        "reason": "neg_funding_blocked",
                        "shadow_net_pnl_24h_bps": -12.0,
                    },
                    {
                        "ts_ms": now_ms - 20_000,
                        "symbol": "SOXL",
                        "venue": "hyperliquid",
                        "apr_pct": 45.0,
                        "reason": "spread_gate",
                        "shadow_net_pnl_24h_bps": 15.0,
                    },
                    {
                        "ts_ms": now_ms - 30_000,
                        "symbol": "SOXL",
                        "venue": "hyperliquid",
                        "apr_pct": 45.0,
                        "reason": "spread_gate",
                        "shadow_net_pnl_24h_bps": 15.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    gates = td.build_gates_diagnostics_payload(tmp_path, window="24h")
    assert all(e["apr_pct"] > 0.0 for e in gates["top_missed_opportunities"])
    assert len(gates["top_missed_opportunities"]) == 2
    assert gates["rejected_counterfactual_24h"]["evaluated_count"] == 2  # WLFI + 1x SOXL


def test_deploy_epochs_meets_min_duration_tolerates_cron_jitter(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - 3_599_900  # 3599.9s (100ms short of 1.0h due to cron jitter)
    xs_dir = tmp_path / "hl_xsec_alpha_paper"
    xs_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"ts_ms": start_ms, "equity_usd": 50_000.0, "build_sha": "sha1", "config_hash": "cfg1"},
            {"ts_ms": now_ms, "equity_usd": 50_100.0, "build_sha": "sha1", "config_hash": "cfg1"},
        ]
    ).to_parquet(xs_dir / "ticks.parquet", index=False)

    res = td._compute_sleeve_deploy_epochs(
        tmp_path,
        "hl_xsec_alpha_paper",
        "xsec_alpha_paper",
        current_sha="sha1",
        min_epoch_hours=1.0,
    )
    assert res is not None
    assert res["current_epoch"]["meets_min_duration"] is True
