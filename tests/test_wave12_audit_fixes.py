"""Regression tests for Wave 12 system audit fixes (INV-09, MM starvation, gates 24h)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import httpx
import pytest

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.hl_telemetry_diagnostics import build_gates_diagnostics_payload


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_inv09_starved_mm_universe_message_is_clear(tmp_path: Path) -> None:
    """INV-09 must not emit '0 active ...; 0 calibrated ... are halted' when universe is starved."""
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "observed_at_ms": 1_800_000_000_000,
            "summaries": {
                "io:ANTH": {
                    "coin": "io:ANTH",
                    "paused": True,
                    "pause_reason": "missing_calibration",
                    "tkan_alpha_ic": 0.1,
                }
            },
        },
    )
    invariants, _, _ = evaluate_system_invariants(tmp_path, window="24h")
    inv09 = next(i for i in invariants if i["id"] == "INV-09")
    assert inv09["status"] == "FAIL"
    assert "0 active MM symbols" in inv09["message"]
    assert "0 calibrated symbol(s) are halted" not in inv09["message"]


def test_mm_auto_discovery_falls_back_to_fresh_calibrated_hip3_coins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When discover_mm_target_coins returns only an uncalibrated coin, fall back to freshly calibrated HIP-3 coins."""
    now_ms = 1_800_000_000_000
    _write_json(
        tmp_path / "hl_mm_calibration" / "calibration.json",
        {
            "io:NBIS": {
                "calibration_ok": True,
                "observed_at_ms": now_ms - 5 * 60_000,
                "r2_fit": 0.85,
                "implied_min_half_spread_bps": 1.2,
                "adverse_term_bps": 0.9,
                "kappa_per_bp": 0.5,
                "sigma_1s_bps": 2.0,
            }
        },
    )

    monkeypatch.setattr("hl_quant.apps.mm_as.queue.coins.discover_mm_target_coins", lambda *a, **kw: ("io:ANTH",))

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("type") == "l2Book":
            return httpx.Response(
                200,
                json={
                    "levels": [
                        [{"px": "100.0", "sz": "10.0"}],
                        [{"px": "100.1", "sz": "10.0"}],
                    ]
                },
            )
        return httpx.Response(200, json={})

    client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    params = mm.ASParams.retargeted_hip3_growth(
        hip3_growth_only=True,
        require_fresh_calibration=True,
    )
    res = mm.run_mm_paper_queue_tick(
        client=client,
        data_root=tmp_path,
        params=params,
        now_ms=now_ms,
        growth_mode_by_coin={"io:NBIS": True},
    )
    assert res["active_universe"] == ["io:NBIS"]
    assert "io:NBIS" in res["summaries"]
    assert res["summaries"]["io:NBIS"]["paused"] is False


def test_gates_24h_uses_windowed_testnet_fills_and_audit_blocks(tmp_path: Path) -> None:
    """gates?window=24h must use tn_attr['windows']['24h']['fills_count'] (not lifetime total_fills) and audit blocks."""
    now_ms = 1_800_000_000_000
    _write_json(
        tmp_path / "hl_testnet_risk" / "latest.json",
        {"observed_at_ms": now_ms, "equity_usd": 937.55},
    )
    _write_json(
        tmp_path / "hl_testnet_attribution" / "attribution.json",
        {
            "observed_at_ms": now_ms,
            "total_fills": 282,
            "windowed_attribution": {"24h": {"fills_count": 0}, "7d": {"fills_count": 12}},
        },
    )
    audit_path = tmp_path / "hl_testnet_audit.jsonl"
    audit_path.write_text(
        "\n".join(
            [
                "{malformed_json_line",
                json.dumps(
                    {
                        "ts_ms": now_ms - 48 * 3_600_000,
                        "oracle_band_blocked_coins": ["OLD"],
                    }
                ),
                json.dumps(
                    {
                        "ts_ms": now_ms - 2 * 3_600_000,
                        "mode": "dry_run",
                        "oracle_band_blocked_coins": ["DRYRUN_COIN"],
                    }
                ),
                json.dumps(
                    {
                        "ts_ms": now_ms - 2 * 3_600_000,
                        "mode": "testnet_alo",
                        "oracle_band_blocked_coins": ["AVAX"],
                        "allowlist_blocked_coins": ["AVAX", "TRUMP", "WLFI"],
                        "thin_book_blocked_coins": ["INIT", "SEI"],
                        "l2_liquidity_rejections": {
                            "INIT": ["spread_bps=62.0 > 45.0"],
                            "SEI": ["depth_usd=120.0 < 250.0"],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    gates = build_gates_diagnostics_payload(tmp_path, window="24h")
    tn = gates["by_strategy"]["testnet_executor"]
    assert tn["passed"] == 0
    assert tn["rejected"] == 5
    assert tn["counts_by_reason"] == {
        "spread_gate": 1,
        "l2_slippage": 1,
        "book_mark_div": 1,
        "liquidity_gate": 2,
    }
    # Spread-only rejection INIT must be a sole blocker for spread_gate (no synthetic l2_slippage co-failure)
    assert tn["gate_breakdown"]["spread_gate"]["sole_blocker_count"] == 1
    assert tn["pass_rate_pct"] == 0.0

    # since_deploy without explicit fill evidence keeps passed=None and pass_rate_pct=None (never 0/282)
    built_at_iso = datetime.fromtimestamp((now_ms - 6 * 3_600_000) / 1000.0, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    gates_sd = build_gates_diagnostics_payload(
        tmp_path, window="since_deploy", build_sha="test_sha", built_at=built_at_iso
    )
    tn_sd = gates_sd["by_strategy"]["testnet_executor"]
    assert tn_sd["passed"] is None
    assert tn_sd["rejected"] == 5
    assert tn_sd["pass_rate_pct"] is None
