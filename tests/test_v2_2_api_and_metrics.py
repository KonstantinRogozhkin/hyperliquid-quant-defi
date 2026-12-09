"""Tests for Architecture v2.1/v2.2 read-only API endpoint and OpenMetrics gauges."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

from fastapi.testclient import TestClient
import pytest

from hl_quant.api.app import (
    _EXTRA_CACHE_PATHS,
    ARTIFACT_FILES,
    ARTIFACT_SLA_MINUTES,
    build_v2_architecture_payload,
    create_app,
)
from hl_quant.metrics import V2_ARCHITECTURE_ARTIFACT_PATHS, render_prometheus_metrics

V2_GAUGE_NAMES: tuple[str, ...] = (
    "hl_v2_order_ledger_open_orders",
    "hl_v2_order_ledger_total_events",
    "hl_v2_order_ledger_last_recon_ok",
    "hl_v2_market_data_ws_connected",
    "hl_v2_market_data_stale_coins",
    "hl_v2_market_data_dropped_messages",
    "hl_v2_unified_netting_efficiency_pct",
    "hl_v2_unified_unswept_cash_pct",
    "hl_v2_unified_hlp_weight",
    "hl_v2_shadow_candidates_count",
    "hl_v2_shadow_approved_count",
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _parse_gauge_samples(prom_text: str) -> dict[str, float]:
    samples: dict[str, float] = {}
    for line in prom_text.splitlines():
        if not line or line.startswith("#"):
            continue
        metric_part, _, val_part = line.rpartition(" ")
        name = metric_part.split("{", 1)[0]
        val = float(val_part)
        assert math.isfinite(val), f"Non-finite Prometheus sample: {line}"
        samples[name] = val
    return samples


def _populate_v2_artifacts(root: Path) -> None:
    _write_json(
        root / "hl_order_ledger" / "summary.json",
        {
            "observed_at_ms": 1_796_100_000_000,
            "total_events": 128,
            "open_orders_count": 4,
            "open_orders": [{"cloid": "0x1"}, {"cloid": "0x2"}, {"cloid": "0x3"}, {"cloid": "0x4"}],
            "net_positions": {"BTC": 0.25, "ETH": -3.5},
            "last_reconciliation": {
                "run_id": 7,
                "ts_ms": 1_796_099_999_000,
                "ok": True,
                "breaches": [],
                "summary": {"ok": True},
            },
        },
    )
    _write_json(
        root / "hl_market_data_bus" / "snapshot.json",
        {
            "schema_version": 1,
            "seq": 9876,
            "ts_ms": 1_796_100_001_000,
            "bbo_by_coin": {
                "BTC": [99995.0, 100005.0, 1_796_100_001_000],
                "ETH": [2999.0, 3001.0, 1_796_100_001_000],
                "SOL": [199.5, 200.5, 1_796_100_001_000],
            },
            "books_by_coin": {
                "BTC": {"coin": "BTC", "best_bid": 99995.0, "best_ask": 100005.0},
                "ETH": {"coin": "ETH", "best_bid": 2999.0, "best_ask": 3001.0},
            },
            "recent_trades_by_coin": {
                "BTC": [{"px": 100000.0, "sz": 0.5, "side": "B", "ts_ms": 1_796_100_000_500}] * 25,
            },
            "stale_coins": ["SOL"],
            "ws_connected": True,
            "reconnect_count": 2,
            "dropped_messages": 5,
        },
    )
    _write_json(
        root / "hl_low_latency_runner" / "state.json",
        {
            "observed_at_ms": 1_796_100_002_000,
            "status": "running",
            "halted": False,
            "halt_reason": None,
            "mm_quotes_refreshed": 19,
            "stale_quotes_cancelled": 3,
            "cycle_latency_us": 14.25,
            "active_quotes_count": 6,
        },
    )
    _write_json(
        root / "hl_unified_portfolio" / "state.json",
        {
            "observed_at_ms": 1_796_100_003_000,
            "equity_usd": 250_000.0,
            "intents_count": 11,
            "pretrade_netting_efficiency_pct": 42.5,
            "estimated_fee_savings_usd": 18.75,
            "net_dollar_frac": 0.004,
            "net_btc_beta": 0.012,
            "gross_leverage": 1.35,
            "solve_ms": 6.4,
            "converged": True,
            "treasury": {
                "hlp_weight": 0.045,
                "unswept_cash_pct": 0.25,
                "blended_idle_apr_pct": 8.65,
                "free_collateral_usd": 175_000.0,
            },
        },
    )
    _write_json(
        root / "hl_shadow" / "report.json",
        {
            "observed_at_ms": 1_796_100_004_000,
            "strategy_id": "mm_as",
            "active_config_version": "v2.2.1",
            "active_config_sha256": "0123456789abcdef",
            "build_sha": "d9a77f6abcde",
            "candidates_count": 3,
            "approved_count": 1,
            "decisions": [
                {
                    "candidate_id": "cand_fast_skew",
                    "verdict": "PROMOTE",
                    "approved": True,
                    "reasons": ["all_gates_passed"],
                    "paired_tstat": 2.31,
                    "sharpe_delta": 0.42,
                },
                {
                    "candidate_id": "cand_wide_spread",
                    "verdict": "HOLD",
                    "approved": False,
                    "reasons": ["insufficient_clean_hours:36.00<72.00"],
                    "paired_tstat": 0.85,
                    "sharpe_delta": 0.09,
                },
            ],
        },
    )


def test_v2_paths_cache_only_and_not_required_sla() -> None:
    scheduled_v2_rel_to_key = {
        "hl_unified_portfolio/state.json": "unified_portfolio_shadow",
        "hl_shadow/report.json": "shadow_runner_eval",
    }
    for key, rel in V2_ARCHITECTURE_ARTIFACT_PATHS.items():
        assert rel in _EXTRA_CACHE_PATHS
        sla_key = scheduled_v2_rel_to_key.get(rel)
        if sla_key is not None:
            assert ARTIFACT_FILES[sla_key] == rel
            assert sla_key in ARTIFACT_SLA_MINUTES
        else:
            assert rel not in ARTIFACT_FILES.values()
            assert key not in ARTIFACT_FILES
            assert key not in ARTIFACT_SLA_MINUTES


def test_v2_architecture_endpoint_empty_data_root(tmp_path: Path) -> None:
    app = create_app(data_root=tmp_path, build_sha="deadbeef")
    client = TestClient(app)

    resp = client.get("/api/v1/v2/architecture")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"

    body = resp.json()
    assert isinstance(body["observed_at_utc"], str) and body["observed_at_utc"].endswith("UTC")
    assert body["order_ledger"] == {
        "present": False,
        "observed_at_ms": None,
        "total_events": 0,
        "open_orders_count": 0,
        "net_positions_count": 0,
        "last_reconciliation_ok": None,
        "last_reconciliation_breaches_count": 0,
    }
    assert body["market_data_bus"] == {
        "present": False,
        "seq": 0,
        "ts_ms": None,
        "ws_connected": False,
        "reconnect_count": 0,
        "dropped_messages": 0,
        "coins_count": 0,
        "stale_coins_count": 0,
        "stale_coins": [],
    }
    assert body["low_latency_runner"] == {
        "present": False,
        "observed_at_ms": None,
        "status": None,
        "halted": False,
        "halt_reason": None,
        "mm_quotes_refreshed": 0,
        "stale_quotes_cancelled": 0,
        "cycle_latency_us": None,
        "active_quotes_count": 0,
    }
    assert body["unified_portfolio"] == {
        "present": False,
        "observed_at_ms": None,
        "equity_usd": None,
        "intents_count": 0,
        "pretrade_netting_efficiency_pct": None,
        "estimated_fee_savings_usd": None,
        "net_dollar_frac": None,
        "net_btc_beta": None,
        "gross_leverage": None,
        "solve_ms": None,
        "converged": None,
        "treasury": {
            "hlp_weight": None,
            "unswept_cash_pct": None,
            "blended_idle_apr_pct": None,
            "free_collateral_usd": None,
        },
    }
    assert body["shadow_runner"] == {
        "present": False,
        "observed_at_ms": None,
        "strategy_id": None,
        "active_config_version": None,
        "active_config_sha256": None,
        "build_sha": None,
        "candidates_count": 0,
        "approved_count": 0,
        "decisions": [],
    }


def test_v2_architecture_endpoint_populated_compact_and_cache_invalidation(tmp_path: Path) -> None:
    app = create_app(data_root=tmp_path, build_sha="deadbeef")
    client = TestClient(app)

    # Prime empty cache first
    r0 = client.get("/api/v1/v2/architecture")
    assert r0.status_code == 200
    assert r0.json()["order_ledger"]["present"] is False

    # Populate all 5 v2 artifacts; _EXTRA_CACHE_PATHS must invalidate cache immediately
    _populate_v2_artifacts(tmp_path)
    resp = client.get("/api/v1/v2/architecture")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"

    body = resp.json()
    assert body["order_ledger"] == {
        "present": True,
        "observed_at_ms": 1_796_100_000_000,
        "total_events": 128,
        "open_orders_count": 4,
        "net_positions_count": 2,
        "last_reconciliation_ok": True,
        "last_reconciliation_breaches_count": 0,
    }
    # Compact market_data_bus summary must never dump raw trades/books arrays
    assert body["market_data_bus"] == {
        "present": True,
        "seq": 9876,
        "ts_ms": 1_796_100_001_000,
        "ws_connected": True,
        "reconnect_count": 2,
        "dropped_messages": 5,
        "coins_count": 3,
        "stale_coins_count": 1,
        "stale_coins": ["SOL"],
    }
    assert "recent_trades_by_coin" not in body["market_data_bus"]
    assert "books_by_coin" not in body["market_data_bus"]
    assert "bbo_by_coin" not in body["market_data_bus"]

    assert body["low_latency_runner"] == {
        "present": True,
        "observed_at_ms": 1_796_100_002_000,
        "status": "running",
        "halted": False,
        "halt_reason": None,
        "mm_quotes_refreshed": 19,
        "stale_quotes_cancelled": 3,
        "cycle_latency_us": 14.25,
        "active_quotes_count": 6,
    }
    assert body["unified_portfolio"] == {
        "present": True,
        "observed_at_ms": 1_796_100_003_000,
        "equity_usd": 250_000.0,
        "intents_count": 11,
        "pretrade_netting_efficiency_pct": 42.5,
        "estimated_fee_savings_usd": 18.75,
        "net_dollar_frac": 0.004,
        "net_btc_beta": 0.012,
        "gross_leverage": 1.35,
        "solve_ms": 6.4,
        "converged": True,
        "treasury": {
            "hlp_weight": 0.045,
            "unswept_cash_pct": 0.25,
            "blended_idle_apr_pct": 8.65,
            "free_collateral_usd": 175_000.0,
        },
    }
    assert body["shadow_runner"]["present"] is True
    assert body["shadow_runner"]["strategy_id"] == "mm_as"
    assert body["shadow_runner"]["active_config_version"] == "v2.2.1"
    assert body["shadow_runner"]["active_config_sha256"] == "0123456789abcdef"
    assert body["shadow_runner"]["build_sha"] == "d9a77f6abcde"
    assert body["shadow_runner"]["candidates_count"] == 3
    assert body["shadow_runner"]["approved_count"] == 1
    assert len(body["shadow_runner"]["decisions"]) == 2


def test_v2_architecture_redacts_private_keys_bot_tokens_and_evm_addresses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_EXPOSE_ACCOUNT_ADDRESS", raising=False)
    fake_priv_key = "0x" + ("ab" * 32)
    fake_bare_key = "cd" * 32
    fake_evm_addr = "0x1111222233334444555566667777888899990000"
    fake_bot_tok = "bot987654321:AAHSecretTelegramBotToken12345"

    _write_json(
        tmp_path / "hl_low_latency_runner" / "state.json",
        {
            "observed_at_ms": 1_796_100_005_000,
            "status": "halted",
            "halted": True,
            "halt_reason": (
                f"signer failed for {fake_evm_addr} with key={fake_priv_key} "
                f"and telegram={fake_bot_tok}"
            ),
            "mm_quotes_refreshed": 0,
            "stale_quotes_cancelled": 2,
            "cycle_latency_us": 9.5,
            "active_quotes_count": 0,
        },
    )
    _write_json(
        tmp_path / "hl_shadow" / "report.json",
        {
            "observed_at_ms": 1_796_100_005_000,
            "strategy_id": "mm_as",
            "active_config_version": "v2.2.1",
            "active_config_sha256": "0123456789abcdef",
            "build_sha": "d9a77f6",
            "candidates_count": 1,
            "approved_count": 0,
            "decisions": [
                {
                    "candidate_id": "cand_1",
                    "verdict": "REJECT",
                    "approved": False,
                    "reasons": [f"leaked {fake_bare_key} for wallet {fake_evm_addr}"],
                }
            ],
        },
    )

    app = create_app(data_root=tmp_path, build_sha="deadbeef")
    client = TestClient(app)
    resp = client.get("/api/v1/v2/architecture")
    assert resp.status_code == 200
    raw_text = resp.text

    # No raw secrets or unmasked EVM addresses may ever appear in the response
    assert fake_priv_key not in raw_text
    assert fake_bare_key not in raw_text
    assert fake_evm_addr not in raw_text
    assert fake_bot_tok not in raw_text

    body = resp.json()
    halt_reason = body["low_latency_runner"]["halt_reason"]
    assert "0x[REDACTED_KEY]" in halt_reason
    assert "bot[REDACTED]" in halt_reason
    assert "0x1111...0000" in halt_reason

    decision_reason = body["shadow_runner"]["decisions"][0]["reasons"][0]
    assert "0x[REDACTED_KEY]" in decision_reason
    assert "0x1111...0000" in decision_reason
    # Short 16-hex config hash remains intact
    assert body["shadow_runner"]["active_config_sha256"] == "0123456789abcdef"


def test_v2_metrics_defaults_when_absent_and_exact_values_when_present(tmp_path: Path) -> None:
    # 1. Empty data_root (and direct call with no data_root) -> safe finite defaults (0)
    for prom_text in (
        render_prometheus_metrics({}),
        render_prometheus_metrics({}, data_root=tmp_path),
    ):
        samples = _parse_gauge_samples(prom_text)
        for metric_name in V2_GAUGE_NAMES:
            assert metric_name in samples, f"Missing v2 metric {metric_name}"
            assert samples[metric_name] == 0.0

    # 2. Populated v2 JSON artifacts -> exact numeric values via both metrics.py and /api/v1/metrics
    _populate_v2_artifacts(tmp_path)
    direct_prom = render_prometheus_metrics({}, data_root=tmp_path)
    app = create_app(data_root=tmp_path, build_sha="deadbeef")
    client = TestClient(app)
    http_resp = client.get("/api/v1/metrics")
    assert http_resp.status_code == 200
    assert http_resp.headers["cache-control"] == "no-store"

    expected = {
        "hl_v2_order_ledger_open_orders": 4.0,
        "hl_v2_order_ledger_total_events": 128.0,
        "hl_v2_order_ledger_last_recon_ok": 1.0,
        "hl_v2_market_data_ws_connected": 1.0,
        "hl_v2_market_data_stale_coins": 1.0,
        "hl_v2_market_data_dropped_messages": 5.0,
        "hl_v2_unified_netting_efficiency_pct": 42.5,
        "hl_v2_unified_unswept_cash_pct": 0.25,
        "hl_v2_unified_hlp_weight": 0.045,
        "hl_v2_shadow_candidates_count": 3.0,
        "hl_v2_shadow_approved_count": 1.0,
    }
    for prom_text in (direct_prom, http_resp.text):
        samples = _parse_gauge_samples(prom_text)
        for metric_name, expected_val in expected.items():
            assert samples[metric_name] == pytest.approx(expected_val, abs=1e-9), metric_name

    # 3. Reconciliation breach flips hl_v2_order_ledger_last_recon_ok to 0
    _write_json(
        tmp_path / "hl_order_ledger" / "summary.json",
        {
            "observed_at_ms": 1_796_100_010_000,
            "total_events": 130,
            "open_orders_count": 2,
            "net_positions": {"BTC": 0.1},
            "last_reconciliation": {"ok": False, "breaches": ["position_drift:BTC:150.0"]},
        },
    )
    breach_samples = _parse_gauge_samples(render_prometheus_metrics({}, data_root=tmp_path))
    assert breach_samples["hl_v2_order_ledger_last_recon_ok"] == 0.0
    assert breach_samples["hl_v2_order_ledger_open_orders"] == 2.0
    assert breach_samples["hl_v2_order_ledger_total_events"] == 130.0


def test_backend_and_metrics_never_import_or_open_sqlite3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # AST check: neither api/app.py nor metrics.py may import sqlite3 or order_ledger
    repo_root = Path(__file__).resolve().parents[1]
    for rel_src in ("src/hl_quant/api/app.py", "src/hl_quant/metrics.py"):
        tree = ast.parse((repo_root / rel_src).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "sqlite3", f"{rel_src} must never import sqlite3"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("sqlite3"), f"{rel_src} must never import sqlite3"
                assert "order_ledger" not in mod, f"{rel_src} must never import order_ledger"

    # Runtime check: even if a .sqlite3 file exists on disk, sqlite3.connect is never called
    _populate_v2_artifacts(tmp_path)
    fake_db = tmp_path / "hl_order_ledger" / "order_ledger.sqlite3"
    fake_db.write_bytes(b"SQLite format 3\x00dummy")

    def _forbid_sqlite(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("backend and metrics must never open sqlite3 files")

    monkeypatch.setattr(sqlite3, "connect", _forbid_sqlite)

    payload = build_v2_architecture_payload(tmp_path)
    assert payload["order_ledger"]["present"] is True

    app = create_app(data_root=tmp_path, build_sha="deadbeef")
    client = TestClient(app)
    assert client.get("/api/v1/v2/architecture").status_code == 200
    assert client.get("/api/v1/metrics").status_code == 200
    assert "hl_v2_order_ledger_open_orders 4" in render_prometheus_metrics({}, data_root=tmp_path)
