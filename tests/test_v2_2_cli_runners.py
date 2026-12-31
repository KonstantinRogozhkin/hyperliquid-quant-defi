"""Comprehensive unit and CLI tests for Architecture v2.2 runtime entrypoints:
- scripts/ops/run_hl_low_latency_runner.py
- scripts/analytics/run_hl_unified_portfolio_tick.py
- scripts/analytics/run_hl_shadow_tick.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from hl_quant.apps.low_latency_runner import LowLatencyRunnerConfig
from hl_quant.market_data_bus import (
    MarketDataBus,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)

from scripts.ops import run_hl_low_latency_runner as ll_cli


def _publish_snapshot(
    data_root: Path,
    *,
    ts_ms: int,
    coins_bbo: list[tuple[str, float, float]] | None = None,
    ws_connected: bool = True,
) -> Path:
    store = SharedMarketSnapshotStore(default_market_snapshot_path(data_root))
    bus = MarketDataBus(snapshot_store=store, max_stale_ms=10_000)
    bus.ws_connected = ws_connected
    items = coins_bbo or [
        ("ETH", 3000.0, 3000.6),
        ("SOL", 150.0, 150.06),
        ("AVAX", 35.0, 35.02),
        ("xyz:NVDA", 140.0, 140.14),
    ]
    for coin, bid, ask in items:
        bus.ingest_ws_message(
            {
                "channel": "l2Book",
                "data": {
                    "coin": coin,
                    "time": ts_ms,
                    "levels": [
                        [{"px": str(bid), "sz": "50.0"}, {"px": str(bid * 0.999), "sz": "200.0"}],
                        [{"px": str(ask), "sz": "50.0"}, {"px": str(ask * 1.001), "sz": "200.0"}],
                    ],
                },
            },
            now_ms=ts_ms,
        )
    flushed = bus.flush_to_store(now_ms=ts_ms)
    assert flushed is not None
    return flushed


# =========================================================================== 1. LowLatencyExecutionRunner CLI


def test_low_latency_once_missing_and_stale_snapshot_graceful(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_600_000_000

    # Missing snapshot -> clean status="no_snapshot", atomic state.json written
    res_missing = ll_cli.run_low_latency_once(data_root, now_ms=now_ms)
    assert res_missing["status"] == "no_snapshot"
    assert res_missing["halted"] is True
    assert res_missing["halt_reason"] == "no_snapshot"
    assert res_missing["mm_quotes_refreshed"] == 0
    assert res_missing["active_quotes_count"] == 0
    assert res_missing["active_coins"] == []

    state_path = data_root / "hl_low_latency_runner" / "state.json"
    assert state_path.is_file()
    persisted = json.loads(state_path.read_text(encoding="utf-8"))
    for key in (
        "observed_at_ms",
        "status",
        "halted",
        "halt_reason",
        "mm_quotes_refreshed",
        "stale_quotes_cancelled",
        "pre_settlement_triggered",
        "cycle_latency_us",
        "active_quotes_count",
        "active_coins",
    ):
        assert key in persisted
    assert not list(state_path.parent.glob("*.tmp"))

    # Stale snapshot -> also cleanly returns status="no_snapshot"
    _publish_snapshot(data_root, ts_ms=now_ms - 30_000)
    res_stale = ll_cli.run_low_latency_once(
        data_root,
        config=LowLatencyRunnerConfig(max_feed_stale_ms=5_000.0),
        now_ms=now_ms,
    )
    assert res_stale["status"] == "no_snapshot"
    assert res_stale["halted"] is True


def test_low_latency_once_fresh_snapshot_dvol_isolation_and_circuit_breaker(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_600_000_000
    _publish_snapshot(
        data_root,
        ts_ms=now_ms,
        coins_bbo=[("ETH", 3000.0, 3000.6), ("xyz:NVDA", 140.0, 140.14)],
    )

    # High BTC DVOL halts ETH crypto quoting while TradFi HIP-3 xyz:NVDA continues quoting cleanly
    res_ok = ll_cli.run_low_latency_once(
        data_root,
        coins=["ETH", "xyz:NVDA"],
        config=LowLatencyRunnerConfig(hip3_growth_only=True, dry_run=True),
        btc_dvol=85.0,
        now_ms=now_ms,
    )
    assert res_ok["status"] == "ok"
    assert res_ok["halted"] is False
    assert res_ok["mm_quotes_refreshed"] == 1
    assert res_ok["active_quotes_count"] == 1
    assert res_ok["active_coins"] == ["xyz:NVDA"]

    # Circuit breaker trip -> fail-closed halt
    (data_root / "circuit_breaker.json").write_text(
        json.dumps({"tripped": True, "severity": "halted", "manual_ack_required": True, "reasons": ["dd_breach"]}),
        encoding="utf-8",
    )
    res_cb = ll_cli.run_low_latency_once(
        data_root,
        coins=["xyz:NVDA"],
        now_ms=now_ms + 250,
    )
    assert res_cb["status"] == "halted"
    assert res_cb["halted"] is True
    assert str(res_cb["halt_reason"]).startswith("circuit_breaker:")
    assert res_cb["active_quotes_count"] == 0


def test_low_latency_cli_runner_modes_and_fail_closed_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)

    # 1. --once with missing snapshot exits 0 cleanly
    res = runner.invoke(ll_cli.app, ["--data-root", str(data_root), "--once"])
    assert res.exit_code == 0, res.output
    doc = json.loads(res.stdout)
    assert doc["status"] == "no_snapshot"
    assert (data_root / "hl_low_latency_runner" / "state.json").is_file()

    # 2. --no-dry-run without --execute-paper or --execute-testnet MUST refuse fail-closed
    res_refuse = runner.invoke(ll_cli.app, ["--data-root", str(data_root), "--no-dry-run", "--once"])
    assert res_refuse.exit_code != 0
    assert "Refusing --no-dry-run" in res_refuse.output

    # 3. --no-dry-run --execute-testnet without HL_ENABLE_TESTNET_EXECUTION=true MUST refuse fail-closed
    monkeypatch.delenv("HL_ENABLE_TESTNET_EXECUTION", raising=False)
    res_testnet_refuse = runner.invoke(
        ll_cli.app,
        ["--data-root", str(data_root), "--no-dry-run", "--execute-testnet", "--once"],
    )
    assert res_testnet_refuse.exit_code != 0
    assert "HL_ENABLE_TESTNET_EXECUTION" in res_testnet_refuse.output

    # 4. --no-dry-run --execute-paper --once against fresh snapshot routes into PaperL2QueueAdapter
    import time

    live_now_ms = int(time.time() * 1000)
    _publish_snapshot(data_root, ts_ms=live_now_ms, coins_bbo=[("xyz:NVDA", 140.0, 140.14)])
    res_paper = runner.invoke(
        ll_cli.app,
        [
            "--data-root",
            str(data_root),
            "--coins",
            "xyz:NVDA",
            "--no-dry-run",
            "--execute-paper",
            "--once",
        ],
    )
    assert res_paper.exit_code == 0, res_paper.output
    doc_paper = json.loads(res_paper.stdout)
    assert doc_paper["status"] == "ok"
    assert doc_paper["dry_run"] is False
    assert doc_paper["orders_submitted"] >= 1
    assert doc_paper["active_coins"] == ["xyz:NVDA"]

    # 5. Short finite polling loop (--duration-sec) runs and exits cleanly
    res_loop = runner.invoke(
        ll_cli.app,
        [
            "--data-root",
            str(data_root),
            "--coins",
            "xyz:NVDA",
            "--poll-interval-ms",
            "15",
            "--duration-sec",
            "0.04",
        ],
    )
    assert res_loop.exit_code == 0, res_loop.output
    doc_loop = json.loads(res_loop.stdout)
    assert doc_loop["ticks_executed"] >= 1


# =========================================================================== 2. Unified Portfolio Tick CLI


def _seed_legacy_strategy_states(data_root: Path, now_ms: int) -> dict[Path, str]:
    """Write realistic multi-strategy state.json files + malformed file and return original texts."""
    files: dict[Path, Any] = {
        data_root / "hl_xsec_alpha_paper" / "state.json": {
            "equity_usd": 100_000.0,
            "betas": {"ETH": 1.05, "SOL": 1.35, "AVAX": 1.15, "BTC": 1.0},
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 20_000.0, "alpha_bps": 24.0, "btc_beta": 1.05},
                "SOL": {"coin": "SOL", "signed_notional_usd": -18_000.0, "alpha_bps": -22.0, "btc_beta": 1.35},
            },
        },
        data_root / "hl_xs_funding_shock_paper" / "state.json": {
            "equity_usd": 50_000.0,
            "positions": {
                # Opposes xsec_alpha on ETH -> triggers pre-trade internal netting!
                "ETH": {"coin": "ETH", "side": "short", "notional_usd": 10_000.0, "alpha_bps": 12.0},
                "AVAX": {"coin": "AVAX", "side": "long", "notional_usd": 12_000.0, "alpha_bps": 18.0},
            },
        },
        data_root / "hl_stat_arb_paper" / "state.json": {
            "equity_usd": 50_000.0,
            "positions": {
                "ETH_SOL": {
                    "coin_a": "ETH",
                    "coin_b": "SOL",
                    "sign_a": 1.0,
                    "notional_a_usd": 5_000.0,
                    "notional_b_usd": 5_000.0,
                }
            },
        },
        data_root / "hl_spot_perp_paper" / "state.json": {
            "equity_usd": 40_000.0,
            "positions": {
                "BTC": {"base_symbol": "BTC", "direction": "forward", "perp_notional_usd": 8_000.0},
            },
        },
        data_root / "hl_hip3_paper" / "state.json": {
            "equity_usd": 30_000.0,
            "positions": {
                "NVDA": {
                    "long_symbol": "xyz:NVDA",
                    "short_symbol": "lighter:NVDA",  # non-HL external leg must be skipped
                    "long_notional_usd": 6_000.0,
                    "short_notional_usd": 6_000.0,
                }
            },
        },
        data_root / "hl_micro_alpha_paper" / "state.json": {
            "equity_usd": 25_000.0,
            "positions": {
                "RESTING": {"coin": "DOGE", "side": "long", "notional_usd": 4_000.0, "status": "resting_alo"},
                "FILLED": {"coin": "AVAX", "side": "short", "notional_usd": 3_000.0, "status": "open"},
            },
        },
        data_root / "hl_boros_paper" / "state.json": {
            "equity_usd": 20_000.0,
            "positions": {
                "ETH_YU": {"underlying": "ETH", "side": "long", "notional_usd": 4_000.0},
            },
        },
        data_root / "hl_mm_calibration" / "calibration.json": {
            "ETH": {"coin": "ETH", "empirical_sigma_1s_bps": 1.4, "median_book_spread_bps": 0.6},
            "SOL": {"coin": "SOL", "empirical_sigma_1s_bps": 2.1, "median_book_spread_bps": 1.2},
            "BTC": {"coin": "BTC", "empirical_sigma_1s_bps": 1.0, "median_book_spread_bps": 0.2},
        },
    }

    originals: dict[Path, str] = {}
    for p, doc in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        txt = json.dumps(doc, indent=2, sort_keys=True)
        p.write_text(txt, encoding="utf-8")
        originals[p] = txt

    # Malformed JSON in one sleeve must be skipped cleanly without failing the tick
    bad_path = data_root / "hl_cex_dex_paper" / "state.json"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_txt = "{not valid json"
    bad_path.write_text(bad_txt, encoding="utf-8")
    originals[bad_path] = bad_txt

    _publish_snapshot(data_root, ts_ms=now_ms)
    return originals


# =========================================================================== 3. ShadowRunner + Promoter CLI


