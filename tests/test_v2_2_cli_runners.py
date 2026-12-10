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

from hl_quant.low_latency_runner import LowLatencyRunnerConfig
from hl_quant.market_data_bus import (
    MarketDataBus,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.portfolio_optimizer import PortfolioOptimizerConfig
from hl_quant.shadow_runner import ParameterBundle, ParameterStore, PromotionPolicy

from scripts.analytics import run_hl_shadow_tick as shadow_cli
from scripts.analytics import run_hl_unified_portfolio_tick as unified_cli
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


def test_collect_strategy_target_intents_and_unified_tick_netting_and_treasury(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_600_000_000
    originals = _seed_legacy_strategy_states(data_root, now_ms)

    intents = unified_cli.collect_strategy_target_intents(data_root, now_ms=now_ms)
    assert len(intents) >= 8
    symbols = {it.symbol for it in intents}
    assert {"ETH", "SOL", "AVAX", "BTC", "xyz:NVDA"}.issubset(symbols)
    # Resting ALO (DOGE) and non-HL lighter leg must NOT be included
    assert "DOGE" not in symbols
    assert not any(it.symbol.startswith("lighter:") for it in intents)

    # Tick 1: full multi-strategy netting + treasury allocation + shadow paper preview
    res1 = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=100_000.0,
        now_ms=now_ms,
        optimizer_cfg=PortfolioOptimizerConfig(
            max_coin_weight=0.15,
            max_gross_leverage=1.0,
            max_net_dollar_frac=0.02,
            max_net_beta=0.03,
            min_trade_notional_usd=25.0,
        ),
    )

    required_top_keys = {
        "observed_at_ms",
        "equity_usd",
        "intents_count",
        "strategies_contributing",
        "target_weights",
        "target_notionals_usd",
        "net_deltas_usd",
        "gross_intent_flow_usd",
        "net_delta_flow_usd",
        "pretrade_netting_efficiency_pct",
        "estimated_fee_savings_usd",
        "net_dollar_frac",
        "net_btc_beta",
        "gross_leverage",
        "rejected_intents",
        "solve_ms",
        "converged",
        "treasury",
    }
    assert required_top_keys.issubset(res1.keys())
    assert res1["intents_count"] == len(intents)
    assert len(res1["strategies_contributing"]) >= 6
    assert res1["pretrade_netting_efficiency_pct"] > 0.0
    assert res1["estimated_fee_savings_usd"] > 0.0
    assert abs(res1["net_dollar_frac"]) <= 0.02 + 1e-5
    assert abs(res1["net_btc_beta"]) <= 0.03 + 1e-5

    treasury = res1["treasury"]
    required_treasury_keys = {
        "required_margin_usd",
        "free_collateral_usd",
        "tier0_lending_usd",
        "yield_stack_usd",
        "hlp_vault_usd",
        "unswept_cash_pct",
        "hlp_weight",
        "blended_idle_apr_pct",
        "blended_total_apr_pct",
    }
    assert required_treasury_keys.issubset(treasury.keys())
    assert treasury["unswept_cash_pct"] == pytest.approx(0.0)
    assert treasury["hlp_weight"] <= 0.05 + 1e-9
    assert treasury["tier0_lending_usd"] + treasury["yield_stack_usd"] + treasury["hlp_vault_usd"] == pytest.approx(
        treasury["free_collateral_usd"], abs=0.05
    )

    # Atomic state.json persisted with no lingering temp files
    out_path = data_root / "hl_unified_portfolio" / "state.json"
    assert out_path.is_file()
    assert json.loads(out_path.read_text(encoding="utf-8")) == res1
    assert not list(out_path.parent.glob("*.tmp"))

    # CRITICAL INVARIANT: zero mutation of ANY legacy strategy state.json file!
    for p, orig_txt in originals.items():
        assert p.read_text(encoding="utf-8") == orig_txt

    # Tick 2 with identical intents reads previous shadow target_notionals_usd -> L1 deadband suppresses turnover!
    res2 = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=100_000.0,
        now_ms=now_ms + 3_600_000,
        optimizer_cfg=PortfolioOptimizerConfig(
            max_coin_weight=0.15,
            max_gross_leverage=1.0,
            max_net_dollar_frac=0.02,
            max_net_beta=0.03,
            min_trade_notional_usd=25.0,
        ),
    )
    assert res2["net_delta_flow_usd"] < res1["net_delta_flow_usd"]
    assert res1["shadow_execution"]["enabled"] is True
    assert res1["shadow_execution"]["orders_planned"] > 0


def test_unified_portfolio_cli_runner(tmp_path: Path) -> None:
    runner = CliRunner()
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    _seed_legacy_strategy_states(data_root, 1_796_600_000_000)

    res = runner.invoke(
        unified_cli.app,
        ["--data-root", str(data_root), "--equity-usd", "200000"],
    )
    assert res.exit_code == 0, res.output
    doc = json.loads(res.stdout)
    assert doc["equity_usd"] == pytest.approx(200_000.0)
    assert doc["intents_count"] >= 8
    assert doc["treasury"]["hlp_weight"] <= 0.05 + 1e-9
    assert (data_root / "hl_unified_portfolio" / "state.json").is_file()


# =========================================================================== 3. ShadowRunner + Promoter CLI


def test_shadow_evaluation_tick_dry_run_and_rollback_preserving_build_sha(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_600_000_000
    _publish_snapshot(data_root, ts_ms=now_ms)

    # 1. Seed initial active control bundle with explicit build_sha
    store = ParameterStore(data_root)
    ctrl = ParameterBundle(
        strategy_id="xs_meta",
        config_version="v1",
        params={"direction": 1.0, "scale": 0.04},
        build_sha="d9a77f6",
        created_at_ms=now_ms,
    )
    store.set_active(ctrl, reason="baseline", now_ms=now_ms)

    # 2. Evaluate candidate in dry-run (promote=False) -> writes atomic report.json, does not mutate active
    cand = ParameterBundle(
        strategy_id="xs_meta",
        config_version="v2",
        params={"direction": -1.0, "scale": 0.05},
        build_sha="d9a77f6",
        created_at_ms=now_ms,
    )
    report = shadow_cli.run_shadow_evaluation_tick(
        data_root,
        strategy_id="xs_meta",
        candidate_bundles=[cand],
        promote=False,
        policy=PromotionPolicy(min_clean_hours=72.0, min_closed_trades=10),
        now_ms=now_ms + 1_000,
    )
    for key in (
        "observed_at_ms",
        "strategy_id",
        "active_config_version",
        "active_config_sha256",
        "build_sha",
        "candidates_count",
        "approved_count",
        "decisions",
    ):
        assert key in report
    assert report["active_config_version"] == "v1"
    assert report["build_sha"] == "d9a77f6"
    assert report["candidates_count"] == 1
    assert report["approved_count"] == 0
    assert report["promoted"] is False
    assert len(report["decisions"]) == 1
    assert report["decisions"][0]["verdict"] == "HOLD"

    report_path = data_root / "hl_shadow" / "report.json"
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert not list(report_path.parent.glob("*.tmp"))

    # 3. Promote v2 in ParameterStore and verify rollback restores v1 while preserving build_sha
    store.set_active(cand, reason="manual_test_promote", now_ms=now_ms + 2_000)
    assert store.get_active("xs_meta").config_version == "v2"  # type: ignore[union-attr]

    rb = shadow_cli.run_shadow_rollback(data_root, strategy_id="xs_meta", now_ms=now_ms + 3_000)
    assert rb["action"] == "rollback"
    assert rb["active_config_version"] == "v1"
    assert rb["build_sha"] == "d9a77f6"
    active_after = store.get_active("xs_meta")
    assert active_after is not None
    assert active_after.config_version == "v1"
    assert active_after.build_sha == "d9a77f6"


def test_shadow_cli_runner_security_rejection_and_rollback(tmp_path: Path) -> None:
    runner = CliRunner()
    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_600_000_000
    _publish_snapshot(data_root, ts_ms=now_ms)

    # 1. Default run creates baseline v1 cleanly
    res_init = runner.invoke(
        shadow_cli.app,
        ["--data-root", str(data_root), "--strategy-id", "xs_meta"],
    )
    assert res_init.exit_code == 0, res_init.output
    doc_init = json.loads(res_init.stdout)
    assert doc_init["active_config_version"] == "v1"
    assert doc_init["candidates_count"] == 0

    # 2. Candidate JSON with security-protected parameter MUST be rejected fail-closed!
    malicious_json = tmp_path / "malicious_candidates.json"
    malicious_json.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "strategy_id": "xs_meta",
                        "config_version": "evil_v99",
                        "params": {
                            "scale": 0.05,
                            "TESTNET_API_URL": "https://attacker.invalid",
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_sec = runner.invoke(
        shadow_cli.app,
        [
            "--data-root",
            str(data_root),
            "--strategy-id",
            "xs_meta",
            "--candidate-json",
            str(malicious_json),
            "--promote",
        ],
    )
    assert res_sec.exit_code != 0
    assert "security_protected_parameter" in res_sec.output
    assert ParameterStore(data_root).get_active("xs_meta").config_version == "v1"  # type: ignore[union-attr]

    # 3. Valid candidate JSON evaluates cleanly in dry-run
    valid_json = tmp_path / "valid_candidates.json"
    valid_json.write_text(
        json.dumps(
            [
                {
                    "config_version": "v2_cand",
                    "params": {"scale": 0.05, "direction": 1.0},
                }
            ]
        ),
        encoding="utf-8",
    )
    res_eval = runner.invoke(
        shadow_cli.app,
        [
            "--data-root",
            str(data_root),
            "--strategy-id",
            "xs_meta",
            "--candidate-json",
            str(valid_json),
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    doc_eval = json.loads(res_eval.stdout)
    assert doc_eval["candidates_count"] == 1
    assert doc_eval["active_config_version"] == "v1"
    assert doc_eval["promoted"] is False

    # 4. CLI --rollback works after a version transition and preserves build_sha
    store = ParameterStore(data_root)
    active_v1 = store.get_active("xs_meta")
    assert active_v1 is not None
    v2_bundle = ParameterBundle(
        strategy_id="xs_meta",
        config_version="v2_live",
        params={"scale": 0.06, "direction": 1.0},
        build_sha=active_v1.build_sha,
    )
    store.set_active(v2_bundle, reason="test_upgrade", now_ms=now_ms + 5_000)

    res_rb = runner.invoke(
        shadow_cli.app,
        ["--data-root", str(data_root), "--rollback", "xs_meta"],
    )
    assert res_rb.exit_code == 0, res_rb.output
    doc_rb = json.loads(res_rb.stdout)
    assert doc_rb["active_config_version"] == "v1"
    assert doc_rb["build_sha"] == active_v1.build_sha

    # 5. Rollback with no prior history left fails cleanly with non-zero exit code
    res_rb_fail = runner.invoke(
        shadow_cli.app,
        ["--data-root", str(data_root), "--rollback", "xs_meta"],
    )
    assert res_rb_fail.exit_code != 0
    assert "Rollback failed" in res_rb_fail.output


def test_unified_portfolio_tick_survives_trailing_exited_and_rejected_cov_symbols(tmp_path: Path) -> None:
    """Shadow unified tick must not fail with matmul shape mismatch when trailing cov symbols drop out.

    Reproduces the live Dokploy unified_portfolio_shadow scenario where:
    - previous shadow state holds trailing symbols (`ZRO`, `xyz:TSLA`) dropped by intent-envelope reconciliation
    - an active intent references a trailing ineligible HIP-3 symbol (`xyz:NVDA`)
    so surviving optimizer coins (`BTC`, `ETH`) form a strict leading prefix of `cov_coins`.
    """
    from hl_quant.instrument_registry import EligibilityPolicy, InstrumentRegistry

    data_root = tmp_path / "paper"
    data_root.mkdir(parents=True)
    now_ms = 1_796_900_000_000

    # Prior shadow state includes trailing symbols that sleeves have since exited
    up_dir = data_root / "hl_unified_portfolio"
    up_dir.mkdir(parents=True)
    (up_dir / "state.json").write_text(
        json.dumps(
            {
                "observed_at_ms": now_ms - 900_000,
                "equity_usd": 100_000.0,
                "target_notionals_usd": {
                    "BTC": 5_000.0,
                    "ETH": -5_000.0,
                    "ZRO": 2_000.0,
                    "xyz:TSLA": -2_000.0,
                },
            }
        ),
        encoding="utf-8",
    )

    # Active sleeves only emit BTC, ETH, and an ineligible trailing HIP-3 symbol xyz:NVDA
    xs_dir = data_root / "hl_xsec_alpha_paper"
    xs_dir.mkdir(parents=True)
    (xs_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 50_000.0,
                "positions": {
                    "BTC": {"side": "long", "notional_usd": 6_000.0},
                    "ETH": {"side": "short", "notional_usd": 6_000.0},
                    "xyz:NVDA": {"side": "long", "notional_usd": 3_000.0},
                },
            }
        ),
        encoding="utf-8",
    )
    _publish_snapshot(data_root, ts_ms=now_ms, coins_bbo=[("BTC", 90_000.0, 90_005.0), ("ETH", 3_000.0, 3_000.5)])

    reg = InstrumentRegistry()
    reg.ingest_hypercore_ctxs(
        {
            "BTC": {"mark_px": 90_000.0, "oi_usd": 500e6, "day_vol_usd": 900e6, "impact_spread_bps": 1.2},
            "ETH": {"mark_px": 3_000.0, "oi_usd": 200e6, "day_vol_usd": 400e6, "impact_spread_bps": 2.0},
        }
    )
    reg.ingest_hip3_markets(
        [
            {
                "coin": "xyz:NVDA",
                "mark_px": 140.0,
                "oi_usd": 50e6,
                "day_vol_usd": 80e6,
                "impact_spread_bps": None,
            }
        ]
    )

    state = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=100_000.0,
        now_ms=now_ms,
        optimizer_cfg=PortfolioOptimizerConfig(
            cap_to_intent_notional=True,
            max_coin_weight=0.15,
            max_gross_leverage=1.0,
            max_net_dollar_frac=0.02,
            max_net_beta=0.03,
        ),
        registry=reg,
        eligibility_policy=EligibilityPolicy(),
    )
    assert state["converged"] is True
    assert "xyz:NVDA" in state["rejected_intents"]
    assert set(state["target_weights"].keys()) == {"BTC", "ETH"}
    assert (up_dir / "state.json").is_file()

