"""Focused regression tests for Waves P0–P3 system improvements."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant.alpha.rl_oou_validator import (
    RLCandidateGatePolicy,
    check_two_prefix_causality,
    evaluate_alpha_candidate,
)
from hl_quant.apps.low_latency_runner import (
    LowLatencyExecutionRunner,
    LowLatencyRunnerConfig,
)
from hl_quant.common.config_loader import build_autopilot_cli_args_from_config
from hl_quant.data.market_data_bus import BookSnapshot, MarketDataSnapshot
from hl_quant.execution.adapters.paper_l2 import L2TopBook, PaperL2QueueAdapter
from hl_quant.execution.core import ExecutionCore
from hl_quant.hl_mm_avellaneda_stoikov import ASParams
from hl_quant.hl_rl_alpha_ensemble import (
    RLAlphaEnsembleConfig,
    compute_rl_alpha_ensemble_weights,
)
from hl_quant.metrics import render_prometheus_metrics
from hl_quant.shadow.promotion_gate import (
    UnifiedPortfolioPromotionPolicy,
    evaluate_unified_portfolio_promotion_gate,
)


# --------------------------------------------------------------------------- P0: Autopilot & RL Ensemble


def test_p0_autopilot_epoch_baseline_equity_unlocks_upgraded_sleeve_health(tmp_path: Path) -> None:
    """Upgraded sleeve below legacy starting_capital but positive in new config_hash epoch MUST pass health check."""
    sleeve_dir = tmp_path / "hl_xsec_alpha_paper"
    sleeve_dir.mkdir(parents=True)
    (sleeve_dir / "state.json").write_text(
        json.dumps({"config_hash": "epoch_new", "equity_usd": 48_300.0, "starting_capital_usd": 50_000.0}),
        encoding="utf-8",
    )
    df = pd.DataFrame(
        {
            "ts_ms": [1_000, 2_000, 3_000, 4_000, 5_000, 6_000],
            "equity_usd": [50_000.0, 48_100.0, 48_150.0, 48_200.0, 48_250.0, 48_300.0],
            "config_hash": ["epoch_old", "epoch_old", "epoch_new", "epoch_new", "epoch_new", "epoch_new"],
        }
    )
    t_path = sleeve_dir / "ticks.parquet"
    df.to_parquet(t_path, index=False)

    ep_eq = ap._read_sleeve_epoch_start_equity_usd(t_path)
    assert ep_eq == pytest.approx(48_150.0)
    s_info = {
        "equity_usd": 48_300.0,
        "starting_capital_usd": 50_000.0,
        "epoch_start_equity_usd": ep_eq,
    }
    baseline = ap._sleeve_health_baseline_equity_usd(s_info)
    assert baseline == pytest.approx(48_150.0)
    assert s_info["equity_usd"] >= baseline * 0.98


def test_p0_autopilot_yaml_exposes_xs_cap_overrides() -> None:
    args = build_autopilot_cli_args_from_config(
        environ={
            "HL_AP_MAX_XSEC_ALPHA_WEIGHT": "0.24",
            "HL_AP_MAX_XS_CLV_PRESSURE_WEIGHT": "0.02",
            "HL_AP_MAX_XS_SESSION_VOL_WEIGHT": "0.01",
        }
    )
    assert args[args.index("--max-xsec-alpha-weight") + 1] == "0.24"
    assert args[args.index("--max-xs-clv-pressure-weight") + 1] == "0.02"
    assert args[args.index("--max-xs-session-vol-weight") + 1] == "0.01"


def test_p0_rl_ensemble_single_projection_and_expanded_universe_config() -> None:
    cfg = xsec.default_rl_alpha_ensemble_config()
    assert cfg.use_rl_alpha_ensemble is True
    assert cfg.min_oi_usd == pytest.approx(5_000_000.0)
    assert cfg.min_day_vol_usd == pytest.approx(5_000_000.0)
    assert cfg.max_impact_spread_bps == pytest.approx(15.0)

    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-10-01", periods=220, freq="1h", tz="UTC")
    coins = [f"C{i}" for i in range(10)]
    coins[0] = "BTC"
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (220, 10)), axis=0)), index=idx, columns=coins)
    rate = pd.DataFrame(rng.normal(0.0001, 0.0002, (220, 10)), index=idx, columns=coins)
    notional = pd.DataFrame(rng.uniform(5e6, 5e7, (220, 10)), index=idx, columns=coins)

    w_proj, _ = compute_rl_alpha_ensemble_weights(
        close, rate, notional, config=RLAlphaEnsembleConfig(target_gross=1.5), project_final=True
    )
    w_raw, _ = compute_rl_alpha_ensemble_weights(
        close, rate, notional, config=RLAlphaEnsembleConfig(target_gross=1.5), project_final=False
    )
    assert w_proj.shape == w_raw.shape
    assert float(w_raw.iloc[-1].abs().sum()) > 0.0
    assert float(w_proj.iloc[-1].abs().sum()) > 0.0


# --------------------------------------------------------------------------- P1b: MM Per-Coin Stale & Dust Guard


def test_p1b_low_latency_runner_isolates_partial_stale_coin_and_blocks_dust() -> None:
    t0 = 1_796_700_000_000
    books_init = {
        "xyz:META": L2TopBook(
            coin="xyz:META",
            best_bid=599.9,
            best_ask=600.1,
            bid_usd1=6_000.0,
            ask_usd1=6_000.0,
            top5_depth_usd=30_000.0,
            ts_ms=t0,
        ),
        "xyz:TSLA": L2TopBook(
            coin="xyz:TSLA",
            best_bid=249.9,
            best_ask=250.1,
            bid_usd1=2_500.0,
            ask_usd1=2_500.0,
            top5_depth_usd=15_000.0,
            ts_ms=t0,
        ),
    }
    adapter = PaperL2QueueAdapter(books=books_init)
    core = ExecutionCore(adapter=adapter, strategy_id="test_mm")
    runner = LowLatencyExecutionRunner(
        config=LowLatencyRunnerConfig(dry_run=False, max_feed_stale_ms=5_000.0, max_quote_age_ms=15_000.0),
        execution_core=core,
        mm_coins=("xyz:META", "xyz:TSLA"),
        as_params=ASParams(min_book_spread_bps=0.0, hip3_growth_mode=True, hip3_growth_only=False),
    )

    def _mk_book(coin: str, bid: float, ask: float, ts: int) -> BookSnapshot:
        mid = 0.5 * (bid + ask)
        return BookSnapshot(
            coin=coin,
            best_bid=bid,
            best_ask=ask,
            bid_sz1=10.0,
            ask_sz1=10.0,
            bid_usd1=bid * 10.0,
            ask_usd1=ask * 10.0,
            top5_depth_usd=mid * 50.0,
            mid_px=mid,
            spread_bps=(ask - bid) / mid * 10_000.0,
            imbalance5=0.0,
            ts_ms=ts,
        )

    def _mk_snap(ts: int, seq: int, books: dict[str, BookSnapshot], stale: tuple[str, ...]) -> MarketDataSnapshot:
        return MarketDataSnapshot(
            ts_ms=ts,
            seq=seq,
            ws_connected=True,
            books_by_coin=books,
            bbo_by_coin={},
            recent_trades_by_coin={},
            oracle_by_coin={},
            funding_by_coin={},
            stale_coins=stale,
            reconnect_count=0,
            dropped_messages=0,
        )

    # Tick 1: both fresh -> both quoted
    snap_ok = _mk_snap(
        t0,
        1,
        {
            "xyz:META": _mk_book("xyz:META", 599.9, 600.1, t0),
            "xyz:TSLA": _mk_book("xyz:TSLA", 249.9, 250.1, t0),
        },
        (),
    )
    rep1 = runner.on_snapshot(snap_ok, now_ms=t0)
    assert rep1.halted is False
    assert rep1.mm_quotes_refreshed == 2

    # Tick 2: ONLY xyz:TSLA stale -> xyz:TSLA cancelled, xyz:META stays live (no global halt!)
    t1 = t0 + 6_000
    snap_partial = _mk_snap(
        t1,
        2,
        {
            "xyz:META": _mk_book("xyz:META", 600.4, 600.6, t1),
            "xyz:TSLA": _mk_book("xyz:TSLA", 249.9, 250.1, t0),
        },
        ("xyz:TSLA",),
    )
    rep2 = runner.on_snapshot(snap_partial, now_ms=t1)
    assert rep2.halted is False
    assert rep2.stale_quotes_cancelled >= 1
    assert "xyz:TSLA" not in runner._active_quotes
    assert "xyz:META" in runner._active_quotes

    # Dust guard: non-reduceOnly < $10 skipped; reduceOnly < $10 permitted to unwind dust
    dust_dec = replace(
        runner.last_decisions["xyz:META"],
        bid_px=599.0,
        ask_px=601.0,
        bid_sz=0.01,  # $5.99 non-reduceOnly -> must be skipped
        ask_sz=0.01,  # $6.01 reduceOnly -> must be allowed
        bid_reduce_only=False,
        ask_reduce_only=True,
    )
    n_sub, _ = runner._submit_mm_orders("xyz:META", dust_dec, seq=3, ts_ms=t1)
    assert n_sub == 1


# --------------------------------------------------------------------------- P2: Promotion Gate & OOU Validator


def test_p2_promotion_gate_trailing_build_epoch_and_rolling_latency_window() -> None:
    pol = UnifiedPortfolioPromotionPolicy(
        min_clean_shadow_ticks=5,
        min_clean_hours=0.0,
        max_optimizer_latency_p99_ms=5.0,
        latency_window_ticks=20,
        latency_epoch_min_ticks=10,
    )
    # Old build had 25ms spike; new build has 12 consecutive sub-1ms ticks -> must NOT be blocked
    old_rows = [
        {
            "observed_at_ms": 1_796_000_000_000 + i * 60_000,
            "build_sha": "old_sha",
            "solve_ms": 25.0 if i == 0 else 1.0,
            "converged": True,
            "reconciliation_ok": True,
            "pretrade_netting_efficiency_pct": 50.0,
            "gross_intent_flow_usd": 10_000.0,
            "estimated_fee_savings_usd": 5.0,
        }
        for i in range(5)
    ]
    new_rows = [
        {
            "observed_at_ms": 1_796_010_000_000 + i * 60_000,
            "build_sha": "new_sha",
            "solve_ms": 0.85,
            "converged": True,
            "reconciliation_ok": True,
            "pretrade_netting_efficiency_pct": 55.0,
            "gross_intent_flow_usd": 10_000.0,
            "estimated_fee_savings_usd": 5.0,
        }
        for i in range(12)
    ]
    latest = {**new_rows[-1], "weight_l1_drift_vs_autopilot": 0.10}
    verdict = evaluate_unified_portfolio_promotion_gate(latest, history_rows=old_rows + new_rows, policy=pol)
    assert verdict.status == "READY"
    assert verdict.summary_metrics["optimizer_latency_p99_ms"] == pytest.approx(0.85, abs=0.01)


def test_p2_rl_oou_validator_catches_lookahead_and_scores_causal_candidate() -> None:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-09-01", periods=260, freq="1h", tz="UTC")
    coins = ["BTC"] + [f"ALT{i}" for i in range(1, 22)]
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, (260, len(coins))), axis=0)), index=idx, columns=coins)
    rate = pd.DataFrame(rng.normal(0.0001, 0.0002, (260, len(coins))), index=idx, columns=coins)
    notional = pd.DataFrame(rng.uniform(5e6, 5e7, (260, len(coins))), index=idx, columns=coins)

    def leaky_fn(c: pd.DataFrame, r: pd.DataFrame, n: pd.DataFrame) -> pd.DataFrame:
        # Deliberately peeks 2 bars into the future
        fut = (c.shift(-2) / c - 1.0).fillna(0.0)
        return fut.sub(fut.mean(axis=1), axis=0)

    leak_diff = check_two_prefix_causality(leaky_fn, close, rate, notional)
    assert leak_diff > 1e-6

    verdict_rej = evaluate_alpha_candidate(
        "leaky_model",
        leaky_fn,
        close,
        rate,
        notional,
        policy=RLCandidateGatePolicy(min_oou_coins=20, require_orthogonality_check=False),
    )
    assert verdict_rej.passed is False
    assert verdict_rej.status == "REJECT"
    assert any(g.startswith("causality_leakage:") for g in verdict_rej.failed_gates)


# --------------------------------------------------------------------------- P3: Observability Gauges


def test_p3_metrics_emit_rl_mm_idle_and_ledger_gauges(tmp_path: Path) -> None:
    (tmp_path / "hl_xsec_alpha_paper").mkdir()
    (tmp_path / "hl_xsec_alpha_paper" / "state.json").write_text(
        json.dumps(
            {
                "positions": {"BTC": {}, "ETH": {}, "SOL": {}},
                "last_meta": {
                    "rl_ensemble_active_components": 4,
                    "rl_ensemble_internal_netting_pct": 14.5,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_mm_universe.json").write_text(
        json.dumps({"fresh_calibrated_coins": ["xyz:META", "xyz:TSLA", "xyz:PLTR"]}),
        encoding="utf-8",
    )
    (tmp_path / "hl_autopilot").mkdir()
    (tmp_path / "hl_autopilot" / "state.json").write_text(
        json.dumps(
            {
                "actual_weights": {"micro_alpha_paper": 0.02, "cex_dex_paper": 0.24, "hyperevm_yield_stack": 0.35},
                "last_sleeve_deployed_fracs": {"micro_alpha_paper": 0.0, "cex_dex_paper": 0.42},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "hl_order_ledger").mkdir()
    (tmp_path / "hl_order_ledger" / "ledger.sqlite3").write_bytes(b"x" * 2_500_000)

    text = render_prometheus_metrics({}, data_root=tmp_path)
    assert "hl_rl_ensemble_active_components 4" in text
    assert "hl_rl_ensemble_internal_netting_pct 14.5" in text
    assert "hl_rl_ensemble_coins_active 3" in text
    assert "hl_mm_fresh_calibrated_coins 3" in text
    assert "hl_autopilot_idle_capital_weight 0.02" in text
    assert "hl_order_ledger_db_size_mb 2.5" in text
