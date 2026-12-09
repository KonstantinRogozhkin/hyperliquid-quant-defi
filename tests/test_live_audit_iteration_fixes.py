"""Regression tests for live audit iteration fixes (Cross-DEX blacklist, LL churn, MM fallback, epoch-aware CUSUM/Bayes)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_cross_dex_paper as cross_dex
from hl_quant.apps.low_latency_runner import (
    LowLatencyExecutionRunner,
    LowLatencyRunnerConfig,
)
from hl_quant.data.market_data_bus import BookSnapshot, MarketDataSnapshot
from hl_quant.instrument_registry import InstrumentRegistry
from hl_quant.portfolio.bayes_cusum import extract_ticks_parquet_sharpe_stats
from hl_quant.scheduler import build_job_specs

ROOT = Path(__file__).resolve().parents[1]


def test_cross_dex_paper_force_exits_blacklisted_lit_position(tmp_path: Path) -> None:
    """Canonical blacklist from config/instruments.yaml force-exits open LIT and blocks re-entry."""
    state_dir = tmp_path / "hl_cross_dex_paper"
    state_dir.mkdir(parents=True, exist_ok=True)
    now_ms = 1_796_680_000_000
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_000.0,
                "free_cash_usd": 46_500.0,
                "last_tick_ms": now_ms - 3_600_000,
                "positions": {
                    "LIT": {
                        "coin": "LIT",
                        "other_dex": "aster",
                        "direction": "Short HL / Long aster",
                        "hl_sign": -1.0,
                        "leg_notional_usd": 1_750.0,
                        "hl_margin_usd": 1_750.0,
                        "other_margin_usd": 1_750.0,
                        "entry_hl_mark_px": 1.0,
                        "entry_other_mark_px": 1.0,
                        "last_hl_mark_px": 1.0,
                        "last_other_mark_px": 1.0,
                        "opened_ms": now_ms - 7_200_000,
                        "last_accrual_ms": now_ms - 3_600_000,
                        "entry_spread_apr_pct": 60.0,
                        "live_spread_apr_pct": 40.0,
                        "ewma_spread_apr_pct": 55.0,
                        "cum_funding_usd": 2.0,
                        "cum_cost_usd": 1.5,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    hl_q = {
        "LIT": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="LIT",
            raw_symbol="LIT",
            mark_px=1.0,
            funding_rate_h=0.0001,
            funding_apr_pct=87.6,
            day_vol_usd=10_000_000.0,
            oi_usd=10_000_000.0,
            spread_bps=2.0,
        )
    }
    other_q = {
        "aster": {
            "LIT": cds.DexMarketQuote(
                dex="aster",
                coin="LIT",
                raw_symbol="LITUSDT",
                mark_px=1.0,
                funding_rate_h=0.00001,
                funding_apr_pct=8.76,
                day_vol_usd=10_000_000.0,
                oi_usd=10_000_000.0,
                spread_bps=2.0,
            )
        }
    }
    cfg = cross_dex.CrossDexPaperConfig(enforce_canonical_blacklist=True)
    res = cross_dex.run_cross_dex_paper_tick(
        client=None,  # type: ignore[arg-type]
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms,
        hl_quotes=hl_q,
        lighter_quotes={},
        extended_quotes={},
        paradex_quotes={},
        dydx_quotes={},
        aster_quotes=other_q["aster"],
        variational_quotes={},
        grvt_quotes={},
        book_fetcher=lambda *_a, **_k: None,
        exit_only=True,
    )
    assert "LIT" not in res["state"]["positions"]
    trades_df = pd.read_parquet(state_dir / "trades.parquet")
    closed = trades_df[(trades_df["action"] == "CLOSE") & (trades_df["coin"] == "LIT")]
    assert len(closed) == 1
    assert str(closed.iloc[0]["reason"]) == "blacklisted_pair"


def _make_book(coin: str, mid: float, ts_ms: int) -> BookSnapshot:
    half = mid * 0.0005
    return BookSnapshot(
        coin=coin,
        best_bid=mid - half,
        best_ask=mid + half,
        bid_sz1=50.0,
        ask_sz1=50.0,
        bid_usd1=50.0 * (mid - half),
        ask_usd1=50.0 * (mid + half),
        top5_depth_usd=500.0 * mid,
        imbalance5=0.0,
        mid_px=mid,
        spread_bps=10.0,
        ts_ms=ts_ms,
    )


def _make_snap(books: dict[str, BookSnapshot], ts_ms: int, seq: int) -> MarketDataSnapshot:
    return MarketDataSnapshot(
        ts_ms=ts_ms,
        seq=seq,
        ws_connected=True,
        books_by_coin=books,
        bbo_by_coin={},
        recent_trades_by_coin={},
        oracle_by_coin={},
        funding_by_coin={},
        stale_coins=(),
        reconnect_count=0,
        dropped_messages=0,
    )


def test_low_latency_runner_reprice_hysteresis_and_emergency_override() -> None:
    """Small sub-3bp / sub-5s price jitter does not churn quotes, while >=12bp emergency move reprices immediately."""
    cfg = LowLatencyRunnerConfig(
        max_quote_age_ms=15_000.0,
        max_feed_stale_ms=10_000.0,
        hip3_growth_only=False,
        dry_run=True,
        min_quote_reprice_interval_ms=5_000.0,
        min_requote_deadband_bps=3.0,
        emergency_reprice_bps=12.0,
    )
    runner = LowLatencyExecutionRunner(config=cfg, mm_coins=["xyz:NVDA"])
    t0 = 1_796_680_000_000

    # Tick 1: initial quote placement
    snap1 = _make_snap({"xyz:NVDA": _make_book("xyz:NVDA", 100.0, t0)}, t0, 1)
    r1 = runner.on_snapshot(snap1, now_ms=t0)
    assert r1.mm_quotes_refreshed == 1

    # Tick 2 (+1s, +4 bps move < 12 bps emergency and < 5s min reprice interval): must NOT churn
    snap2 = _make_snap({"xyz:NVDA": _make_book("xyz:NVDA", 100.04, t0 + 1_000)}, t0 + 1_000, 2)
    r2 = runner.on_snapshot(snap2, now_ms=t0 + 1_000)
    assert r2.mm_quotes_refreshed == 0

    # Tick 3 (+2s, +25 bps emergency move >= 12 bps): MUST reprice immediately despite < 5s interval
    snap3 = _make_snap({"xyz:NVDA": _make_book("xyz:NVDA", 100.25, t0 + 2_000)}, t0 + 2_000, 3)
    r3 = runner.on_snapshot(snap3, now_ms=t0 + 2_000)
    assert r3.mm_quotes_refreshed == 1


def test_low_latency_runner_empty_universe_falls_back_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When hl_mm_universe.json has active_coins=[], HL_MM_LIQUID_FALLBACK_ENABLED keeps quoting live non-evicted books."""
    monkeypatch.setenv("HL_MM_LIQUID_FALLBACK_ENABLED", "true")
    (tmp_path / "hl_mm_universe.json").write_text(
        json.dumps(
            {
                "active_coins": [],
                "fresh_calibrated_coins": [],
                "toxic_evicted_coins": {"io:DRAM": "toxic"},
            }
        ),
        encoding="utf-8",
    )
    cfg = LowLatencyRunnerConfig(
        max_quote_age_ms=15_000.0,
        max_feed_stale_ms=10_000.0,
        hip3_growth_only=False,
        dry_run=True,
        use_unified_mm_universe=True,
    )
    runner = LowLatencyExecutionRunner(config=cfg, data_root=tmp_path, registry=InstrumentRegistry())
    t0 = 1_796_680_000_000
    snap = _make_snap(
        {
            "xyz:NVDA": _make_book("xyz:NVDA", 130.0, t0),
            "io:DRAM": _make_book("io:DRAM", 50.0, t0),
        },
        t0,
        1,
    )
    rep = runner.on_snapshot(snap, now_ms=t0)
    assert rep.mm_quotes_refreshed == 1
    assert "xyz:NVDA" in runner._active_quotes
    assert "io:DRAM" not in runner._active_quotes


def test_epoch_aware_cusum_bayes_and_yield_target_on_config_upgrade(tmp_path: Path) -> None:
    """Upgrading a sleeve's config_hash isolates CUSUM, trailing DD, Bayes Sharpe, and yield_target to the new epoch."""
    import scripts.analytics.run_hl_unified_portfolio_tick as upt

    paper_root = tmp_path / "paper"
    sleeve_dir = paper_root / "hl_xsec_alpha_paper"
    sleeve_dir.mkdir(parents=True)
    base_ms = 1_796_600_000_000
    rows = []
    # Old retired algorithm lost -4% across 10 ticks
    for i in range(10):
        rows.append(
            {
                "ts_ms": base_ms + i * 3_600_000,
                "equity_usd": 50_000.0 * (1.0 - 0.0045 * i),
                "config_hash": "old_retired_hash",
            }
        )
    # New upgraded RL ensemble makes steady gains (+0.1% per tick over 8 ticks)
    for j in range(8):
        rows.append(
            {
                "ts_ms": base_ms + (10 + j) * 3_600_000,
                "equity_usd": 48_000.0 * (1.0 + 0.0012 * j),
                "config_hash": "new_rl_ensemble_hash",
            }
        )
    pd.DataFrame(rows).to_parquet(sleeve_dir / "ticks.parquet", index=False)
    final_eq = float(rows[-1]["equity_usd"])
    (sleeve_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": final_eq,
                "config_hash": "new_rl_ensemble_hash",
                "positions": {"ETH": {"signed_notional_usd": 5_000.0}},
            }
        ),
        encoding="utf-8",
    )

    z_rets = ap.extract_ticks_parquet_z_returns(sleeve_dir / "ticks.parquet")
    assert len(z_rets) == 7
    assert all(z > 0.0 for z in z_rets)
    assert ap._read_sleeve_trailing_dd_pct(sleeve_dir / "ticks.parquet") == 0.0

    sharpe, n_eff = extract_ticks_parquet_sharpe_stats(sleeve_dir / "ticks.parquet", min_obs=6)
    assert sharpe is not None and sharpe > 0.0
    assert n_eff >= 6.0

    _sw, sapr, neg = upt._extract_yield_target_sleeve_inputs(
        paper_root,
        {"hl_xsec_alpha_paper": {"ETH": 10_000.0}},
        250_000.0,
        now_ms=base_ms + 18 * 3_600_000,
    )
    assert "hl_xsec_alpha_paper" not in neg
    assert sapr["hl_xsec_alpha_paper"] > 0.0


def test_scheduler_and_docker_compose_audit_iteration_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify BLAS single-threading, LL hysteresis/rotation env vars, MM cal buffer, and Stat-Arb rev-prob wiring."""
    monkeypatch.setenv("HL_STAT_ARB_STATIONARITY_MIN_REV_PROB", "0.52")
    specs = {s.name: s for s in build_job_specs()}
    sa_cmd = specs["stat_arb_paper"].build_command(ROOT, ROOT / "data", False)
    assert "--stationarity-min-reversion-prob" in sa_cmd
    assert sa_cmd[sa_cmd.index("--stationarity-min-reversion-prob") + 1] == "0.52"

    compose = yaml.safe_load((ROOT / "docker-compose.v2-dev.yml").read_text(encoding="utf-8"))
    ll_env = compose["services"]["low-latency-runner"]["environment"]
    assert int(ll_env["HL_LL_MIN_QUOTE_REPRICE_MS"]) >= 5000
    assert float(ll_env["HL_LL_MIN_REQUOTE_DEADBAND_BPS"]) >= 3.0
    assert ll_env["HL_ORDER_LEDGER_MAX_MB"] == "25"
    assert ll_env["OPENBLAS_NUM_THREADS"] == "1"

    for svc in ("worker-exec", "worker-batch"):
        env = compose["services"][svc]["environment"]
        assert env["OPENBLAS_NUM_THREADS"] == "1"
        assert env["HL_MM_MAX_CALIBRATION_AGE_HOURS"] == "6.0"
        assert int(env["HL_MM_CALIBRATION_SEC"]) >= 260
        assert env["HL_STAT_ARB_STATIONARITY_MIN_REV_PROB"] == "0.52"
        assert env["HL_STAT_ARB_MAX_VOL_SCALE"] == "1.25"
