"""Tests for ShadowRunner multi-tick checkpoint persistence, live Empirical-Bayes Sharpe
extraction from ticks.parquet/trades.parquet, persistent Unified Portfolio shadow execution,
and stale-position intent-envelope reconciliation for realistic Autopilot L1 drift.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.execution_core import L2TopBook
from hl_quant.hl_testnet_executor import AssetSpec, RiskLimits
from hl_quant.market_data_bus import (
    MarketDataBus,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.portfolio.bayes_cusum import extract_ticks_parquet_sharpe
from hl_quant.portfolio_optimizer import PortfolioOptimizerConfig
from hl_quant.shadow_runner import (
    CONTROL_VARIANT_ID,
    ParameterBundle,
    ParameterStore,
    ShadowRunner,
)
from scripts.analytics import run_hl_shadow_tick as shadow_cli
from scripts.analytics import run_hl_unified_portfolio_tick as unified_cli


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _sample_meta() -> dict[str, AssetSpec]:
    return {
        "BTC": AssetSpec(coin="BTC", sz_decimals=4, max_leverage=20, only_isolated=False),
        "ETH": AssetSpec(coin="ETH", sz_decimals=3, max_leverage=20, only_isolated=False),
        "SOL": AssetSpec(coin="SOL", sz_decimals=2, max_leverage=20, only_isolated=False),
    }


def _make_books(btc_mid: float, eth_mid: float, ts_ms: int) -> dict[str, L2TopBook]:
    return {
        "BTC": L2TopBook(
            coin="BTC",
            best_bid=btc_mid - 2.0,
            best_ask=btc_mid + 2.0,
            bid_usd1=500.0,
            ask_usd1=500.0,
            top5_depth_usd=250_000.0,
            ts_ms=ts_ms,
        ),
        "ETH": L2TopBook(
            coin="ETH",
            best_bid=eth_mid - 0.10,
            best_ask=eth_mid + 0.10,
            bid_usd1=500.0,
            ask_usd1=500.0,
            top5_depth_usd=250_000.0,
            ts_ms=ts_ms,
        ),
    }


def _crossing_trades(books: dict[str, L2TopBook], ts_ms: int) -> dict[str, list[dict[str, Any]]]:
    return {
        coin: [
            {"px": b.best_bid * 0.9995, "sz": 50.0, "side": "A", "time": ts_ms},
            {"px": b.best_ask * 1.0005, "sz": 50.0, "side": "B", "time": ts_ms},
        ]
        for coin, b in books.items()
    }


def _publish_snapshot(
    data_root: Path,
    *,
    ts_ms: int,
    prices: dict[str, tuple[float, float]],
    trades: dict[str, list[dict[str, Any]]] | None = None,
) -> None:
    store = SharedMarketSnapshotStore(default_market_snapshot_path(data_root))
    bus = MarketDataBus(snapshot_store=store, max_stale_ms=60_000)
    bus.ws_connected = True
    for coin, (bid, ask) in prices.items():
        bus.ingest_ws_message(
            {
                "channel": "l2Book",
                "data": {
                    "coin": coin,
                    "time": ts_ms,
                    "levels": [
                        [{"px": str(bid), "sz": "20.0"}, {"px": str(bid * 0.999), "sz": "100.0"}],
                        [{"px": str(ask), "sz": "20.0"}, {"px": str(ask * 1.001), "sz": "100.0"}],
                    ],
                },
            },
            now_ms=ts_ms,
        )
    if trades:
        for coin, tlist in trades.items():
            bus.ingest_ws_message(
                {
                    "channel": "trades",
                    "data": [
                        {
                            "coin": coin,
                            "side": "B" if str(t.get("side", "B")).upper() in {"B", "BUY"} else "A",
                            "px": str(t["px"]),
                            "sz": str(t["sz"]),
                            "time": int(t.get("time", ts_ms)),
                            "tid": idx + 1,
                        }
                        for idx, t in enumerate(tlist)
                    ],
                },
                now_ms=ts_ms,
            )
    assert bus.flush_to_store(now_ms=ts_ms) is not None


# =========================================================================== 1. ShadowRunner Checkpoint Persistence


def test_shadow_runner_checkpoint_roundtrip_accumulates_ticks_clean_hours_fills_and_closed_trades(
    tmp_path: Path,
) -> None:
    meta = _sample_meta()
    ctrl = ParameterBundle(strategy_id="xs_meta", config_version="v1", params={"scale": 0.05})
    cand = ParameterBundle(strategy_id="xs_meta", config_version="v2", params={"scale": 0.10})
    limits = RiskLimits(max_child_usd=50_000.0, min_order_usd=10.0, two_leg_sequential_mode=False)

    # Signal flips direction on tick 3 so existing positions close/reverse (generating closed_trades_count >= 1).
    base_ts = 1_796_600_000_000

    def _signal(bundle: ParameterBundle, _books: dict[str, L2TopBook], _pos: dict[str, float], ts_ms: int) -> dict[str, float]:
        scale = float(bundle.params["scale"])
        sign = 1.0 if ts_ms < base_ts + 3_600_000 else -1.0
        return {"BTC": sign * scale, "ETH": -sign * scale}

    cp_path = tmp_path / "hl_shadow" / "runner_state.json"

    # Also run a continuous in-memory reference runner on identical ticks to verify exact parity.
    ref = ShadowRunner(
        control_bundle=ctrl,
        candidate_bundles=[cand],
        signal_fn=_signal,
        meta=meta,
        initial_equity_usd=100_000.0,
        risk_limits=limits,
    )

    step_inputs = [
        (base_ts, _make_books(95_000.0, 3_200.0, base_ts), None),
        (
            base_ts + 1_800_000,
            _make_books(95_500.0, 3_180.0, base_ts + 1_800_000),
            _crossing_trades(_make_books(95_000.0, 3_200.0, base_ts), base_ts + 1_800_000),
        ),
        (
            base_ts + 3_600_000,
            _make_books(96_000.0, 3_150.0, base_ts + 3_600_000),
            _crossing_trades(_make_books(95_500.0, 3_180.0, base_ts + 1_800_000), base_ts + 3_600_000),
        ),
        (
            base_ts + 5_400_000,
            _make_books(95_800.0, 3_170.0, base_ts + 5_400_000),
            _crossing_trades(_make_books(96_000.0, 3_150.0, base_ts + 3_600_000), base_ts + 5_400_000),
        ),
    ]

    last_runner: ShadowRunner | None = None
    for idx, (ts_ms, books, trades) in enumerate(step_inputs, start=1):
        ref.step(books, trades_by_coin=trades, ts_ms=ts_ms)
        restored = ShadowRunner.from_checkpoint(
            cp_path,
            control_bundle=ctrl,
            candidate_bundles=[cand],
            signal_fn=_signal,
            meta=meta,
            initial_equity_usd=100_000.0,
            risk_limits=limits,
        )
        restored.step(books, trades_by_coin=trades, ts_ms=ts_ms)
        restored.save_checkpoint(cp_path)
        assert restored.get_metrics("v2").ticks == idx
        last_runner = restored

    assert last_runner is not None
    assert cp_path.is_file()
    for vid in (CONTROL_VARIANT_ID, "v2"):
        m_cp = last_runner.get_metrics(vid)
        m_ref = ref.get_metrics(vid)
        assert m_cp.ticks == 4
        assert m_cp.clean_hours == pytest.approx(1.5, abs=1e-6)
        assert m_cp.fills_count == m_ref.fills_count and m_cp.fills_count > 0
        assert m_cp.closed_trades_count == m_ref.closed_trades_count and m_cp.closed_trades_count >= 1
        assert m_cp.equity_usd == pytest.approx(m_ref.equity_usd, rel=1e-9, abs=1e-6)
        assert m_cp.total_fees_usd == pytest.approx(m_ref.total_fees_usd, abs=1e-6)
        assert m_cp.total_turnover_usd == pytest.approx(m_ref.total_turnover_usd, abs=1e-6)
        assert m_cp.max_drawdown_pct == pytest.approx(m_ref.max_drawdown_pct, abs=1e-6)

    # Changing control_bundle params -> hash mismatch -> clean reset!
    ctrl_new = ParameterBundle(strategy_id="xs_meta", config_version="v1", params={"scale": 0.06})
    reset_ctrl = ShadowRunner.from_checkpoint(
        cp_path,
        control_bundle=ctrl_new,
        candidate_bundles=[cand],
        signal_fn=_signal,
        meta=meta,
        initial_equity_usd=100_000.0,
        risk_limits=limits,
    )
    assert reset_ctrl.get_metrics(CONTROL_VARIANT_ID).ticks == 0
    assert reset_ctrl.get_metrics("v2").ticks == 0
    assert reset_ctrl.get_metrics("v2").fills_count == 0

    # Changing candidate params -> hash mismatch -> clean reset!
    cand_new = ParameterBundle(strategy_id="xs_meta", config_version="v2", params={"scale": 0.12})
    reset_cand = ShadowRunner.from_checkpoint(
        cp_path,
        control_bundle=ctrl,
        candidate_bundles=[cand_new],
        signal_fn=_signal,
        meta=meta,
        initial_equity_usd=100_000.0,
        risk_limits=limits,
    )
    assert reset_cand.get_metrics(CONTROL_VARIANT_ID).ticks == 0
    assert reset_cand.get_metrics("v2").ticks == 0


def test_run_hl_shadow_tick_persists_across_runs_and_uses_live_build_sha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HL_BUILD_SHA", raising=False)
    monkeypatch.delenv("GIT_SHA", raising=False)
    monkeypatch.delenv("SOURCE_COMMIT", raising=False)

    data_root = tmp_path / "paper"
    t0 = 1_796_600_000_000

    # Seed stale build_sha on active_params.json, plus live deploy_epoch.json
    store = ParameterStore(data_root)
    store.set_active(
        ParameterBundle(
            strategy_id="xs_meta",
            config_version="v1",
            params={"scale": 0.04, "direction": 1.0},
            build_sha="old_stale_sha",
        ),
        reason="init",
        now_ms=t0,
    )
    _write_json(data_root / "deploy_epoch.json", {"build_sha": "v2-dev-epoch", "cutoff_ms": t0})
    _write_json(
        data_root / "hl_unified_portfolio" / "state.json",
        {"observed_at_ms": t0, "equity_usd": 250_000.0, "target_weights": {"BTC": 0.08, "ETH": -0.08}},
    )
    _publish_snapshot(data_root, ts_ms=t0, prices={"BTC": (95_000.0, 95_010.0), "ETH": (3_200.0, 3_201.0)})

    # Tick 1: creates runner_state.json, resolves build_sha from deploy_epoch.json
    rep1 = shadow_cli.run_shadow_evaluation_tick(data_root, strategy_id="xs_meta", now_ms=t0)
    assert rep1["build_sha"] == "v2-dev-epoch"
    assert (data_root / "hl_shadow" / "runner_state.json").is_file()
    assert rep1["variants"]["unified_portfolio_smart_v2"]["ticks"] == 1
    assert rep1["variants"]["unified_portfolio_smart_v2"]["clean_hours"] == pytest.approx(0.0)

    # Tick 2 (30 min later): live target_weights evolve AND BBO moves across resting orders;
    # HL_BUILD_SHA overrides deploy_epoch.json, and ticks/clean_hours/fills accumulate!
    t1 = t0 + 1_800_000
    monkeypatch.setenv("HL_BUILD_SHA", "live_env_sha_999")
    _write_json(
        data_root / "hl_unified_portfolio" / "state.json",
        {"observed_at_ms": t1, "equity_usd": 250_000.0, "target_weights": {"BTC": 0.09, "ETH": -0.09}},
    )
    _publish_snapshot(
        data_root,
        ts_ms=t1,
        prices={"BTC": (94_800.0, 94_810.0), "ETH": (3_220.0, 3_221.0)},
        trades={
            "BTC": [{"px": 94_805.0, "sz": 5.0, "side": "A", "time": t1}],
            "ETH": [{"px": 3_220.5, "sz": 50.0, "side": "B", "time": t1}],
        },
    )
    rep2 = shadow_cli.run_shadow_evaluation_tick(data_root, strategy_id="xs_meta", now_ms=t1)
    assert rep2["build_sha"] == "live_env_sha_999"
    v_up = rep2["variants"]["unified_portfolio_smart_v2"]
    assert v_up["ticks"] == 2
    assert v_up["clean_hours"] == pytest.approx(0.5, abs=1e-4)
    assert v_up["fills_count"] > 0
    assert v_up["total_turnover_usd"] > 0.0


# =========================================================================== 2. Empirical-Bayes Real Sharpe Extraction


def test_extract_ticks_parquet_sharpe_distinguishes_winners_bleeders_carry_and_fallbacks(
    tmp_path: Path,
) -> None:
    base_ts = 1_796_600_000_000

    # 1. Strong winning sleeve (+1.6% over 16 hourly ticks)
    win_dir = tmp_path / "winner"
    win_dir.mkdir()
    eq = 50_000.0
    win_rows = []
    for i in range(16):
        if i > 0:
            eq *= 1.0 + (0.0012 if i % 3 else 0.0005)
        win_rows.append({"ts_ms": base_ts + i * 3_600_000, "equity_usd": eq})
    pd.DataFrame(win_rows).to_parquet(win_dir / "ticks.parquet", index=False)
    sh_win = extract_ticks_parquet_sharpe(win_dir / "ticks.parquet")
    assert sh_win is not None and 2.0 < sh_win <= 6.0

    # 2. Bleeding sleeve (-3.5% over 16 hourly ticks)
    lose_dir = tmp_path / "bleeder"
    lose_dir.mkdir()
    eq = 50_000.0
    lose_rows = []
    for i in range(16):
        if i > 0:
            eq *= 1.0 + (-0.0026 if i % 2 else -0.0018)
        lose_rows.append({"ts_ms": base_ts + i * 3_600_000, "equity_usd": eq})
    pd.DataFrame(lose_rows).to_parquet(lose_dir / "ticks.parquet", index=False)
    sh_lose = extract_ticks_parquet_sharpe(lose_dir / "ticks.parquet")
    assert sh_lose is not None and -6.0 <= sh_lose < -2.0

    # 3. Smooth positive carry (+0.01% over 40 15-min ticks, zero variance -> vol floor protects from +6 explosion)
    carry_dir = tmp_path / "carry"
    carry_dir.mkdir()
    carry_rows = [{"tick_ms": base_ts + i * 900_000, "equity_usd": 100_000.0 + i * 0.25} for i in range(40)]
    pd.DataFrame(carry_rows).to_parquet(carry_dir / "ticks.parquet", index=False)
    sh_carry = extract_ticks_parquet_sharpe(carry_dir / "ticks.parquet")
    assert sh_carry is not None and 0.1 < sh_carry < 2.5

    # 4. Fallback to trades.parquet when ticks.parquet is missing
    tr_dir = tmp_path / "trades_fallback"
    tr_dir.mkdir()
    pd.DataFrame(
        [{"ts_ms": base_ts + i * 7_200_000, "return_pct": 0.4 + (i % 2) * 0.2} for i in range(10)]
    ).to_parquet(tr_dir / "trades.parquet", index=False)
    sh_trades = extract_ticks_parquet_sharpe(tr_dir / "ticks.parquet")
    assert sh_trades is not None and sh_trades > 1.0

    # 5. Fallback to state.json equity return when both parquets are missing
    st_dir = tmp_path / "state_fallback"
    st_dir.mkdir()
    _write_json(
        st_dir / "state.json",
        {"starting_capital_usd": 50_000.0, "equity_usd": 48_500.0},
    )
    sh_state = extract_ticks_parquet_sharpe(st_dir / "ticks.parquet")
    assert sh_state is not None and sh_state < -0.5

    # 6. Missing directory -> None
    assert extract_ticks_parquet_sharpe(tmp_path / "missing" / "ticks.parquet") is None


def test_unified_portfolio_tick_wires_real_sharpe_into_empirical_bayes(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    base_ts = 1_796_600_000_000
    now_ms = base_ts + 16 * 3_600_000

    # Winner: hl_xs_funding_vr_paper (+1.6%), NO sharpe key in state.json
    _write_json(
        data_root / "hl_xs_funding_vr_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_800.0,
            "betas": {"ETH": 1.0, "SOL": 1.0},
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": 10_000.0, "alpha_bps": 20.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": -10_000.0, "alpha_bps": -20.0},
            },
        },
    )
    eq = 50_000.0
    vr_rows = []
    for i in range(16):
        if i > 0:
            eq *= 1.0 + (0.0014 if i % 2 else 0.0006)
        vr_rows.append({"ts_ms": base_ts + i * 3_600_000, "equity_usd": eq})
    pd.DataFrame(vr_rows).to_parquet(data_root / "hl_xs_funding_vr_paper" / "ticks.parquet", index=False)

    # Bleeder: hl_xsec_alpha_paper (-3.5%), NO sharpe key in state.json
    _write_json(
        data_root / "hl_xsec_alpha_paper" / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 48_250.0,
            "betas": {"ETH": 1.0, "SOL": 1.0},
            "positions": {
                "ETH": {"coin": "ETH", "signed_notional_usd": -10_000.0, "alpha_bps": -20.0},
                "SOL": {"coin": "SOL", "signed_notional_usd": 10_000.0, "alpha_bps": 20.0},
            },
        },
    )
    eq = 50_000.0
    xs_rows = []
    for i in range(16):
        if i > 0:
            eq *= 1.0 + (-0.0028 if i % 2 else -0.0018)
        xs_rows.append({"ts_ms": base_ts + i * 3_600_000, "equity_usd": eq})
    pd.DataFrame(xs_rows).to_parquet(data_root / "hl_xsec_alpha_paper" / "ticks.parquet", index=False)

    state = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=250_000.0,
        now_ms=now_ms,
        optimizer_cfg=PortfolioOptimizerConfig(max_coin_weight=0.15, max_gross_leverage=1.5),
    )
    eb = state["smart_autopilot"]["empirical_bayes"]
    vr_eb = eb["hl_xs_funding_vr_paper"]
    xs_eb = eb["hl_xsec_alpha_paper"]

    assert vr_eb["raw_sharpe"] > 2.0
    assert vr_eb["posterior_sharpe"] > 1.0
    assert vr_eb["confidence_scale"] > 1.10

    assert xs_eb["raw_sharpe"] < -2.0
    assert xs_eb["posterior_sharpe"] < 0.0
    assert xs_eb["confidence_scale"] < 0.70
    assert not math.isclose(vr_eb["raw_sharpe"], 0.6)
    assert not math.isclose(xs_eb["raw_sharpe"], 0.6)


# =========================================================================== 3. Shadow Execution Persistence & L1 Drift


def test_unified_portfolio_shadow_execution_persists_fills_mtm_and_reconciles_stale_drift(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "paper"
    t0 = 1_796_600_000_000

    # Autopilot allocates $25k to stat_arb ($100k sandbox -> 0.25x scale) -> +/- $12.5k BTC/ETH (+/-0.05 weight)
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "positions": {
                "ETH_BTC": {
                    "coin_a": "ETH",
                    "coin_b": "BTC",
                    "sign_a": 1.0,
                    "notional_a_usd": 50_000.0,
                    "notional_b_usd": 50_000.0,
                }
            },
        },
    )
    _write_json(
        data_root / "hl_autopilot" / "state.json",
        {
            "equity_usd": 250_000.0,
            "sleeve_allocations_usd": {"stat_arb_paper": 25_000.0},
            "target_weights": {"stat_arb_paper": 0.10},
            "last_sleeve_equities": {"stat_arb_paper": 100_000.0},
        },
    )
    # Seed a STALE bloated prior hl_unified_portfolio/state.json (like pre-cap live state:
    # 10x oversized ETH/BTC + legacy exited coin DOT) to prove stale ratchet is reconciled!
    _write_json(
        data_root / "hl_unified_portfolio" / "state.json",
        {
            "observed_at_ms": t0 - 900_000,
            "equity_usd": 250_000.0,
            "target_notionals_usd": {
                "ETH": 36_000.0,
                "BTC": -36_000.0,
                "DOT": 25_000.0,
                "ADA": -25_000.0,
            },
        },
    )

    _publish_snapshot(data_root, ts_ms=t0, prices={"BTC": (95_000.0, 95_010.0), "ETH": (3_200.0, 3_201.0)})

    opt_cfg = PortfolioOptimizerConfig(
        max_coin_weight=0.15,
        max_gross_leverage=1.50,
        max_net_dollar_frac=0.02,
        max_net_beta=0.03,
        cap_to_intent_notional=True,
    )

    # Tick 1: stale bloated prev_positions reconciled -> realistic gross (~0.10x), low L1 drift (<= 0.35, NOT BLOCKED),
    # and shadow_execution places resting ALO orders & writes shadow_exec_state.json!
    res1 = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=250_000.0,
        now_ms=t0,
        optimizer_cfg=opt_cfg,
    )
    assert "DOT" not in res1["target_weights"]
    assert "ADA" not in res1["target_weights"]
    assert res1["gross_leverage"] < 0.25
    assert res1["promotion_gate"]["summary_metrics"]["weight_l1_drift_vs_autopilot"] <= 0.35
    assert res1["promotion_gate"]["status"] != "BLOCKED"
    assert (data_root / "hl_unified_portfolio" / "shadow_exec_state.json").is_file()
    se1 = res1["shadow_execution"]
    assert se1["enabled"] is True
    assert se1["placed_count"] > 0
    assert se1["resting_orders_count"] > 0
    assert se1["ticks"] == 1

    # Tick 2 (15 min later): identical intents -> L1 deadband holds (net_delta_flow_usd == 0),
    # AND live market trades/BBO move across Tick 1's resting ALO orders -> real shadow fills + MTM equity change!
    t1 = t0 + 900_000
    _publish_snapshot(
        data_root,
        ts_ms=t1,
        prices={"BTC": (95_400.0, 95_410.0), "ETH": (3_180.0, 3_181.0)},
        trades={
            "BTC": [{"px": 95_405.0, "sz": 10.0, "side": "B", "time": t1}],
            "ETH": [{"px": 3_180.5, "sz": 100.0, "side": "A", "time": t1}],
        },
    )
    res2 = unified_cli.run_unified_portfolio_tick(
        data_root,
        equity_usd=250_000.0,
        now_ms=t1,
        optimizer_cfg=opt_cfg,
    )
    assert res2["net_delta_flow_usd"] == pytest.approx(0.0, abs=1e-6)
    se2 = res2["shadow_execution"]
    assert se2["ticks"] == 2
    assert se2["fills_count"] > 0
    assert se2["open_positions_count"] > 0
    assert se2["fees_paid_usd"] > 0.0
    assert se2["equity_usd"] != 250_000.0
