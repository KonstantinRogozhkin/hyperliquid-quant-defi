"""Tests for ShadowRunner multi-tick checkpoint persistence, live Empirical-Bayes Sharpe
extraction from ticks.parquet/trades.parquet, persistent Unified Portfolio shadow execution,
and stale-position intent-envelope reconciliation for realistic Autopilot L1 drift.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.execution_core import L2TopBook
from hl_quant.hl_testnet_executor import AssetSpec
from hl_quant.market_data_bus import (
    MarketDataBus,
    SharedMarketSnapshotStore,
    default_market_snapshot_path,
)
from hl_quant.portfolio.bayes_cusum import extract_ticks_parquet_sharpe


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


# =========================================================================== 3. Shadow Execution Persistence & L1 Drift


