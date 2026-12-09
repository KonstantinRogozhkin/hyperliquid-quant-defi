"""Black-box acceptance & regression tests for R3 Domain C (C-A1..C-A5)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path

import pytest

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.apps.low_latency_runner import (
    LowLatencyExecutionRunner,
    LowLatencyRunnerConfig,
)
from hl_quant.data.market_data_bus import (
    BookSnapshot,
    MarketDataSnapshot,
    SharedMarketSnapshotStore,
)
from hl_quant.execution.adapters.paper_l2 import L2TopBook, PaperL2QueueAdapter
from hl_quant.execution.core import ExecutionCore, PlannedOrder
from hl_quant.risk.precision import compute_kappa_alo_passive_px, round_hl_price
from hl_quant.risk.violations import classify_violations
from hl_quant.storage.order_ledger import OrderEventType, OrderLedger
from scripts.ops.run_hl_low_latency_runner import (
    _ShadowLedgerRecorder,
    run_low_latency_once,
)


def _book_snap(coin: str, mid: float, ts_ms: int, spread_bps: float = 4.0) -> BookSnapshot:
    half = mid * (spread_bps / 2.0) / 1e4
    bid = round(mid - half, 4)
    ask = round(mid + half, 4)
    return BookSnapshot(
        coin=coin,
        best_bid=bid,
        best_ask=ask,
        bid_sz1=500.0,
        ask_sz1=500.0,
        bid_usd1=bid * 500.0,
        ask_usd1=ask * 500.0,
        top5_depth_usd=100_000.0,
        mid_px=mid,
        spread_bps=spread_bps,
        imbalance5=0.0,
        ts_ms=ts_ms,
    )


def _mkt_snap(seq: int, ts_ms: int, books: dict[str, BookSnapshot]) -> MarketDataSnapshot:
    return MarketDataSnapshot(
        seq=seq,
        ts_ms=ts_ms,
        bbo_by_coin={c: (b.best_bid, b.best_ask, b.ts_ms) for c, b in books.items()},
        books_by_coin=books,
        recent_trades_by_coin={c: [] for c in books},
        oracle_by_coin={c: b.mid_px for c, b in books.items()},
        funding_by_coin={c: 0.00001 for c in books},
        stale_coins=(),
        ws_connected=True,
        reconnect_count=0,
        dropped_messages=0,
    )


def test_c_a1_paper_l2_seeds_oid_tid_across_restart_and_ledger_handles_cloid_collisions(
    tmp_path: Path,
) -> None:
    """C-A1: PaperL2QueueAdapter seeds _next_oid/_next_tid on restart; record_fill preserves same-cloid idempotency and disambiguates distinct cloids."""
    db_path = tmp_path / "order_ledger.sqlite3"
    t0 = 1_700_000_000_000
    ledger1 = OrderLedger(db_path)
    meta = {"ETH": mm.AssetSpec(coin="ETH", sz_decimals=4, max_leverage=20)} if hasattr(mm, "AssetSpec") else None
    from hl_quant.execution_core import AssetSpec

    _ = meta
    specs = {"ETH": AssetSpec(coin="ETH", sz_decimals=4, max_leverage=20)}
    books = {
        "ETH": L2TopBook(
            coin="ETH",
            best_bid=2000.0,
            best_ask=2001.0,
            bid_usd1=50_000.0,
            ask_usd1=50_000.0,
            top5_depth_usd=100_000.0,
            ts_ms=t0,
        )
    }

    adapter1 = PaperL2QueueAdapter(
        initial_equity_usd=50_000.0,
        meta=specs,
        ledger=ledger1,
        strategy_id="test_mm",
        books=books,
    )
    o1 = PlannedOrder(
        coin="ETH",
        side="buy",
        sz=1.0,
        limit_px=2000.0,
        notional_usd=2000.0,
        tif="Alo",
        cloid="cloid_run1_1",
    )
    adapter1.place_bulk_alo_orders([o1])
    # Trigger fill via crossing trade
    fills1 = adapter1.advance_trades("ETH", [{"px": 1999.0, "sz": 1.0, "side": "B", "time": t0 + 100}], ts_ms=t0 + 100)
    assert len(fills1) == 1
    tid1 = int(fills1[0]["tid"])
    oid1 = int(fills1[0]["oid"])
    ledger1.close()

    # Simulate process restart with a fresh PaperL2QueueAdapter against the same SQLite ledger
    ledger2 = OrderLedger(db_path)
    adapter2 = PaperL2QueueAdapter(
        initial_equity_usd=50_000.0,
        meta=specs,
        ledger=ledger2,
        strategy_id="test_mm",
        books=books,
    )
    assert adapter2._next_oid > oid1
    assert adapter2._next_tid > tid1

    o2 = PlannedOrder(
        coin="ETH",
        side="buy",
        sz=1.0,
        limit_px=2000.0,
        notional_usd=2000.0,
        tif="Alo",
        cloid="cloid_run2_1",
    )
    adapter2.place_bulk_alo_orders([o2])
    fills2 = adapter2.advance_trades("ETH", [{"px": 1999.0, "sz": 1.0, "side": "B", "time": t0 + 200}], ts_ms=t0 + 200)
    assert len(fills2) == 1
    assert int(fills2[0]["tid"]) > tid1
    rec2 = ledger2.get_order("cloid_run2_1")
    assert rec2 is not None
    assert rec2.filled_sz == pytest.approx(1.0)

    # Same-cloid record_fill remains strictly idempotent
    seq_first = ledger2.record_fill(
        cloid="cloid_idem",
        venue="paper_l2",
        strategy_id="test_mm",
        coin="ETH",
        side="buy",
        fill_sz=0.5,
        fill_px=2000.0,
        oid=999,
        tid=777,
        ts_ms=t0 + 300,
    )
    assert seq_first is not None
    seq_dup = ledger2.record_fill(
        cloid="cloid_idem",
        venue="paper_l2",
        strategy_id="test_mm",
        coin="ETH",
        side="buy",
        fill_sz=0.5,
        fill_px=2000.0,
        oid=999,
        tid=777,
        ts_ms=t0 + 300,
    )
    assert seq_dup is None

    # Distinct cloid colliding on same tid on paper_l2 is NOT dropped via IntegrityError!
    seq_distinct = ledger2.record_fill(
        cloid="cloid_distinct",
        venue="paper_l2",
        strategy_id="test_mm",
        coin="ETH",
        side="buy",
        fill_sz=0.5,
        fill_px=2000.0,
        oid=999,
        tid=777,
        ts_ms=t0 + 300,
    )
    assert seq_distinct is not None
    rec_distinct = ledger2.get_order("cloid_distinct")
    assert rec_distinct is not None
    assert rec_distinct.filled_sz == pytest.approx(0.5)
    ledger2.close()


def test_c_a2_low_latency_runner_stale_book_cancel_and_shadow_pruning_and_boot_summary(
    tmp_path: Path,
) -> None:
    """C-A2: LowLatencyExecutionRunner cancels stale quotes on missing book; _ShadowLedgerRecorder prunes filled/orphaned coins on 0-refresh ticks and exports summary.json on boot."""
    from hl_quant.execution_core import AssetSpec

    t0 = 1_700_000_000_000
    data_root = tmp_path / "paper"
    ledger_dir = data_root / "hl_order_ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    db_path = ledger_dir / "order_ledger.sqlite3"
    summary_path = ledger_dir / "summary.json"

    # Seed a stale OPEN order from a crashed prior process
    prior_ledger = OrderLedger(db_path)
    prior_ledger.append_event(
        OrderEventType.ORDER_SUBMITTED,
        cloid="stale_prior_cloid",
        venue="paper_l2",
        strategy_id="low_latency_mm",
        coin="ETH",
        side="buy",
        tif="Alo",
        oid=42,
        limit_px=2000.0,
        order_sz=1.0,
        ts_ms=t0 - 60_000,
    )
    prior_ledger.close()

    specs = {
        "ETH": AssetSpec(coin="ETH", sz_decimals=4, max_leverage=20),
        "SOL": AssetSpec(coin="SOL", sz_decimals=2, max_leverage=20),
    }
    ledger = OrderLedger(db_path)
    adapter = PaperL2QueueAdapter(
        initial_equity_usd=50_000.0,
        meta=specs,
        ledger=ledger,
        strategy_id="low_latency_mm",
    )
    core = ExecutionCore(adapter=adapter, ledger=ledger, strategy_id="low_latency_mm")
    store = SharedMarketSnapshotStore(data_root)

    # First run with NO snapshot yet: boot reconciliation runs and exports summary.json clearing stale OPEN order
    recorder = _ShadowLedgerRecorder(
        execution_core=core,
        summary_path=summary_path,
        shadow_dry_run=True,
    )
    cfg = LowLatencyRunnerConfig(max_quote_age_ms=1000.0, max_feed_stale_ms=2000.0, hip3_growth_only=False, dry_run=True)
    runner = LowLatencyExecutionRunner(
        config=cfg,
        data_root=data_root,
        execution_core=core,
        mm_coins=("ETH", "SOL"),
    )
    assert runner.last_boot_reconciliation is not None

    out_boot = run_low_latency_once(
        data_root,
        coins=("ETH", "SOL"),
        config=cfg,
        now_ms=t0,
        runner=runner,
        execution_core=core,
        snapshot_store=store,
        write_state=True,
        record_shadow_ledger=True,
        shadow_recorder=recorder,
    )
    assert out_boot["status"] == "no_snapshot"
    assert summary_path.is_file()
    summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_doc["open_orders_count"] == 0

    # Tick 1: both ETH and SOL have fresh books -> shadow recorder places resting quotes for both
    snap1 = _mkt_snap(1, t0 + 100, {"ETH": _book_snap("ETH", 2000.0, t0 + 100), "SOL": _book_snap("SOL", 100.0, t0 + 100)})
    store.publish(snap1)
    out1 = run_low_latency_once(
        data_root,
        coins=("ETH", "SOL"),
        config=cfg,
        now_ms=t0 + 100,
        runner=runner,
        execution_core=core,
        snapshot_store=store,
        write_state=True,
        record_shadow_ledger=True,
        shadow_recorder=recorder,
    )
    assert set(out1["active_coins"]) == {"ETH", "SOL"}
    assert "ETH" in recorder.resting_by_coin
    assert "SOL" in recorder.resting_by_coin

    # Tick 2: SOL drops out of snap.books_by_coin beyond max_feed_stale_ms (2000ms), while ETH quote doesn't reprice (mm_quotes_refreshed == 0)
    t2 = t0 + 2_500
    snap2 = _mkt_snap(2, t2, {"ETH": _book_snap("ETH", 2000.0, t2)})
    store.publish(snap2)
    # Keep ETH active quote fresh in-place by bumping quoted_ts_ms to avoid age-triggered refresh so mm_quotes_refreshed==0
    if "ETH" in runner._active_quotes:
        runner._active_quotes["ETH"] = replace(runner._active_quotes["ETH"], quoted_ts_ms=t2 - 100)
    out2 = run_low_latency_once(
        data_root,
        coins=("ETH", "SOL"),
        config=cfg,
        now_ms=t2,
        runner=runner,
        execution_core=core,
        snapshot_store=store,
        write_state=True,
        record_shadow_ledger=True,
        shadow_recorder=recorder,
    )
    # SOL was cancelled because book is None and (ts_ms - _book_last_seen_ms["SOL"]) > max_feed_stale_ms
    assert out2["stale_quotes_cancelled"] >= 1
    assert "SOL" not in runner.active_quotes
    assert "SOL" not in recorder.resting_by_coin

    # Also verify _ShadowLedgerRecorder prunes filled coins even when mm_quotes_refreshed == 0 & stale_quotes_cancelled == 0
    if "ETH" in recorder.resting_by_coin:
        adapter._resting_orders.clear()
        snap3 = _mkt_snap(3, t2 + 100, {"ETH": _book_snap("ETH", 2000.0, t2 + 100)})
        store.publish(snap3)
        report3 = runner.on_snapshot(snap3, now_ms=t2 + 100)
        assert report3.mm_quotes_refreshed == 0
        recorder.record_tick(
            runner=runner,
            report=report3,
            prev_quotes=runner.active_quotes,
            t0_ns=0,
            ts_ms=t2 + 100,
        )
        assert "ETH" not in recorder.resting_by_coin

    recorder.close()


def test_c_a3_run_mm_paper_ws_loop_params_none_does_not_raise_attribute_error(tmp_path: Path) -> None:
    """C-A3: run_mm_paper_ws_loop(..., params=None) uses eff_params.max_quote_age_sec cleanly."""
    res = asyncio.run(
        mm.run_mm_paper_ws_loop(
            tmp_path / "mm_ws",
            coins=("BTC",),
            params=None,
            duration_sec=0.05,
            ws_messages=[],
        )
    )
    assert isinstance(res, dict)


def test_c_a4_compute_kappa_alo_passive_px_locked_and_crossed_books() -> None:
    """C-A4: compute_kappa_alo_passive_px enforces strict buy < ask and sell > bid on locked & crossed books."""
    # Locked book: bid == ask
    for sz_dec, px in ((5, 100.0), (2, 1234.5), (0, 100_000.0)):
        buy_locked = compute_kappa_alo_passive_px("buy", px, px, sz_dec, kappa_per_bp=None)
        sell_locked = compute_kappa_alo_passive_px("sell", px, px, sz_dec, kappa_per_bp=None)
        assert buy_locked < px
        assert sell_locked > px
        assert buy_locked == round_hl_price(buy_locked, sz_dec, side="buy")
        assert sell_locked == round_hl_price(sell_locked, sz_dec, side="sell")

        # Crossed book: bid > ask
        bid_cross = px * 1.001
        ask_cross = px * 0.999
        buy_cross = compute_kappa_alo_passive_px("buy", bid_cross, ask_cross, sz_dec, kappa_per_bp=2.0, sigma_1s_bps=0.5)
        sell_cross = compute_kappa_alo_passive_px("sell", bid_cross, ask_cross, sz_dec, kappa_per_bp=2.0, sigma_1s_bps=0.5)
        assert buy_cross < ask_cross
        assert sell_cross > bid_cross


def test_c_a5_classify_violations_capital_floor_sets_drawdown() -> None:
    """C-A5: classify_violations(['capital_floor:5000<10000']) sets drawdown=True."""
    data_integrity, account_risk, drawdown = classify_violations(["capital_floor:5000<10000"])
    assert data_integrity is False
    assert account_risk is True
    assert drawdown is True
