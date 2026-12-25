"""Regression tests for OrderLedger multi-process flock hardening, WAL checkpointing,
oversized archive rollover, LowLatencyExecutionRunner boot reconciliation, anti-churn
sub-deadband refresh, and realistic PaperL2 fill matching.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import pytest

from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner, LowLatencyRunnerConfig
from hl_quant.data.market_data_bus import MarketDataBus
from hl_quant.execution.adapters.paper_l2 import PaperL2QueueAdapter
from hl_quant.execution.core import ExecutionCore
from hl_quant.hl_mm_avellaneda_stoikov import ASParams
from hl_quant.hl_testnet_executor import AssetSpec
from hl_quant.instrument_registry import InstrumentRegistry
from hl_quant.storage.order_ledger import (
    OrderEventType,
    OrderLedger,
    OrderState,
    default_order_ledger_path,
    generate_cloid,
)


def _make_l2_msg(
    coin: str,
    bid: float,
    ask: float,
    *,
    bid_sz: float = 20.0,
    ask_sz: float = 20.0,
    ts_ms: int = 1_796_650_000_000,
) -> dict:
    return {
        "channel": "l2Book",
        "data": {
            "coin": coin,
            "time": ts_ms,
            "levels": [
                [{"px": str(bid), "sz": str(bid_sz), "n": 1}],
                [{"px": str(ask), "sz": str(ask_sz), "n": 1}],
            ],
        },
    }


def _make_nvda_registry() -> InstrumentRegistry:
    reg = InstrumentRegistry()
    reg.ingest_hypercore_ctxs(
        {
            "xyz:NVDA": {
                "mark_px": 130.05,
                "oracle_px": 130.05,
                "oi_usd": 50_000_000.0,
                "day_vol_usd": 80_000_000.0,
                "impact_spread_bps": 4.0,
                "only_isolated": True,
                "growth_mode": True,
            }
        }
    )
    return reg


def test_order_ledger_flock_pragmas_and_sync_env_toggle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = default_order_ledger_path(tmp_path)

    # Default (HL_LEDGER_SYNC_FULL unset) keeps FULL durability + 10s busy_timeout + wal_autocheckpoint=1000
    monkeypatch.delenv("HL_LEDGER_SYNC_FULL", raising=False)
    with OrderLedger(db_path) as ledger:
        assert ledger.lock_path == Path(f"{db_path}.lock")
        assert ledger.lock_path.is_file()
        conn = ledger._require_conn()
        assert str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "wal"
        assert int(conn.execute("PRAGMA busy_timeout;").fetchone()[0]) == 10_000
        assert int(conn.execute("PRAGMA wal_autocheckpoint;").fetchone()[0]) == 1_000
        assert int(conn.execute("PRAGMA synchronous;").fetchone()[0]) == 2  # FULL

    # HL_LEDGER_SYNC_FULL=0 switches cleanly to NORMAL (1)
    monkeypatch.setenv("HL_LEDGER_SYNC_FULL", "0")
    with OrderLedger(db_path) as ledger_norm:
        conn = ledger_norm._require_conn()
        assert int(conn.execute("PRAGMA synchronous;").fetchone()[0]) == 1  # NORMAL

    # HL_LEDGER_SYNC_FULL=1 enforces FULL (2)
    monkeypatch.setenv("HL_LEDGER_SYNC_FULL", "1")
    with OrderLedger(db_path) as ledger_full:
        conn = ledger_full._require_conn()
        assert int(conn.execute("PRAGMA synchronous;").fetchone()[0]) == 2  # FULL


def test_order_ledger_concurrent_writers_and_auto_checkpoint_no_corruption(tmp_path: Path) -> None:
    db_path = default_order_ledger_path(tmp_path)
    t0 = 1_796_650_000_000

    def _worker(worker_idx: int) -> int:
        written = 0
        with OrderLedger(db_path, checkpoint_every_writes=25) as ledger:
            for i in range(40):
                cloid = generate_cloid("paper_l2", f"w{worker_idx}", "xyz:NVDA", "buy", i)
                seq = ledger.append_event(
                    OrderEventType.ORDER_SUBMITTED,
                    cloid=cloid,
                    venue="paper_l2",
                    strategy_id=f"w{worker_idx}",
                    coin="xyz:NVDA",
                    side="buy",
                    limit_px=130.0,
                    order_sz=0.5,
                    ts_ms=t0 + worker_idx * 1_000 + i,
                )
                assert seq is not None
                written += 1
            ledger.wal_checkpoint("TRUNCATE")
        return written

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(4)))
    assert sum(results) == 160

    with OrderLedger(db_path) as check_ledger:
        conn = check_ledger._require_conn()
        assert conn.execute("PRAGMA integrity_check;").fetchone()[0] == "ok"
        assert conn.execute("SELECT COUNT(*) FROM order_events;").fetchone()[0] == 160
        check_ledger.wal_checkpoint("TRUNCATE")

    wal_path = Path(f"{db_path}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0


def test_order_ledger_oversized_rollover_preserves_open_orders_positions_and_reconciliation(
    tmp_path: Path,
) -> None:
    db_path = default_order_ledger_path(tmp_path)
    t0 = 1_796_650_000_000

    with OrderLedger(db_path) as ledger:
        # Write enough cancelled shadow orders to exceed a small rollover threshold
        for i in range(80):
            c_old = generate_cloid("paper_l2", "shadow", "xyz:NVDA", "buy", i)
            ledger.append_event(
                OrderEventType.ORDER_SUBMITTED,
                cloid=c_old,
                oid=i + 1,
                venue="paper_l2",
                strategy_id="shadow",
                coin="xyz:NVDA",
                side="buy",
                limit_px=130.0,
                order_sz=0.2,
                payload={"pad": "x" * 256},
                ts_ms=t0 + i,
            )
            ledger.append_event(
                OrderEventType.ORDER_CANCELLED,
                cloid=c_old,
                oid=i + 1,
                venue="paper_l2",
                strategy_id="shadow",
                coin="xyz:NVDA",
                side="buy",
                limit_px=130.0,
                order_sz=0.2,
                payload={"pad": "y" * 256},
                ts_ms=t0 + i + 1,
            )

        # Keep 1 filled position on ETH and 1 open resting order on xyz:NVDA
        c_fill = generate_cloid("paper_l2", "shadow", "ETH", "buy", 999)
        ledger.append_event(
            OrderEventType.ORDER_SUBMITTED,
            cloid=c_fill,
            oid=999,
            venue="paper_l2",
            strategy_id="shadow",
            coin="ETH",
            side="buy",
            limit_px=3000.0,
            order_sz=0.5,
            ts_ms=t0 + 500,
        )
        ledger.record_fill(
            cloid=c_fill,
            venue="paper_l2",
            strategy_id="shadow",
            coin="ETH",
            side="buy",
            fill_sz=0.5,
            fill_px=3000.0,
            oid=999,
            tid="t-roll-1",
            ts_ms=t0 + 501,
        )
        c_open = generate_cloid("paper_l2", "shadow", "xyz:NVDA", "sell", 1000)
        ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING,
            cloid=c_open,
            oid=1000,
            venue="paper_l2",
            strategy_id="shadow",
            coin="xyz:NVDA",
            side="sell",
            limit_px=131.0,
            order_sz=0.25,
            ts_ms=t0 + 600,
        )
        rep = ledger.reconcile_on_boot(
            exchange_open_orders=[{"coin": "xyz:NVDA", "oid": 1000, "cloid": c_open}],
            exchange_positions={"ETH": 0.5},
            venue="paper_l2",
            mark_prices={"ETH": 3000.0},
            now_ms=t0 + 700,
        )
        assert rep.ok is True
        ledger.wal_checkpoint("TRUNCATE")
        size_before = db_path.stat().st_size
        assert size_before > 10_000

        archive = ledger.rotate_if_oversized(max_db_bytes=4_096, max_archives=2, now_ms=t0 + 800)
        assert archive is not None and archive.is_file()

        # Verify state preservation and append-only trigger integrity on compacted DB
        open_orders = ledger.get_open_orders(venue="paper_l2")
        assert [o.cloid for o in open_orders] == [c_open]
        assert ledger.get_net_positions(venue="paper_l2") == {"ETH": pytest.approx(0.5)}
        summary = ledger.export_summary_json(tmp_path / "hl_order_ledger" / "summary.json", now_ms=t0 + 900)
        assert summary["reconciliation_runs_count"] == 1
        assert summary["last_reconciliation"]["ok"] is True
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            ledger._require_conn().execute("DELETE FROM order_events WHERE seq = 1")


@pytest.mark.parametrize("fails_at", ["archive", "compact", "reopen", "any_open"])
def test_failed_rollover_keeps_the_ledger_usable_and_is_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, fails_at: str
) -> None:
    ledger = OrderLedger(tmp_path / "order_ledger.sqlite3", auto_checkpoint=False, max_db_bytes=100_000)

    def _add(i: int, *events: OrderEventType) -> None:
        for event in events:
            ledger.append_event(
                event, cloid=f"0x{i:032x}", venue="paper_l2", strategy_id="s", coin="BTC", side="buy",
                limit_px=1.0, order_sz=1.0, ts_ms=1_000 + i,
            )

    for i in range(200):
        _add(i, OrderEventType.ORDER_SUBMITTED, OrderEventType.ORDER_CANCELLED)
    _add(200, OrderEventType.ORDER_SUBMITTED)
    before = ledger._require_conn()
    full = sqlite3.OperationalError("database or disk is full")

    def _fail(*_a: object, **_k: object) -> None:
        raise full

    with monkeypatch.context() as patch:
        if fails_at == "archive":
            patch.setattr(OrderLedger, "hot_backup", _fail)
        elif fails_at == "compact":
            patch.setattr("hl_quant.storage.ledger_sqlite.generate_cloid", _fail)
            patch.setattr(OrderLedger, "get_net_positions", lambda _self, venue: {"BTC": 1.0})
            _add_fill = dict(venue="paper_l2", strategy_id="s", coin="BTC", side="buy", fill_sz=1.0, fill_px=1.0)
            ledger.append_event(OrderEventType.ORDER_FILLED, cloid="0x" + "f" * 32, ts_ms=5_000, **_add_fill)
        elif fails_at == "reopen":  # the new file is already in place
            patch.setattr("hl_quant.storage.ledger_sqlite.open_rw_connection", _fail)
        else:
            patch.setattr(sqlite3, "connect", _fail)
        for _ in range(3):
            assert ledger.run_deferred_maintenance(force=True) is True
    assert "OrderLedger rollover" in caplog.text and "disk is full" in caplog.text

    with pytest.raises(sqlite3.ProgrammingError, match="closed"):  # nothing waits for the garbage collector
        before.execute("SELECT 1")
    _add(201, OrderEventType.ORDER_SUBMITTED)
    assert len(ledger.get_open_orders(venue="paper_l2")) == 2
    archives = list(tmp_path.glob("*.archive.*"))
    # A retry leaves no second full copy of a ledger that is still in place; a replaced one keeps its archive.
    assert len(archives) == (1 if fails_at == "reopen" else 0)
    ledger.close()


def test_failed_rollover_keeps_the_archive_once_it_touched_the_live_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader blocks the checkpoint, so the last events are only in the WAL that the rollover removes before the swap."""
    db_path = tmp_path / "order_ledger.sqlite3"
    ledger = OrderLedger(db_path, auto_checkpoint=False, max_db_bytes=0, busy_timeout_ms=1_000)

    def _add(i: int) -> None:
        ledger.append_event(
            OrderEventType.ORDER_CANCELLED, cloid=f"0x{i:032x}", venue="paper_l2", strategy_id="s", coin="BTC", side="buy",
            limit_px=1.0, order_sz=1.0, ts_ms=1_000 + i,
        )

    _add(0)
    ledger.wal_checkpoint("TRUNCATE")
    reader = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)  # as the API opens it
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM order_events").fetchone()
    for i in range(1, 20):
        _add(i)

    real_replace = Path.replace

    def _replace(self: Path, target: Path) -> Path:
        if self.name.endswith(".compact.tmp"):
            raise OSError("Input/output error")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", _replace)
    with pytest.raises(OSError, match="Input/output"):
        ledger.rotate_if_oversized(max_db_bytes=1)
    reader.close()
    ledger.close()
    counts = []
    for path in (*tmp_path.glob("*.archive.*"), db_path):
        conn = sqlite3.connect(path)
        counts.append(conn.execute("SELECT count(*) FROM order_events").fetchone()[0])
        conn.close()
    assert max(counts) == 20, counts


def test_low_latency_runner_reconcile_on_boot_anti_churn_and_paper_fills(tmp_path: Path) -> None:
    db_path = default_order_ledger_path(tmp_path)
    t0 = int(datetime(2026, 12, 7, 14, 30, 0, tzinfo=timezone.utc).timestamp() * 1000)

    # 1. Seed stale prior-process paper_l2 OPEN orders (simulating container restart)
    stale_cloid = generate_cloid("paper_l2", "low_latency_runner_paper", "xyz:NVDA", "buy", 1)
    with OrderLedger(db_path) as pre_ledger:
        pre_ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING,
            cloid=stale_cloid,
            oid=42,
            venue="paper_l2",
            strategy_id="low_latency_runner_paper",
            coin="xyz:NVDA",
            side="buy",
            limit_px=129.90,
            order_sz=0.25,
            ts_ms=t0 - 60_000,
        )

    reg = _make_nvda_registry()
    with OrderLedger(db_path) as ledger:
        adapter = PaperL2QueueAdapter(
            initial_equity_usd=50_000.0,
            meta={
                "xyz:NVDA": AssetSpec(
                    coin="xyz:NVDA",
                    sz_decimals=2,
                    max_leverage=20,
                    only_isolated=True,
                    growth_mode=True,
                )
            },
            ledger=ledger,
            strategy_id="low_latency_runner_paper",
        )
        core = ExecutionCore(adapter=adapter, registry=reg, ledger=ledger, strategy_id="low_latency_runner_paper")
        runner = LowLatencyExecutionRunner(
            config=LowLatencyRunnerConfig(
                max_quote_age_ms=1_500.0,
                max_feed_stale_ms=10_000.0,
                hip3_growth_only=True,
                dry_run=False,
            ),
            data_root=tmp_path,
            execution_core=core,
            mm_coins=["xyz:NVDA"],
            as_params=ASParams.retargeted_hip3_growth(
                hip3_growth_only=True,
                min_half_spread_bps=3.0,
                min_edge_bps=2.0,
                requote_threshold_bps=5.0,
            ),
        )

        # Startup reconcile_on_boot ran automatically and cleanly reconciled stale prior-process order
        assert runner.last_boot_reconciliation is not None
        assert runner.last_boot_reconciliation.ok is True
        assert stale_cloid in runner.last_boot_reconciliation.reconciled_cancelled
        assert ledger.get_order(stale_cloid).state == OrderState.CANCELLED  # type: ignore[union-attr]
        recon_cnt = ledger._require_conn().execute("SELECT COUNT(*) FROM reconciliation_runs;").fetchone()[0]
        assert recon_cnt >= 1

        bus = MarketDataBus(max_stale_ms=10_000)
        bus.ws_connected = True
        bus.ingest_ws_message(_make_l2_msg("xyz:NVDA", 130.00, 130.10, ts_ms=t0), now_ms=t0)
        bus.sync_paper_adapter(adapter)

        # Tick 1: places 2 resting ALO orders
        rep1 = runner.on_snapshot(bus.snapshot(now_ms=t0), now_ms=t0)
        assert rep1.halted is False
        assert rep1.orders_submitted == 2
        assert len(adapter.resting_orders) == 2
        events_after_t1 = ledger._require_conn().execute("SELECT COUNT(*) FROM order_events;").fetchone()[0]

        # Tick 2 (+1600ms > max_quote_age_ms, tiny 0.5 bps move inside 5 bps deadband):
        # MUST NOT churn OrderLedger with redundant cancel+resubmit writes!
        t1 = t0 + 1_600
        bus.ingest_ws_message(_make_l2_msg("xyz:NVDA", 130.005, 130.105, ts_ms=t1), now_ms=t1)
        bus.sync_paper_adapter(adapter)
        rep2 = runner.on_snapshot(bus.snapshot(now_ms=t1), now_ms=t1)
        assert rep2.stale_quotes_cancelled == 1
        assert rep2.mm_quotes_refreshed == 1
        assert rep2.orders_submitted == 0
        events_after_t2 = ledger._require_conn().execute("SELECT COUNT(*) FROM order_events;").fetchone()[0]
        assert events_after_t2 == events_after_t1

        # Tick 3 (+2000ms): market sweeps UP through our resting ask -> realistic paper L2 fill recorded!
        t2 = t0 + 2_000
        bus.ingest_ws_message(_make_l2_msg("xyz:NVDA", 130.60, 130.70, ts_ms=t2), now_ms=t2)
        bus.sync_paper_adapter(adapter)
        rep3 = runner.on_snapshot(bus.snapshot(now_ms=t2), now_ms=t2)
        assert rep3.halted is False
        assert len(adapter.fills) >= 1
        filled_rows = (
            ledger._require_conn()
            .execute("SELECT COUNT(*) FROM order_events WHERE event_type IN ('ORDER_FILLED', 'ORDER_PARTIAL_FILL');")
            .fetchone()[0]
        )
        assert filled_rows >= 1
        assert "xyz:NVDA" in ledger.get_net_positions(venue="paper_l2")
