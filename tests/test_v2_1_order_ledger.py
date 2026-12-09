from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tarfile

import pytest

from hl_quant import hl_reconciliation as rec
from hl_quant.order_ledger import (
    NON_TERMINAL_STATES,
    OrderEventType,
    OrderLedger,
    OrderState,
    default_order_ledger_path,
    fill_dedup_key,
    generate_cloid,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts" / "ops") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "ops"))

import backup_hl_data  # noqa: E402


def test_generate_cloid_and_fill_dedup_key():
    c1 = generate_cloid("hl", "stat_arb", "ETH", "BUY", 42, leg_index=0)
    c2 = generate_cloid("hl", "stat_arb", "ETH", "buy", 42, leg_index=0)
    c3 = generate_cloid("hl", "stat_arb", "ETH", "buy", 42, leg_index=1)
    assert c1 == c2
    assert c1 != c3
    assert c1.startswith("0x")
    assert len(c1) == 34
    int(c1[2:], 16)  # valid 128-bit hex

    assert fill_dedup_key({"tid": 987654321, "coin": "ETH"}) == "tid:987654321"
    assert fill_dedup_key({"tid": "abc-1"}) == "tid:abc-1"
    fb = fill_dedup_key(
        {"coin": "BTC", "oid": 55, "side": "B", "sz": "0.123456789", "time": 1_796_000_000_000, "hash": "0xdead"},
    )
    assert fb == "fb:BTC|55|B|0.12345679|1796000000000|0xdead"
    fb_empty_tid = fill_dedup_key({"tid": ""}, coin="SOL", oid=9, side="sell", sz=2.5, ts_ms=1_796_000_000_123)
    assert fb_empty_tid == "fb:SOL|9|sell|2.5|1796000000123|"


def test_sqlite_wal_pragmas_and_append_only_triggers(tmp_path: Path):
    db_path = default_order_ledger_path(tmp_path)
    with OrderLedger(db_path) as ledger:
        conn = ledger._require_conn()
        assert str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "wal"
        assert int(conn.execute("PRAGMA synchronous;").fetchone()[0]) == 2  # FULL
        assert int(conn.execute("PRAGMA foreign_keys;").fetchone()[0]) == 1

        cloid = generate_cloid("hl", "mm", "ETH", "buy", 1)
        seq = ledger.append_event(
            OrderEventType.INTENT_CREATED,
            cloid=cloid,
            venue="testnet",
            strategy_id="mm",
            coin="ETH",
            side="buy",
            limit_px=3000.0,
            order_sz=0.5,
            ts_ms=1_796_000_000_000,
        )
        assert seq == 1

        # Append-only triggers block UPDATE and DELETE on order_events
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE order_events SET coin = 'BTC' WHERE seq = 1")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM order_events WHERE seq = 1")

        # Run reconciliation to populate reconciliation_runs and verify its append-only triggers
        rep = ledger.reconcile_on_boot(
            exchange_open_orders=[{"coin": "ETH", "oid": 1001, "cloid": cloid}],
            exchange_positions={},
            venue="testnet",
            now_ms=1_796_000_001_000,
        )
        assert rep.ok is True
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE reconciliation_runs SET ok = 0 WHERE run_id = 1")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM reconciliation_runs WHERE run_id = 1")


def test_order_lifecycle_folding_idempotent_fills_and_validation(tmp_path: Path):
    db_path = default_order_ledger_path(tmp_path)
    t0 = 1_796_000_000_000
    cloid = generate_cloid("hl", "exec", "ETH", "buy", 10)

    with OrderLedger(db_path) as ledger:
        # Reject non-finite values
        with pytest.raises(ValueError, match="finite"):
            ledger.append_event(
                OrderEventType.INTENT_CREATED,
                cloid=cloid,
                venue="testnet",
                strategy_id="exec",
                coin="ETH",
                side="buy",
                limit_px=math.nan,
                ts_ms=t0,
            )
        with pytest.raises(ValueError, match="finite"):
            ledger.append_event(
                OrderEventType.INTENT_CREATED,
                cloid=cloid,
                venue="testnet",
                strategy_id="exec",
                coin="ETH",
                side="buy",
                order_sz=math.inf,
                ts_ms=t0,
            )
        with pytest.raises(ValueError, match="non-negative"):
            ledger.append_event(
                OrderEventType.ORDER_PARTIAL_FILL,
                cloid=cloid,
                venue="testnet",
                strategy_id="exec",
                coin="ETH",
                side="buy",
                fill_sz=-0.1,
                ts_ms=t0,
            )

        # Create -> submit -> ack -> partial fill -> duplicate partial fill -> final fill
        assert ledger.append_event(
            OrderEventType.INTENT_CREATED,
            cloid=cloid,
            venue="testnet",
            strategy_id="exec",
            coin="ETH",
            side="buy",
            tif="Alo",
            limit_px=3000.0,
            order_sz=1.0,
            ts_ms=t0,
        ) is not None
        assert ledger.get_order(cloid).state == OrderState.PENDING_SUBMIT  # type: ignore[union-attr]

        ledger.append_event(
            OrderEventType.ORDER_SUBMITTED,
            cloid=cloid,
            venue="testnet",
            strategy_id="exec",
            coin="ETH",
            side="buy",
            ts_ms=t0 + 100,
        )
        assert ledger.get_order(cloid).state == OrderState.SUBMITTED  # type: ignore[union-attr]

        ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING,
            cloid=cloid,
            oid=5001,
            venue="testnet",
            strategy_id="exec",
            coin="ETH",
            side="buy",
            ts_ms=t0 + 200,
        )
        rec_open = ledger.get_order(cloid)
        assert rec_open is not None
        assert rec_open.state == OrderState.OPEN
        assert rec_open.oid == 5001
        assert len(ledger.get_open_orders(venue="testnet", strategy_id="exec")) == 1
        assert ledger.get_open_orders(venue="paper") == []
        assert ledger.get_known_coins(venue="testnet") == {"ETH"}

        # First partial fill (0.4 @ 3000)
        seq_f1 = ledger.record_fill(
            cloid=cloid,
            venue="testnet",
            strategy_id="exec",
            coin="ETH",
            side="buy",
            fill_sz=0.4,
            fill_px=3000.0,
            fee_usd=0.36,
            tid="tid-100",
            ts_ms=t0 + 500,
        )
        assert seq_f1 is not None
        # Repeated callback with same tid is strictly idempotent
        seq_f1_dup = ledger.record_fill(
            cloid=cloid,
            venue="testnet",
            strategy_id="exec",
            coin="ETH",
            side="buy",
            fill_sz=0.4,
            fill_px=3000.0,
            fee_usd=0.36,
            tid="tid-100",
            ts_ms=t0 + 500,
        )
        assert seq_f1_dup is None

        rec_partial = ledger.get_order(cloid)
        assert rec_partial is not None
        assert rec_partial.state == OrderState.PARTIALLY_FILLED
        assert rec_partial.state in NON_TERMINAL_STATES
        assert rec_partial.filled_sz == pytest.approx(0.4)

        # Second fill completes order (0.6 @ 3010) -> auto-detects ORDER_FILLED
        seq_f2 = ledger.record_fill(
            cloid=cloid,
            venue="testnet",
            strategy_id="exec",
            coin="ETH",
            side="buy",
            fill_sz=0.6,
            fill_px=3010.0,
            fee_usd=0.54,
            raw_fill={"hash": "0xabc", "time": t0 + 900},
            ts_ms=t0 + 900,
        )
        assert seq_f2 is not None
        # Duplicate fallback key (no tid) is also idempotent
        assert (
            ledger.record_fill(
                cloid=cloid,
                venue="testnet",
                strategy_id="exec",
                coin="ETH",
                side="buy",
                fill_sz=0.6,
                fill_px=3010.0,
                fee_usd=0.54,
                raw_fill={"hash": "0xabc", "time": t0 + 900},
                ts_ms=t0 + 900,
            )
            is None
        )

        rec_done = ledger.get_order(cloid)
        assert rec_done is not None
        assert rec_done.state == OrderState.FILLED
        assert rec_done.filled_sz == pytest.approx(1.0)
        assert rec_done.avg_fill_px == pytest.approx(0.4 * 3000.0 + 0.6 * 3010.0)
        assert rec_done.cum_fee_usd == pytest.approx(0.90)
        assert rec_done.event_count == 5
        assert ledger.get_open_orders(venue="testnet") == []
        assert ledger.get_net_positions(venue="testnet") == {"ETH": pytest.approx(1.0)}

        # Closing sell fill offsets net position to 0 -> omitted from get_net_positions
        sell_cloid = generate_cloid("hl", "exec", "ETH", "sell", 11)
        ledger.append_event(
            OrderEventType.INTENT_CREATED,
            cloid=sell_cloid,
            venue="testnet",
            strategy_id="exec",
            coin="ETH",
            side="A",
            order_sz=1.0,
            reduce_only=True,
            ts_ms=t0 + 1000,
        )
        ledger.record_fill(
            cloid=sell_cloid,
            venue="testnet",
            strategy_id="exec",
            coin="ETH",
            side="A",
            fill_sz=1.0,
            fill_px=3020.0,
            tid="tid-200",
            ts_ms=t0 + 1100,
        )
        assert ledger.get_net_positions(venue="testnet") == {}
        assert ledger.get_known_coins(venue="testnet") == set()


def test_reconcile_on_boot_all_outcomes_and_position_modes(tmp_path: Path):
    db_path = default_order_ledger_path(tmp_path)
    t0 = 1_796_000_000_000

    cloid_open = generate_cloid("hl", "s1", "BTC", "buy", 1)
    cloid_filled = generate_cloid("hl", "s1", "ETH", "buy", 2)
    cloid_cancel = generate_cloid("hl", "s1", "SOL", "sell", 3)
    cloid_lost = generate_cloid("hl", "s1", "AVAX", "buy", 4)

    with OrderLedger(db_path) as ledger:
        # 1. Submitted order still open on exchange (oid newly discovered on boot)
        ledger.append_event(
            OrderEventType.ORDER_SUBMITTED,
            cloid=cloid_open,
            venue="testnet",
            strategy_id="s1",
            coin="BTC",
            side="buy",
            limit_px=90_000.0,
            order_sz=0.1,
            ts_ms=t0,
        )
        # 2. Resting order completed via recent_fills on boot
        ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING,
            cloid=cloid_filled,
            oid=2002,
            venue="testnet",
            strategy_id="s1",
            coin="ETH",
            side="buy",
            limit_px=3_000.0,
            order_sz=0.5,
            ts_ms=t0 + 10,
        )
        # 3. Cancel-pending order absent on exchange -> reconciled cancelled
        ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING,
            cloid=cloid_cancel,
            oid=2003,
            venue="testnet",
            strategy_id="s1",
            coin="SOL",
            side="sell",
            limit_px=150.0,
            order_sz=5.0,
            ts_ms=t0 + 20,
        )
        ledger.append_event(
            OrderEventType.CANCEL_REQUESTED,
            cloid=cloid_cancel,
            oid=2003,
            venue="testnet",
            strategy_id="s1",
            coin="SOL",
            side="sell",
            ts_ms=t0 + 30,
        )
        # 4. Submitted order vanished with no fill -> LOST_IN_FLIGHT
        ledger.append_event(
            OrderEventType.ORDER_SUBMITTED,
            cloid=cloid_lost,
            venue="testnet",
            strategy_id="s1",
            coin="AVAX",
            side="buy",
            limit_px=30.0,
            order_sz=10.0,
            ts_ms=t0 + 40,
        )

        report = ledger.reconcile_on_boot(
            exchange_open_orders=[
                {"coin": "BTC", "oid": 2001, "cloid": cloid_open, "side": "B", "limitPx": "90000", "sz": "0.1"},
                {"coin": "DOGE", "oid": 9999, "side": "B", "limitPx": "0.2", "sz": "100"},  # untracked!
                {"coin": "ARB", "oid": 8888, "side": "B", "limitPx": "1.0", "sz": "10"},  # foreign oid -> ignored
                {"coin": "FOREIGN", "oid": 7777, "side": "B", "limitPx": "1.0", "sz": "10"},  # foreign coin -> ignored
            ],
            exchange_positions={
                "ETH": 0.5,  # matches recent_fills 0.5 ETH!
                "DOGE": 1000.0,  # untracked position drift ($200 @ $0.20)
                "FOREIGN": 500.0,  # foreign coin -> ignored
            },
            recent_fills=[
                {"coin": "ETH", "oid": 2002, "sz": "0.5", "px": "3000.0", "fee": "0.45", "tid": "fill-eth-1", "time": t0 + 50}
            ],
            venue="testnet",
            foreign_coins={"FOREIGN"},
            foreign_order_oids={8888},
            max_pos_drift_usd=25.0,
            mark_prices={"ETH": 3000.0, "DOGE": 0.20, "FOREIGN": 1.0},
            now_ms=t0 + 1_000,
        )

        assert report.ok is False
        assert report.reconciled_open == [cloid_open]
        assert report.reconciled_filled == [cloid_filled]
        assert report.reconciled_cancelled == [cloid_cancel]
        assert set(report.reconciled_orders) == {cloid_open, cloid_filled, cloid_cancel}
        assert report.lost_in_flight == [cloid_lost]
        assert len(report.untracked_orders) == 1
        assert report.untracked_orders[0]["coin"] == "DOGE"
        assert len(report.position_drifts) == 1
        assert report.position_drifts[0]["coin"] == "DOGE"
        assert f"lost_in_flight:AVAX:{cloid_lost}" in report.breaches
        assert "untracked_exchange_order:DOGE:9999" in report.breaches
        assert "boot_position_drift:DOGE:200.00" in report.breaches

        # Verify folded states after boot reconciliation
        assert ledger.get_order(cloid_open).oid == 2001  # type: ignore[union-attr]
        assert ledger.get_order(cloid_open).state == OrderState.OPEN  # type: ignore[union-attr]
        assert ledger.get_order(cloid_filled).state == OrderState.FILLED  # type: ignore[union-attr]
        assert ledger.get_order(cloid_cancel).state == OrderState.CANCELLED  # type: ignore[union-attr]
        assert ledger.get_order(cloid_lost).state == OrderState.LOST_IN_FLIGHT  # type: ignore[union-attr]

        # Untracked events never pollute managed open orders!
        assert [o.cloid for o in ledger.get_open_orders(venue="testnet")] == [cloid_open]

        # Second clean boot reconciliation without mark_prices (signed USD notionals mode)
        rep2 = ledger.reconcile_on_boot(
            exchange_open_orders=[
                {"coin": "BTC", "oid": 2001, "cloid": cloid_open, "side": "B", "limitPx": "90000", "sz": "0.1"}
            ],
            exchange_positions={"ETH": 1500.0},  # 0.5 ETH * $3000 last fill px
            venue="testnet",
            max_pos_drift_usd=25.0,
            mark_prices=None,
            now_ms=t0 + 2_000,
        )
        assert rep2.ok is True
        assert rep2.breaches == []


def test_export_summary_json_and_hot_backup(tmp_path: Path):
    db_path = default_order_ledger_path(tmp_path)
    summary_path = tmp_path / "hl_order_ledger" / "summary.json"
    backup_path = tmp_path / "snap" / "order_ledger_backup.sqlite3"
    t0 = 1_796_000_000_000
    cloid = generate_cloid("hl", "mm", "ETH", "buy", 77)

    with OrderLedger(db_path) as ledger:
        ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING,
            cloid=cloid,
            oid=7001,
            venue="testnet",
            strategy_id="mm",
            coin="ETH",
            side="buy",
            limit_px=2500.0,
            order_sz=0.4,
            ts_ms=t0,
        )
        ledger.record_fill(
            cloid=cloid,
            venue="testnet",
            strategy_id="mm",
            coin="ETH",
            side="buy",
            fill_sz=0.1,
            fill_px=2500.0,
            tid="t-77",
            ts_ms=t0 + 100,
        )
        ledger.reconcile_on_boot(
            exchange_open_orders=[{"coin": "ETH", "oid": 7001, "cloid": cloid}],
            exchange_positions={"ETH": 0.1},
            venue="testnet",
            mark_prices={"ETH": 2500.0},
            now_ms=t0 + 200,
        )

        summary = ledger.export_summary_json(summary_path, now_ms=t0 + 300)
        assert summary_path.is_file()
        loaded = json.loads(summary_path.read_text(encoding="utf-8"))
        assert loaded == summary
        assert loaded["observed_at_ms"] == t0 + 300
        assert loaded["total_events"] == 3
        assert loaded["open_orders_count"] == 1
        assert loaded["open_orders"][0]["cloid"] == cloid
        assert loaded["net_positions"] == {"ETH": pytest.approx(0.1)}
        assert loaded["last_reconciliation"]["ok"] is True
        assert not list(summary_path.parent.glob("*.tmp"))

        # Hot backup while source WAL ledger is open and active
        out = ledger.hot_backup(backup_path)
        assert out == backup_path
        assert backup_path.is_file()
        assert not Path(f"{backup_path}-wal").exists()
        assert not Path(f"{backup_path}-shm").exists()

    # Verify backup opens cleanly as standalone SQLite file with all rows
    conn = sqlite3.connect(str(backup_path))
    try:
        ev_count = conn.execute("SELECT COUNT(*) FROM order_events").fetchone()[0]
        rec_count = conn.execute("SELECT COUNT(*) FROM reconciliation_runs").fetchone()[0]
        assert ev_count == 3
        assert rec_count == 1
    finally:
        conn.close()


def test_reconciliation_integrates_order_ledger_known_coins_and_fails_soft(tmp_path: Path):
    # 1. No audit and no ledger -> None
    assert rec._latest_live_executor_known_coins(tmp_path) is None

    # 2. Empty ledger (0 open orders / 0 positions) still preserves None contract
    ledger_path = default_order_ledger_path(tmp_path)
    with OrderLedger(ledger_path):
        pass
    assert rec._latest_live_executor_known_coins(tmp_path) is None

    # 3. Ledger with active order/position exposes coin even without hl_testnet_audit.jsonl
    with OrderLedger(ledger_path) as ledger:
        cloid = generate_cloid("hl", "exec", "HYPE", "buy", 1)
        ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING,
            cloid=cloid,
            oid=3001,
            venue="testnet",
            strategy_id="exec",
            coin="HYPE",
            side="buy",
            order_sz=10.0,
            ts_ms=1_796_000_000_000,
        )
    assert rec._latest_live_executor_known_coins(tmp_path) == {"HYPE"}

    # 4. Unions ledger coins with hl_testnet_audit.jsonl live coins
    (tmp_path / "hl_testnet_audit.jsonl").write_text(
        json.dumps(
            {
                "mode": "testnet_live",
                "orders": [{"mode": "testnet_live", "coin": "ETH", "side": "buy", "sz": 0.1}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert rec._latest_live_executor_known_coins(tmp_path) == {"ETH", "HYPE"}

    # 5. Corrupt DB fails soft without breaking reconciliation
    corrupt_root = tmp_path / "corrupt_case"
    corrupt_db = default_order_ledger_path(corrupt_root)
    corrupt_db.parent.mkdir(parents=True, exist_ok=True)
    corrupt_db.write_text("not a valid sqlite database", encoding="utf-8")
    assert rec._latest_live_executor_known_coins(corrupt_root) is None

    (corrupt_root / "hl_testnet_risk").mkdir(parents=True, exist_ok=True)
    (corrupt_root / "hl_testnet_risk" / "latest.json").write_text(
        json.dumps({"equity_usd": 1000.0, "per_coin": [{"coin": "ETH", "szi": 0.1, "mark_px": 3000.0, "notional_usd": 300.0}]}),
        encoding="utf-8",
    )
    ch = {
        "marginSummary": {"accountValue": "1000"},
        "assetPositions": [{"position": {"coin": "ETH", "szi": "0.1", "positionValue": "300", "entryPx": "3000"}}],
    }
    rep = rec.run_reconciliation_tick(data_root=corrupt_root, now_ms=1_796_000_000_000, clearinghouse_state=ch)
    assert rep["ok"] is True


def test_backup_hl_data_hot_backups_active_wal_sqlite_without_sidecars(tmp_path: Path):
    # Create normal json + excluded temp/backup files + active WAL OrderLedger
    (tmp_path / "hl_autopilot").mkdir(parents=True)
    (tmp_path / "hl_autopilot" / "state.json").write_text('{"equity_usd": 250000}', encoding="utf-8")
    (tmp_path / "backups").mkdir(parents=True)
    (tmp_path / "backups" / "ignored.sqlite3").write_text("ignore", encoding="utf-8")
    (tmp_path / ".tmp_ignore.sqlite3").write_text("ignore", encoding="utf-8")

    db_path = default_order_ledger_path(tmp_path)
    cloid = generate_cloid("hl", "exec", "BTC", "buy", 5)

    # Keep WAL ledger connection OPEN while backup runs (online hot-backup test)
    with OrderLedger(db_path) as ledger:
        ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING,
            cloid=cloid,
            oid=4001,
            venue="testnet",
            strategy_id="exec",
            coin="BTC",
            side="buy",
            limit_px=90_000.0,
            order_sz=0.05,
            ts_ms=1_796_000_000_000,
        )
        ledger.record_fill(
            cloid=cloid,
            venue="testnet",
            strategy_id="exec",
            coin="BTC",
            side="buy",
            fill_sz=0.05,
            fill_px=90_000.0,
            tid="wal-fill-1",
            ts_ms=1_796_000_001_000,
        )

        # Verify _should_include excludes raw sqlite & WAL sidecars
        rel_db = db_path.relative_to(tmp_path)
        assert backup_hl_data._should_include(rel_db) is False
        assert backup_hl_data._should_include(Path("hl_order_ledger/order_ledger.sqlite3-wal")) is False
        assert backup_hl_data._should_include(Path("hl_order_ledger/order_ledger.sqlite3-shm")) is False
        assert backup_hl_data._should_include(Path("hl_order_ledger/order_ledger.sqlite3-journal")) is False

        discovered = backup_hl_data._discover_sqlite_files(tmp_path)
        assert discovered == [db_path]

        bdir = tmp_path / "backups"
        now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)

        # Dry run includes SQLite DB in files_count
        dry = backup_hl_data.create_data_backup(tmp_path, backup_dir=bdir, keep=3, now_utc=now, dry_run=True)
        assert dry["status"] == "dry_run"
        assert dry["files_count"] == 2  # state.json + order_ledger.sqlite3

        # Live backup snapshots WAL DB online
        res = backup_hl_data.create_data_backup(tmp_path, backup_dir=bdir, keep=3, now_utc=now)
        assert res["status"] == "ok"
        assert res["files_count"] == 2
        assert int(res["bytes"]) > 0
        assert res["retained_count"] == 1
        assert res["pruned"] == []

    # Extract archive and verify SQLite snapshot is intact with zero -wal/-shm sidecars
    archive = Path(str(res["archive_path"]))
    extract_dir = tmp_path / "extracted"
    with tarfile.open(archive, "r:gz") as tf:
        names = tf.getnames()
        assert "hl_autopilot/state.json" in names
        assert "hl_order_ledger/order_ledger.sqlite3" in names
        assert not any(n.endswith(("-wal", "-shm", "-journal")) for n in names)
        tf.extractall(extract_dir, filter="data")

    restored_db = extract_dir / "hl_order_ledger" / "order_ledger.sqlite3"
    with OrderLedger(restored_db, read_only=True) as restored:
        rec_btc = restored.get_order(cloid)
        assert rec_btc is not None
        assert rec_btc.state == OrderState.FILLED
        assert rec_btc.filled_sz == pytest.approx(0.05)
        assert restored.get_net_positions(venue="testnet") == {"BTC": pytest.approx(0.05)}


def test_open_rw_does_not_quarantine_valid_readonly_database(tmp_path: Path):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses POSIX file mode 0444 write restriction")
    src_db = default_order_ledger_path(tmp_path / "src")
    bak_db = tmp_path / "ro" / "order_ledger.sqlite3"
    cloid = generate_cloid("hl", "exec", "BTC", "buy", 99)

    with OrderLedger(src_db) as ledger:
        ledger.append_event(
            OrderEventType.ORDER_ACK_RESTING,
            cloid=cloid,
            oid=9001,
            venue="testnet",
            strategy_id="exec",
            coin="BTC",
            side="buy",
            limit_px=90_000.0,
            order_sz=0.1,
            ts_ms=1_796_000_000_000,
        )
        ledger.hot_backup(bak_db)

    os.chmod(bak_db, 0o444)
    try:
        with pytest.raises(sqlite3.OperationalError):
            OrderLedger(bak_db)
        assert not list(bak_db.parent.glob("*.corrupt.*"))
        with OrderLedger(bak_db, read_only=True) as ro_ledger:
            rec_btc = ro_ledger.get_order(cloid)
            assert rec_btc is not None
            assert rec_btc.oid == 9001
    finally:
        if bak_db.exists():
            os.chmod(bak_db, 0o644)
