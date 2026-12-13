"""Read-only journal reuse across scrapes, health checks and the public trade API."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import Mock

import pandas as pd

from hl_quant.common.parquet import read_parquet_cached
from hl_quant.diagnostics.telemetry import gates, metrics_bundle, trade_extraction as trades
from hl_quant.diagnostics.telemetry.trades import build_trades_payload

STRATEGY = "spot_perp_paper"


def _journal(root: Path, ts: int) -> Path:
    folder = root / "hl_spot_perp_paper"
    folder.mkdir()
    (folder / "state.json").write_text(json.dumps({"build_sha": "initial", "last_tick_ms": ts}))
    path = folder / "trades.parquet"
    pd.DataFrame([
        {"action": "OPEN", "tick_ms": ts - 3600000, "coin": "ETH"},
        {
            "action": "CLOSE", "tick_ms": ts, "coin": "ETH", "exit_reason": "spread_inverted",
            "hours_held": 1.0, "min_payback_hours_at_entry": 8, "net_pnl_usd": -3.0,
            "would_have_earned_4h_usd": 0.0,
        },
    ]).to_parquet(path, index=False)
    return path


def test_scrapes_share_history_but_recompute_sliding_windows(tmp_path: Path, monkeypatch) -> None:
    now = datetime.now(timezone.utc)
    ts = int(now.timestamp() * 1000)
    path = _journal(tmp_path, ts)
    decode = Mock(wraps=trades.string_records)
    monkeypatch.setattr(trades, "string_records", decode)
    first = metrics_bundle.build_metrics_diagnostics_bundle(tmp_path)
    assert first["trade_exits"][STRATEGY] == {"spread_inverted": 1}
    assert first["trade_premature_exits_24h"] == {STRATEGY: 1}
    assert first["sleeve_stats"][STRATEGY]["win_rate_pct"] == 0
    gate = gates.build_gates_diagnostics_payload(tmp_path)["by_strategy"][STRATEGY]
    assert (gate["passed"], gate["passed_but_failed_payback_24h"]) == (1, 1)

    class Tomorrow(datetime):
        @classmethod
        def now(cls, tz=None):
            return now + timedelta(hours=25)

    monkeypatch.setattr(metrics_bundle, "datetime", Tomorrow)
    newer = metrics_bundle.build_metrics_diagnostics_bundle(tmp_path)
    assert newer["trade_premature_exits_24h"] == {}
    assert newer["trade_exits"] == first["trade_exits"]
    assert decode.call_count == 1

    replacement = path.with_suffix(".new")
    df = pd.read_parquet(path)
    df.loc[1, "net_pnl_usd"] = 3.0
    df.to_parquet(replacement, index=False)
    os.utime(replacement, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns))
    replacement.replace(path)
    assert metrics_bundle.build_metrics_diagnostics_bundle(tmp_path)["sleeve_stats"][STRATEGY]["win_rate_pct"] == 100
    assert decode.call_count == 2
    path.unlink()
    assert STRATEGY not in metrics_bundle.build_metrics_diagnostics_bundle(tmp_path)["trade_exits"]


def test_public_rows_are_isolated_from_cached_history_and_counterfactuals(tmp_path: Path) -> None:
    ts = 1797100000000
    path = _journal(tmp_path, ts)
    cf = tmp_path / "hl_counterfactual" / "latest.json"
    cf.parent.mkdir()
    key = f"{STRATEGY}|ETH|{ts}"
    cf.write_text(json.dumps({"post_exit_trades": {key: {"would_have_earned_4h_usd": 5, "would_have_earned_24h_usd": 7}}}))
    row = build_trades_payload(tmp_path, strategy=STRATEGY)["trades"][0]
    assert row["post_exit_counterfactual"] == {"would_have_earned_4h_usd": 0, "would_have_earned_24h_usd": 7}
    row["legs"].clear()
    row["exit_diagnostics"]["premature_exit_flag"] = False
    row["trade_id"] = "edited"
    cf.unlink()
    fresh = build_trades_payload(tmp_path, strategy=STRATEGY)["trades"][0]
    assert fresh["legs"] and fresh["trade_id"] != "edited"
    assert fresh["exit_diagnostics"]["premature_exit_flag"]
    assert fresh["post_exit_counterfactual"]["would_have_earned_24h_usd"] is None
    assert fresh["build_sha"] == "initial"
    path.with_name("state.json").write_text('{"build_sha":"next","config_hash":"new"}')
    updated, _ = trades._extract_strategy_trades(tmp_path, STRATEGY, tier0_apr=12)
    assert (updated[0]["build_sha"], updated[0]["config_hash"]) == ("next", "new")
    assert updated[0]["entry_decision_audit"]["benchmark_tier0_apr_at_entry"] == 12
    same_state, _ = trades._extract_strategy_trades(tmp_path, STRATEGY, tier0_apr=8)
    assert same_state[0]["entry_decision_audit"]["benchmark_tier0_apr_at_entry"] == 8


def test_large_history_decoded_once_per_scrape_without_retention(tmp_path: Path, monkeypatch) -> None:
    _journal(tmp_path, 1797100000000)
    monkeypatch.setattr(trades, "_MAX_HISTORY_ROWS", 1)
    decode = Mock(wraps=trades.string_records)
    monkeypatch.setattr(trades, "string_records", decode)
    for count in (1, 2):
        metrics_bundle.build_metrics_diagnostics_bundle(tmp_path)
        assert decode.call_count == count


def test_concurrent_parquet_readers_share_a_single_snapshot(tmp_path: Path, monkeypatch) -> None:
    path = _journal(tmp_path, 1797100000000)
    barrier = Barrier(5)
    entered, resume = Event(), Event()
    original = pd.read_parquet

    def blocked_read(path):
        entered.set()
        assert resume.wait(timeout=5)
        return original(path)

    def load():
        barrier.wait(timeout=5)
        return read_parquet_cached(path)

    read = Mock(side_effect=blocked_read)
    monkeypatch.setattr(pd, "read_parquet", read)
    with ThreadPoolExecutor(max_workers=4) as pool:
        readers = [pool.submit(load) for _ in range(4)]
        barrier.wait(timeout=5)
        assert entered.wait(timeout=5)
        resume.set()
        frames = [task.result(timeout=5) for task in readers]
    assert read.call_count == 1
    assert frames[0] is not None and all(frame is frames[0] for frame in frames)


def test_parquet_retries_failed_and_changed_reads(tmp_path: Path, monkeypatch) -> None:
    path = _journal(tmp_path, 1797100000000)
    original = pd.read_parquet
    calls = 0

    def read(key):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("temporary read error")
        frame = original(key)
        if calls == 2:
            other = path.with_suffix(".new")
            frame.iloc[:1].to_parquet(other, index=False)
            other.replace(path)
        return frame

    monkeypatch.setattr(pd, "read_parquet", read)
    assert read_parquet_cached(path) is None
    assert len(read_parquet_cached(path)) == 2
    assert len(read_parquet_cached(path)) == 1
    assert len(read_parquet_cached(path)) == 1
    assert calls == 3
