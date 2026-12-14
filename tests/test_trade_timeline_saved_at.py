"""``trade_timelines.json`` must stamp the closing tick, never the wall clock.

A retried or replayed tick (``make check-portfolio`` rollover recovery) has to write the same
bytes as the uninterrupted run, and ring-buffer eviction must keep the most recently closed
trades by simulated time.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from hl_quant.diagnostics.telemetry import recording
from hl_quant.hl_telemetry_diagnostics import (
    finalize_closed_position_timeline,
    persist_closed_trade_timeline,
)

HOUR = 3_600_000
T0 = 1_771_200_000_000


class _FarFuture(datetime):
    @classmethod
    def now(cls, tz=None):  # noqa: ANN001, ANN206 - datetime.now signature
        return datetime(2099, 1, 1, tzinfo=tz or timezone.utc)


def _timelines(state_dir: Path) -> dict:
    return json.loads((state_dir / "trade_timelines.json").read_text(encoding="utf-8"))["trades"]


def _close(state_dir: Path, *, opened_ms: int, ts_ms: int, pair: str = "ARB") -> None:
    finalize_closed_position_timeline(
        state_dir,
        strategy_id="spot_perp_paper",
        pair=pair,
        pos={"opened_ms": opened_ms, "timeline_snapshots": [{"ts_ms": opened_ms, "event": "open"}]},
        ts_ms=ts_ms,
        exit_reason="signal_flip",
        net_pnl_usd=1.5,
    )


def test_saved_at_ms_is_closing_tick_and_replay_is_byte_identical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recording, "datetime", _FarFuture)
    first, second = tmp_path / "first", tmp_path / "second"
    _close(first, opened_ms=T0, ts_ms=T0 + 5 * HOUR)
    _close(second, opened_ms=T0, ts_ms=T0 + 5 * HOUR)

    (entry,) = _timelines(first).values()
    assert entry["saved_at_ms"] == T0 + 5 * HOUR
    assert (first / "trade_timelines.json").read_bytes() == (second / "trade_timelines.json").read_bytes()


def test_saved_at_ms_defaults_to_exit_snapshot_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recording, "datetime", _FarFuture)
    persist_closed_trade_timeline(
        tmp_path,
        trade_id="t1",
        strategy_id="boros_paper",
        pair="BTC",
        snapshots=[{"ts_ms": T0, "event": "open"}, {"ts_ms": T0 + 3 * HOUR, "event": "exit:maturity"}, {"event": "note"}],
    )
    assert _timelines(tmp_path)["t1"]["saved_at_ms"] == T0 + 3 * HOUR


def test_eviction_keeps_latest_closes_by_tick_time(tmp_path: Path) -> None:
    for trade_id, closed_ms in (("late", T0 + 9 * HOUR), ("early", T0 + HOUR), ("mid", T0 + 5 * HOUR)):
        persist_closed_trade_timeline(
            tmp_path,
            trade_id=trade_id,
            strategy_id="boros_paper",
            pair="BTC",
            snapshots=[{"ts_ms": closed_ms, "event": "exit:maturity"}],
            max_trades=2,
            saved_at_ms=closed_ms,
        )
    assert set(_timelines(tmp_path)) == {"late", "mid"}
