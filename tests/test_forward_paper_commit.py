"""The forward tracker's two files are one tick: a process killed between them must not leave half of it."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant.alpha.forward_paper import tracker as fp
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.apps.forward_paper import run_forward_paper_ledger_tick
from hl_quant.common.state_format import STATE_FORMAT_KEY, StateFormatError
from tests.test_goal100_pair_sizing import PAIR, _closes, _snap, _walk

REPO = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 12, 24, 20, 50, tzinfo=timezone.utc)
STEP = timedelta(hours=4)


def _market(step: int) -> Any:
    """``PAIR`` opens at once; KAS gains one percent with every step."""
    kas, algo = _walk(0.06, 1), _walk(0.02, 2)
    kas[-1] *= np.exp(0.2)
    perp = _closes("coin", {"KAS": kas, "ALGO": algo}).assign(quote_vol=1e8)
    marks = {"KAS": float(kas[-1]) * (1 + 0.01 * step), "ALGO": float(algo[-1])}

    def fetch(_cache: Path, _now: datetime) -> MarketSnapshot:
        return _snap(perp_daily=perp, marks=marks, funding_hourly={"KAS": 0.0, "ALGO": 0.0})

    return fetch


def _tick(root: Path, step: int, *, late: timedelta = timedelta(0)) -> dict[str, Any]:
    state = run_forward_paper_ledger_tick(root, now_utc=T0 + step * STEP + late, fetcher=_market(step))
    return next(c for c in state["candidates"] if c["candidate_id"] == PAIR)


def _rows(root: Path) -> pd.DataFrame:
    ticks = pd.read_parquet(root / fp.PAPER_DIR_NAME / fp.TICKS_FILE_NAME)
    return ticks[ticks["candidate_id"] == PAIR].sort_values("ts_ms")


def _assert_books_agree(root: Path) -> None:
    """The tick rows add up to the state: every interval once, every rebalance once."""
    state = json.loads((root / fp.PAPER_DIR_NAME / fp.STATE_FILE_NAME).read_text())
    doc = next(c for c in state["candidates"] if c["candidate_id"] == PAIR)
    rows = _rows(root)
    booked = float((rows["price_pnl_usd"] + rows["funding_pnl_usd"]).sum()) - doc["fees_paid_usd"]
    assert doc["nav_usd"] - doc["initial_capital_usd"] == pytest.approx(booked, abs=0.01)
    assert int(rows["rebalanced"].sum()) == doc["rebalance_cycles"] == doc["traded_cycles"]
    assert int(rows["ts_ms"].max()) == doc["last_tick_ms"]


def _killed_at(monkeypatch: pytest.MonkeyPatch, root: Path, name: str, step: int) -> None:
    """The process ends just before ``name`` lands in the ledger directory."""
    target = root / fp.PAPER_DIR_NAME / name
    replace = os.replace

    def interrupt(source: Any, destination: Any) -> None:
        if Path(destination) == target:
            raise OSError("killed")
        replace(source, destination)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="killed"):
            _tick(root, step)


def test_two_separate_writes_count_the_lost_tick_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Why the job goes through the ledger: the plain tracker leaves rows that its state does not know."""
    write = fp.write_json_atomic

    def killed(path: Path, *args: Any) -> None:
        if Path(path).name == fp.STATE_FILE_NAME:
            raise OSError("killed")
        write(path, *args)

    with monkeypatch.context() as m:
        m.setattr(fp, "write_json_atomic", killed)
        with pytest.raises(OSError, match="killed"):
            fp.run_forward_paper_tick(tmp_path, now_utc=T0, fetcher=_market(0))
    fp.run_forward_paper_tick(tmp_path, now_utc=T0 + timedelta(minutes=9), fetcher=_market(0))
    assert int(_rows(tmp_path)["rebalanced"].sum()) == 2  # one trade, two cycles for the promotion gate


@pytest.mark.parametrize("name", [".pending-tick", fp.TICKS_FILE_NAME, fp.STATE_FILE_NAME])
@pytest.mark.parametrize("step", [0, 1], ids=["rebalance", "hold"])
def test_a_killed_tick_is_finished_or_never_happened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, step: int
) -> None:
    for done in range(step):
        _tick(tmp_path, done)
    _killed_at(monkeypatch, tmp_path, name, step)
    doc = _tick(tmp_path, step, late=timedelta(minutes=9))
    _assert_books_agree(tmp_path)
    decided = name != ".pending-tick"  # the rename to it is the decision
    assert len(_rows(tmp_path)) == step + 1 + decided
    assert doc["rebalance_cycles"] == 1
    _tick(tmp_path, step + 1)
    _assert_books_agree(tmp_path)
    assert not list((tmp_path / fp.PAPER_DIR_NAME).glob(".*tick*"))


def test_the_ledger_changes_neither_the_numbers_nor_the_files(tmp_path: Path) -> None:
    for step in range(3):
        now = T0 + step * STEP
        plain = fp.run_forward_paper_tick(tmp_path / "plain", now_utc=now, fetcher=_market(step))
        assert run_forward_paper_ledger_tick(tmp_path / "ledger", now_utc=now, fetcher=_market(step)) == plain
        assert STATE_FORMAT_KEY not in plain
    plain_dir, ledger_dir = (tmp_path / name / fp.PAPER_DIR_NAME for name in ("plain", "ledger"))
    assert sorted(p.name for p in ledger_dir.iterdir()) == sorted(p.name for p in plain_dir.iterdir())
    state = (ledger_dir / fp.STATE_FILE_NAME).read_text()
    assert state == (plain_dir / fp.STATE_FILE_NAME).read_text()
    assert next(iter(json.loads(state).items())) == (STATE_FORMAT_KEY, 1)
    pd.testing.assert_frame_equal(
        pd.read_parquet(ledger_dir / fp.TICKS_FILE_NAME), pd.read_parquet(plain_dir / fp.TICKS_FILE_NAME)
    )


def test_a_half_written_parquet_of_a_killed_process_is_cleaned_up(tmp_path: Path) -> None:
    """``write_parquet_atomic`` leaves a temporary file of its own when the process dies inside the stage."""
    _tick(tmp_path, 0)
    before = _rows(tmp_path)
    directory = tmp_path / fp.PAPER_DIR_NAME
    child = """
import os, sys
from pathlib import Path
import pandas as pd
from hl_quant.alpha.forward_paper.market_feeds import write_parquet_atomic
from hl_quant.storage.tick_commit import stage_tick
os.fsync = lambda _fd: os._exit(77)
with stage_tick(Path(sys.argv[1]), ("ticks.parquet", "state.json")) as stage:
    write_parquet_atomic(pd.DataFrame({"a": [1]}), stage / "ticks.parquet")
"""
    done = subprocess.run([sys.executable, "-c", child, str(directory)], cwd=REPO / "src", timeout=60)
    assert done.returncode == 77
    assert list(directory.glob(".tmp-tick-*/files/.ticks.parquet.*.tmp.parquet"))
    _tick(tmp_path, 1)
    assert not list(directory.glob(".tmp-tick-*"))
    assert len(_rows(tmp_path)) == len(before) + 1


def test_a_state_of_a_newer_build_stops_the_tick_untouched(tmp_path: Path) -> None:
    directory = tmp_path / fp.PAPER_DIR_NAME
    directory.mkdir()
    text = json.dumps({STATE_FORMAT_KEY: 2, "candidates": []})
    (directory / fp.STATE_FILE_NAME).write_text(text)
    with pytest.raises(StateFormatError, match="has state format 2"):
        _tick(tmp_path, 0)
    assert {p.name: p.read_text() for p in directory.iterdir()} == {fp.STATE_FILE_NAME: text}


def test_the_scheduled_script_uses_the_ledger() -> None:
    script = (REPO / "scripts/analytics/run_hl_forward_paper_tick.py").read_text(encoding="utf-8")
    assert "run_forward_paper_ledger_tick(" in script
