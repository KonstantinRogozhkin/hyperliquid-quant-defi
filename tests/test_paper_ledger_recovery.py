"""Failure boundaries for shared paper strategy state and Parquet history."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from hl_quant import (
    hl_boros_paper as boros,
    hl_cex_dex_paper as cex,
    hl_cross_dex_paper as cross,
    hl_hip3_paper as hip3,
    hl_listing_short_paper as listing,
    hl_micro_alpha_paper as micro,
    hl_spot_perp_arb as spot,
    hl_stat_arb_paper as stat,
    hl_xsec_alpha_paper as xs,
    paper_tracker,
)
from hl_quant.storage import paper_ledger as ledger

T0 = 1_796_000_000_000
HOUR = 3_600_000


@pytest.mark.parametrize(
    "load,cfg",
    [
        (boros._load_or_init_state, boros.BorosPaperConfig()),
        (cex._load_or_init_state, cex.CexDexPaperConfig()),
        (cross._load_or_init_state, cross.CrossDexPaperConfig()),
        (hip3._load_or_init_state, hip3.Hip3PaperConfig()),
        (listing._load_state, listing.ListingShortConfig()),
        (micro._load_or_init_state, micro.MicroAlphaPaperConfig()),
        (spot._load_or_init_state, spot.SpotPerpPaperConfig()),
        (stat._load_or_init_state, stat.StatArbPaperConfig()),
        (xs._load_or_init_state, xs.XSecAlphaConfig()),
        (paper_tracker._load_or_init_paper_state, 50000.0),
    ],
    ids=["boros", "cex", "cross", "hip3", "listing", "micro", "spot", "pairs", "xs", "tracker"],
)
@pytest.mark.parametrize("history", ["ticks.parquet", "trades.parquet"])
def test_strategy_never_reinitializes_an_existing_book(tmp_path, load, cfg, history):
    path = tmp_path / "state.json"
    assert load(path, cfg)["positions"] == {}
    marker = tmp_path / history
    marker.write_bytes(b"preserve")
    with pytest.raises(ValueError, match="Missing paper checkpoint"):
        load(path, cfg)
    for broken in (
        "{",
        "[]",
        "{}",
        '{"positions":{}}',
        '{"equity_usd":"NaN","positions":{}}',
        '{"equity_usd":12,"positions":{"BTC":null}}',
    ):
        path.write_text(broken)
        with pytest.raises(ValueError):
            load(path, cfg)
        assert path.read_text() == broken
        assert marker.read_bytes() == b"preserve"
    path.write_text('{"equity_usd":0,"positions":{}}')
    assert load(path, cfg)["equity_usd"] == 0


def run_boros(directory, now=T0):
    return boros.run_boros_paper_tick(state_dir=directory, now_ms=now, snapshot={"observed_at_ms": now, "markets": []})


def test_unreadable_cold_checkpoint_is_never_bootstrapped(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text("{}")

    def deny(*args, **kwargs):
        raise PermissionError("access denied")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", deny)
        with pytest.raises(PermissionError, match="access denied"):
            run_boros(tmp_path)
    assert path.read_text() == "{}"
    assert not (tmp_path / "ticks.parquet").exists()


def test_xs_rejects_damaged_history_before_publishing_state(tmp_path):
    def run(now):
        return xs.run_xsec_alpha_paper_tick(
            state_dir=tmp_path, now_ms=now, live_ctxs={}, candles_by_coin={}, funding_by_coin={}
        )

    run(T0)
    ticks = tmp_path / "ticks.parquet"
    previous = ticks.read_bytes()
    ticks.write_bytes(b"truncated")
    checkpoint = (tmp_path / "state.json").read_bytes()
    with pytest.raises((OSError, ValueError)):
        run(T0 + HOUR)
    assert ticks.read_bytes() == b"truncated"
    assert (tmp_path / "state.json").read_bytes() == checkpoint
    ticks.write_bytes(previous)
    run(T0 + HOUR)
    assert len(pd.read_parquet(ticks)) == 2


def test_xs_rejects_stale_plan_even_on_same_slot(tmp_path):
    kwargs = dict(state_dir=tmp_path, now_ms=T0, live_ctxs={}, candles_by_coin={}, funding_by_coin={})
    plans = [xs.plan_xsec_alpha_tick_intents(**kwargs) for _ in range(2)]
    xs.apply_xsec_alpha_fills(plans[0])
    with pytest.raises(ValueError, match="Stale paper plan"):
        xs.apply_xsec_alpha_fills(plans[1])
    assert len(pd.read_parquet(tmp_path / "ticks.parquet")) == 1


def commit(directory, slot):
    ledger.commit_paper_tick(
        directory,
        {"last_tick_ms": slot, "equity_usd": 100, "positions": {}},
        ticks=[{"ts": slot}],
        trades=[{"ts": slot, "coin": "BTC"}],
    )


@pytest.mark.parametrize("filename", ["ticks.parquet", "trades.parquet", "state.json"])
def test_each_interrupted_publication_resumes_before_next_read(tmp_path, monkeypatch, filename):
    commit(tmp_path, T0)
    replace = os.replace

    def interrupt(source, target, *args, **kwargs):
        if Path(target) == tmp_path / filename:
            raise OSError("power cut")
        return replace(source, target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="power cut"):
            commit(tmp_path, T0 + HOUR)
    assert json.loads((tmp_path / "state.json").read_text())["last_tick_ms"] == T0
    assert run_boros(tmp_path, T0 + HOUR)["status"] == "duplicate_hour_skipped"
    assert json.loads((tmp_path / "state.json").read_text())["last_tick_ms"] == T0 + HOUR
    for name in ("ticks.parquet", "trades.parquet"):
        assert pd.read_parquet(tmp_path / name)["ts"].tolist() == [T0, T0 + HOUR]
    assert not (tmp_path / ".pending-tick").exists()


def test_failure_writing_second_frame_keeps_previous_tick_and_positions(tmp_path, monkeypatch):
    commit(tmp_path, T0)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    append = ledger.append_frame

    def fail_trades(path, *args, **kwargs):
        if path.name == "trades.parquet":
            raise OSError("no space")
        return append(path, *args, **kwargs)

    monkeypatch.setattr(ledger, "append_frame", fail_trades)
    with pytest.raises(OSError, match="no space"):
        commit(tmp_path, T0 + HOUR)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_simultaneous_ticks_on_same_strategy_commit_once(tmp_path):
    with ThreadPoolExecutor(3) as pool:
        status = sorted(r["status"] for r in pool.map(run_boros, [tmp_path] * 3))
    assert status == ["duplicate_hour_skipped", "duplicate_hour_skipped", "ok"]
    assert len(pd.read_parquet(tmp_path / "ticks.parquet")) == 1


def test_lock_error_never_falls_back_to_unprotected_write(tmp_path, monkeypatch):
    def deny(*args):
        raise OSError("flock unavailable")

    monkeypatch.setattr(ledger.fcntl, "flock", deny)
    with pytest.raises(OSError, match="flock unavailable"):
        run_boros(tmp_path)
    assert not list(tmp_path.iterdir())


def test_invalid_result_never_replaces_previous_checkpoint(tmp_path):
    commit(tmp_path, T0)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="Invalid paper checkpoint"):
        ledger.commit_paper_tick(
            tmp_path, {"positions": {}, "equity_usd": float("nan")}, ticks=[{"ts": T0 + HOUR}], trades=[]
        )
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_corrupt_pending_trade_aborts_recovery_before_installing_any_file(tmp_path, monkeypatch):
    commit(tmp_path, T0)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    replace = os.replace

    def interrupt(source, target, *args, **kwargs):
        if Path(target) == tmp_path / "ticks.parquet":
            raise OSError("interrupted")
        return replace(source, target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            commit(tmp_path, T0 + HOUR)
    (tmp_path / ".pending-tick/trades.parquet").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="trades.parquet"):
        run_boros(tmp_path, T0 + HOUR)
    assert {name: (tmp_path / name).read_bytes() for name in before} == before
    assert (tmp_path / ".pending-tick/commit.json").is_file()


def test_process_exit_before_commit_reclaims_only_owned_stage(tmp_path):
    import subprocess
    import sys

    commit(tmp_path, T0)
    unrelated = tmp_path / ".tmp-tick-manual"
    unrelated.mkdir()
    (unrelated / "state.json").write_text("keep")
    child = """
import os, sys
from pathlib import Path
from hl_quant.storage.paper_ledger import commit_paper_tick
directory = Path(sys.argv[1])
replace = os.replace
def kill_before_decision(source, target, *args, **kwargs):
    if Path(target) == directory / ".pending-tick":
        os._exit(77)
    return replace(source, target, *args, **kwargs)
os.replace = kill_before_decision
commit_paper_tick(directory, {"equity_usd": 42, "positions": {}}, ticks=[{"ts": 99}], trades=[])
"""
    # The CI environment installs dependencies only. A child interpreter does not
    # inherit the src entry that pytest adds to the parent process's sys.path.
    src = Path(__file__).resolve().parents[1] / "src"
    result = subprocess.run([sys.executable, "-c", child, str(tmp_path)], cwd=src, timeout=25)
    assert result.returncode == 77
    assert len(list(tmp_path.glob(".tmp-tick-*"))) == 2
    with ledger.paper_ledger_lock(tmp_path):
        assert json.loads((tmp_path / "state.json").read_text())["last_tick_ms"] == T0
        assert pd.read_parquet(tmp_path / "ticks.parquet")["ts"].tolist() == [T0]
    assert list(tmp_path.glob(".tmp-tick-*")) == [unrelated]
    assert (unrelated / "state.json").read_text() == "keep"
