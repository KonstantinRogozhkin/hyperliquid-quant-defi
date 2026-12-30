"""``state_format``: files from before the field, files of a newer build and upgrade steps (ADR-005)."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant.apps import shadow_ledger
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios.runner import run_portfolio_ticks
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.state_format import STATE_FORMAT_KEY, StateFormat, StateFormatError
from hl_quant.storage import data_backup, paper_ledger
from tests.invariants import carry_golden, state_format_compat, test_autopilot_golden as fund_golden
from tests.test_paper_ledger_recovery import BOOKS, LOADERS

T0 = 1_796_000_000_000
HOUR = 3_600_000
CONFIG = Path(__file__).resolve().parents[1] / "config"


def _files(directory: Path) -> dict[str, bytes]:
    return {str(p.relative_to(directory)): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


def _commit(directory: Path, slot: int, **kwargs: Any) -> None:
    state = {"last_tick_ms": slot, "equity_usd": 100.0, "positions": {}}
    paper_ledger.commit_paper_tick(directory, state, ticks=[{"tick_ms": slot}], trades=[], **kwargs)


def _doc(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "state.json").read_text())


def _from_the_future(directory: Path) -> None:
    (directory / "state.json").write_text(json.dumps({**_doc(directory), STATE_FORMAT_KEY: 2}))


def test_the_file_has_the_version_and_the_state_does_not(tmp_path: Path) -> None:
    _commit(tmp_path, T0)
    assert list(_doc(tmp_path).items())[0] == (STATE_FORMAT_KEY, 1)
    state = paper_ledger.read_paper_state(tmp_path / "state.json")
    assert state == {"last_tick_ms": T0, "equity_usd": 100.0, "positions": {}}
    assert carry_golden.without_state_format(_doc(tmp_path)) == state  # what the golden snapshots leave out


@pytest.mark.parametrize("load,cfg", LOADERS, ids=BOOKS)
def test_a_file_from_before_the_field_is_version_one_and_reading_it_writes_nothing(
    tmp_path: Path, load: Callable[..., dict[str, Any]], cfg: Any
) -> None:
    _commit(tmp_path, T0)
    legacy = carry_golden.without_state_format(_doc(tmp_path))
    versioned = load(tmp_path / "state.json", cfg)
    (tmp_path / "state.json").write_text(json.dumps(legacy))
    before = _files(tmp_path)
    assert load(tmp_path / "state.json", cfg) == versioned
    assert STATE_FORMAT_KEY not in versioned
    assert _files(tmp_path) == before


@pytest.mark.parametrize("history", [True, False], ids=["history", "no-history"])
@pytest.mark.parametrize("load,cfg", LOADERS, ids=BOOKS)
def test_a_newer_file_is_neither_read_nor_replaced_by_a_new_book(
    tmp_path: Path, load: Callable[..., dict[str, Any]], cfg: Any, history: bool
) -> None:
    _commit(tmp_path, T0)
    _from_the_future(tmp_path)
    if not history:
        (tmp_path / "ticks.parquet").unlink()
    before = _files(tmp_path)
    with pytest.raises(StateFormatError, match="has state format 2, this build reads up to 1"):
        load(tmp_path / "state.json", cfg)
    assert _files(tmp_path) == before


def test_shadow_books_read_through_the_same_check(tmp_path: Path) -> None:
    _commit(tmp_path, T0)
    _from_the_future(tmp_path)
    with pytest.raises(StateFormatError):
        shadow_ledger.load_shadow_state(tmp_path / "state.json")


def _own_state_scenarios() -> dict[str, dict[str, Any]]:
    """One recorded tick of every kind that continues from a state of its own."""
    out: dict[str, dict[str, Any]] = {}
    for scenario in state_format_compat.recorded_ticks().values():
        own = scenario["kwargs"].get("state_dir")
        if isinstance(own, dict) and f"{own.get('__path__')}/state.json" in scenario["files"]:
            out.setdefault(scenario["call"], scenario)
    return out


OWN_STATE = _own_state_scenarios()


@pytest.mark.parametrize("call", sorted(OWN_STATE))
def test_a_whole_tick_stops_before_its_first_write(tmp_path: Path, call: str) -> None:
    scenario = OWN_STATE[call]
    harness = fund_golden if call == "run_autopilot_tick" else carry_golden
    rel = f"{scenario['kwargs']['state_dir']['__path__']}/state.json"
    newer = json.dumps({**json.loads(scenario["files"][rel]["__text__"]), STATE_FORMAT_KEY: 2})
    files = {**scenario["files"], rel: {"__text__": newer}}
    harness.materialize_files(tmp_path / "expected", files)
    with pytest.raises(StateFormatError):
        harness.render_scenario({**scenario, "files": files}, tmp_path / "actual")
    actual, expected = (
        {k: v for k, v in _files(tmp_path / name).items() if not k.endswith(".lock")} for name in ("actual", "expected")
    )
    assert actual == expected


def test_every_carry_book_and_the_fund_are_covered() -> None:
    assert set(OWN_STATE) >= {
        "run_cex_dex_paper_tick",
        "run_cross_dex_paper_tick",
        "run_hip3_paper_tick",
        "run_spot_perp_paper_tick",
        "run_stat_arb_paper_tick",
        "run_autopilot_tick",
    }


def test_a_virtual_portfolio_of_a_newer_build_fails_alone(tmp_path: Path) -> None:
    specs = [s for s in load_portfolio_specs(CONFIG) if s.cohort == "forward_trial"][:2]
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    first = run_portfolio_ticks(tmp_path, AutopilotConfig(), market, specs, now_ms=T0)
    assert {r["status"] for r in first.values()} == {"ok"}
    dirs = [tmp_path / "hl_portfolios" / s.id for s in specs]
    assert [_doc(d)[STATE_FORMAT_KEY] for d in dirs] == [1, 1]
    _from_the_future(dirs[0])
    before = _files(dirs[0])
    second = run_portfolio_ticks(tmp_path, AutopilotConfig(), market, specs, now_ms=T0 + HOUR)
    assert [second[s.id]["status"] for s in specs] == ["failed", "ok"]
    assert _files(dirs[0]) == before
    assert _doc(dirs[1])["last_tick_ms"] == T0 + HOUR


def test_a_pending_tick_of_a_newer_build_is_installed_and_then_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Killed while publishing, then rolled back: the decided tick is finished, nothing is lost, nothing is guessed."""
    _commit(tmp_path, T0)
    replace = os.replace

    def interrupt(source: Any, target: Any) -> None:
        if Path(target) == tmp_path / "state.json":
            raise OSError("power cut")
        replace(source, target)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="power cut"):
            _commit(tmp_path, T0 + HOUR, state_format=StateFormat(2, {1: dict}))
    assert (_doc(tmp_path)["last_tick_ms"], _doc(tmp_path)[STATE_FORMAT_KEY]) == (T0, 1)
    with paper_ledger.paper_ledger_lock(tmp_path), pytest.raises(StateFormatError):
        paper_ledger.read_paper_state(tmp_path / "state.json")
    assert (_doc(tmp_path)["last_tick_ms"], _doc(tmp_path)[STATE_FORMAT_KEY]) == (T0 + HOUR, 2)
    assert pd.read_parquet(tmp_path / "ticks.parquet")["tick_ms"].tolist() == [T0, T0 + HOUR]


def test_a_pending_tick_from_before_the_field_is_finished_as_usual(tmp_path: Path) -> None:
    _commit(tmp_path, T0)
    pending = tmp_path / ".pending-tick"
    pending.mkdir()
    (pending / "state.json").write_text(json.dumps({"last_tick_ms": T0 + HOUR, "equity_usd": 101.0, "positions": {}}))
    digest = hashlib.sha256((pending / "state.json").read_bytes()).hexdigest()
    (pending / "commit.json").write_text(json.dumps({"state.json": digest}))
    with paper_ledger.paper_ledger_lock(tmp_path):
        state = paper_ledger.read_paper_state(tmp_path / "state.json")
    assert state == {"last_tick_ms": T0 + HOUR, "equity_usd": 101.0, "positions": {}}


def test_a_book_upgrades_in_memory_and_keeps_the_new_version_with_its_next_tick(tmp_path: Path) -> None:
    steps = StateFormat(
        3,
        {
            1: lambda s: {**{k: v for k, v in s.items() if k != "equity_usd"}, "nav": s["equity_usd"]},
            2: lambda s: {**{k: v for k, v in s.items() if k != "nav"}, "equity_usd": s["nav"] * 2.0},
        },
    )
    _commit(tmp_path, T0)
    before = _files(tmp_path)
    state = paper_ledger.read_paper_state(tmp_path / "state.json", state_format=steps)
    assert state == {"last_tick_ms": T0, "positions": {}, "equity_usd": 200.0}
    assert _files(tmp_path) == before
    paper_ledger.commit_paper_tick(tmp_path, state, ticks=[{"tick_ms": T0 + HOUR}], trades=[], state_format=steps)
    assert _doc(tmp_path)[STATE_FORMAT_KEY] == 3
    assert paper_ledger.read_paper_state(tmp_path / "state.json", state_format=steps) == state  # not upgraded twice


@pytest.mark.parametrize("version,upgrades", [(0, {}), (2, {}), (3, {1: dict}), (1, {1: dict}), (3, {2: dict, 3: dict})])
def test_a_version_without_its_upgrade_step_does_not_start(version: int, upgrades: dict[int, Any]) -> None:
    with pytest.raises(ValueError, match="upgrade step"):
        StateFormat(version, upgrades)


@pytest.mark.parametrize("value", [0, -1, True, "1", 1.0, None])
def test_a_damaged_version_is_not_guessed(tmp_path: Path, value: object) -> None:
    with pytest.raises(StateFormatError, match="Invalid state_format"):
        StateFormat().load({STATE_FORMAT_KEY: value, "equity_usd": 1}, tmp_path / "state.json")


def test_a_backup_of_a_newer_state_is_complete_and_restores_it(tmp_path: Path) -> None:
    """The copy is checked for damage, not for the version: after a rollback the newer state must still be kept."""
    data, dest, out = tmp_path / "paper", tmp_path / "backups", tmp_path / "restored"
    market = {"closes": {"BTC": [100.0] * 75}, "mids": {"BTC": 100.0}, "funding": {}}
    run_autopilot_tick(data_root=data, now_ms=T0, market_snapshot=market)
    _commit(data / "hl_boros_paper", T0)
    for name in ("hl_autopilot", "hl_boros_paper"):
        _from_the_future(data / name)
    report = data_backup.create_data_backup(data, dest, max_total_bytes=10**9, min_free_bytes=0)
    assert (report["status"], report["problems"]) == ("ok", [])
    data_backup.restore_archive(data_backup.list_archives(dest)[0], out)
    assert _files(out / "hl_boros_paper") == _files(data / "hl_boros_paper")
    assert _doc(out / "hl_autopilot")[STATE_FORMAT_KEY] == 2
