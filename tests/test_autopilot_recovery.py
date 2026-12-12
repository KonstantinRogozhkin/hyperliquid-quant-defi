"""Failure and retry paths for the funded paper portfolio."""

import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant.autopilot.risk_budget import DAY_MS, RESERVE, XS, PaperRiskPolicy, check_paper_book
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import write_json_atomic

T0 = 20500 * DAY_MS + 3_600_000


def advance(root, elapsed_ms, mids):
    return run_autopilot_tick(
        data_root=root, now_ms=T0 + elapsed_ms, risk_policy=PaperRiskPolicy(),
        market_snapshot={"closes": {"BTC": [100.0] * 75}, "mids": mids, "funding": {}},
    )


@pytest.fixture
def fund(tmp_path):
    child = {"equity_usd": 50000, "last_tick_ms": T0, "positions": {"BTC": {"qty": 100, "last_mark_px": 100}}}
    write_json_atomic(tmp_path / f"hl_{XS[0]}/state.json", child)
    directory = tmp_path / "hl_autopilot"
    write_json_atomic(directory / "state.json", {
        "starting_capital_usd": 250000, "net_equity_usd": 250000, "gross_equity_usd": 250000,
        "last_tick_ms": T0, "last_rebalance_ms": T0,
        "last_sleeve_equities": {XS[0]: 50000},
        "sleeve_allocations_usd": {XS[0]: 25000, RESERVE: 225000},
    })
    assert check_paper_book(tmp_path, now_ms=T0 + 60000, mids={"BTC": 88})
    return directory


@pytest.mark.parametrize("body", [None, "{", "[]", "{}", '{"last_tick_ms":1}', '{"starting_capital_usd":250000}'])
def test_never_bootstrap_over_existing_fund(fund, body):
    advance(fund.parent, 61000, {"BTC": 88})
    state_path = fund / "state.json"
    if body is None:
        state_path.unlink()
    else:
        state_path.write_text(body)
    before = {p.name: p.read_bytes() for p in fund.iterdir() if p.is_file()}
    with pytest.raises(ValueError):
        advance(fund.parent, 3600000, {"BTC": 88})
    assert before == {p.name: p.read_bytes() for p in fund.iterdir() if p.is_file()}


def test_read_error_never_resets_nav_or_loss_mode(fund, monkeypatch):
    accepted = advance(fund.parent, 61000, {"BTC": 88})["state"]
    path = fund / "state.json"
    before = path.read_bytes()
    original = Path.read_text

    def fail_read(self, *args, **kwargs):
        if self == path:
            raise OSError("temporarily unavailable")
        return original(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", fail_read)
        with pytest.raises(OSError):
            advance(fund.parent, 3600000, {"BTC": 88})
    assert path.read_bytes() == before
    resumed = advance(fund.parent, 3600000, {"BTC": 88})["state"]
    assert resumed["net_equity_usd"] == pytest.approx(accepted["net_equity_usd"], abs=5)
    assert resumed["risk_telemetry"]["loss_budget"]["mode"] == "defensive"
    assert len(pd.read_parquet(fund / "ticks.parquet")) == 2


def test_true_cold_start_is_allowed(tmp_path):
    advance(tmp_path, 1000, {})
    assert json.loads((tmp_path / "hl_autopilot/state.json").read_text())["last_tick_ms"] == T0 + 1000


def test_missing_quote_books_watched_loss_once_before_reduction(fund):
    check_paper_book(fund.parent, now_ms=T0 + 120000, mids={})
    state = advance(fund.parent, 121000, {})["state"]
    assert state["risk_telemetry"]["loss_budget"]["mode"] == "defensive"
    assert state["sleeve_allocations_usd"][XS[0]] == 0
    assert state["net_equity_usd"] == pytest.approx(249400, abs=3)
    resumed = advance(fund.parent, 3600000, {"BTC": 88})["state"]
    assert resumed["net_equity_usd"] == pytest.approx(249400, abs=5)


def test_current_quote_wins_and_changed_position_does_not_inherit_price(fund):
    child_path = fund.parent / f"hl_{XS[0]}/state.json"
    child = json.loads(child_path.read_text())
    child["positions"]["BTC"]["qty"] = 10
    child["positions"]["ETH"] = {"qty": 50, "last_mark_px": 100}
    write_json_atomic(child_path, child)
    check_paper_book(fund.parent, now_ms=T0 + 65000, mids={"BTC": 80, "ETH": 85})
    child["positions"]["BTC"]["qty"] = 20
    write_json_atomic(child_path, child)
    assert advance(fund.parent, 66000, {"ETH": 92})["state"]["net_equity_usd"] == pytest.approx(249800, abs=3)


def test_repeated_missing_mids_do_not_refresh_expired_quote(fund):
    check_paper_book(fund.parent, now_ms=T0 + 420000, mids={})
    before = (fund / "state.json").read_bytes()
    with pytest.raises(ValueError, match="expired"):
        advance(fund.parent, 421000, {})
    assert (fund / "state.json").read_bytes() == before
    assert advance(fund.parent, 422000, {"BTC": 88})["state"]["net_equity_usd"] == pytest.approx(249400, abs=3)


def test_held_cta_uses_own_watch_without_polluting_shared_market(tmp_path):
    directory = tmp_path / "hl_autopilot"
    write_json_atomic(directory / "state.json", {
        "starting_capital_usd": 250000, "net_equity_usd": 250000, "gross_equity_usd": 250000,
        "last_tick_ms": T0, "last_rebalance_ms": T0,
        "sleeve_allocations_usd": {"crisis_cta": 10000, RESERVE: 240000},
        "cta_state": {"positions_qty": {"BTC": 50}, "weights": {"BTC": 0.5}, "last_closes": {"BTC": 100}},
    })
    assert check_paper_book(tmp_path, now_ms=T0 + 60000, mids={"BTC": 88})
    mids = {}
    state = advance(tmp_path, 61000, mids)["state"]
    assert mids == {}
    assert state["net_equity_usd"] == pytest.approx(249400, abs=15)


@pytest.mark.parametrize("body", [None, "{", '{"equity_usd":"bad"}'])
def test_funded_basket_cannot_disappear_during_defensive_exit(fund, body):
    path = fund.parent / f"hl_{XS[0]}/state.json"
    if body is None:
        path.unlink()
    else:
        path.write_text(body)
    with pytest.raises(ValueError):
        advance(fund.parent, 61000, {})
    assert not (fund / "ticks.parquet").exists()


@pytest.mark.parametrize("body", [None, "{", '{"last_tick_ms":1}', '{"equity_usd":50000}'])
def test_xs_writer_cannot_bootstrap_over_a_traded_book(tmp_path, body):
    from hl_quant.hl_xsec_alpha_paper import XSecAlphaConfig, _load_or_init_state

    path = tmp_path / "state.json"
    assert _load_or_init_state(path, XSecAlphaConfig())["last_tick_ms"] == 0
    pd.DataFrame([{"tick_ms": T0, "equity_usd": 48000}]).to_parquet(tmp_path / "ticks.parquet")
    if body is not None:
        path.write_text(body)
    with pytest.raises(ValueError):
        _load_or_init_state(path, XSecAlphaConfig())


@pytest.mark.parametrize("filename", ["ticks.parquet", "rebalances.parquet", "netting_snapshot.json", "state.json"])
def test_publish_interruption_then_retry_commits_one_turnover(fund, monkeypatch, filename):
    import os

    replace = os.replace

    def interrupt(src, dst, *args, **kwargs):
        if Path(dst) == fund / filename:
            raise OSError("interrupted publication")
        return replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            advance(fund.parent, 61000, {"BTC": 88})
    assert json.loads((fund / "state.json").read_text())["last_tick_ms"] == T0
    retry = advance(fund.parent, 76000, {"BTC": 95})
    assert retry.get("status") == "duplicate_tick_skipped"
    state = json.loads((fund / "state.json").read_text())
    assert state["last_tick_ms"] == T0 + 61000
    assert state["net_equity_usd"] == pytest.approx(249400, abs=3)
    rows = pd.read_parquet(fund / "rebalances.parquet")
    ticks = pd.read_parquet(fund / "ticks.parquet")
    assert len(ticks) == len(rows) == state["rebalances_count"] == 1
    assert state["cum_turnover_usd"] == pytest.approx(rows.turnover_usd.sum())
    assert state["cum_rebalance_cost_usd"] == pytest.approx(ticks.rebalance_cost_usd.sum(), abs=0.01)
    assert (fund / "netting_snapshot.json").is_file()
    assert not list(fund.glob(".*"))


def test_failed_preparation_does_not_change_existing_ledger(fund, monkeypatch):
    from hl_quant.autopilot import tick

    advance(fund.parent, 61000, {"BTC": 88})
    before = {p.name: p.read_bytes() for p in fund.iterdir()}

    def fail(*args, **kwargs):
        raise OSError("checkpoint unavailable")

    with monkeypatch.context() as m:
        m.setattr(tick, "write_json_atomic", fail)
        with pytest.raises(OSError, match="checkpoint unavailable"):
            advance(fund.parent, 3600000, {"BTC": 99})
    assert {p.name: p.read_bytes() for p in fund.iterdir()} == before


def test_concurrent_ticks_commit_only_once(fund):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: advance(fund.parent, 61000, {"BTC": 88}), range(2)))
    assert sum(r.get("status") == "duplicate_tick_skipped" for r in results) == 1
    assert len(pd.read_parquet(fund / "ticks.parquet")) == 1
    assert len(pd.read_parquet(fund / "rebalances.parquet")) == 1
