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
