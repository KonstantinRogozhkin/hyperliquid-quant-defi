"""One on-disk layout for every fund portfolio, and the minute risk watch of virtual portfolios."""

from __future__ import annotations

from pathlib import Path

import pytest

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.risk_budget import NEUTRAL, PaperRiskPolicy, check_paper_book
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import read_json_safe
from hl_quant.common.portfolio_store import (
    portfolio_store,
    store_for_row_id,
    virtual_portfolio_stores,
    cohort_summary_path,
)

T = 1_797_159_600_000
HOUR = 3_600_000


def test_primary_and_virtual_portfolios_share_one_layout(tmp_path: Path) -> None:
    primary = portfolio_store(tmp_path)
    assert primary.is_primary and primary.row_id == "autopilot"
    assert primary.state == tmp_path / "hl_autopilot" / "state.json"
    # A cohort's summary is a file beside the portfolio directories, never a portfolio of its own.
    assert cohort_summary_path(tmp_path) == tmp_path / "hl_portfolios" / "forward_trial.json"
    assert [s.portfolio_id for s in virtual_portfolio_stores(tmp_path)] == []
    virtual = portfolio_store(tmp_path, "evidence")
    assert not virtual.is_primary and virtual.row_id == "pf_evidence"
    assert virtual.ticks == tmp_path / "hl_portfolios" / "evidence" / "ticks.parquet"
    assert virtual.risk_watch == tmp_path / "hl_portfolios" / "evidence" / "risk_watch.json"
    assert virtual.cost_stress == tmp_path / "hl_portfolios" / "evidence" / "cost_stress.json"
    assert virtual.read_state() is None


@pytest.mark.parametrize("bad", ["../hl_autopilot", "Evidence", "x", "a/b", ""])
def test_an_invalid_id_never_becomes_a_path(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError):
        portfolio_store(tmp_path, bad)
    assert store_for_row_id(tmp_path, "pf_" + bad) is None


def test_row_ids_map_only_fund_portfolios(tmp_path: Path) -> None:
    assert store_for_row_id(tmp_path, "autopilot") == portfolio_store(tmp_path)
    assert store_for_row_id(tmp_path, "pf_max_sharpe") == portfolio_store(tmp_path, "max_sharpe")
    for other in ("live", "xs_funding_vr_paper", "crisis_cta", "pf_"):
        assert store_for_row_id(tmp_path, other) is None
    for name in ("risk_parity", "evidence", "Not_Valid"):
        (tmp_path / "hl_portfolios" / name).mkdir(parents=True)
    (tmp_path / "hl_portfolios" / "last_run.json").write_text("{}", encoding="utf-8")
    assert [s.portfolio_id for s in virtual_portfolio_stores(tmp_path)] == ["evidence", "risk_parity"]


def test_virtual_portfolio_gets_its_own_minute_risk_watch(tmp_path: Path) -> None:
    cfg = AutopilotConfig(max_directional_weight=0, enforce_readiness_caps=False)
    store = portfolio_store(tmp_path, "evidence")
    for i in range(2):
        run_autopilot_tick(
            data_root=tmp_path, state_dir=store.root, risk_policy=NEUTRAL, now_ms=T + i * HOUR, daily_closes={}, cfg=cfg
        )
    check_paper_book(tmp_path, now_ms=T + HOUR + 60_000, mids={}, portfolio_id="evidence", policy=NEUTRAL)
    watch = read_json_safe(store.risk_watch)
    assert watch is not None and watch["base_tick_ms"] == T + HOUR
    assert isinstance(watch["budget"], dict) and watch["budget"]["mode"]
    # The primary fund's watch is untouched by a virtual portfolio's minute.
    assert not portfolio_store(tmp_path).risk_watch.exists()
    # The portfolio's next tick reads its own watch (the loss budget carries over).
    nxt = run_autopilot_tick(
        data_root=tmp_path, state_dir=store.root, risk_policy=NEUTRAL, now_ms=T + 2 * HOUR, daily_closes={}, cfg=cfg
    )
    assert nxt["state"]["risk_telemetry"]["loss_budget"]["mode"] == watch["budget"]["mode"]


def test_primary_watch_keeps_its_production_default(tmp_path: Path) -> None:
    cfg = AutopilotConfig(max_directional_weight=0, enforce_readiness_caps=False)
    for i in range(2):
        run_autopilot_tick(data_root=tmp_path, risk_policy=PaperRiskPolicy(), now_ms=T + i * HOUR, daily_closes={}, cfg=cfg)
    check_paper_book(tmp_path, now_ms=T + HOUR + 60_000, mids={})
    assert portfolio_store(tmp_path).risk_watch.is_file()
    assert not (tmp_path / "hl_portfolios").exists()
