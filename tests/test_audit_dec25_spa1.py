"""Audit 2026-12-25, package spa1: the numbers the fund pages read from the backend."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hl_quant.autopilot.risk_budget import (
    PaperRiskPolicy,
    check_paper_book,
    loss_budget,
    next_loss_buffer,
)
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.diagnostics.telemetry.open_trade_rows import _open_trade_rows

T0 = 1_798_214_400_000


def _xs_state(position: dict) -> dict:
    return {"last_tick_ms": T0, "positions": {"ZEC": {"symbol": "ZEC", "opened_ms": T0 - 86_400_000, **position}}}


def test_open_trade_names_the_part_already_booked_by_partial_closes():
    # US-Session ZEC on production, 2026-12-25: $79 open, $1 365 booked by trims, one number in the answer.
    pos = {
        "notional_usd": 422.0,
        "net_pnl_usd": 78.9,
        "cum_price_pnl_usd": 80.0,
        "cum_funding_usd": 0.0,
        "cum_cost_usd": 1.1,
        "partial_realized_pnl_usd": 1365.1,
        "partial_realized_gross_pnl_usd": 1370.1,
        "partial_realized_fees_usd": 5.0,
        "partial_realized_funding_usd": 0.0,
    }
    row = _open_trade_rows("xs_session_vol_paper", _xs_state(pos), 5.0, SimpleNamespace(partials_by_key={}))[0]
    assert row["net_pnl_usd"] == pytest.approx(1444.0)  # still reconciles with closed rows and equity
    assert row["partial_realized_pnl_usd"] == pytest.approx(1365.1)
    assert row["net_pnl_usd"] - row["partial_realized_pnl_usd"] == pytest.approx(pos["net_pnl_usd"])


def test_open_trade_takes_the_booked_part_from_the_trim_log_too():
    trims = [{"ts_ms": T0 - 3_600_000, "net_pnl": 40.0, "basis_pnl": 41.0, "funding_pnl": 0.0, "rt_cost": 1.0}]
    history = SimpleNamespace(partials_by_key={"ZEC": {"trims": trims}})
    pos = {"notional_usd": 422.0, "net_pnl_usd": -10.0, "cum_price_pnl_usd": -9.0, "cum_cost_usd": 1.0}
    row = _open_trade_rows("xs_session_vol_paper", _xs_state(pos), 5.0, history)[0]
    assert (row["net_pnl_usd"], row["partial_realized_pnl_usd"]) == (pytest.approx(30.0), pytest.approx(40.0))
    whole = _open_trade_rows("xs_session_vol_paper", _xs_state(pos), 5.0, SimpleNamespace(partials_by_key={}))[0]
    assert "partial_realized_pnl_usd" not in whole


def test_loss_allowance_is_the_limit_the_buffer_is_measured_to():
    live = PaperRiskPolicy(freeze_loss=0.004, defensive_loss=0.008, defensive_drawdown=0.025)
    # Production, 2026-12-25 16:21 UTC: the day is flat, the all-time peak is far away.
    budget = loss_budget({"peak_net_usd": 251_451.92}, now_ms=T0, prev_net=249_085.0, marked_net=249_100.7, policy=live)
    allowance = live.loss_allowance(budget)
    assert allowance == pytest.approx(249_085.0 * 0.004, abs=0.01)
    assert next_loss_buffer(budget, 249_100.7, live) >= allowance  # nothing of the day's budget is spent

    # Near the drawdown limit that one is closer than the day's: its own size is the scale.
    deep = loss_budget({"peak_net_usd": 251_451.92}, now_ms=T0, prev_net=245_700.0, marked_net=245_700.0, policy=live)
    assert deep["mode"] == "normal"
    assert live.loss_allowance(deep) == pytest.approx(251_451.92 * 0.025, abs=0.01)
    assert next_loss_buffer(deep, 245_700.0, live) == pytest.approx(245_700.0 - 251_451.92 * 0.975, abs=0.01)

    frozen = loss_budget({}, now_ms=T0, prev_net=250_000.0, marked_net=248_900.0, policy=live)
    assert frozen["mode"] == "freeze"
    assert live.loss_allowance(frozen) == pytest.approx(2_000.0)
    assert live.loss_allowance({**frozen, "mode": "defensive"}) is None


def test_minute_watch_publishes_the_allowance_next_to_the_buffer(tmp_path):
    state = {
        "last_tick_ms": T0,
        "net_equity_usd": 250_000,
        "gross_equity_usd": 250_000,
        "sleeve_allocations_usd": {"tier0_lending_reserve": 250_000},
        "risk_telemetry": {"loss_budget": {"mode": "normal"}},
    }
    write_json_atomic(tmp_path / "hl_autopilot" / "state.json", state)
    policy = PaperRiskPolicy(freeze_loss=0.004, defensive_loss=0.008, defensive_drawdown=0.025)
    check_paper_book(tmp_path, now_ms=T0 + 60_000, mids={}, policy=policy)
    watch = read_json_safe(tmp_path / "hl_autopilot" / "risk_watch.json")
    assert watch["next_loss_buffer_usd"] == watch["next_loss_allowance_usd"] == pytest.approx(1_000.0)


def test_go_live_gate_does_not_call_the_capital_loss_a_drawdown():
    from hl_quant.hl_payback import _build_go_live_gate

    def testnet_gate(risk: dict) -> dict:
        gate = _build_go_live_gate([], [], [], {"testnet_risk": risk})
        return next(c for c in gate["criteria"] if c["id"] == "testnet_alo_quality")

    # Production, 2026-12-25: 5.2% under the peak, 6.2% under the starting capital.
    loss = testnet_gate({"drawdown_from_peak_pct": 5.1677, "capital_loss_pct": 6.2198, "equity_usd": 586.7})
    assert "capital loss 6.2%" in loss["actual_en"] and "потеря капитала 6.2%" in loss["actual_ru"]
    assert "DD" not in loss["actual_en"] + loss["actual_ru"]
    drawdown = testnet_gate({"drawdown_from_peak_pct": 6.24, "capital_loss_pct": 1.0, "equity_usd": 586.7})
    assert "DD 6.2%" in drawdown["actual_en"]
