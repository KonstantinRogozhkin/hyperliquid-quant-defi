"""One tick of the live fund in the states it is really in: prices moved, reserve open or broken, entries halted.

Every tick runs ``primary_policy`` on ``live_fund_config``, so an argument that ``tick.py`` forgets to pass on fails
here even when the function it calls has tests of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from hl_quant.autopilot import tick as tick_mod
from hl_quant.autopilot.reserve_guard import ReserveGuard
from hl_quant.common.io import write_json_atomic
from hl_quant.common.state_io import read_state
from tests import test_audit_dec24_allocator as stack_kit
from tests.live_fund import xs_leg
from tests.test_audit_dec25_fund import CASH, CEX, NAV, RESERVE, SHOCK, STACK, T0, WEIGHTS, Fund, _sleeves


@pytest.fixture(autouse=True)
def healthy_reserve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tick_mod, "reserve_guard", lambda _root, now_ms: ReserveGuard("ok", now_ms, 0.0))


def _break_reserve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tick_mod, "reserve_guard", lambda _root, now_ms: ReserveGuard("peg_deviation", now_ms, 80.0))


def _edit_state(root: Path, change: Callable[[dict[str, Any]], object]) -> None:
    path = root / "hl_autopilot/state.json"
    state = read_state(path)
    assert state is not None
    change(state)
    write_json_atomic(path, state)


# --------------------------------------------------------------------------- XS baskets at moved prices


def test_a_short_leg_costs_the_fund_money_when_its_coin_rises(tmp_path: Path) -> None:
    fund = Fund(tmp_path, WEIGHTS)
    write_json_atomic(tmp_path / f"hl_{SHOCK}/state.json", {
        "equity_usd": 100_000.0, "starting_capital_usd": 50_000.0, "last_tick_ms": T0 - 60_000,
        "positions": {"UP": xs_leg("UP", 4_000.0), "DN": xs_leg("DN", -6_000.0)},
    })  # fmt: skip
    before = fund.tick(0, _sleeves(), mids={"UP": 100.0, "DN": 100.0})
    after = fund.tick(1, _sleeves(), mids={"UP": 101.0, "DN": 110.0})
    # The basket: +$40 on the long, -$600 on the short.
    held = before["sleeve_allocations_usd"][SHOCK]
    assert after["sleeve_allocations_usd"][SHOCK] == pytest.approx(held * (1 - 560.0 / 100_000.0), abs=0.05)
    assert after["net_equity_usd"] < before["net_equity_usd"] - 60.0
    # What the desk shows of it: the largest coin is a short, the net is signed and below the gross.
    share = after["sleeve_allocations_usd"][SHOCK] / after["net_equity_usd"] / 99_440.0
    budget = after["risk_telemetry"]["loss_budget"]
    assert budget["max_coin_pct"] == pytest.approx(100 * 6_600.0 * share, rel=1e-3)
    assert budget["net_delta_pct"] == pytest.approx(100 * (4_040.0 - 6_600.0) * share, rel=1e-3)
    assert budget["coin_limit_pct"] == pytest.approx(3.5) and budget["xs_limit_pct"] == pytest.approx(20.0)


# --------------------------------------------------------------------------- the NAV guard


def test_a_clamped_tick_books_nothing(tmp_path: Path) -> None:
    fund = Fund(tmp_path, WEIGHTS)
    costs = {"reported_costs_usd": 40.0}
    for hour in range(2):
        sleeves = _sleeves()
        sleeves[CEX] |= costs
        before = fund.tick(hour, sleeves)
    assert before["cum_yield_collateral_usd"] > 0.0 and before["last_sleeve_costs_usd"] == {CEX: 40.0}
    jumped = _sleeves()
    jumped[CEX] |= {"equity_usd": 130_000.0, "reported_costs_usd": 90.0}
    clamped = fund.tick(2, jumped)
    assert clamped["risk_telemetry"]["nav_guard_triggered"] is True
    for key in (
        "gross_equity_usd", "net_equity_usd", "sleeve_allocations_usd", "sleeve_cum_pnl_usd", "last_sleeve_equities",
        "last_sleeve_costs_usd", "cta_marks_ts_ms", "cum_yield_collateral_usd", "cum_margin_netting_recycle_usd",
    ):  # fmt: skip
        assert clamped[key] == before[key], key
    # The hour is owed to the next accepted tick.
    assert clamped["nav_guard_deferred_hours"] == 1.0


# --------------------------------------------------------------------------- a broken reserve


def test_recycled_margin_earns_nothing_while_the_reserve_is_broken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def recycled(root: Path) -> float:
        fund = Fund(root, WEIGHTS)
        fund.tick(0, _sleeves())
        _edit_state(root, lambda s: s["risk_telemetry"].update(standing_freed_margin_usd=20_000.0))
        return fund.tick(1, _sleeves())["cum_margin_netting_recycle_usd"]

    assert recycled(tmp_path / "ok") > 0.05
    _break_reserve(monkeypatch)
    assert recycled(tmp_path / "broken") == 0.0


def test_a_fund_born_halted_next_to_a_broken_reserve_stays_in_cash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fund = Fund(tmp_path, {})
    (tmp_path / "hl_autopilot/state.json").unlink()
    fund.halt()
    _break_reserve(monkeypatch)
    held = {k: v for k, v in fund.tick(0, _sleeves())["sleeve_allocations_usd"].items() if v > 0.0}
    assert held == {CASH: NAV}


# --------------------------------------------------------------------------- cash inside the Yield Stack


def _emptied_stack(root: Path, monkeypatch: pytest.MonkeyPatch, keep: tuple[str, ...]) -> tuple[Any, Any]:
    """The live fund after its stack sold or redeemed every lot but ``keep``; the rest of the stack is cash."""
    fund, feeds = stack_kit.Fund(root, stack_kit.W_STACK), stack_kit.Feeds()
    stack_kit._stack_tick(fund, feeds, 0, monkeypatch)
    for key in ("yield_stack_held_mix", "yield_stack_held_lots"):
        _edit_state(root, lambda s, key=key: s.update({key: {p: s[key][p] for p in keep}}))
    return fund, feeds


def test_a_halted_fund_buys_no_lot_with_the_cash_of_the_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fund, feeds = _emptied_stack(tmp_path / "open", monkeypatch, keep=("tori",))
    assert set(stack_kit._stack_tick(fund, feeds, 1, monkeypatch)["yield_stack_held_mix"]) == {"axis", "tori"}
    halted, feeds = _emptied_stack(tmp_path / "halted", monkeypatch, keep=("tori",))
    Fund.halt(halted)
    after = stack_kit._stack_tick(halted, feeds, 1, monkeypatch)
    assert after["risk_telemetry"]["circuit_breaker_halted"] is True
    assert set(after["yield_stack_held_mix"]) == {"tori"}


def test_a_stack_left_in_cash_pays_to_get_back_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fund, feeds = _emptied_stack(tmp_path, monkeypatch, keep=())
    mix = stack_kit._stack_tick(fund, feeds, 1, monkeypatch)["risk_telemetry"]["yield_stack_mix"]
    assert mix["reason"] == "cash_entry(axis)" and mix["switch_cost_usd"] > 100.0  # adopting the target would be free


# --------------------------------------------------------------------------- the free rebalance


@pytest.mark.parametrize(("hours", "moved"), [(5.0, True), (3.0, False)])
def test_a_free_move_waits_four_hours_not_twelve(tmp_path: Path, hours: float, moved: bool) -> None:
    """After the reserve reopens its cash goes back to Tier-0 for nothing, long before a paid rebalance may run."""
    weights = {CASH: 0.10, RESERVE: 0.50, STACK: 0.40}
    fund = Fund(tmp_path, weights, last_rebalance_h=hours, target_weights={RESERVE: 0.60, STACK: 0.40})
    risk = fund.tick(0, {RESERVE: _sleeves()[RESERVE]})["risk_telemetry"]
    assert risk["est_rebalance_cost_usd"] == 0.0 and risk["delta_expected_daily_net_carry_usd"] > 1.0
    assert risk["rebalance_deadband_pct"] == 2.5  # half the band of a paid move
    assert risk["rebalanced_this_tick"] is moved
    assert risk["rebalance_skip_reason"] == ("" if moved else "cooldown_active")
