"""A book whose checkpoint is lost and a Yield Stack in trouble on the same tick: neither rule may hold up the other.

Each case runs twice, with every book present and with one lost, and what the stack and the loss limits do must match.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from hl_quant.autopilot.risk_budget import check_paper_book
from hl_quant.common.io import write_json_atomic
from hl_quant.portfolio.yield_stack_mix import pt_price
from tests.test_audit_dec24_allocator import DAY_MS, HOUR_MS, MIN_MS, RESERVE, STACK, T0, XS_BOOKS
from tests.test_issuer_depeg_stop import MODEL, _cost, _crash
from tests.test_yield_stack_held_lots import SNAPSHOT, World, _fallen_implied, _lot_usd, _mode, _stack

CEX, MICRO = "cex_dex_paper", "micro_alpha_paper"


class Lossy(World):
    """The world of the stack's tests. The fund has no record of the books in ``lost``, as when their files are gone."""

    lost: frozenset[str] = frozenset()

    def tick(self, hour: float, *, rescan: bool = True) -> dict[str, Any]:
        real = self.fund.tick
        self.patch.setattr(self.fund, "tick", lambda h, sleeves: real(h, {k: v for k, v in sleeves.items() if k not in self.lost}))
        try:
            state = super().tick(hour, rescan=rescan)
        finally:
            self.patch.setattr(self.fund, "tick", real)
        assert set(state["risk_telemetry"].get("frozen_books") or {}) == self.lost
        return state


@pytest.fixture(params=[CEX, MICRO])
def worlds(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Lossy, Lossy, str]:
    whole, lossy = (Lossy(tmp_path / name, monkeypatch) for name in ("whole", "lossy"))
    before = [world.tick(1)["sleeve_allocations_usd"] for world in (whole, lossy)]
    assert before[0] == before[1] and before[0][request.param] > 10_000.0
    lossy.lost = frozenset({request.param})
    return whole, lossy, request.param


def _both(worlds: tuple[Lossy, Lossy, str], step: Callable[[Lossy], dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    return step(worlds[0]), step(worlds[1])


def _same_stack(want: dict[str, Any], got: dict[str, Any]) -> None:
    assert _stack(got)["reason"] == _stack(want)["reason"] and _mode(got) == _mode(want)
    assert got["yield_stack_held_mix"] == pytest.approx(want["yield_stack_held_mix"], abs=1e-4)
    # The whole fund may sell the book the other one has lost. Everything it holds shares that cost, and nothing else differs.
    assert got["sleeve_allocations_usd"][STACK] == pytest.approx(want["sleeve_allocations_usd"][STACK], abs=6.0)
    before_costs = [state["net_equity_usd"] + state["cum_rebalance_cost_usd"] for state in (got, want)]
    assert before_costs[0] == pytest.approx(before_costs[1], abs=0.5)


def test_a_pt_jump_waits_and_is_booked_as_usual_while_a_book_is_lost(worlds: tuple[Lossy, Lossy, str]) -> None:
    name, usd = worlds[2], worlds[1].tick(1.25)["sleeve_allocations_usd"][worlds[2]]
    worlds[0].tick(1.25)
    for hour, reason in ((2, "held_unconfirmed_mark(axis)"), (3, "held_pt_discount(axis)"), (4, "held_pt_discount(axis)")):
        for world in worlds[:2]:
            world.feeds.axis_implied = _fallen_implied(0.03, hour)
        want, got = _both(worlds, lambda world, h=hour: world.tick(h))
        _same_stack(want, got)
        assert _stack(got)["reason"] == reason
        lot = got["yield_stack_held_lots"]["axis"]
        assert (lot["mark_apr_pct"] == 12.6) is (hour == 2)
        assert got["sleeve_allocations_usd"][name] == usd
    assert _mode(got) == "freeze"  # 3% of a fifth of the fund: the loss of the day still counts
    worlds[1].lost = frozenset()
    want, got = _both(worlds, lambda world: world.tick(5))
    _same_stack(want, got)
    assert got["sleeve_allocations_usd"] == pytest.approx(want["sleeve_allocations_usd"], abs=2.0)


def test_the_depeg_stop_sells_a_waiting_lot_while_a_book_is_lost(
    worlds: tuple[Lossy, Lossy, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(MODEL, "axis", lambda now: pt_price(12.6, (90 - (now - T0) / DAY_MS) / 365) * 0.94)
    crash = _crash(0.80, start_h=1.5)

    def stop(world: Lossy) -> dict[str, Any]:
        world.feeds.axis_implied = _fallen_implied(0.06, 2)
        world.prices.llama, world.prices.pendle, world.prices.sale = crash, crash, _cost(crash)
        world.prices.read(world.root, T0 + 96 * MIN_MS)
        write_json_atomic(world.root / SNAPSHOT, world.feeds.scan(T0 + 102 * MIN_MS, monkeypatch))
        world.prices.read(world.root, T0 + 108 * MIN_MS)
        assert check_paper_book(world.root, now_ms=T0 + 109 * MIN_MS, mids={"BTC": 100.0}, policy=world.fund.policy)
        return world.tick(2, rescan=False)

    _calm, frozen = _both(worlds, lambda world: world.tick(1.25))
    want, got = _both(worlds, stop)
    assert _stack(got)["reason"] == "forced_depeg(axis)" and "axis" not in got["yield_stack_held_mix"]
    _same_stack(want, got)
    assert got["sleeve_allocations_usd"][worlds[2]] == frozen["sleeve_allocations_usd"][worlds[2]]


def test_a_defensive_fund_sells_the_rest_and_keeps_the_lost_book(worlds: tuple[Lossy, Lossy, str]) -> None:
    name = worlds[2]
    for hour in (2, 3):
        for world in worlds[:2]:
            world.feeds.axis_implied = _fallen_implied(0.20, hour)
        want, got = _both(worlds, lambda world, h=hour: world.tick(h))
    _same_stack(want, got)
    assert _mode(got) == "defensive"
    alloc, control = got["sleeve_allocations_usd"], want["sleeve_allocations_usd"]
    assert all(alloc[k] == control[k] == 0.0 for k in XS_BOOKS)
    others = {CEX, MICRO} - {name}
    assert control[MICRO] == 0.0 and all(alloc[k] == pytest.approx(control[k], abs=5.0) for k in others)
    usd = alloc[name]
    assert usd > 10_000.0 and alloc[RESERVE] == pytest.approx(control[RESERVE] + control[name] - usd, abs=20.0)  # and the costs
    # Nothing is left to sell, so the minute watch does not wake the fund for the lost book again and again.
    assert not check_paper_book(worlds[1].root, now_ms=T0 + 3 * HOUR_MS + 2 * MIN_MS, mids={"BTC": 100.0}, policy=worlds[1].fund.policy)
    trades = got["rebalances_count"]
    for world in worlds[:2]:
        world.feeds.axis_implied = _fallen_implied(0.20, 4)
    want, got = _both(worlds, lambda world: world.tick(4))
    assert got["sleeve_allocations_usd"][name] == usd and got["rebalances_count"] == trades and _mode(got) == "defensive"
    # The file is back: what defensive has to close is closed now, and the two funds are the same again.
    worlds[1].lost = frozenset()
    for world in worlds[:2]:
        world.feeds.axis_implied = _fallen_implied(0.20, 5)
    want, got = _both(worlds, lambda world: world.tick(5))
    assert got["sleeve_allocations_usd"] == pytest.approx(want["sleeve_allocations_usd"], abs=10.0)


def test_the_lots_keep_their_dollars_when_a_lost_book_blocks_a_purchase(worlds: tuple[Lossy, Lossy, str]) -> None:
    """The allocator gives the share of a lost book to the others; no dollar of it goes into the stack's lots."""
    before = worlds[1].tick(1.5)
    for hour in (14, 15):
        after = worlds[1].tick(hour)
        assert after["sleeve_allocations_usd"][worlds[2]] == before["sleeve_allocations_usd"][worlds[2]]
        for issuer in before["yield_stack_held_mix"]:
            assert _lot_usd(after, issuer) <= _lot_usd(before, issuer) * 1.002, issuer
