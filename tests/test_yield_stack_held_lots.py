"""What one bad reading or a closed entry filter may do to a lot the Yield Stack already holds.

A jump of a held PT's price waits for a second snapshot, and a lot that may no longer be bought is not sold for that.
Every document the fund reads here is written by the code that writes it in production, and the fund ticks with its
live policy and the reserve guard on.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant.autopilot import reserve_guard as guard_mod
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.autopilot.yield_stack import _effective_yield_stack_cap
from hl_quant.common.io import write_json_atomic
from hl_quant.hl_hyperevm_yield_stack import parse_pendle_v2_pt_marks
from hl_quant.portfolio.issuer_peg import IssuerPegs, shares_after_transfer, with_issuer_pegs
from hl_quant.portfolio import pt_series
from hl_quant.portfolio.pt_series import unbooked_loss, with_confirmed_pt_marks
from hl_quant.portfolio.yield_stack_feed import held_pt_marks, with_held_lots
from hl_quant.portfolio.yield_stack_mix import InstrumentQuote, PtMark, pt_loop_apr_pct, pt_price
from tests.test_audit_dec24_allocator import DAY_MS, HOUR_MS, MIN_MS, NAV, RESERVE, STACK, T0, W_STACK, XS_BOOKS, Fund, _lot, _mix, _stack_tick
from tests.test_issuer_depeg_stop import MODEL, PAR, Market, PricedFeeds, _cost, _crash
from tests.test_pt_costs_and_cash_entry import Pools

SUSDX, STRUSD = "Pendle PT-sUSDx (Ethereum)", "Pendle PT-strUSD (Monad)"
SNAPSHOT = "hl_hyperevm_yield_stack/snapshot.json"


class World:
    """The live policy on mocked Pendle, DefiLlama and peg answers; the stack was bought an hour ago."""

    def __init__(
        self, root: Path, monkeypatch: pytest.MonkeyPatch, *, history: bool = True, weights: dict[str, float] = W_STACK,
        feeds: PricedFeeds | None = None,
    ) -> None:
        self.root, self.patch = root, monkeypatch
        self.feeds = feeds or PricedFeeds()
        self.prices = Market(PAR, PAR, PAR)
        monkeypatch.setattr(guard_mod, "fetch_stable_peg_usdt0_per_usdc", lambda _c, **_kw: (1.0002, None, "test"))
        self.fund = Fund(root, weights, last_rebalance_h=2.0)
        if history:
            for k in range(5, 0, -1):  # five rounds eight hours apart, one series per call
                now = T0 - 8 * k * HOUR_MS
                write_json_atomic(root / SNAPSHOT, self.feeds.scan(now, monkeypatch))
                assert None not in [Pools(cost=0.002).read(root, now + i * MIN_MS) for i in range(3)]
        self.tick(0)

    def tick(self, hour: float, *, rescan: bool = True, healthy: bool = True) -> dict[str, Any]:
        now = T0 + int(hour * HOUR_MS)
        self.prices.read(self.root, now - 2 * MIN_MS)
        with httpx.Client() as client:
            guard_mod.sample_peg(self.root, client, now - MIN_MS)
        write_json_atomic(self.root / "hl_hyperevm_defi/snapshot.json", {"observed_at_ms": now - MIN_MS, "chain": {"usdt0_peg_discount_bps": 2.0}})
        before = (self.root / SNAPSHOT).read_text(encoding="utf-8") if not rescan else ""
        if before:  # an out-of-cycle tick reads the snapshot that is already there
            self.patch.setattr(self.feeds, "scan", lambda _now, _patch: json.loads(before))
        state = _stack_tick(self.fund, self.feeds, hour, self.patch)
        if before:
            self.patch.delattr(self.feeds, "scan")
        assert not healthy or state["risk_telemetry"]["reserve_guard"]["reason"] == "ok"
        return state


def _stack(state: dict[str, Any]) -> dict[str, Any]:
    return state["risk_telemetry"]["yield_stack_mix"]


def _mode(state: dict[str, Any]) -> str:
    return state["risk_telemetry"]["loss_budget"]["mode"]


def _lot_usd(state: dict[str, Any], issuer: str = "axis") -> float:
    return state["sleeve_allocations_usd"][STACK] * state["yield_stack_held_mix"].get(issuer, 0.0)


def _fallen_implied(drop: float, hour: float, usual: float = 0.13) -> float:
    """Implied yield of the 90-day sUSDx PT once it has lost ``drop`` of its price."""
    years = (90.0 - hour / 24) / 365.0
    return ((1 + usual) ** (-years) * (1.0 - drop)) ** (-1.0 / years) - 1.0


# --------------------------------------------------------------------------- a price jump needs a second snapshot


@pytest.mark.parametrize(
    ("implied", "history"),
    [(0.44, True), (0.25, True), (0.013, True), (0.90, True), (0.44, False)],
    ids=["44%", "25%", "1.3%", "90%, past the entry filter", "44%, a series without a week of yields"],
)
def test_one_strange_pt_yield_changes_neither_the_nav_nor_a_weight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, implied: float, history: bool
) -> None:
    calm, hit = (World(tmp_path / name, monkeypatch, history=history) for name in ("calm", "hit"))
    for world in (calm, hit):
        world.tick(1)
    hit.feeds.axis_implied = implied
    want, got = calm.tick(2), hit.tick(2)
    assert got["net_equity_usd"] == want["net_equity_usd"] and _mode(got) == "normal"
    assert got["actual_weights"] == want["actual_weights"] and got["target_weights"] == want["target_weights"]
    assert all(got["actual_weights"][k] > 0.02 for k in XS_BOOKS)
    # The state says which reading is waited on.
    assert _stack(got)["reason"] == "held_unconfirmed_mark(axis)" and _stack(want)["reason"] == "held"
    lot = got["yield_stack_held_lots"]["axis"]
    assert lot["mark_apr_pct"] == lot["pt_jump"]["held_apr_pct"] == 12.6
    assert lot["pt_jump"]["apr_pct"] == pytest.approx(implied * 100 - 0.4, abs=0.01)
    hit.feeds.axis_implied = 0.13
    want, got = calm.tick(3), hit.tick(3)
    got["yield_stack_held_lots"]["axis"].pop("pt_jump")  # remembered for a few hours, but nothing waits
    assert got["net_equity_usd"] == want["net_equity_usd"] and got["yield_stack_held_lots"] == want["yield_stack_held_lots"]
    assert got["yield_stack_held_mix"] == want["yield_stack_held_mix"] and _stack(got)["reason"] == "held"


@pytest.mark.parametrize(
    ("drop", "history"),
    [(0.03, True), (0.55, True), (-0.028, True), (0.20, False)],
    ids=["-3%", "-55%", "+2.8%", "-20%, a series without a week of yields"],
)
def test_a_real_move_is_in_the_nav_on_the_second_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drop: float, history: bool
) -> None:
    world = World(tmp_path, monkeypatch, history=history)
    before = world.tick(1)
    held_usd = _lot_usd(before)
    world.feeds.axis_implied = _fallen_implied(drop, 2)
    first = world.tick(2)
    assert first["gross_equity_usd"] == pytest.approx(before["gross_equity_usd"], abs=30.0)
    world.feeds.axis_implied = _fallen_implied(drop, 3)
    second = world.tick(3)
    # At -55% the loss is far past the 4% NAV guard: it had its second look, so the guard does not add a third.
    assert second["risk_telemetry"]["nav_guard_triggered"] is False
    lost = before["gross_equity_usd"] - second["gross_equity_usd"] - _stack(second)["switch_cost_usd"]
    assert lost == pytest.approx(held_usd * drop, rel=0.02, abs=40.0)
    assert _mode(second) == ("defensive" if held_usd * drop > 0.008 * NAV else "freeze" if drop > 0 else "normal")
    assert "unconfirmed" not in _stack(second)["reason"]
    third = world.tick(4)
    assert third["gross_equity_usd"] == pytest.approx(second["gross_equity_usd"], abs=30.0)


def test_a_fall_that_goes_on_is_booked_one_snapshot_late(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch)
    before = world.tick(1)
    held_usd, lost = _lot_usd(before), []
    for hour, drop in ((2, 0.03), (3, 0.07), (4, 0.12), (5, 0.12)):
        world.feeds.axis_implied = _fallen_implied(drop, hour)
        lost.append((before["gross_equity_usd"] - world.tick(hour)["gross_equity_usd"]) / held_usd)
    assert lost == [pytest.approx(share, abs=0.001) for share in (0.0, 0.03, 0.07, 0.12)]


def test_neither_a_repeated_snapshot_nor_the_opposite_jump_confirms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch)
    before = world.tick(1)
    world.feeds.axis_implied = 0.44
    world.tick(2)
    again = world.tick(2.4, rescan=False)
    world.feeds.axis_implied = 0.013
    other = world.tick(3)
    assert _stack(again)["reason"] == _stack(other)["reason"] == "held_unconfirmed_mark(axis)"
    assert _mode(other) == "normal" and other["gross_equity_usd"] == pytest.approx(before["gross_equity_usd"], abs=30.0)


def test_the_stop_of_a_broken_coin_does_not_wait_for_the_pt_yield(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch)
    before = world.tick(1)
    world.prices.llama = _crash(0.80, start_h=1.2)
    world.prices.sale = _cost(_crash(0.80, start_h=1.2))
    world.prices.read(world.root, T0 + 100 * MIN_MS)
    world.feeds.axis_implied = 0.44  # the first snapshot with this yield, and the second reading of the coin
    after = world.tick(2)
    assert _stack(after)["reason"] == "forced_depeg(axis)" and "axis" not in after["yield_stack_held_mix"]
    assert before["gross_equity_usd"] - after["gross_equity_usd"] == pytest.approx(_lot_usd(before) * (1 - 0.8 * 0.992), rel=0.02)


def test_a_waiting_lot_gets_no_new_money(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch, history=False)
    world.feeds.lend_borrow = httpx.Response(500, json={})  # Tier-0 pays 5.9%, so spare cash buys sUSDx and strUSD
    path = tmp_path / "hl_autopilot/state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["yield_stack_held_mix"] |= {"axis": 0.30, "tori": 0.20}
    write_json_atomic(path, state)
    world.feeds.axis_implied = 0.44
    assert _stack(world.tick(1))["reason"] == "cash_entry(liminal,tori)"
    world.feeds.axis_implied = 0.13
    assert _stack(world.tick(2))["reason"] == "cash_entry(axis)"


# --------------------------------------------------------------------------- a loss may wait, it is never dropped


class LeavingFeeds(PricedFeeds):
    """sUSDx disappears after its first strange yield: from a drained pool's marks, or with all of Pendle."""

    def __init__(self, how: str) -> None:
        super().__init__()
        self.how, self.gone = how, False
        self.pendle = lambda now: httpx.Response(500, json={}) if self.gone and how == "Pendle is down" else httpx.Response(200, json={"markets": self.pts(now)})

    def pts(self, now_ms: int) -> list[dict[str, Any]]:
        rows = super().pts(now_ms)
        if self.gone:
            rows[0]["details"]["liquidity"] = 0.0
        return rows


def _ledger_gap(state: dict[str, Any]) -> float:
    """P&L of the sleeve less what the lots' own ledger adds up to; the ledger starts a tick after the sleeve."""
    lots = state["open_leg_pnl"]["yield_stack"].values()
    return state["sleeve_cum_pnl_usd"][STACK] - sum(entry["pnl"][0] for entry in lots)


@pytest.mark.parametrize("how", ["the series is gone", "Pendle is down"])
def test_a_jump_nobody_repeats_or_denies_is_booked_within_three_hours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    feeds = LeavingFeeds(how)
    world = World(tmp_path, monkeypatch, feeds=feeds)
    before = world.tick(1)
    feeds.axis_implied = _fallen_implied(0.10, 2)
    states = [world.tick(2)]
    feeds.gone = True
    states += [world.tick(hour) for hour in (3, 4, 5)]
    lost = [(before["gross_equity_usd"] - s["gross_equity_usd"]) / _lot_usd(before) for s in states]
    assert lost == [pytest.approx(share, abs=0.001) for share in (0.0, 0.0, 0.0, 0.10)]
    assert _ledger_gap(states[-1]) == pytest.approx(_ledger_gap(before), abs=0.05)


def test_only_the_repeated_part_of_a_jump_is_booked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch)
    before = world.tick(1)
    states = []
    for hour, drop in ((2, 0.025), (3, 0.12), (4, 0.0)):
        world.feeds.axis_implied = _fallen_implied(drop, hour)
        states.append(world.tick(hour))
    lost = [(before["gross_equity_usd"] - s["gross_equity_usd"]) / _lot_usd(before) for s in states]
    assert lost == [pytest.approx(share, abs=0.001) for share in (0.0, 0.025, 0.0)]
    assert _mode(states[1]) == "freeze" and _stack(states[1])["reason"] == "held_unconfirmed_mark(axis)"
    assert _ledger_gap(states[-1]) == pytest.approx(_ledger_gap(before), abs=0.05)


@pytest.mark.parametrize("rest", [0.50, 0.10], ids=["the NAV guard throws the tick away", "the reserve is paused"])
def test_the_rest_of_a_jump_outlives_a_tick_that_books_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rest: float) -> None:
    """A part is in the NAV, the series is gone, and the tick that had to book the rest does not count."""
    feeds = LeavingFeeds("the series is gone")
    world = World(tmp_path, monkeypatch, feeds=feeds)
    before = world.tick(1)
    for hour, drop in ((2, 0.03), (3, rest)):
        feeds.axis_implied = _fallen_implied(drop, hour)
        state = world.tick(hour)
    assert (before["gross_equity_usd"] - state["gross_equity_usd"]) / _lot_usd(before) == pytest.approx(0.03, abs=0.001)
    feeds.gone = True
    refused = 0
    for hour in range(4, 14):
        # A peg 2% away pauses the reserve for the tick; it needs two good readings to go on.
        away = rest == 0.10 and hour in (5, 6)
        monkeypatch.setattr(guard_mod, "fetch_stable_peg_usdt0_per_usdc", lambda _c, _px=1.02 if away else 1.0002, **_kw: (_px, None, "test"))
        state = world.tick(hour, healthy=False)
        refused += bool(state["risk_telemetry"]["reserve_guard"]["blocked"] or state.get("nav_guard_pending_ms"))
    assert refused
    assert (before["gross_equity_usd"] - state["gross_equity_usd"]) / _lot_usd(before) == pytest.approx(rest, abs=0.003)


def test_a_new_strange_yield_after_a_real_fall_waits_its_own_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch)
    before = world.tick(1)
    lost = []
    for hour, drop in ((2, 0.03), (3, 0.06), (4, 0.09), (5, 0.20), (6, 0.09)):
        world.feeds.axis_implied = _fallen_implied(drop, hour)
        lost.append((before["gross_equity_usd"] - world.tick(hour)["gross_equity_usd"]) / _lot_usd(before))
    assert lost == [pytest.approx(share, abs=0.002) for share in (0.0, 0.03, 0.06, 0.09, 0.09)]


def test_a_strange_yield_after_an_outage_is_not_booked_for_the_reading_before_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    feeds = LeavingFeeds("Pendle is down")
    world = World(tmp_path, monkeypatch, feeds=feeds)
    before = world.tick(1)
    lost = []
    for hour, drop in ((2, 0.03), (3, None), (4, None), (5, 0.20), (6, 0.03)):
        feeds.gone = drop is None
        if drop is not None:
            feeds.axis_implied = _fallen_implied(drop, hour)
        state = world.tick(hour)
        lost.append((before["gross_equity_usd"] - state["gross_equity_usd"]) / _lot_usd(before))
        assert _mode(state) != "defensive"
    assert lost == [pytest.approx(share, abs=0.002) for share in (0.0, 0.0, 0.0, 0.03, 0.03)]


def test_the_wait_goes_on_through_ticks_that_are_thrown_away() -> None:
    """The second sight books all of it, but the reserve is paused for hours, and then the series is gone."""
    lot: dict[str, Any] = {"instrument": "Pendle PT-sUSDx (Ethereum)", "maturity_ms": T0 + 90 * DAY_MS, "mark_apr_pct": 13.0}

    def _booked(hour: float, apr: float | None) -> float | None:
        now = T0 + int(hour * HOUR_MS)
        own = None if apr is None else PtMark("Pendle PT-sUSDx (Ethereum)", apr, lot["maturity_ms"])
        return pt_series._yield_to_book(lot, own, [], quotes_ms=now if own else 0, now_ms=now)

    assert _booked(0, 40.0) == 13.0
    assert [_booked(hour, 40.0) for hour in (1, 2)] == [40.0, 40.0]  # neither tick counts: the mark stays at 13
    assert _booked(2.6, None) == 40.0


def test_a_fall_seen_in_every_other_snapshot_is_booked_on_its_second_sight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch)
    before = world.tick(1)
    lost = []
    for hour, drop in ((2, 0.05), (3, 0.0), (4, 0.05), (5, 0.0), (6, 0.05)):
        world.feeds.axis_implied = _fallen_implied(drop, hour)
        lost.append((before["gross_equity_usd"] - world.tick(hour)["gross_equity_usd"]) / _lot_usd(before))
    assert lost == [pytest.approx(share, abs=0.001) for share in (0.0, 0.0, 0.05, 0.0, 0.05)]


def test_an_old_sight_confirms_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch)
    before = world.tick(1)
    world.feeds.axis_implied = 0.44
    world.tick(2)
    later = world.tick(30)  # the fund was down for a day
    assert _stack(later)["reason"] == "held_unconfirmed_mark(axis)"
    assert later["gross_equity_usd"] == pytest.approx(before["gross_equity_usd"], abs=100.0)
    assert before["gross_equity_usd"] - world.tick(31)["gross_equity_usd"] == pytest.approx(_lot_usd(before) * 0.058, rel=0.03)


def test_a_sight_left_by_another_build_is_not_booked_over_a_newer_mark() -> None:
    """A build without this rule took the reading, and later ones, and left the record on the lot."""
    jump = {"apr_pct": 43.6, "from_apr_pct": 12.6, "held_apr_pct": 12.6, "since_ms": T0 - DAY_MS, "seen_ms": T0 - DAY_MS, "quotes_ms": 1}
    down: dict[str, Any] = {"yield_stack_pt_feed_ok": False, "yield_stack_quotes_ms": T0}
    for mark, booked in ((12.6, [43.6]), (13.1, []), (43.6, [])):
        state = {"yield_stack_held_mix": {"axis": 1.0}, "yield_stack_held_lots": {"axis": _lot(SUSDX, mark, 90, pt_jump=dict(jump))}}
        seen = with_confirmed_pt_marks(state, down, now_ms=T0)
        assert [m["apr_pct"] for m in seen.get("yield_stack_pt_marks") or []] == booked


def test_the_stop_sells_a_waiting_lot_for_what_its_quote_pays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The PT is 6% cheaper in a coin that is itself at $0.80, and the quote was taken against that cheaper PT."""
    world = World(tmp_path, monkeypatch)
    before = world.tick(1)
    world.feeds.axis_implied = _fallen_implied(0.06, 2)
    monkeypatch.setitem(MODEL, "axis", lambda now: pt_price(12.6, (90 - (now - T0) / DAY_MS) / 365) * 0.94)
    crash = _crash(0.80, start_h=1.5)
    world.prices.llama, world.prices.pendle, world.prices.sale = crash, crash, _cost(crash)
    world.prices.read(tmp_path, T0 + 96 * MIN_MS)
    write_json_atomic(tmp_path / SNAPSHOT, world.feeds.scan(T0 + 102 * MIN_MS, monkeypatch))
    world.prices.read(tmp_path, T0 + 108 * MIN_MS)
    after = world.tick(2, rescan=False)
    assert _stack(after)["reason"] == "forced_depeg(axis)"
    lost = before["gross_equity_usd"] - after["gross_equity_usd"] - after["risk_telemetry"]["tick_rebalance_cost_usd"]
    assert lost == pytest.approx(_lot_usd(before) * (1 - 0.94 * 0.8 * 0.992), rel=0.001)


@pytest.mark.parametrize(("drop", "booked"), [(0.05, 0.05), (-0.025, 0.0)], ids=["a loss is paid", "a gain nobody confirmed is not"])
def test_a_waiting_lot_over_its_cap_is_trimmed_at_the_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drop: float, booked: float) -> None:
    world = World(tmp_path, monkeypatch)
    before = world.tick(1)
    path = tmp_path / "hl_autopilot/state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["yield_stack_held_mix"] = {"axis": 0.60, "tori": 0.40}
    state["yield_stack_held_lots"] = {p: state["yield_stack_held_lots"][p] for p in ("axis", "tori")}
    write_json_atomic(path, state)
    world.feeds.axis_implied = _fallen_implied(drop, 2)
    after = world.tick(2)
    assert _stack(after)["reason"] == "forced_cap(axis)" and ("pt_jump" in after["yield_stack_held_lots"]["axis"]) is (booked == 0.0)
    paid = _stack(after)["switch_cost_usd"] + after["risk_telemetry"]["tick_rebalance_cost_usd"]
    lost = before["gross_equity_usd"] - after["gross_equity_usd"] - paid
    assert lost == pytest.approx(before["sleeve_allocations_usd"][STACK] * 0.60 * booked, rel=0.005, abs=5.0)


def test_a_smaller_stack_gives_its_cash_first_and_a_waiting_lot_last() -> None:
    waits, shut = IssuerPegs(waiting=frozenset({"axis"})), IssuerPegs(closed=frozenset({"axis"}))

    def usd(after: float, shares: dict[str, float], pegs: IssuerPegs | None = None) -> dict[str, float]:
        left = shares_after_transfer(shares, pegs or IssuerPegs(), before_usd=100.0, after_usd=after)
        return {p: round(f * after, 6) for p, f in left.items()}

    with_cash = {"axis": 0.5, "tori": 0.3}
    assert usd(85.0, with_cash) == {"axis": 50.0, "tori": 30.0}  # the cash covers it
    assert usd(60.0, with_cash) == {"axis": 37.5, "tori": 22.5}  # then the lots alike
    assert usd(60.0, with_cash, waits) == {"axis": 50.0, "tori": 10.0}
    assert usd(40.0, with_cash, waits) == {"axis": 40.0}
    assert usd(200.0, with_cash, shut) == {"axis": 50.0, "tori": 60.0}
    whole = {"axis": 0.4, "tori": 0.6}
    assert shares_after_transfer(whole, IssuerPegs(), before_usd=100.0, after_usd=80.0) == whole


def test_a_rebalance_that_sells_a_waiting_lot_pays_its_loss() -> None:
    lot = _lot(SUSDX, 13.0, 90, pt_jump={"apr_pct": 40.0, "held_apr_pct": 13.0, "from_apr_pct": 13.0})
    mix = _mix({"axis": 0.5, "tori": 0.5}, {"axis": lot, "tori": _lot(STRUSD, 11.0, 90)}, {"axis": 13.0, "tori": 11.0}, [])
    outside, loss = unbooked_loss(mix, IssuerPegs(waiting=frozenset({"axis"})), T0)
    assert outside == pytest.approx(50_000.0, rel=0.001)
    assert loss == pytest.approx(1 - (1.13 / 1.40) ** (90 / 365), rel=1e-6)
    costs = RebalanceCosts(AutopilotConfig(yield_stack_rebalance_cost_bps=0.0), {}, 1e5, stack_unbooked=(outside, loss))

    def paid(to: float) -> float:
        return costs.yield_stack_flow_cost_usd({STACK: to}, {STACK: 0.40}, 250_000.0)

    assert paid(0.25) == paid(0.50) == 0.0  # the other lot covers it, and a purchase loses nothing
    assert paid(0.10) == pytest.approx((75_000.0 - outside) * loss)
    assert unbooked_loss(mix, IssuerPegs(), T0) == (math.inf, 0.0)
    risen = replace(mix, lots={**mix.lots, "axis": {**mix.lots["axis"], "pt_jump": {**lot["pt_jump"], "apr_pct": 1.3}}})
    assert unbooked_loss(risen, IssuerPegs(waiting=frozenset({"axis"})), T0)[1] == 0.0  # it waits for the next snapshot
    # Nor does it pay for the loss of another lot that waits.
    rose = {**mix.lots["tori"], "pt_jump": {"apr_pct": 1.0, "held_apr_pct": 11.0, "from_apr_pct": 11.0}}
    both = unbooked_loss(replace(mix, lots={**mix.lots, "tori": rose}), IssuerPegs(waiting=frozenset({"axis", "tori"})), T0)
    assert both == (pytest.approx(0.0, abs=100.0), pytest.approx(loss * 0.5, rel=0.001))


def test_money_leaves_the_stack_at_the_price_of_what_is_sold_for_it() -> None:
    lots = {"axis": _lot(SUSDX, 13.0, 90, swap_bps=40.0), "tori": _lot(STRUSD, 11.0, 90, swap_bps=20.0)}
    mix = _mix({"axis": 0.3, "tori": 0.3}, lots, {"axis": 13.0, "tori": 11.0}, [])  # and 40% in cash
    cfg = AutopilotConfig()

    def paid(to: float, *waiting: str) -> float:
        pegs = IssuerPegs(waiting=frozenset(waiting))
        costs = RebalanceCosts(cfg, {}, 1e5, pt_series.stack_entry_bps(cfg, mix, pegs), stack_sale=pt_series.stack_sale(cfg, mix, pegs))
        return costs.yield_stack_flow_cost_usd({STACK: to / mix.stack_usd}, {STACK: 1.0}, mix.stack_usd) / mix.stack_usd * 1e4

    total = mix.stack_usd
    assert paid(0.7 * total) == 0.0  # its cash is enough
    assert paid(0.2 * total) == pytest.approx(0.4 * 30.0, rel=1e-4)
    assert paid(0.4 * total, "axis") == pytest.approx(0.2 * 20.0, rel=1e-4) and paid(0.0, "axis") == pytest.approx(0.3 * 20.0 + 0.3 * 40.0, rel=1e-4)
    assert paid(1.1 * total) == pytest.approx(0.1 * (0.3 * 40.0 + 0.3 * 20.0), rel=1e-4)  # money that comes in is spread over the lots
    # The share of a closed lot waits in Tier-0: nothing is bought for it.
    for shut in (IssuerPegs(closed=frozenset({"axis"})), IssuerPegs(no_buy=frozenset({"axis"}))):
        assert pt_series.stack_entry_bps(cfg, mix, shut) == pytest.approx(0.3 * 20.0, rel=1e-4)
    assert pt_series.stack_entry_bps(cfg, mix, IssuerPegs(closed=frozenset(lots))) == 0.0
    flat = replace(mix, lots={p: {k: v for k, v in lot.items() if k != "swap_bps"} for p, lot in lots.items()})
    assert pt_series.stack_entry_bps(cfg, flat, IssuerPegs()) == cfg.yield_stack_rebalance_cost_bps


def test_a_stack_whose_lots_are_not_known_is_not_free_to_sell() -> None:
    mix = replace(_mix({"axis": 1.0}, {"axis": _lot(SUSDX, 13.0, 90)}, {"axis": 13.0}, []), fractions={}, lots={})
    assert mix.stack_usd > 0.0 and pt_series.stack_sale(AutopilotConfig(), mix, IssuerPegs()) == ()


def test_a_loop_waits_at_the_yield_of_its_pt_and_keeps_paying_its_loan() -> None:
    name = "Pendle PT-sUSDx Loop 2x (Ethereum)"
    net = pt_loop_apr_pct(13.0, 8.0, 2.0)
    lot = _lot(name, net, 90, pt_yield_pct=13.0, borrow_apr_pct=8.0)
    state: dict[str, Any] = {"yield_stack_held_mix": {"axis": 1.0}, "yield_stack_held_lots": {"axis": lot}}
    loop = InstrumentQuote(name, "axis", pt_loop_apr_pct(44.0, 8.0, 2.0), True, "Ethereum", 90.0, borrow_apr_pct=8.0)
    info: dict[str, Any] = {
        "yield_stack_protocol_aprs": {"axis": loop.apr_pct}, "yield_stack_apr_pct": loop.apr_pct, "yield_stack_healthy": True,
        "yield_stack_instrument_quotes": {name: asdict(loop), SUSDX: asdict(replace(loop, instrument_id=SUSDX, apr_pct=44.0, borrow_apr_pct=None))},
        "yield_stack_pt_marks": [asdict(PtMark(SUSDX, 44.0, T0 + 90 * DAY_MS))], "yield_stack_quotes_ms": T0,
    }
    seen = with_confirmed_pt_marks(state, info, now_ms=T0)
    assert seen["yield_stack_protocol_aprs"] == {"axis": net} and seen["yield_stack_pt_waiting"] == ["axis"]
    quotes = [InstrumentQuote(**q) for q in seen["yield_stack_instrument_quotes"].values()]
    assert {q.instrument_id: q.apr_pct for q in quotes} == {name: net, SUSDX: 13.0}
    pegs = with_issuer_pegs(state, seen, now_ms=T0)["yield_stack_pegs"]
    mix = _mix({"axis": 1.0}, state["yield_stack_held_lots"], {"axis": net}, quotes, marks=held_pt_marks(seen), pegs=pegs)
    assert mix.reason == "held_unconfirmed_mark(axis)" and mix.lots["axis"]["pt_yield_pct"] == 13.0
    assert 0.0 < mix.period_return < 1e-4  # an hour of carry, not twice the fall of the PT


def test_the_guard_judges_what_no_second_snapshot_shows() -> None:
    """A fall booked because no other reading came in time was not looked at twice, one that was repeated was."""
    years = 90.0 / 365.0
    jump = {"from_apr_pct": 13.0, "apr_pct": 25.0, "agreed_apr_pct": 25.0, "held_apr_pct": 25.0, "since_ms": T0, "seen_ms": T0}
    marks = [PtMark(SUSDX, 25.0, T0 + 90 * DAY_MS)]

    def settled(**changes: Any) -> float:
        lot = _lot(SUSDX, 13.0, 90, pt_jump={**jump, **changes})
        return _mix({"axis": 1.0}, {"axis": lot}, {"axis": 13.0}, [], marks=marks).settled_return

    assert settled() == pytest.approx(pt_price(25.0, years) / pt_price(13.0, years) - 1.0)
    assert settled(agreed_apr_pct=13.0) == 0.0
    assert settled(from_apr_pct=25.0) == 0.0  # booked an hour ago


def test_scanner_marks_a_yield_of_44_percent_as_it_is() -> None:
    """The reading itself is not filtered: a crash looks the same as a glitch for an hour."""
    row = PricedFeeds()
    row.axis_implied = 0.44
    assert parse_pendle_v2_pt_marks(row.pts(T0), now_ms=T0)[0]["net_apr_pct"] == pytest.approx(43.6)


# --------------------------------------------------------------------------- an entry filter does not sell


class ClosingFeeds(PricedFeeds):
    """The PTs of sUSDx and strUSD, which carry 34% of the NAV, stop being offered after the purchase."""

    def __init__(self, why: str) -> None:
        super().__init__()
        self.why = why

    def pts(self, now_ms: int) -> list[dict[str, Any]]:
        rows = super().pts(now_ms)
        for row in rows[:2]:
            if self.why == "two weeks to maturity":  # 14.02 days when bought: one hour later the scanner drops both
                expiry = datetime.fromtimestamp((T0 + 14.02 * DAY_MS) / 1000, tz=timezone.utc)
                row["expiry"] = expiry.isoformat()
            if self.why == "thin pools" and now_ms > T0:
                row["details"]["liquidity"] = 1.5e6
        return rows

    def scan(self, now_ms: int, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        snap = super().scan(now_ms, monkeypatch)
        if self.why == "no strategies" and now_ms > T0:
            snap["strategies"] = []
        if self.why == "rates under another name" and now_ms > T0:
            snap["strategies"] = [{("apr" if k == "net_deposit_apr_pct" else k): v for k, v in r.items()} for r in snap["strategies"]]
        return snap


CLOSED_BY = ("two weeks to maturity", "thin pools", "no strategies", "rates under another name")


def _issuer_usd(state: dict[str, Any]) -> dict[str, float]:
    return {p: _lot_usd(state, p) for p in state["yield_stack_held_mix"]}


@pytest.mark.parametrize("why", CLOSED_BY)
def test_lots_closed_to_new_money_are_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, why: str) -> None:
    world = World(tmp_path, monkeypatch, history=False, feeds=ClosingFeeds(why))
    bought = json.loads((tmp_path / "hl_autopilot/state.json").read_text(encoding="utf-8"))
    # At 11 the rebalance cooldown is over. Without any row LIMUSD, which has no mark of its own, is gone by the third hour.
    for hour in (1, 11) if why == "no strategies" else (1, 2, 11):
        state = world.tick(hour)
        assert state["actual_weights"][STACK] == pytest.approx(bought["actual_weights"][STACK], abs=0.005), hour
        assert state["target_weights"][STACK] == pytest.approx(0.40, abs=0.005)
        assert state["cum_yield_stack_switch_cost_usd"] == 0.0
        assert "missing" not in _stack(state)["reason"]
    before, after = _issuer_usd(bought), _issuer_usd(state)
    assert {"axis", "tori"} <= set(after) and after == {p: pytest.approx(usd, rel=0.003) for p, usd in before.items()}
    # They go on earning their own yield. Read from the ledger of the lots: the rebalance at 11 rounds weights to four
    # digits, which moves a few dollars between the stack and Tier-0, and those are not income.
    lots = state["open_leg_pnl"]["yield_stack"]
    for issuer, apr in (("axis", 1.126), ("tori", 1.112)):
        assert lots[issuer]["pnl"][0] / before[issuer] == pytest.approx(apr ** (11 / 8760) - 1.0, rel=0.005), issuer


def test_a_larger_stack_puts_nothing_into_the_closed_lots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = {**W_STACK, "micro_alpha_paper": 0.03, STACK: 0.28, RESERVE: 0.4401}
    world = World(tmp_path, monkeypatch, history=False, weights=weights, feeds=ClosingFeeds("thin pools"))
    before = world.tick(1)
    # Tier-0 pays 5.9% and LIMUSD 18%: now more money in the stack repays its entry.
    world.feeds.lend_borrow = httpx.Response(500, json={})
    world.feeds.POOLS = [(p, s, tvl, 18.0 if pid == "li" else apy, pid) for p, s, tvl, apy, pid in world.feeds.POOLS]  # type: ignore[misc]
    after = world.tick(11)
    assert after["risk_telemetry"]["rebalanced_this_tick"] is True
    assert after["actual_weights"][STACK] > before["actual_weights"][STACK] + 0.05  # the fund topped the stack up
    was, now = _issuer_usd(before), _issuer_usd(after)
    assert all(now[p] == pytest.approx(was[p], rel=0.003) for p in ("axis", "tori"))
    # The rest waits in Tier-0 for an issuer that is open.
    later = world.tick(12)
    assert _issuer_usd(later)["axis"] == pytest.approx(was["axis"], rel=0.003)
    assert _issuer_usd(later)["liminal"] > was["liminal"]


def test_an_outage_closes_every_lot_to_new_money(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = {**W_STACK, "micro_alpha_paper": 0.03, STACK: 0.28, RESERVE: 0.4401}
    feeds = LeavingFeeds("Pendle is down")
    world = World(tmp_path, monkeypatch, history=False, weights=weights, feeds=feeds)
    world.feeds.lend_borrow = httpx.Response(500, json={})
    world.feeds.POOLS = [(p, s, tvl, 18.0 if pid == "li" else apy, pid) for p, s, tvl, apy, pid in world.feeds.POOLS]  # type: ignore[misc]
    before = world.tick(1)
    feeds.gone = True
    after = world.tick(11)
    assert after["risk_telemetry"]["rebalanced_this_tick"] is True
    assert after["actual_weights"][STACK] > before["actual_weights"][STACK] + 0.05
    was, now = _issuer_usd(before), _issuer_usd(after)
    assert all(now[p] == pytest.approx(was[p], rel=0.003) for p in ("axis", "tori", "usdai"))


def test_a_closed_lot_still_leaves_for_a_real_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch, history=False, feeds=ClosingFeeds("thin pools"))
    before = world.tick(1)
    # Its PT falls: booked on the second snapshot, and the lot is not sold for it.
    world.feeds.axis_implied = _fallen_implied(0.05, 2)
    world.tick(2)
    fell = world.tick(3)
    assert before["gross_equity_usd"] - fell["gross_equity_usd"] == pytest.approx(_lot_usd(before) * 0.05, rel=0.05)
    assert "axis" in fell["yield_stack_held_mix"]
    # Over its issuer's cap it is trimmed to it.
    path = tmp_path / "hl_autopilot/state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["yield_stack_held_mix"] = {"axis": 0.36, "tori": 0.60}
    state["yield_stack_held_lots"] = {p: state["yield_stack_held_lots"][p] for p in ("axis", "tori")}
    write_json_atomic(path, state)
    trimmed = world.tick(4)
    assert _stack(trimmed)["reason"] == "forced_cap(tori)"
    # Its coin breaks: sold on the second reading.
    world.prices.llama = _crash(0.80, start_h=4.2)
    world.prices.sale = _cost(_crash(0.80, start_h=4.2))
    world.prices.read(world.root, T0 + 280 * MIN_MS)
    assert _stack(world.tick(5))["reason"] == "forced_depeg(axis)"


def test_only_lots_that_need_not_be_sold_hold_the_cap_up() -> None:
    cfg = AutopilotConfig(max_yield_stack_weight=0.40, max_single_protocol_yield_stack_weight=0.20)
    names = {"axis": SUSDX, "tori": STRUSD, "usdai": "Pendle PT-sUSDai (Arbitrum)"}
    state = {
        "gross_equity_usd": 100_000.0, "sleeve_allocations_usd": {STACK: 40_000.0},
        "yield_stack_held_mix": {"axis": 0.45, "tori": 0.35, "usdai": 0.20},
        "yield_stack_held_lots": {p: _lot(name, 12.0, days) for (p, name), days in zip(names.items(), (60.0, 10.0, 60.0), strict=True)},
    }
    info: dict[str, Any] = {"apr_pct": 6.0, "yield_stack_healthy": True, "yield_stack_protocol_aprs": {"liminal": 9.0},
                            "yield_stack_pt_marks": [asdict(PtMark(SUSDX, 12.0, T0 + 60 * DAY_MS))]}

    def cap(**changes: Any) -> float:
        return _effective_yield_stack_cap(cfg, with_held_lots(state, {**info, **changes}, now_ms=T0))

    assert _effective_yield_stack_cap(cfg, info) == pytest.approx(0.20)  # what is on offer alone
    # axis has a live mark (18%), tori runs to its maturity (14%); nobody quotes usdai any more.
    seen = with_held_lots(state, info, now_ms=T0)
    assert seen["yield_stack_held_weights"] == {"axis": pytest.approx(0.18), "tori": pytest.approx(0.14)}
    assert seen["yield_stack_pegs"].closed == {"axis", "tori"} and not seen["yield_stack_pegs"].no_buy
    assert cap() == pytest.approx(0.40)
    assert cap(yield_stack_protocol_aprs={}) == pytest.approx(0.32)  # nothing on offer at all
    assert _effective_yield_stack_cap(cfg, seen, buying=False) == pytest.approx(0.32)
    assert _effective_yield_stack_cap(cfg, info, buying=False) == 0.0
    assert cap(yield_stack_pegs=IssuerPegs(exits={"axis": 0.6})) == pytest.approx(0.34)  # its coin broke
    assert cap(yield_stack_healthy=False) == pytest.approx(0.20)  # offers, yet unhealthy: a peg alert works as before
    state["yield_stack_held_lots"]["tori"]["maturity_ms"] = T0
    assert cap() == pytest.approx(0.38)  # redeemed this hour
    # An issuer never holds the cap above its own.
    state["yield_stack_held_mix"] = {"axis": 1.0}
    assert cap(yield_stack_protocol_aprs={}) == pytest.approx(0.20)
