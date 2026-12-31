"""What one bad reading or a closed entry filter may do to a lot the Yield Stack already holds.

A jump of a held PT's price waits for a second snapshot, and a lot that may no longer be bought is not sold for that.
Every document the fund reads here is written by the code that writes it in production, and the fund ticks with its
live policy and the reserve guard on.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant.autopilot import reserve_guard as guard_mod
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.yield_stack import _effective_yield_stack_cap
from hl_quant.common.io import write_json_atomic
from hl_quant.hl_hyperevm_yield_stack import parse_pendle_v2_pt_marks
from hl_quant.portfolio.issuer_peg import IssuerPegs
from hl_quant.portfolio.pt_series import with_confirmed_pt_marks
from hl_quant.portfolio.yield_stack_feed import carry_unquoted_held_lots, with_held_lots
from hl_quant.portfolio.yield_stack_mix import JUMP_CONFIRM_SNAPSHOTS, InstrumentQuote, PtMark, pt_loop_apr_pct, pt_price
from tests.test_audit_dec24_allocator import DAY_MS, HOUR_MS, MIN_MS, NAV, RESERVE, STACK, T0, W_STACK, XS_BOOKS, Fund, _lot, _mix, _stack_tick
from tests.test_issuer_depeg_stop import PAR, Market, PricedFeeds, _cost, _crash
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

    def tick(self, hour: float, *, rescan: bool = True) -> dict[str, Any]:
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
        assert state["risk_telemetry"]["reserve_guard"]["reason"] == "ok"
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
    assert lot["mark_apr_pct"] == 12.6
    assert lot["pt_jump"]["snapshots"] == 1 and lot["pt_jump"]["apr_pct"] == pytest.approx(implied * 100 - 0.4, abs=0.01)
    hit.feeds.axis_implied = 0.13
    want, got = calm.tick(3), hit.tick(3)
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
    if drop > 0:  # a PT this dear is sold at a profit, which now is one
        assert second["yield_stack_held_lots"]["axis"]["pt_jump"]["snapshots"] == JUMP_CONFIRM_SNAPSHOTS
    third = world.tick(4)
    assert "pt_jump" not in third["yield_stack_held_lots"].get("axis", {})
    assert third["gross_equity_usd"] == pytest.approx(second["gross_equity_usd"], abs=30.0)


def test_a_fall_that_goes_on_is_booked_every_hour_after_the_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch)
    before = world.tick(1)
    held_usd, lost = _lot_usd(before), []
    for hour, drop in ((2, 0.03), (3, 0.07), (4, 0.12)):
        world.feeds.axis_implied = _fallen_implied(drop, hour)
        lost.append((before["gross_equity_usd"] - world.tick(hour)["gross_equity_usd"]) / held_usd)
    assert lost == [pytest.approx(0.0, abs=0.001), pytest.approx(0.07, abs=0.001), pytest.approx(0.12, abs=0.001)]


def test_neither_a_repeated_snapshot_nor_the_opposite_jump_confirms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch)
    before = world.tick(1)
    world.feeds.axis_implied = 0.44
    world.tick(2)
    again = world.tick(2.4, rescan=False)
    assert again["yield_stack_held_lots"]["axis"]["pt_jump"]["snapshots"] == 1
    world.feeds.axis_implied = 0.013
    other = world.tick(3)
    assert other["yield_stack_held_lots"]["axis"]["pt_jump"]["snapshots"] == 1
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


def test_a_waiting_lot_gets_no_new_money_and_the_mix_is_not_traded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch, history=False)
    world.feeds.lend_borrow = httpx.Response(500, json={})  # Tier-0 pays 5.9%, so spare cash buys strUSD
    path = tmp_path / "hl_autopilot/state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["yield_stack_held_mix"]["tori"] = 0.05  # cash the stack would spend on an ordinary hour
    write_json_atomic(path, state)
    world.feeds.axis_implied = 0.44
    waits = world.tick(1)
    assert _stack(waits)["reason"] == "held_unconfirmed_mark(axis)" and _stack(waits)["switch_cost_usd"] == 0.0
    world.feeds.axis_implied = 0.13
    assert _stack(world.tick(2))["reason"].startswith("cash_entry(")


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
    seen = carry_unquoted_held_lots(state, with_confirmed_pt_marks(state, info, now_ms=T0), now_ms=T0)
    assert seen["yield_stack_protocol_aprs"] == {"axis": net} and seen["yield_stack_pt_marks"] == []
    quotes = [InstrumentQuote(**q) for q in seen["yield_stack_instrument_quotes"].values()]
    mix = _mix({"axis": 1.0}, state["yield_stack_held_lots"], {"axis": net}, quotes, unquoted=seen["yield_stack_unquoted"])
    assert mix.reason == "held_unconfirmed_mark(axis)" and mix.lots["axis"]["pt_yield_pct"] == 13.0
    assert 0.0 < mix.period_return < 1e-4  # an hour of carry, not twice the fall of the PT


def test_the_guard_judges_what_only_the_second_snapshot_shows() -> None:
    """A mild jump followed by a wild one: two snapshots agree on the mild part alone."""
    years = 90.0 / 365.0
    jump = {"from_apr_pct": 13.0, "apr_pct": 900.0, "agreed_apr_pct": 25.0, "snapshots": 2, "quotes_ms": T0}
    marks = [PtMark(SUSDX, 900.0, T0 + 90 * DAY_MS)]
    lot = _lot(SUSDX, 13.0, 90, pt_jump=jump)
    mix = _mix({"axis": 1.0}, {"axis": lot}, {"axis": 13.0}, [], marks=marks)
    assert mix.period_return < -0.4
    assert mix.settled_return == pytest.approx(pt_price(25.0, years) / pt_price(13.0, years) - 1.0)
    # Booked once: the next tick on the same snapshot has nothing left to settle.
    assert _mix(mix.fractions, mix.lots, {"axis": 13.0}, [], marks=marks).settled_return == 0.0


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
    # They go on earning their own yield.
    assert after["axis"] / before["axis"] - 1.0 == pytest.approx(1.126 ** (11 / 8760) - 1.0, rel=0.2)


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
