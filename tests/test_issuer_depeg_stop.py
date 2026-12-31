"""The Yield Stack marks a PT at its stablecoin's dollar price and sells it when that coin breaks.

``fixtures/issuer_depegs.json`` holds DefiLlama prices of real episodes: three crashes (msUSD, USR, USDX), a dip that
recovered (USDai, May 2026) and five hours of wrong data (iUSD at $0.245, January 2026).
"""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant.apps import issuer_watch
from hl_quant.autopilot import risk_budget
from hl_quant.autopilot import tick as tick_mod
from hl_quant.autopilot.portfolios.spec import primary_policy
from hl_quant.autopilot.reserve_guard import ReserveGuard
from hl_quant.autopilot.trial_inputs import freeze_inputs
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.data.issuer_prices import fetch_llama_prices, fetch_pt_sale_usd
from hl_quant.diagnostics.issuer_peg import issuer_peg_checks
from hl_quant.portfolio.fund_positions import yield_stack_rows
from hl_quant.portfolio.issuer_peg import (
    ISSUER_PRICE_FILE,
    SAMPLE_INTERVAL_MS,
    STOPPED_REENTRY_MS,
    IssuerPegs,
    confirmed_price,
    with_issuer_pegs,
    shares_after_transfer,
)
from hl_quant.portfolio.yield_stack_mix import InstrumentQuote
from hl_quant.scheduler import WorkerScheduler, build_job_specs
from tests import test_audit_dec24_allocator as fund_kit
from tests.test_audit_dec24_allocator import HOUR_MS, MIN_MS, NAV, RESERVE, ROOT, STACK, T0, W_STACK, Feeds, Fund, _lot, _mix, _stack_tick

EPISODES = json.loads((Path(__file__).parent / "fixtures/issuer_depegs.json").read_text(encoding="utf-8"))
ASSETS = {"axis": ("1-0xa551", "1-0xf7a"), "tori": ("143-0xa552", "143-0xf7b"), "usdai": ("42161-0xa553", "42161-0xf7c")}
CHAINS = {"1": "ethereum", "143": "monad", "42161": "arbitrum"}
SWAP_COST = 0.008
Price = Callable[[str, int], float | None]


class Market:
    """DefiLlama, Pendle prices and Pendle sale quotes for the three issuers; a price of ``None`` is an outage."""

    def __init__(self, llama: Price, pendle: Price, sale: Price) -> None:
        self.llama, self.pendle, self.sale = llama, pendle, sale
        self.now_ms, self.quotes = 0, 0

    def handler(self, req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "coins.llama.fi" in url:
            coins = {}
            for issuer, (asset, _pt) in ASSETS.items():
                price = self.llama(issuer, self.now_ms)
                if price is not None:
                    chain, address = asset.split("-")
                    coins[f"{CHAINS[chain]}:{address}"] = {"price": price, "decimals": 18, "timestamp": self.now_ms // 1000}
            return httpx.Response(200, json={"coins": coins})
        if "/prices/assets" in url:
            seen = {a: self.pendle(i, self.now_ms) for i, (a, _) in ASSETS.items()}
            return httpx.Response(200, json={"prices": {a: p for a, p in seen.items() if p is not None}})
        self.quotes += 1
        issuer = next(i for i, (_, pt) in ASSETS.items() if pt.split("-")[1] == req.url.params["tokensIn"])
        price = self.sale(issuer, self.now_ms)
        if price is None:
            return httpx.Response(500, json={})
        face = int(req.url.params["amountsIn"]) / 1e18
        paid = {"token": req.url.params["tokensOut"], "amount": str(int(face * MODEL[issuer](self.now_ms) * price * 1e6))}
        return httpx.Response(200, json={"routes": [{"outputs": [paid]}]})

    def read(self, root: Path, now_ms: int) -> list[str]:
        self.now_ms = now_ms
        with httpx.Client(transport=httpx.MockTransport(self.handler)) as client:
            return issuer_watch.sample_issuer_prices(root, client, now_ms)


def _model(net_pct: float, days: float) -> Callable[[int], float]:
    return lambda now_ms: (1 + net_pct / 100) ** (-(days - (now_ms - T0) / 86_400_000) / 365)


MODEL = {"axis": _model(12.6, 90), "tori": _model(11.2, 60), "usdai": _model(10.1, 50)}
PAR: Price = lambda _i, _t: 1.0  # noqa: E731


class PricedFeeds(Feeds):
    """The hourly scan with the token addresses Pendle lists next to each market."""

    def pts(self, now_ms: int) -> list[dict[str, Any]]:
        return [
            {**m, "pt": pt, "accountingAsset": asset} for m, (asset, pt) in zip(super().pts(now_ms), ASSETS.values(), strict=True)
        ]


@pytest.fixture
def fund(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Fund, PricedFeeds]:
    for module in (tick_mod, risk_budget):
        monkeypatch.setattr(module, "reserve_guard", lambda _root, now_ms: ReserveGuard("ok", now_ms, 0.0))
    book, feeds = Fund(tmp_path, W_STACK, last_rebalance_h=2.0), PricedFeeds()
    _stack_tick(book, feeds, 0, monkeypatch)
    return book, feeds


def _at(hour: float) -> int:
    return T0 + int(hour * HOUR_MS)


def _crash(to: float, *, start_h: float, issuer: str = "axis") -> Price:
    return lambda i, now: to if i == issuer and now >= _at(start_h) else 1.0


def _cost(price: Price) -> Price:
    return lambda i, now: None if (p := price(i, now)) is None else p * (1 - SWAP_COST)


def _urgent(book: Fund, now_ms: int) -> bool:
    return risk_budget.check_paper_book(book.root, now_ms=now_ms, mids={"BTC": 100.0}, policy=primary_policy(ROOT / "config"))


# --------------------------------------------------------------------------- the readings, on real episodes


def _replay(root: Path, coin: str, *, pendle: float | None = 1.0, truth: float | None = None) -> tuple[list[tuple[int, float]], list[bool]]:
    """Ten-minute readings of one episode. Returns the sale quotes of due stops and whether each reading closed purchases."""
    ep = EPISODES[coin]
    origin = ep["start_s"] * 1000

    def market(issuer: str, now: int) -> float | None:
        at_s = (now - T0 + origin) / 1000
        past = [p for p in ep["prices"] if p[0] <= at_s]
        return 1.0 if issuer != "axis" or not past else past[-1][1]

    sale = _cost(market if truth is None else lambda i, _t: truth if i == "axis" else 1.0)
    source = Market(market, lambda i, _t: pendle if i == "axis" else 1.0, sale)
    stops, closed = [], []
    for step in range(0, (ep["end_s"] - ep["start_s"]) * 1000, SAMPLE_INTERVAL_MS):
        now = T0 + step
        due = source.read(root, now)
        doc = read_json_safe(root / ISSUER_PRICE_FILE) or {}
        closed.append("axis" in IssuerPegs.read(doc, stopped={}, now_ms=now).no_buy)
        if due:
            stops.append((step // MIN_MS, doc["issuers"]["axis"]["sale_quote"]))
    return stops, closed


@pytest.mark.parametrize(("coin", "saved"), [("msUSD", 0.90), ("USR", 0.61), ("USDX", 0.81)])
def test_real_crash_is_stopped_while_pendle_still_shows_par(
    fund: tuple[Fund, PricedFeeds], coin: str, saved: float
) -> None:
    stops, closed = _replay(fund[0].root, coin)  # Pendle's feed lagged the msUSD crash by seven hours
    assert stops and stops[0][1] >= saved
    below = next(t for t, p in EPISODES[coin]["prices"] if p < 0.97)
    assert stops[0][0] * 60 + EPISODES[coin]["start_s"] - below <= 25 * 60  # the second ten-minute reading
    assert closed[0] is False and closed[-1] is True


def test_wrong_data_and_a_recovered_dip_sell_nothing(fund: tuple[Fund, PricedFeeds]) -> None:
    stops, closed = _replay(fund[0].root, "iUSD", truth=1.0)
    assert stops == [] and not any(closed)  # the sale quote settles it at once
    (fund[0].root / ISSUER_PRICE_FILE).unlink()
    stops, closed = _replay(fund[0].root, "USDai", pendle=None)
    assert stops == [] and any(closed) and closed[-1] is False


def test_price_needs_two_sources() -> None:
    assert confirmed_price(0.245, 1.0, 0.993) == 0.993
    assert confirmed_price(0.36, 1.0, 0.35) == 0.36
    assert confirmed_price(0.998, 1.0, None) == 0.998
    assert confirmed_price(None, 0.998, 0.99) == 0.998  # the quote vouches, its swap cost is not a discount
    assert confirmed_price(0.36, 1.0, None) is None and confirmed_price(None, None, 0.9) is None


def test_unsettled_price_only_stops_buying_until_an_hour_has_passed(fund: tuple[Fund, PricedFeeds]) -> None:
    book, _ = fund
    source = Market(_crash(0.6, start_h=0), PAR, lambda _i, _t: None)
    marks = []
    for k in range(7):
        now = T0 + k * SAMPLE_INTERVAL_MS
        assert source.read(book.root, now) == []
        pegs = IssuerPegs.read(read_json_safe(book.root / ISSUER_PRICE_FILE), stopped={}, now_ms=now)
        assert "axis" in pegs.no_buy and not pegs.exits and not pegs.settled
        marks.append(pegs.marks.get("axis"))
    assert marks == [None] * 5 + [0.6] * 2


def test_a_restart_does_not_turn_one_bad_price_into_two(fund: tuple[Fund, PricedFeeds]) -> None:
    book, _ = fund
    source = Market(_crash(0.8, start_h=0), PAR, _cost(_crash(0.8, start_h=0)))
    assert [source.read(book.root, T0 + s * 1000) for s in (0, 20, 40)] == [[], [], []]
    assert source.read(book.root, T0 + SAMPLE_INTERVAL_MS) == ["axis"]


def test_healthy_coins_cost_no_sale_quotes_and_stay_at_par(fund: tuple[Fund, PricedFeeds], monkeypatch: pytest.MonkeyPatch) -> None:
    book, feeds = fund
    source = Market(lambda _i, _t: 0.9965, PAR, lambda _i, _t: None)
    source.read(book.root, _at(1) - MIN_MS)
    assert source.quotes == 0
    state = _stack_tick(book, feeds, 1, monkeypatch)
    assert state["risk_telemetry"]["yield_stack_mix"]["reason"] == "held"
    assert not any("asset_px" in lot for lot in state["yield_stack_held_lots"].values()) and "yield_stack_stops" not in state


# --------------------------------------------------------------------------- the fund


@pytest.mark.parametrize("price", [0.93, 0.60, 0.15])
def test_fund_sells_a_broken_issuer_out_of_cycle_and_books_the_loss(
    fund: tuple[Fund, PricedFeeds], monkeypatch: pytest.MonkeyPatch, price: float
) -> None:
    """At $0.15 the loss is far past the 4% NAV guard, which would have held the sale back for an hour."""
    book, feeds = fund
    source = Market(_crash(price, start_h=1.2), PAR, _cost(_crash(price, start_h=1.2)))
    source.read(book.root, _at(1) - MIN_MS)
    before = _stack_tick(book, feeds, 1, monkeypatch)
    held_usd = before["sleeve_allocations_usd"][STACK] * before["yield_stack_held_mix"]["axis"]
    others = {p: lot["instrument"] for p, lot in before["yield_stack_held_lots"].items() if p != "axis"}

    first, second = _at(1.3), _at(1.3) + SAMPLE_INTERVAL_MS
    assert source.read(book.root, first) == [] and not _urgent(book, first + MIN_MS)
    assert source.read(book.root, second) == ["axis"] and _urgent(book, second + MIN_MS)
    after = _stack_tick(book, feeds, (second + 2 * MIN_MS - T0) / HOUR_MS, monkeypatch)

    mix = after["risk_telemetry"]["yield_stack_mix"]
    assert mix["reason"] == "forced_depeg(axis)" and after["risk_telemetry"]["nav_guard_triggered"] is False
    lost = before["gross_equity_usd"] - after["gross_equity_usd"]
    assert lost == pytest.approx(held_usd * (1 - price * (1 - SWAP_COST)), rel=0.02)
    assert "axis" not in after["yield_stack_held_mix"] and after["yield_stack_stops"] == {"axis": after["last_tick_ms"]}
    assert {p: lot["instrument"] for p, lot in after["yield_stack_held_lots"].items()} == others
    assert not _urgent(book, second + 4 * MIN_MS)  # sold once

    # The coin is back at par: the issuer still waits a week, whatever its yield.
    source.llama = source.sale = PAR
    source.read(book.root, _at(3) - MIN_MS)
    later = _stack_tick(book, feeds, 3, monkeypatch)
    assert "axis" not in later["yield_stack_held_mix"] and "axis" not in later["risk_telemetry"]["yield_stack_mix"]["target_fractions"]


def test_fund_tick_between_the_two_readings_does_not_freeze_the_fund(
    fund: tuple[Fund, PricedFeeds], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Marked on the first reading, a crash trips the NAV guard, and the fund may not act for an hour."""
    book, feeds = fund
    source = Market(_crash(0.15, start_h=1.9), PAR, _cost(_crash(0.15, start_h=1.9)))
    before = _stack_tick(book, feeds, 1, monkeypatch)
    source.read(book.root, _at(1.95))
    between = _stack_tick(book, feeds, 2, monkeypatch)
    assert between["risk_telemetry"]["nav_guard_triggered"] is False
    assert between["gross_equity_usd"] == pytest.approx(before["gross_equity_usd"], abs=60.0)
    assert source.read(book.root, _at(1.95) + SAMPLE_INTERVAL_MS) == ["axis"] and _urgent(book, _at(2.15))
    assert _stack_tick(book, feeds, 2.2, monkeypatch)["risk_telemetry"]["yield_stack_mix"]["reason"] == "forced_depeg(axis)"


def test_yield_alone_shows_no_loss(fund: tuple[Fund, PricedFeeds], monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the readings the same crash is invisible: Pendle's yield has not moved."""
    book, feeds = fund
    before = _stack_tick(book, feeds, 1, monkeypatch)
    after = _stack_tick(book, feeds, 2, monkeypatch)
    assert after["gross_equity_usd"] >= before["gross_equity_usd"] - 1.0


def test_no_quote_no_sale_but_the_lower_price_is_booked(
    fund: tuple[Fund, PricedFeeds], monkeypatch: pytest.MonkeyPatch
) -> None:
    book, feeds = fund
    broken = _crash(0.94, start_h=1.2)
    source = Market(PAR, PAR, lambda _i, _t: None)
    source.read(book.root, _at(1) - MIN_MS)
    before = _stack_tick(book, feeds, 1, monkeypatch)
    source.llama = source.pendle = broken  # both feeds agree, the route is dead
    for k in range(2):
        assert source.read(book.root, _at(1.5) + k * SAMPLE_INTERVAL_MS) == []
    after = _stack_tick(book, feeds, 2, monkeypatch)
    held_usd = before["sleeve_allocations_usd"][STACK] * before["yield_stack_held_mix"]["axis"]
    assert before["gross_equity_usd"] - after["gross_equity_usd"] == pytest.approx(held_usd * 0.06, rel=0.05)
    assert after["yield_stack_held_lots"]["axis"]["asset_px"] == 0.94
    assert after["risk_telemetry"]["yield_stack_mix"]["reason"] == "held_weak_peg(axis)"
    (check,) = issuer_peg_checks(book.root, now_ms=_at(2))
    assert check["status"] == "CRIT" and "axis $0.940" in check["summary"]
    (stale,) = issuer_peg_checks(book.root, now_ms=_at(9))
    assert stale["status"] == "WARN" and "min old" in stale["summary"]
    (row,) = [r for r in yield_stack_rows(after, 100_000.0, stack_apr_pct=12, tier0_apr_pct=6, exit_cost_bps=0, blocked=False) if "sUSDx" in r["symbol"]]
    assert row["status_en"] == "Stablecoin at $0.940"
    assert row["asset_px"] == 0.94

    # The price is not booked twice, and a recovery comes back into the NAV.
    source.llama = source.pendle = PAR
    source.read(book.root, _at(3) - MIN_MS)
    back = _stack_tick(book, feeds, 3, monkeypatch)
    assert back["gross_equity_usd"] == pytest.approx(before["gross_equity_usd"], abs=60.0)


def test_stop_works_while_the_reserve_is_paused(fund: tuple[Fund, PricedFeeds], monkeypatch: pytest.MonkeyPatch) -> None:
    book, feeds = fund
    source = Market(_crash(0.9, start_h=0.5), PAR, _cost(_crash(0.9, start_h=0.5)))
    for k in range(2):
        source.read(book.root, _at(0.6) + k * SAMPLE_INTERVAL_MS)
    monkeypatch.setattr(tick_mod, "reserve_guard", lambda _root, now_ms: ReserveGuard("peg_deviation", now_ms, 80.0))
    state = _stack_tick(book, feeds, 1, monkeypatch)
    assert state["risk_telemetry"]["yield_stack_mix"]["reason"] == "forced_depeg(axis)"
    assert "axis" not in state["yield_stack_held_mix"]


# --------------------------------------------------------------------------- the rules one by one


def test_weak_issuer_is_not_offered_and_a_held_one_is_not_topped_up() -> None:
    row = {"price": 0.985, "mark": 0.985, "below_stop": 0, "weak_ms": T0, "sale_quote": 0.98}
    doc = {"observed_ms": T0, "issuers": {"axis": row, "tori": {**row, "weak_ms": 0, "price": 1.0, "mark": 1.0}}}
    info = {
        "yield_stack_issuer_prices": doc, "yield_stack_healthy": True, "yield_stack_apr_pct": 14.0,
        "yield_stack_protocol_aprs": {"axis": 14.0, "tori": 13.0},
        "yield_stack_instrument_quotes": {"a": {"group": "axis"}, "t": {"group": "tori"}},
    }
    free = with_issuer_pegs({"yield_stack_held_mix": {"tori": 1.0}}, info, now_ms=T0)
    assert free["yield_stack_protocol_aprs"] == {"tori": 13.0} and list(free["yield_stack_instrument_quotes"]) == ["t"]
    assert free["yield_stack_apr_pct"] == 13.0 and info["yield_stack_protocol_aprs"] == {"axis": 14.0, "tori": 13.0}
    held = with_issuer_pegs({"yield_stack_held_mix": {"axis": 1.0}}, info, now_ms=T0)
    assert held["yield_stack_protocol_aprs"] == info["yield_stack_protocol_aprs"]

    lots = {"axis": _lot("Pendle PT-sUSDx (Ethereum)", 9.0, 60), "tori": _lot("Pendle PT-strUSD (Monad)", 13.0, 60)}
    mix = _mix(
        {"axis": 0.5, "tori": 0.5}, lots, {"axis": 9.0, "tori": 13.0}, [], target_fractions={"tori": 1.0},
        target_apr_pct=40.0, pegs=held["yield_stack_pegs"],
    )
    assert mix.reason == "held_weak_peg(axis)" and mix.switch_cost_usd == 0.0

    # Sold as gone from the market, its lot is not swapped for another instrument on the same coin.
    gone = {"held": {"axis": 1.0}, "lots": {"axis": lots["axis"]}, "aprs": {"tori": 13.0}}
    other = [InstrumentQuote("Axis sUSDx", "axis", 12.5, False, "", None)]
    assert "axis" in _mix(**gone, quotes=other).fractions
    assert "axis" not in _mix(**gone, quotes=other, pegs=held["yield_stack_pegs"]).fractions

    shares = {"axis": 0.4, "tori": 0.6}
    topped = shares_after_transfer(shares, IssuerPegs(no_buy=frozenset({"axis"})), before_usd=80_000.0, after_usd=100_000.0)
    assert topped == {"axis": pytest.approx(0.32), "tori": 0.6}  # still $32k of axis
    assert shares_after_transfer(shares, IssuerPegs(no_buy=frozenset({"axis"})), before_usd=100_000.0, after_usd=80_000.0) == shares


@pytest.mark.parametrize(("name", "leverage"), [("Pendle PT-sUSDx (Ethereum)", 1), ("Pendle PT-sUSDx Loop 2x (Ethereum)", 2)])
def test_the_stop_books_the_gap_on_all_the_collateral(name: str, leverage: int) -> None:
    """A 2x loop holds two dollars of the coin per dollar of its own, so a sale at $0.90 costs it 20%."""
    lot = {**_lot(name, 14.0, 90.0), "pt_yield_pct": 12.0, "borrow_apr_pct": 8.0}
    pegs = IssuerPegs(marks={"axis": 1.0}, no_buy=frozenset({"axis"}), exits={"axis": 0.90}, settled=frozenset({"axis"}))
    mix = _mix({"axis": 1.0}, {"axis": lot}, {"axis": 14.0}, [], pegs=pegs, target_fractions={}, target_apr_pct=6.0)
    assert mix.stopped == ("axis",) and mix.fractions == {}
    assert mix.switch_cost_usd == pytest.approx(100_000.0 * leverage * 0.10, rel=1e-3)
    assert mix.settled_return == pytest.approx(-leverage * 0.10, rel=1e-3)  # the NAV guard judges the rest


def test_a_stopped_issuer_returns_a_week_after_its_coin_did() -> None:
    row = {"price": 1.0, "mark": 1.0, "below_stop": 0, "weak_ms": T0 + 2 * HOUR_MS}

    def closed(now_ms: int, doc: dict[str, Any] | None) -> bool:
        return "axis" in IssuerPegs.read(doc, stopped={"axis": T0}, now_ms=now_ms).no_buy

    week = T0 + STOPPED_REENTRY_MS
    assert closed(week + HOUR_MS, {"observed_ms": week + HOUR_MS, "issuers": {"axis": row}})
    assert not closed(week + 3 * HOUR_MS, {"observed_ms": week + 3 * HOUR_MS, "issuers": {"axis": row}})
    assert closed(week - HOUR_MS, None) and not closed(week, None)  # the pause outlives a lost file


def test_old_readings_sell_nothing_and_stop_buying() -> None:
    row = {"price": 0.9, "mark": 0.9, "below_stop": 5, "weak_ms": T0, "sale_quote": 0.89}
    doc = {"observed_ms": T0, "issuers": {"axis": row}}
    assert IssuerPegs.read(doc, stopped={}, now_ms=T0 + 20 * MIN_MS).exits == {"axis": 0.89}
    empty_pool = {"observed_ms": T0, "issuers": {"axis": {**row, "sale_quote": 0.4}}}
    assert IssuerPegs.read(empty_pool, stopped={}, now_ms=T0).exits == {}  # not a fire sale over a 10% dip
    late = IssuerPegs.read(doc, stopped={}, now_ms=T0 + 40 * MIN_MS)
    assert late.exits == {} and late.marks == {"axis": 0.9}
    lost = IssuerPegs.read(doc, stopped={}, now_ms=T0 + 3 * HOUR_MS)
    assert lost.marks == {} and lost.no_buy == {"axis"}


def test_sources_reject_old_prices_and_broken_quotes() -> None:
    answer: dict[str, Any] = {}
    client = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=answer)))
    answer["coins"] = {"ethereum:0xa551": {"price": 1.0, "timestamp": T0 / 1000 - 7_200}}
    assert fetch_llama_prices(client, ["1-0xa551"], now_ms=T0) == {}
    for routes in ([], [{"outputs": []}], [{"outputs": [{"token": "0xother", "amount": "5"}]}]):
        answer["routes"] = routes
        assert fetch_pt_sale_usd(client, "1-0xf7a", 100.0) is None
    assert fetch_pt_sale_usd(client, "56-0xf7a", 100.0) is None  # no USDC known on that chain


def test_portfolios_read_the_same_prices_and_the_worker_wakes_the_risk_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_json_atomic(tmp_path / ISSUER_PRICE_FILE, {"observed_ms": T0, "issuers": {}})
    freeze_inputs(tmp_path, tmp_path / "frozen", {})
    assert (tmp_path / "frozen" / ISSUER_PRICE_FILE).is_file()

    worker = WorkerScheduler(root_dir=ROOT, data_dir=tmp_path, jobs=build_job_specs())
    allocator = next(j for j in worker.jobs if j.name == "autopilot_allocator")

    def read(root: Path, _client: httpx.Client) -> list[str]:
        assert root == worker.paper_dir
        worker._stop_event.set()
        return ["axis"]

    monkeypatch.setattr(issuer_watch, "sample_issuer_prices", read)
    worker._risk_wakeup.clear()
    worker._watch_issuer_prices(allocator)
    assert worker._risk_wakeup.is_set()


def test_kit_matches_the_live_policy() -> None:
    assert fund_kit.CFG.max_tick_nav_jump_pct == 4.0 and NAV * W_STACK[STACK] > 0 and RESERVE in W_STACK
