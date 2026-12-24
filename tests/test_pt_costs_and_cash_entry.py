"""Swap costs of the Yield Stack's PTs are measured, and cash left by a redeemed PT buys the next one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant.autopilot import tick as tick_mod
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.autopilot.reserve_guard import ReserveGuard
from hl_quant.autopilot.trial_inputs import freeze_inputs
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.portfolio.fund_positions import yield_stack_rows
from hl_quant.portfolio.issuer_peg import IssuerPegs, with_issuer_pegs
from hl_quant.portfolio.yield_stack_mix import InstrumentQuote, PtMark, pt_price
from hl_quant.scheduler import WorkerScheduler, build_job_specs
from tests.test_audit_dec24_allocator import DAY_MS, HOUR_MS, ROOT, STACK, T0, W_STACK, Feeds, Fund, _lot, _mix, _stack_tick

SUSDX, STRUSD, LIMUSD = "Pendle PT-sUSDx (Ethereum)", "Pendle PT-strUSD (Monad)", "Liminal Basis (LIMUSD, Unlevered)"
PT_AXIS, PT_TORI = "1-0xf7a", "143-0xf7b"


def _quote(name: str, issuer: str, apr: float, days: float | None, chain: str = "Ethereum") -> InstrumentQuote:
    return InstrumentQuote(name, issuer, apr, days is not None, chain, days)


# --------------------------------------------------------------------------- the readings


class Pools:
    """Pendle's quotes on pools that charge ``cost`` one way for a coin that trades ``discount`` under par."""

    def __init__(self, cost: float, discount: float = 0.0) -> None:
        self.cost, self.discount = cost, discount
        self.asked: list[tuple[str, float]] = []
        self.down = False

    def handler(self, req: httpx.Request) -> httpx.Response:
        if self.down:
            return httpx.Response(500, json={})
        p = req.url.params
        amount, coin = int(p["amountsIn"]), 0.97 * (1 - self.discount)
        buys = not p["tokensIn"].startswith("0xf7")
        if buys:
            self.asked.append((p["tokensOut"], amount / 1e6))
        out = amount / 1e6 * (1 - self.cost) / coin * 1e18 if buys else amount / 1e18 * coin * (1 - self.cost) * 1e6
        return httpx.Response(200, json={"routes": [{"outputs": [{"token": p["tokensOut"], "amount": str(int(out))}]}]})

    def read(self, root: Path, now_ms: int) -> str | None:
        from hl_quant.apps.pt_quotes import sample_pt_series

        with httpx.Client(transport=httpx.MockTransport(self.handler)) as client:
            return sample_pt_series(root, client, now_ms)


def _series(root: Path) -> dict[str, Any]:
    from hl_quant.portfolio.pt_series import PT_SERIES_FILE

    return (read_json_safe(root / PT_SERIES_FILE) or {}).get("series") or {}


def _mark_row(symbol: str, issuer: str, chain: str, pt: str, apr: float, days: float, liquidity: float = 8e6) -> dict[str, Any]:
    return {"symbol": symbol, "issuer_group": issuer, "chain": chain, "net_apr_pct": apr, "liquidity_usd": liquidity,
            "maturity_ms": int(T0 + days * DAY_MS), "pt": pt, "asset": "1-0xa"}


@pytest.fixture
def book(tmp_path: Path) -> Path:
    write_json_atomic(tmp_path / "hl_autopilot/state.json", {
        "sleeve_allocations_usd": {STACK: 100_000.0},
        "yield_stack_held_mix": {"axis": 0.44},
        "yield_stack_held_lots": {"axis": _lot(SUSDX, 13.0, 90)},
        "risk_telemetry": {"yield_stack_mix": {"target_fractions": {"axis": 0.3, "tori": 0.2}}},
    })
    rows = [
        _mark_row("PT-sUSDx", "axis", "Ethereum", PT_AXIS, 13.0, 90),
        _mark_row("PT-strUSD", "tori", "Monad", PT_TORI, 11.0, 41),
        _mark_row("PT-siUSD", "infinifi", "Ethereum", "1-0xf7d", 8.0, 97, liquidity=2_500.0),  # empty pool, not held
        _mark_row("PT-sUSDai", "usdai", "Arbitrum", "42161-0xf7c", 10.0, 9),  # too short to buy, not held
    ]
    write_json_atomic(tmp_path / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": {"pendle_pt_marks": rows}})
    return tmp_path


@pytest.mark.parametrize("discount", [0.0, 0.005, 0.10])
def test_measured_cost_is_the_swap_alone_whatever_the_coin_trades_at(book: Path, discount: float) -> None:
    pools = Pools(cost=0.0037, discount=discount)
    assert pools.read(book, T0) == PT_AXIS
    row = _series(book)[PT_AXIS]
    assert row["swap_bps"] == [pytest.approx(37.0, abs=0.1)]
    assert row["issuer"] == "axis" and row["net_apr_pct"] == [13.0]


def test_one_series_a_round_at_the_size_of_its_lot(book: Path) -> None:
    pools = Pools(cost=0.002)
    ten_min = HOUR_MS // 6
    assert [pools.read(book, T0 + k * ten_min) for k in range(4)] == [PT_AXIS, PT_TORI, None, None]
    # The lot held is quoted whole, the other at what the last target would put into it.
    assert pools.asked == [("0xf7a", 44_000.0), ("0xf7b", 20_000.0)]
    assert pools.read(book, T0 + 8 * HOUR_MS) == PT_AXIS


def test_one_bad_route_or_an_outage_does_not_set_the_cost(book: Path) -> None:
    from hl_quant.portfolio.pt_series import with_pt_series

    pools = Pools(cost=0.0037)
    for k, cost in enumerate((0.0037, 0.0040, 0.16, None)):
        pools.down, pools.cost = cost is None, cost or 0.0
        pools.read(book, T0 + 9 * k * HOUR_MS)
        pools.read(book, T0 + (9 * k + 1) * HOUR_MS)
    row = _series(book)[PT_AXIS]
    assert row["swap_bps"] == [pytest.approx(37.0, abs=0.1), pytest.approx(40.0, abs=0.1), pytest.approx(1472.0, abs=1.0)]
    assert len(row["net_apr_pct"]) == 4  # the yield is known although the quote failed
    info = {"yield_stack_pt_series": {"series": _series(book)}, "yield_stack_pt_marks": [
        {"instrument_id": SUSDX, "apr_pct": 13.0, "maturity_ms": T0 + 90 * DAY_MS, "pt": PT_AXIS}
    ]}
    (mark,) = with_pt_series(info, now_ms=T0)["yield_stack_pt_marks"]
    assert mark["swap_bps"] == pytest.approx(40.0, abs=0.1)


def test_worker_reads_the_quotes_after_the_prices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.apps import issuer_watch, pt_quotes

    write_json_atomic(tmp_path / "hl_autopilot/pt_series.json", {"series": {}})
    freeze_inputs(tmp_path, tmp_path / "frozen", {})  # virtual portfolios read the same costs
    assert (tmp_path / "frozen/hl_autopilot/pt_series.json").is_file()

    worker = WorkerScheduler(root_dir=ROOT, data_dir=tmp_path, jobs=build_job_specs())
    calls: list[str] = []

    def prices(_root: Path, _client: httpx.Client) -> list[str]:
        calls.append("prices")
        raise RuntimeError("feed down")

    def quotes(_root: Path, _client: httpx.Client) -> None:
        calls.append("quotes")
        worker._stop_event.set()

    monkeypatch.setattr(issuer_watch, "sample_issuer_prices", prices)
    monkeypatch.setattr(pt_quotes, "sample_pt_series", quotes)
    worker._watch_issuer_prices(next(j for j in worker.jobs if j.name == "autopilot_allocator"))
    assert calls == ["prices", "quotes"]


# --------------------------------------------------------------------------- where the cost is used


def test_measured_costs_price_the_stack_in_decisions_and_on_the_page() -> None:
    from hl_quant.portfolio.yield_stack_mix import stack_leg_cost_bps

    cfg = AutopilotConfig()
    lots = {"axis": _lot(SUSDX, 13.0, 90), "liminal": {**_lot(LIMUSD, 10.0, None), "chain": "HyperEVM"}}
    fractions = {"axis": 0.5, "liminal": 0.3}
    assert stack_leg_cost_bps(cfg, fractions, lots) == 15.0  # nothing measured yet
    marks = [PtMark(SUSDX, 13.0, T0 + 90 * DAY_MS, swap_bps=37.0)]
    quotes = [_quote(SUSDX, "axis", 13.0, 90), _quote(LIMUSD, "liminal", 10.0, None, "HyperEVM")]
    mix = _mix(fractions, lots, {"axis": 13.0, "liminal": 10.0}, quotes, marks=marks)
    assert mix.lots["axis"]["swap_bps"] == 37.0 and "swap_bps" not in mix.lots["liminal"]
    bps = stack_leg_cost_bps(cfg, fractions, mix.lots)
    assert bps == pytest.approx(0.5 * 37.0 + 0.3 * 5.0)
    assert stack_leg_cost_bps(AutopilotConfig(yield_stack_rebalance_cost_bps=0.0), fractions, mix.lots) == 0.0
    assert RebalanceCosts(cfg, {}, 1e5, bps).yield_stack_leg_cost_usd(10_000.0) == pytest.approx(bps)

    state = {"yield_stack_held_mix": fractions, "yield_stack_held_lots": mix.lots}
    kw: dict[str, Any] = {"stack_apr_pct": 12.0, "tier0_apr_pct": 6.0, "exit_cost_bps": 15.0, "blocked": False}
    cost = [r["entry_plus_exit_cost_usd"] for r in yield_stack_rows(state, 100_000.0, **kw)]
    assert cost == pytest.approx([185.0, 15.0, 0.0])  # the cash part leaves for free

    # The cost outlives a round in which Pendle lists nothing.
    again = _mix(mix.fractions, mix.lots, {"axis": 13.0, "liminal": 10.0}, quotes)
    assert again.lots["axis"]["swap_bps"] == 37.0


def test_a_dear_lot_is_not_swapped_on_a_payback_its_real_cost_does_not_give() -> None:
    held, lots = {"axis": 1.0}, {"axis": _lot(SUSDX, 6.0, 90)}
    quotes = [_quote(SUSDX, "axis", 6.0, 90), _quote(LIMUSD, "liminal", 14.0, None, "HyperEVM")]
    kw: dict[str, Any] = {"target_fractions": {"liminal": 1.0}, "target_apr_pct": 14.0}
    aprs = {"axis": 6.0, "liminal": 14.0}
    # 8 points a year repay 30 bps in 14 days, but not 45.
    marks = [PtMark(SUSDX, 6.0, T0 + 90 * DAY_MS)]
    assert _mix(held, lots, aprs, quotes, marks=marks, **kw).reason == "switch_payback"
    marks = [PtMark(SUSDX, 6.0, T0 + 90 * DAY_MS, swap_bps=40.0)]
    assert _mix(held, lots, aprs, quotes, marks=marks, **kw).reason == "held"


def test_a_broken_route_closes_a_series_but_does_not_price_the_sale_of_a_held_lot() -> None:
    kw: dict[str, Any] = {"target_fractions": {"axis": 0.6}, "target_apr_pct": 10.0, "tier0_apr_pct": 6.1}
    quotes, marks = [_quote(SUSDX, "axis", 12.0, 90)], [PtMark(SUSDX, 12.0, T0 + 90 * DAY_MS, swap_bps=4_448.0)]
    held = _mix({"axis": 0.4}, {"axis": _lot(SUSDX, 12.0, 90, swap_bps=30.0)}, {"axis": 12.0}, quotes, marks=marks, **kw)
    assert held.reason == "held" and held.lots["axis"]["swap_bps"] == 30.0  # not topped up through that pool
    trimmed = _mix(held.fractions, held.lots, {"axis": 12.0}, quotes, marks=marks, **kw | {"protocol_cap": lambda _p: 0.08})
    assert trimmed.reason == "forced_cap(axis)" and trimmed.switch_cost_usd == pytest.approx(100_000 * 0.2 * 30 / 1e4, rel=0.01)


# --------------------------------------------------------------------------- cash left by a redeemed PT


def _redeemed(days: float, apr: float = 12.0, **kw: Any) -> Any:
    """tori matured this hour next to a held LIMUSD lot; axis is on offer for ``days`` at ``apr``."""
    lots = {"tori": _lot(STRUSD, 11.0, 0.0), "liminal": {**_lot(LIMUSD, 10.0, None), "chain": "HyperEVM"}}
    quotes = [_quote(SUSDX, "axis", apr, days), _quote(LIMUSD, "liminal", 10.0, None, "HyperEVM")]
    return _mix({"tori": 0.4, "liminal": 0.6}, lots, {"axis": apr, "liminal": 10.0}, quotes, **{
        "target_fractions": {"axis": 0.5, "liminal": 0.5}, "target_apr_pct": (apr + 10.0) / 2, "tier0_apr_pct": 6.1, **kw,
    })


def test_redeemed_pt_is_replaced_although_14_days_do_not_repay_the_entry() -> None:
    mix = _redeemed(90)
    assert mix.matured == ("tori",) and mix.reason == "cash_entry(axis)" and mix.switched
    assert mix.fractions == {"axis": pytest.approx(0.4, abs=1e-3), "liminal": pytest.approx(0.6, abs=1e-3)}
    assert mix.switch_cost_usd == pytest.approx(100_000.0 * 0.4 * 25.0 / 1e4, rel=1e-3)  # only the entry is paid
    assert mix.lots["liminal"]["entry_apr_pct"] == 10.0  # the other lot stays as it was


@pytest.mark.parametrize(
    ("days", "swap_bps", "bought"),
    [(90, 37.0, True), (30, 37.0, False), (30, 8.0, True), (90, 60.0, False)],
    ids=["long enough", "too short for its cost", "short but cheap", "too dear"],
)
def test_entry_costs_at_most_a_third_of_what_the_pt_earns_over_tier0(days: float, swap_bps: float, bought: bool) -> None:
    mix = _redeemed(days, marks=[PtMark(SUSDX, 12.0, T0 + int(days * DAY_MS), swap_bps=swap_bps)])
    assert (mix.reason == "cash_entry(axis)") is bought
    assert ("axis" in mix.fractions) is bought


def test_cash_waits_while_buying_is_closed() -> None:
    assert _redeemed(90, pegs=IssuerPegs(no_buy=frozenset({"axis"}))).fractions.keys() == {"liminal"}
    assert _redeemed(90, entries_open=False).fractions.keys() == {"liminal"}
    assert _redeemed(90, unquoted=["usdai"]).fractions.keys() == {"liminal"}
    # At its cap already: nothing to buy, and no crumbs either.
    assert _redeemed(90, protocol_cap=lambda p: 0.006 if p == "axis" else 1.0).fractions.keys() == {"liminal"}


def test_held_series_is_topped_up_but_another_series_is_not_mixed_into_its_lot() -> None:
    held, aprs = {"axis": 0.3}, {"axis": 12.0}
    kw: dict[str, Any] = {"target_fractions": {"axis": 0.5}, "target_apr_pct": 9.0, "tier0_apr_pct": 6.1}
    lots = {"axis": _lot(SUSDX, 13.0, 90)}
    mix = _mix(held, lots, aprs, [_quote(SUSDX, "axis", 12.0, 90)], **kw)
    assert mix.reason == "cash_entry(axis)" and mix.fractions["axis"] == pytest.approx(0.5)
    assert mix.lots["axis"]["maturity_ms"] == lots["axis"]["maturity_ms"] and mix.lots["axis"]["entry_apr_pct"] == 13.0
    other = _mix(held, lots, aprs, [_quote(SUSDX, "axis", 12.0, 170)], **kw)
    assert other.reason == "held" and other.fractions["axis"] == pytest.approx(0.3, abs=1e-3)


def test_stack_all_in_cash_buys_its_target_instead_of_getting_it_free() -> None:
    quotes = [_quote(SUSDX, "axis", 12.0, 90)]
    kw: dict[str, Any] = {"target_fractions": {"axis": 1.0}, "target_apr_pct": 12.0}
    assert _mix({}, {}, {"axis": 12.0}, quotes, **kw).switch_cost_usd == 0.0  # a new stack: its entry was paid by the fund
    mix = _mix({}, {}, {"axis": 12.0}, quotes, in_cash=True, **kw)
    assert mix.reason == "cash_entry(axis)" and mix.switch_cost_usd == pytest.approx(250.0, rel=1e-3)
    blind = _mix({}, {}, {"axis": 12.0}, quotes, in_cash=True, **kw | {"alloc_usd": 0.0})
    assert blind.fractions == {}


def test_drifting_weights_are_not_traded_every_hour_because_a_swap_is_cheap() -> None:
    lots = {"axis": _lot(SUSDX, 9.0, 90), "liminal": {**_lot(LIMUSD, 14.0, None), "chain": "HyperEVM"}}
    quotes = [_quote(SUSDX, "axis", 9.0, 90), _quote(LIMUSD, "liminal", 14.0, None, "HyperEVM")]
    marks = [PtMark(SUSDX, 9.0, T0 + 90 * DAY_MS, swap_bps=1.0)]

    def reason(share: float) -> str:
        return _mix({"axis": share, "liminal": 1 - share}, lots, {"axis": 9.0, "liminal": 14.0}, quotes, marks=marks,
                    target_fractions={"axis": 0.4, "liminal": 0.6}, target_apr_pct=12.0).reason

    assert reason(0.405) == "held" and reason(0.45) == "switch_payback"


def test_fund_replaces_a_redeemed_lot_and_books_what_it_paid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tick_mod, "reserve_guard", lambda _root, now_ms: ReserveGuard("ok", now_ms, 0.0))
    fund, feeds = Fund(tmp_path, W_STACK, last_rebalance_h=2.0), Feeds()
    feeds.lend_borrow = httpx.Response(500, json={})  # Tier-0 pays 5.9%, not the 8.8% two months of strUSD barely beat
    before = _stack_tick(fund, feeds, 0, monkeypatch)
    path = tmp_path / "hl_autopilot/state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state["yield_stack_held_lots"]["tori"]["maturity_ms"] = T0 + HOUR_MS
    write_json_atomic(path, state)
    after = _stack_tick(fund, feeds, 1, monkeypatch)
    mix = after["risk_telemetry"]["yield_stack_mix"]
    assert mix["matured"] == ["tori"] and mix["reason"] == "cash_entry(tori)"
    share = after["yield_stack_held_mix"]["tori"]
    assert share == pytest.approx(before["yield_stack_held_mix"]["tori"], rel=0.02)
    paid = after["cum_yield_stack_switch_cost_usd"] - before["cum_yield_stack_switch_cost_usd"]
    assert paid == pytest.approx(share * before["sleeve_allocations_usd"][STACK] * 25.0 / 1e4, rel=0.01)
    # Bought once: the next hours only hold it.
    for hour in (2, 3, 4):
        later = _stack_tick(fund, feeds, hour, monkeypatch)
        assert later["risk_telemetry"]["yield_stack_mix"]["reason"] == "held"


# --------------------------------------------------------------------------- a PT far below its usual price


def _fallen(drop: float, days: float = 90.0, usual: float = 13.0) -> float:
    """Yield of a PT that lost ``drop`` of its price at the usual yield."""
    years = days / 365.0
    return ((pt_price(usual, years) * (1.0 - drop)) ** (-1.0 / years) - 1.0) * 100.0


def _offers(apr: float, yields: list[float], held: dict[str, float]) -> dict[str, Any]:
    from hl_quant.portfolio.pt_series import with_pt_series

    info = {
        "yield_stack_protocol_aprs": {"axis": apr, "tori": 11.0}, "yield_stack_healthy": True, "yield_stack_apr_pct": apr,
        "yield_stack_instrument_quotes": {SUSDX: {"group": "axis"}, STRUSD: {"group": "tori"}},
        "yield_stack_pt_marks": [{"instrument_id": SUSDX, "apr_pct": apr, "maturity_ms": T0 + 90 * DAY_MS, "pt": PT_AXIS}],
        "yield_stack_pt_series": {"series": {PT_AXIS: {"issuer": "axis", "net_apr_pct": yields}}},
    }
    return with_issuer_pegs({"yield_stack_held_mix": held}, with_pt_series(info, now_ms=T0), now_ms=T0)


def test_pt_that_fell_five_percent_is_not_bought_as_the_best_yield() -> None:
    fallen = _fallen(0.05)
    assert 35.0 < fallen < 45.0  # inside the scanner's entry range
    week = [13.0] * 21
    assert list(_offers(fallen, week, {})["yield_stack_protocol_aprs"]) == ["tori"]
    assert list(_offers(18.0, week, {})["yield_stack_protocol_aprs"]) == ["axis", "tori"]  # a dearer market, not a panic
    assert list(_offers(fallen, [13.0] * 2, {})["yield_stack_protocol_aprs"]) == ["axis", "tori"]  # not known yet
    # Held, it is neither topped up nor counted on for the panic yield, and the cash goes elsewhere.
    info = _offers(fallen, week, {"axis": 0.3})
    assert "axis" in info["yield_stack_protocol_aprs"] and info["yield_stack_pegs"].no_buy == {"axis"}
    quotes = [_quote(SUSDX, "axis", fallen, 90), _quote(STRUSD, "tori", 11.0, 90, "Monad")]
    kw: dict[str, Any] = {
        "target_fractions": {"axis": 0.7, "tori": 0.3}, "target_apr_pct": 30.0,
        "marks": [PtMark(SUSDX, fallen, T0 + 90 * DAY_MS)],
    }
    lots, aprs = {"axis": _lot(SUSDX, 13.0, 90)}, {"axis": fallen, "tori": 11.0}
    mix = _mix({"axis": 0.3}, lots, aprs, quotes, pegs=info["yield_stack_pegs"], **kw)
    assert mix.reason == "cash_entry(tori)" and mix.fractions["axis"] < 0.3
    assert mix.apr_pct < 13.0
    kw["target_fractions"] = {"axis": 1.0}
    assert _mix({"axis": 0.3}, lots, aprs, quotes, pegs=info["yield_stack_pegs"], **kw).reason == "held_pt_discount(axis)"
    kw["target_fractions"] = {"axis": 0.7}
    assert _mix({"axis": 0.3}, lots, aprs, quotes, **kw).fractions["axis"] == pytest.approx(0.7)
