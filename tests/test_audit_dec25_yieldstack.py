"""Regressions of the 2026-12-25 audit: rates, prices and the depeg stop of the Yield Stack while a feed fails."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant import hl_frontier_persistence as frontier
from hl_quant import hl_hyperevm_defi as evm
from hl_quant import hl_hyperevm_yield_stack as ys
from hl_quant.autopilot import risk_budget
from hl_quant.autopilot import tick as tick_mod
from hl_quant.autopilot.reserve_guard import ReserveGuard
from hl_quant.autopilot.sleeve_metrics import collect_desk_sleeve_metrics
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.diagnostics.issuer_peg import issuer_peg_checks
from hl_quant.portfolio.fund_positions import yield_stack_rows
from hl_quant.portfolio.issuer_peg import ISSUER_PRICE_FILE, SAMPLE_INTERVAL_MS, IssuerPegs
from hl_quant.portfolio.yield_stack_feed import carry_unquoted_held_lots, held_pt_marks
from hl_quant.portfolio.yield_stack_mix import (
    InstrumentQuote,
    YieldStackMix,
    YieldStackSwitchPolicy,
    parse_instrument_quote,
    resolve_held_mix,
)
from tests.test_audit_dec24_allocator import (
    CFG,
    HOUR_MS,
    MIN_MS,
    RESERVE,
    STACK,
    T0,
    W_STACK,
    XS_BOOKS,
    Fund,
    _lot,
    _mix,
    _sleeve,
    _stack_tick,
)
from tests.test_hl_frontier_persistence import _fake_snaps
from tests.test_issuer_depeg_stop import PAR, Market, PricedFeeds, _at, _cost, _crash

KHYPE = "kHYPE + Short HYPE Perp (Floating)"
STHYPE = "stHYPE + Short HYPE Perp"
LIMUSD = "Liminal Basis (LIMUSD, Unlevered)"

# --------------------------------------------------------------------------- a rate below zero is a rate

INPUTS = replace(
    _fake_snaps(T0, 1.0, 1.0)[2].inputs,
    hype_funding_apr_pct=11.0, hype_funding_30d_apr_pct=9.2, hype_funding_30d_available=True,
    boros_hype_fixed_bid_apr_pct=None, liminal_limusd_apy_pct=10.2, liminal_limusd_tvl_usd=1.2e7,
    axis_susdx_apy_pct=13.0, axis_susdx_tvl_usd=3e7, pendle_feed_ok=True,
)


class Stack:
    """A $100k stack ticking every hour on snapshots of the scanner, without the rest of the fund."""

    def __init__(self, root: Path, held: dict[str, float], instruments: dict[str, tuple[str, float]]) -> None:
        self.root, self.hour = root, 0
        self.state: dict[str, Any] = {
            "yield_stack_held_mix": held,
            "yield_stack_held_lots": {p: {**_lot(name, apr, None), "chain": "HyperEVM"} for p, (name, apr) in instruments.items()},
        }

    def tick(self, inputs: ys.HyperEvmYieldInputs) -> YieldStackMix:
        self.hour += 1
        now = T0 + self.hour * HOUR_MS
        rows = ys.build_hyperevm_yield_strategies(inputs)
        snap = ys.HyperEvmYieldSnapshot(inputs=replace(inputs, observed_at_ms=now - MIN_MS), strategies=rows)
        write_json_atomic(self.root / "hl_hyperevm_yield_stack/snapshot.json", snap.to_dict())
        info = carry_unquoted_held_lots(self.state, collect_desk_sleeve_metrics(self.root)[RESERVE], now_ms=now)
        aprs = info["yield_stack_protocol_aprs"]
        assert all(apr > 0.0 for apr in aprs.values())  # what may be bought
        # The buyer takes the best issuer on offer, so whatever is closed for the hour is out of the target.
        best = max(aprs, key=lambda p: aprs[p])
        mix = resolve_held_mix(
            target_fractions={best: 1.0}, target_apr_pct=aprs[best], protocol_aprs=aprs, tier0_apr_pct=5.0,
            protocol_cap=lambda _p: 1.0, alloc_weight=0.4, alloc_usd=100_000.0,
            held_fractions=self.state["yield_stack_held_mix"], policy=YieldStackSwitchPolicy(payback_days=5.0),
            quotes={k: InstrumentQuote(**q) for k, q in info["yield_stack_instrument_quotes"].items()},
            held_lots=self.state["yield_stack_held_lots"], now_ms=now, prev_ms=now - HOUR_MS, accrual_hours=1.0,
            marks=held_pt_marks(info), unquoted=info.get("yield_stack_unquoted") or (),
        )
        self.state.update(yield_stack_held_mix=mix.fractions, yield_stack_held_lots=mix.lots)
        return mix


def _net(inputs: ys.HyperEvmYieldInputs, name: str) -> ys.YieldStackStrategyRow:
    return next(r for r in ys.build_hyperevm_yield_strategies(inputs) if r.name == name)


def test_negative_funding_hours_are_booked_and_do_not_sell_the_lot(tmp_path: Path) -> None:
    stack = Stack(tmp_path, {"axis": 0.7, "kinetiq": 0.2, "sthype": 0.1},
                  {"axis": ("Axis sUSDx (Cross-Venue Delta-Neutral)", 12.6), "kinetiq": (KHYPE, 7.0), "sthype": (STHYPE, 7.0)})
    assert stack.tick(INPUTS).reason == "held"
    crash = replace(INPUTS, hype_funding_apr_pct=-110.0)
    net = _net(crash, KHYPE)
    assert net.net_deposit_apr_pct == pytest.approx(-72.35, abs=0.05)
    for _ in range(5):  # longer than the three snapshots after which a missing issuer is sold
        mix = stack.tick(crash)
        assert (mix.reason, mix.switch_cost_usd) == ("held", 0.0)
        assert mix.lots["kinetiq"]["mark_apr_pct"] == net.net_deposit_apr_pct
        assert mix.period_return < 0.0  # 30% of the stack lost more in the hour than the rest of it earned
    back = stack.tick(INPUTS)
    assert back.reason == "held" and back.lots["kinetiq"]["mark_apr_pct"] == pytest.approx(7.12, abs=0.05)
    assert net.mean_apr_pct == pytest.approx(7.12, abs=0.05)  # what the decision to hold was made on


def test_a_lot_whose_rate_stays_below_zero_is_left_by_payback(tmp_path: Path) -> None:
    stack = Stack(tmp_path, {"axis": 0.5, "kinetiq": 0.5}, {"axis": ("Axis sUSDx (Cross-Venue Delta-Neutral)", 12.6), "kinetiq": (KHYPE, 7.0)})
    bear = replace(INPUTS, hype_funding_apr_pct=-60.0, hype_funding_30d_apr_pct=-55.0)
    mix = stack.tick(bear)
    assert mix.reason == "switch_payback" and "kinetiq" not in mix.fractions


def test_floating_sthype_keeps_its_own_row_next_to_a_better_boros_one() -> None:
    crash = replace(INPUTS, hype_funding_apr_pct=-30.0, boros_hype_fixed_bid_apr_pct=9.0, boros_hype_days_to_maturity=34.0)
    assert _net(crash, STHYPE).net_deposit_apr_pct < 0.0 < _net(crash, f"{STHYPE} + Boros Fix").net_deposit_apr_pct


def test_a_loop_that_loses_money_at_its_fixed_rate_is_left_by_payback() -> None:
    """Its rate is locked on Boros, so a loss is not one bad hour: the entry rate must not keep it in the stack."""
    dear = replace(INPUTS, hype_funding_apr_pct=-30.0, boros_hype_fixed_bid_apr_pct=9.0, boros_hype_days_to_maturity=34.0,
                   khype_borrow_apr_pct=30.0)
    row = next(r for r in ys.build_hyperevm_yield_strategies(dear) if r.name.startswith("Composable Loop"))
    assert row.net_deposit_apr_pct < 0.0 and row.mean_apr_pct == row.net_deposit_apr_pct
    quote = replace(parse_instrument_quote(row.to_dict(), "kinetiq"), tradable=False)
    mix = _mix({"kinetiq": 1.0}, {"kinetiq": _lot(row.name, 12.0, None)}, {"axis": 12.0}, [quote], target_fractions={"axis": 1.0})
    assert mix.reason == "switch_payback"


def _llama(pools: list[dict[str, Any]], borrow: list[dict[str, Any]]) -> ys.HyperEvmYieldInputs:
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "lendBorrow" in url:
            return httpx.Response(200, json=borrow)
        if "yields.llama.fi/pools" in url:
            return httpx.Response(200, json={"data": pools})
        if url.endswith("/info"):
            perps = json.loads(req.content)["type"] == "metaAndAssetCtxs"
            hype = [{"universe": [{"name": "HYPE"}]}, [{"funding": "0.0000125", "markPx": "60"}]]
            return httpx.Response(200, json=hype if perps else [{"universe": [], "tokens": []}, []])
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return ys.fetch_hyperevm_yield_inputs(client)


def _pool(pool: str, project: str, symbol: str, tvl: float, apy: float | None = 0.0, **kw: Any) -> dict[str, Any]:
    return {"pool": pool, "project": project, "symbol": symbol, "tvlUsd": tvl, "apy": apy, "chain": "Hyperliquid L1", **kw}


def test_a_day_without_a_llama_reading_is_not_a_missing_issuer(tmp_path: Path) -> None:
    vaults = [
        _pool("ax", "axis-finance", "SUSDX", 3e7, 13.0, chain="Ethereum", apyMean30d=13.0),
        _pool("to", "tori-finance", "STRUSD", 5e7, 0, chain="Ethereum", apyMean30d=10.6),
        _pool("li", "liminal-basis", "LIMUSD", 1.2e7, 0, apyMean30d=10.2),
    ]
    seen = _llama(vaults, [])
    stack = Stack(tmp_path, {"axis": 0.8, "liminal": 0.2},
                  {"axis": ("Axis sUSDx (Cross-Venue Delta-Neutral)", 12.6), "liminal": (LIMUSD, 10.4)})
    for _ in range(5):
        mix = stack.tick(seen)
        assert mix.reason == "held" and mix.fractions["liminal"] == pytest.approx(0.2, abs=1e-4)
    assert seen.unrated_issuers == ("liminal", "tori")
    row = _net(seen, LIMUSD)
    assert row.net_deposit_apr_pct == 10.2 and not ys.is_allocatable_yield_stack_strategy(row)
    # A larger pool without any rate does not hide the one that has it.
    empty = _pool("ax2", "axis-finance", "SUSDX", 9e7, 0, chain="Ethereum")
    assert _llama([*vaults, empty], []).axis_susdx_apy_pct == 13.0
    # A pool DefiLlama no longer lists at all is still sold after three snapshots.
    gone = _llama(vaults[:1], [])
    assert [stack.tick(gone).reason for _ in range(3)][-1] == "forced_missing(liminal)"


# --------------------------------------------------------------------------- loan markets


def test_isolated_loan_markets_are_read_by_their_own_coin_and_free_cash() -> None:
    pools = [
        _pool("k-usdc", "morpho-blue", "KHYPE", 2.6e7), _pool("k-whype", "morpho-blue", "KHYPE", 2.2e6),
        _pool("fx", "felix-cdp", "WHYPE", 1.2e7), _pool("lim", "morpho-blue", "LIMUSD", 5.8e6),
        _pool("li", "liminal-basis", "LIMUSD", 1.2e7, 10.2), _pool("hl", "hyperlend-pooled", "USDC", 2e7, 5.0),
    ]
    row = {"apyBaseBorrow": 6.95, "mintedCoin": "USDC", "totalSupplyUsd": 5_825_586, "totalBorrowUsd": 3_614_520}
    borrow = [
        {**row, "pool": "k-usdc", "apyBaseBorrow": 6.6, "totalSupplyUsd": 2.6e7, "totalBorrowUsd": 1.07e7, "debtCeilingUsd": 2e6},
        {**row, "pool": "k-whype", "apyBaseBorrow": 0.98, "mintedCoin": "WHYPE", "debtCeilingUsd": 2e6},
        {**row, "pool": "fx", "apyBaseBorrow": 4.57, "mintedCoin": "FEUSD", "totalSupplyUsd": 1.2e7},
        {"pool": "hl", "apyBaseBorrow": 7.5, "totalSupplyUsd": 4.9e7, "totalBorrowUsd": 4.4e7},
        {**row, "pool": "lim", "debtCeilingUsd": 1_068_317},
    ]
    seen = _llama(pools, borrow)
    assert seen.khype_borrow_apr_pct == 6.6  # not a loan in WHYPE, not one against WHYPE
    assert seen.hyperlend_usdc_utilization_pct == pytest.approx(89.8)
    assert seen.limusd_borrow_apr_pct == 6.95 and seen.limusd_borrow_pool_unavailable is False  # 77% used
    borrow[-1]["debtCeilingUsd"] = 0
    assert _llama(pools, borrow).limusd_borrow_pool_unavailable is True


# --------------------------------------------------------------------------- the USDC / USDT0 rate


def test_a_pool_without_its_token_order_gives_no_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    usdc = evm.HYPEREVM_TOKENS["USDC"][0]
    slot0 = "0x" + format(int(1.000287**0.5 * 2**96), "064x") + "0" * 64
    token0: dict[str, str] = {}

    def call(_client: Any, to: str, data: str, **_kw: Any) -> str:
        return {evm.SEL_SLOT0: slot0, evm.SEL_LIQUIDITY: hex(10**18), evm.SEL_TOKEN0: token0.get(to, "0x")}.get(data, "0x")

    monkeypatch.setattr(evm, "eth_call", call)
    first, second = (addr for _name, addr, _fee in evm.STABLE_PEG_POOLS[:2])
    client = httpx.Client()
    assert evm.fetch_stable_peg_usdt0_per_usdc(client) == (1.0, 1.0, "fallback_1.0")
    token0[second] = "0x" + usdc[2:].rjust(64, "0")
    price, _fee, source = evm.fetch_stable_peg_usdt0_per_usdc(client)
    assert price == pytest.approx(1.000287, abs=1e-6) and source == evm.STABLE_PEG_POOLS[1][0]
    token0[first] = token0[second]
    assert evm.fetch_stable_peg_usdt0_per_usdc(client)[2] == evm.STABLE_PEG_POOLS[0][0]


# --------------------------------------------------------------------------- the depeg stop


def _hourly_scan_failed(root: Path) -> None:
    path = root / "hl_hyperevm_yield_stack/snapshot.json"
    snap = read_json_safe(path) or {}
    snap["inputs"] |= {"pendle_feed_ok": False, "pendle_pt_marks": [], "pendle_pt_markets": []}
    write_json_atomic(path, snap)


@pytest.fixture
def fund(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Fund, PricedFeeds]:
    for module in (tick_mod, risk_budget):
        monkeypatch.setattr(module, "reserve_guard", lambda _root, now_ms: ReserveGuard("ok", now_ms, 0.0))
    book, feeds = Fund(tmp_path, W_STACK, last_rebalance_h=2.0), PricedFeeds()
    _stack_tick(book, feeds, 0, monkeypatch)
    return book, feeds


def test_prices_are_read_while_pendles_market_list_is_down(fund: tuple[Fund, PricedFeeds]) -> None:
    book, _ = fund
    source = Market(_crash(0.3, start_h=0.1), PAR, _cost(_crash(0.3, start_h=0.1)))
    assert source.read(book.root, T0) == []
    _hourly_scan_failed(book.root)
    due = [source.read(book.root, T0 + k * SAMPLE_INTERVAL_MS) for k in (1, 2)]
    assert due == [[], ["axis"]]
    doc = read_json_safe(book.root / ISSUER_PRICE_FILE) or {}
    assert set(doc["issuers"]) == {"axis", "tori", "usdai"} and doc["issuers"]["axis"]["mark"] == pytest.approx(0.3, abs=0.01)


def test_a_drained_series_of_a_held_issuer_is_still_read(tmp_path: Path) -> None:
    old = {"price": 1.0, "mark": 1.0, "below_stop": 0, "unresolved": 0, "weak_ms": 0, "asset": "1-0xa551", "decimals": 18}
    write_json_atomic(tmp_path / ISSUER_PRICE_FILE, {"observed_ms": T0, "issuers": {"axis": old, "tori": {**old, "asset": "143-0xa552"}}})
    write_json_atomic(portfolio_store(tmp_path).state, {"yield_stack_held_mix": {"axis": 1.0}})
    mark = {"symbol": "PT-sUSDai", "issuer_group": "usdai", "chain": "Arbitrum", "net_apr_pct": 10.0, "liquidity_usd": 9e6,
            "maturity_ms": T0 + 90 * 24 * HOUR_MS, "pt": "42161-0xf7c", "asset": "42161-0xa553"}
    write_json_atomic(tmp_path / "hl_hyperevm_yield_stack/snapshot.json", {"inputs": {"pendle_pt_marks": [mark]}})
    source = Market(PAR, PAR, lambda _i, _t: None)
    source.read(tmp_path, T0 + SAMPLE_INTERVAL_MS)
    doc = read_json_safe(tmp_path / ISSUER_PRICE_FILE) or {}
    # The list is up and has no strUSD: that issuer is not held, so its row goes.
    assert set(doc["issuers"]) == {"axis", "usdai"} and doc["issuers"]["axis"]["price"] == 1.0
    assert source.quotes == 0


def _outage_tick(
    book: Fund, now_ms: int, requests: list[str], *, up: dict[str, float] | None = None, held: tuple[str, ...] = ()
) -> dict[str, Any]:
    def handler(req: httpx.Request) -> httpx.Response:
        kind = json.loads(req.content)["type"]
        requests.append(kind)
        return httpx.Response(200, json={k: str(v) for k, v in up.items()}) if up and kind == "allMids" else httpx.Response(500)

    sleeves = {"cex_dex_paper": _sleeve(3, 8, 1, apr_pct=3.0), "micro_alpha_paper": _sleeve(35, 8, 2)}
    sleeves |= {name: _sleeve(7, 8, 5 + i) for i, name in enumerate((*XS_BOOKS, *held))}
    sleeves[RESERVE] = collect_desk_sleeve_metrics(book.root)[RESERVE]
    market: dict[str, Any] = {}
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        state = tick_mod.run_autopilot_tick(
            client, data_root=book.root, cfg=CFG, now_ms=now_ms, risk_policy=book.policy, market_snapshot=market,
            sleeve_snapshot=sleeves, durable=False,
        )["state"]
    assert bool(market) is bool(up)  # an outage is not a market the other portfolios may tick on
    return state


def _hold_btc(book: Fund, state: dict[str, Any]) -> None:
    """Put a $2,500 CTA leg in the fund whose signal has gone: any tick free to trade closes it."""
    state["sleeve_allocations_usd"][RESERVE] -= 5000.0
    state["sleeve_allocations_usd"]["crisis_cta"] = 5000.0
    state["cta_state"] |= {"weights": {"BTC": 0.5}, "positions_qty": {"BTC": 25.0}, "last_closes": {"BTC": 100.0}}
    write_json_atomic(portfolio_store(book.root).state, state)
    flat = [{"date": f"d{i}", "close": 100.0} for i in range(75)]
    write_json_atomic(book.root / "hl_benchmarks/daily_closes.json", {"benchmarks": {"BTC": flat}})


@pytest.mark.parametrize("reserve", ["ok", "peg_unavailable"])  # the USDT0 quote comes from Hyperliquid's RPC too
def test_depeg_stop_sells_while_hyperliquid_is_down(
    fund: tuple[Fund, PricedFeeds], monkeypatch: pytest.MonkeyPatch, reserve: str
) -> None:
    book, feeds = fund
    monkeypatch.setattr("hl_quant.autopilot.market_data.time.sleep", lambda _s: None)
    for i, name in enumerate(XS_BOOKS):
        leg = {"coin": f"C{i}", "side": "long", "qty": 100.0, "last_mark_px": 10.0, "opened_ms": T0, "signed_notional_usd": 1000.0}
        write_json_atomic(book.root / f"hl_{name}/state.json", {"equity_usd": 100_000.0, "last_tick_ms": T0, "positions": {f"C{i}": leg}})
    source = Market(_crash(0.9, start_h=1.2), PAR, _cost(_crash(0.9, start_h=1.2)))
    source.read(book.root, _at(1) - MIN_MS)
    before = _stack_tick(book, feeds, 1, monkeypatch)
    _hold_btc(book, before)
    prices = {f"C{i}": 10.5 for i in range(3)}
    watch = lambda now, mids: risk_budget.check_paper_book(book.root, now_ms=now, mids=mids, policy=book.policy)  # noqa: E731
    watch(_at(1) + 2 * MIN_MS, prices)  # the last prices before the outage

    requests: list[str] = []
    watch(_at(1.4), {})
    with pytest.raises(ValueError, match="price expired"):  # without a stop the tick waits, as before
        _outage_tick(book, _at(1.4) + 1000, requests)
    assert requests
    requests.clear()

    source.read(book.root, _at(1.5))
    assert source.read(book.root, _at(1.5) + SAMPLE_INTERVAL_MS) == ["axis"]
    now = _at(1.5) + SAMPLE_INTERVAL_MS + MIN_MS
    for module in (tick_mod, risk_budget):
        monkeypatch.setattr(module, "reserve_guard", lambda _root, now_ms: ReserveGuard(reserve, now_ms, 0.0))
    assert watch(now, {}) is True
    after = _outage_tick(book, now + 1000, requests)
    assert requests == []  # 22 coins of candles against a dead host outlast the job's 180 seconds
    assert after["risk_telemetry"]["yield_stack_mix"]["reason"] == "forced_depeg(axis)"
    assert "axis" not in after["yield_stack_held_mix"] and {"tori", "usdai"} <= set(after["yield_stack_held_mix"])
    # Everything else stays: the baskets at the last prices the watch saw, no rebalance and no residual sweep. The CTA
    # signal has no price to act on either, so its leg is not closed at the old one.
    assert after["cta_state"]["positions_qty"] == {"BTC": 25.0}
    assert after["risk_telemetry"]["rebalanced_this_tick"] is False and after["risk_telemetry"]["tick_rebalance_cost_usd"] == 0.0
    assert after["risk_telemetry"]["rebalance_skip_reason"] == "stale_prices_stop_only"
    for name in XS_BOOKS:
        was = before["sleeve_allocations_usd"][name]
        # The mark, plus half an hour of yield on the basket's idle margin: cents.
        assert 0.0 < after["sleeve_allocations_usd"][name] - was * 1.0005 < 0.05

    # The stop is done: with Hyperliquid still down the fund waits for prices again.
    watch(now + 3 * MIN_MS, {})
    with pytest.raises(ValueError, match="price expired"):
        _outage_tick(book, now + 4 * MIN_MS, requests)
    watch(now + 60 * MIN_MS, prices)
    later = _outage_tick(book, now + 61 * MIN_MS, requests, up={**prices, "BTC": 100.0})
    assert later["last_tick_ms"] == now + 61 * MIN_MS and "axis" not in later["yield_stack_held_mix"]


@pytest.mark.parametrize("gone", ["C2", "BTC"])  # a leg of a basket, a leg of the CTA
def test_one_unquoted_leg_does_not_hold_the_stop_back(
    fund: tuple[Fund, PricedFeeds], monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    book, feeds = fund
    monkeypatch.setattr("hl_quant.autopilot.market_data.time.sleep", lambda _s: None)
    for i, name in enumerate(XS_BOOKS):
        leg = {"coin": f"C{i}", "side": "long", "qty": 100.0, "last_mark_px": 10.0, "opened_ms": T0}
        write_json_atomic(book.root / f"hl_{name}/state.json", {"equity_usd": 100_000.0, "last_tick_ms": T0, "positions": {f"C{i}": leg}})
    source = Market(_crash(0.9, start_h=1.2), PAR, _cost(_crash(0.9, start_h=1.2)))
    _hold_btc(book, _stack_tick(book, feeds, 1, monkeypatch))
    watch = lambda now, mids: risk_budget.check_paper_book(book.root, now_ms=now, mids=mids, policy=book.policy)  # noqa: E731
    watch(_at(1) + 2 * MIN_MS, {"C0": 10.5, "C1": 10.5, "C2": 10.5, "BTC": 101.0})
    for k in range(2):
        source.read(book.root, _at(1.5) + k * SAMPLE_INTERVAL_MS)
    now = _at(1.5) + SAMPLE_INTERVAL_MS + MIN_MS
    quoted = {"C0": 10.4, "C1": 10.4, "C2": 10.4, "BTC": 100.0}
    del quoted[gone]
    watch(now, quoted)
    after = _outage_tick(book, now + 1000, [], up=quoted)
    assert after["risk_telemetry"]["yield_stack_mix"]["reason"] == "forced_depeg(axis)"
    assert after["risk_telemetry"]["rebalance_skip_reason"] == "stale_prices_stop_only"
    marks = after["xs_valuation_marks"]
    assert [marks[name][f"C{i}"]["price"] for i, name in enumerate(XS_BOOKS)] == [10.4, 10.4, 10.5 if gone == "C2" else 10.4]
    assert after["cta_state"]["positions_qty"] == {"BTC": 25.0}
    assert after["cta_state"]["last_closes"]["BTC"] == (101.0 if gone == "BTC" else 100.0)


def test_a_stop_without_prices_moves_nothing_else_in_normal_mode(
    fund: tuple[Fund, PricedFeeds], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small broken lot leaves the loss budget normal, so dust sleeves and the overlay would be traded too."""
    book, feeds = fund
    price = _crash(0.96, start_h=1.2, issuer="usdai")
    source = Market(price, PAR, _cost(price))
    state = _stack_tick(book, feeds, 1, monkeypatch)
    state["sleeve_allocations_usd"][RESERVE] -= 1000.0
    state["sleeve_allocations_usd"]["hip3_paper"] = 1000.0  # dust: no target and far below the unwind threshold
    state["portable_alpha_overlay_usd"] = {XS_BOOKS[0]: 5000.0}
    write_json_atomic(portfolio_store(book.root).state, state)
    for k in range(2):
        source.read(book.root, _at(1.5) + k * SAMPLE_INTERVAL_MS)
    now = _at(1.5) + SAMPLE_INTERVAL_MS + MIN_MS
    risk_budget.check_paper_book(book.root, now_ms=now, mids={}, policy=book.policy)
    after = _outage_tick(book, now + 1000, [], held=("hip3_paper",))
    assert after["risk_telemetry"]["yield_stack_mix"]["reason"] == "forced_depeg(usdai)"
    assert after["risk_telemetry"]["loss_budget"]["mode"] == "normal"
    assert after["sleeve_allocations_usd"]["hip3_paper"] == 1000.0
    assert after["portable_alpha_overlay_usd"] == {XS_BOOKS[0]: 5000.0}


# --------------------------------------------------------------------------- what is booked and shown


def test_costs_are_charged_on_the_stack_after_its_marks() -> None:
    lots = {"axis": _lot("Pendle PT-sUSDx (Ethereum)", 12.0, 90), "tori": _lot("Pendle PT-strUSD (Monad)", 11.0, 60)}
    pegs = IssuerPegs({"axis": 0.65}, frozenset({"axis"}), {"axis": 0.60}, frozenset({"axis"}))
    mix = _mix({"axis": 0.44, "tori": 0.56}, lots, {"axis": 12.0, "tori": 11.0}, [], pegs=pegs, accrual_hours=0.0, prev_ms=T0)
    assert mix.reason == "forced_depeg(axis)"
    # $44k of face at par is sold for 60 cents on the dollar: the stack loses $17.6k, not $18.4k.
    assert 100_000.0 * mix.period_return - mix.switch_cost_usd == pytest.approx(-44_000.0 * 0.40)
    assert 100_000.0 * mix.settled_return == pytest.approx(-44_000.0 * 0.40)
    # The same for an issuer that left the market: the $28.6k its lot is worth now pays the exit.
    gone = _mix(
        {"axis": 0.44, "tori": 0.56}, lots, {"tori": 11.0}, [], pegs=IssuerPegs({"axis": 0.65}),
        target_fractions={"tori": 1.0}, accrual_hours=0.0, prev_ms=T0,
    )
    assert gone.reason == "forced_missing(axis)" and gone.switch_cost_usd == pytest.approx(44_000.0 * 0.65 * 25.0 / 1e4)


def test_a_compounded_yield_is_not_accrued_as_a_simple_rate() -> None:
    """LIMUSD grew 81.8 bps in the 30 days to 25 December at a quoted 10.3%; 10.3% / 8760 an hour books 85.5."""
    lots, held = {"liminal": _lot(LIMUSD, 10.31, None)}, {"liminal": 1.0}
    quote = InstrumentQuote(LIMUSD, "liminal", 10.31, False, "HyperEVM", None)
    grown = 1.0
    for _ in range(30):
        grown *= 1.0 + _mix(held, lots, {"liminal": 10.31}, [quote], accrual_hours=24.0).period_return
    assert grown - 1.0 == pytest.approx(1.1031 ** (30 / 365) - 1.0, abs=1e-9)
    assert (grown - 1.0) * 1e4 == pytest.approx(81.0, abs=0.5)
    # Funding is paid by the hour and is not a yearly yield: a hedged lot keeps the simple rate, a loss included.
    hedged = InstrumentQuote(KHYPE, "kinetiq", -103.0, False, "HyperEVM", None, tradable=False, mean_apr_pct=5.0)
    mix = _mix({"kinetiq": 1.0}, {"kinetiq": _lot(KHYPE, 7.0, None)}, {"axis": 12.0}, [hedged])
    assert mix.period_return == pytest.approx(-1.03 / 8760)


def test_income_per_day_on_the_page_is_what_the_fund_accrues() -> None:
    state = {
        "yield_stack_held_mix": {"axis": 0.5, "liminal": 0.4},
        "yield_stack_held_lots": {"axis": _lot("Pendle PT-sUSDx (Ethereum)", 13.35, 89), "liminal": _lot(LIMUSD, 10.26, None)},
    }
    kw: dict[str, Any] = {"stack_apr_pct": 11.9, "tier0_apr_pct": 5.0, "exit_cost_bps": 15.0}
    rows = {r["symbol"]: r["carry_per_day_usd"] for r in yield_stack_rows(state, 100_000.0, blocked=False, **kw)}
    assert rows["Pendle PT-sUSDx (Ethereum)"] == pytest.approx(50_000.0 * (1.1335 ** (1 / 365) - 1))
    assert rows[LIMUSD] == pytest.approx(40_000.0 * (1.1026 ** (1 / 365) - 1))
    assert all(r["carry_per_day_usd"] == 0.0 for r in yield_stack_rows(state, 100_000.0, blocked=True, **kw))


def test_doctor_names_the_lots_whose_coin_nobody_prices(tmp_path: Path) -> None:
    now = T0 + MIN_MS
    lots = {"axis": _lot("Pendle PT-sUSDx (Ethereum)", 13.0, 90), "liminal": _lot(LIMUSD, 10.2, None)}
    write_json_atomic(portfolio_store(tmp_path).state, {
        "yield_stack_held_mix": {"axis": 0.9, "liminal": 0.1}, "yield_stack_held_lots": lots,
        "sleeve_allocations_usd": {STACK: 100_000.0},
    })
    write_json_atomic(tmp_path / ISSUER_PRICE_FILE, {"observed_ms": T0, "issuers": {"axis": {"price": 0.999}}})
    (check,) = issuer_peg_checks(tmp_path, now_ms=now)
    assert check["status"] == "OK" and check["evidence"]["unwatched_usd"] == {"liminal": 10_000.0}
    assert check["summary"] == "1 held Yield Stack issuer(s) at their peg; no price watch for liminal $10,000"
    # A PT has a depeg stop, and without a price it does not work.
    write_json_atomic(tmp_path / ISSUER_PRICE_FILE, {"observed_ms": T0, "issuers": {"tori": {"price": 1.0}}})
    (check,) = issuer_peg_checks(tmp_path, now_ms=now)
    assert check["status"] == "WARN" and "axis unconfirmed" in check["summary"]


# --------------------------------------------------------------------------- one feed down


def test_yield_stack_snapshot_is_written_while_boros_is_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hip3, _boros, stack = _fake_snaps(T0, 45.0, 12.0)

    def boros_down(_client: httpx.Client) -> Any:
        raise httpx.ConnectError("Boros does not answer")

    monkeypatch.setattr(frontier.hip3_mod, "run_hip3_builder_scan", lambda _c: hip3)
    monkeypatch.setattr(frontier.boros_mod, "run_boros_fixed_funding_scan", boros_down)
    monkeypatch.setattr(frontier.ys_mod, "run_hyperevm_yield_stack_scan", lambda _c: stack)
    with pytest.raises(httpx.ConnectError):  # the job still reports the failure
        frontier.run_frontier_persistence_tick(data_root=tmp_path, now_ms=T0)
    snap = read_json_safe(tmp_path / "hl_hyperevm_yield_stack/snapshot.json") or {}
    assert snap["inputs"]["observed_at_ms"] == T0
    assert (tmp_path / "hl_hip3_arb/snapshot.json").is_file() and not (tmp_path / "hl_boros/snapshot.json").exists()
