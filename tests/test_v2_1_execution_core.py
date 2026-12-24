"""Unit and integration tests for Architecture v2.1 ExecutionCore & VenueAdapter layer (ADR-001)."""

from __future__ import annotations

from dataclasses import replace
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.execution_core import (
    ExecutionCore,
    IOC_NO_MATCH_ERROR,
    L2TopBook,
    POST_ONLY_CROSS_ERROR,
    PaperL2QueueAdapter,
    TestnetExecutorVenueAdapter,
    VenueAdapter,
    make_hl_status_envelope,
)
from hl_quant.hl_portfolio_netting import SleeveOrderIntent
from hl_quant.hl_testnet_executor import (
    AccountSnapshot,
    AssetSpec,
    HyperliquidTestnetSDKAdapter,
    PlannedOrder,
    RiskLimits,
    TESTNET_API_URL,
    _extract_ioc_filled_sz,
    _is_post_only_cross_rejection,
    _order_record_succeeded,
    _submit_alo_orders,
    cancel_failed_coins,
    cancelled_orders_count,
    extract_hl_order_statuses,
    reconcile_unhedged_leg_imbalance,
)
from hl_quant.instrument_registry import EligibilityPolicy, FactorStore, InstrumentRegistry
from hl_quant.order_ledger import OrderLedger, OrderState, fill_dedup_key, generate_cloid


# --------------------------------------------------------------------------- Helpers & Stubs


def _sample_meta() -> dict[str, AssetSpec]:
    return {
        "BTC": AssetSpec(coin="BTC", sz_decimals=4, max_leverage=20, only_isolated=False),
        "ETH": AssetSpec(coin="ETH", sz_decimals=3, max_leverage=20, only_isolated=False),
        "WLFI": AssetSpec(coin="WLFI", sz_decimals=1, max_leverage=5, only_isolated=False),
    }


def _sample_books(ts_ms: int = 1_750_000_000_000) -> dict[str, L2TopBook]:
    return {
        "BTC": L2TopBook(
            coin="BTC",
            best_bid=100_000.0,
            best_ask=100_010.0,
            bid_usd1=5_000.0,
            ask_usd1=5_000.0,
            top5_depth_usd=50_000.0,
            ts_ms=ts_ms,
            impact_eta=0.5,
            impact_coeff_bps=15.0,
        ),
        "ETH": L2TopBook(
            coin="ETH",
            best_bid=2_500.0,
            best_ask=2_500.5,
            bid_usd1=4_000.0,
            ask_usd1=4_000.0,
            top5_depth_usd=40_000.0,
            ts_ms=ts_ms,
            impact_eta=0.5,
            impact_coeff_bps=15.0,
        ),
        "WLFI": L2TopBook(
            coin="WLFI",
            best_bid=0.2000,
            best_ask=0.2002,
            bid_usd1=500.0,
            ask_usd1=500.0,
            top5_depth_usd=2_000.0,
            ts_ms=ts_ms,
            impact_eta=0.5,
            impact_coeff_bps=25.0,
        ),
    }


def _sample_registry() -> InstrumentRegistry:
    reg = InstrumentRegistry(
        default_policy=EligibilityPolicy(
            min_oi_usd=10_000_000.0,
            min_day_vol_usd=10_000_000.0,
            max_impact_spread_bps=12.0,
            require_impact_spread=True,
        )
    )
    reg.ingest_hypercore_ctxs(
        {
            "BTC": {"mark_px": 100_005.0, "oi_usd": 500_000_000.0, "day_vol_usd": 900_000_000.0, "impact_spread_bps": 1.2},
            "ETH": {"mark_px": 2_500.25, "oi_usd": 300_000_000.0, "day_vol_usd": 600_000_000.0, "impact_spread_bps": 2.0},
            "WLFI": {"mark_px": 0.2001, "oi_usd": 1_500_000.0, "day_vol_usd": 800_000.0, "impact_spread_bps": None},
        }
    )
    return reg


class _FakeInnerTestnetAdapter:
    """In-memory fake matching HyperliquidTestnetSDKAdapter surface for unit tests."""

    def __init__(
        self,
        *,
        api_url: str = TESTNET_API_URL,
        is_agent_wallet: bool = True,
        exchange_base_url: str | None = TESTNET_API_URL,
    ) -> None:
        self.api_url = api_url
        self.is_agent_wallet = is_agent_wallet
        if exchange_base_url is not None:
            self._exchange = type("_FakeExch", (), {"base_url": exchange_base_url})()
        self.placed_alo: list[PlannedOrder] = []
        self.placed_ioc: list[PlannedOrder] = []
        self.modified: list[tuple[int, PlannedOrder]] = []
        self.cancelled: list[dict[str, Any]] = []
        self.leverage_calls: list[tuple[str, int, bool]] = []
        self._oid = 500
        self.reject_next_error: str | None = None

    def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]:
        self.placed_alo.append(order)
        if self.reject_next_error:
            err = self.reject_next_error
            self.reject_next_error = None
            return make_hl_status_envelope("testnet_live", order, {"error": err})
        self._oid += 1
        return make_hl_status_envelope("testnet_live", order, {"resting": {"oid": self._oid}})

    def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]:
        if any(str(o.tif) != "Alo" for o in orders):
            raise ValueError("place_bulk_alo_orders requires pure ALO")
        return [self.place_alo_order(o) for o in orders]

    def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for old_oid, order in modifications:
            self.modified.append((old_oid, order))
            self._oid += 1
            env = make_hl_status_envelope("testnet_live", order, {"resting": {"oid": self._oid}})
            env["prev_oid"] = old_oid
            out.append(env)
        return out

    def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]:
        self.placed_ioc.append(order)
        self._oid += 1
        return make_hl_status_envelope(
            "testnet_live",
            replace(order, tif="Ioc"),
            {"filled": {"totalSz": f"{order.sz}", "avgPx": f"{order.limit_px}", "oid": self._oid}},
        )

    def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
        self.cancelled.extend(open_orders)
        reqs = [{"coin": o.get("coin"), "oid": o.get("oid")} for o in open_orders]
        return [
            {
                "mode": "testnet_live",
                "fast": bool(fast),
                "bulk_count": len(reqs),
                "requests": reqs,
                "response": {"status": "ok", "response": {"data": {"statuses": ["success"] * len(reqs)}}},
            }
        ]

    def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
        self.leverage_calls.append((coin, int(leverage), bool(is_cross)))
        return {"mode": "testnet_live", "status": "ok", "coin": coin, "leverage": leverage, "is_cross": is_cross}


# --------------------------------------------------------------------------- 1. Surgical Hook in hl_testnet_executor


def test_planned_order_cloid_backward_compatible_to_dict() -> None:
    o_plain = PlannedOrder(coin="BTC", side="buy", limit_px=100_000.0, sz=0.01, notional_usd=1000.0)
    d_plain = o_plain.to_dict()
    assert "cloid" not in d_plain
    assert d_plain["coin"] == "BTC"

    cid = generate_cloid("hl_v21", "strat", "BTC", "buy", 7)
    o_cloid = replace(o_plain, cloid=cid)
    d_cloid = o_cloid.to_dict()
    assert d_cloid["cloid"] == cid


def test_sdk_adapter_cloid_pass_and_typeerror_fallback() -> None:
    cid = generate_cloid("hl_v21", "strat", "BTC", "buy", 11)
    order_alo = PlannedOrder(coin="BTC", side="buy", limit_px=100_000.0, sz=0.01, notional_usd=1000.0, tif="Alo", cloid=cid)
    order_ioc = PlannedOrder(coin="BTC", side="sell", limit_px=99_900.0, sz=0.01, notional_usd=999.0, tif="Ioc", cloid=cid)

    # Modern SDK accepting cloid= kwarg and bulk req["cloid"]
    calls: list[dict[str, Any]] = []
    bulk_calls: list[list[dict[str, Any]]] = []

    class _ModernExch:
        base_url = TESTNET_API_URL

        def order(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 1}}]}}}

        def bulk_orders(self, reqs: list[dict[str, Any]]) -> dict[str, Any]:
            bulk_calls.append(reqs)
            return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": i + 1}} for i in range(len(reqs))]}}}

    adapter = HyperliquidTestnetSDKAdapter.__new__(HyperliquidTestnetSDKAdapter)
    adapter.api_url = TESTNET_API_URL
    adapter.is_agent_wallet = True
    adapter._exchange = _ModernExch()

    adapter.place_alo_order(order_alo)
    adapter.place_ioc_order(order_ioc)
    assert len(calls) == 2
    assert calls[0]["cloid"] is not None
    assert str(calls[0]["cloid"]).lower() == cid.lower()
    assert calls[1]["cloid"] is not None

    # Bulk ALO passes cloid in req dict and keeps pure-ALO guard intact
    order_alo_2 = replace(order_alo, coin="ETH", cloid=generate_cloid("hl_v21", "strat", "ETH", "sell", 11))
    adapter.place_bulk_alo_orders([order_alo, order_alo_2])
    assert len(bulk_calls) == 1
    assert "cloid" in bulk_calls[0][0] and "cloid" in bulk_calls[0][1]

    with pytest.raises(ValueError, match="pure ALO"):
        adapter.place_bulk_alo_orders([order_alo, order_ioc])

    # Legacy mock raising TypeError on cloid= falls back gracefully
    legacy_calls: list[dict[str, Any]] = []

    class _LegacyExch:
        base_url = TESTNET_API_URL

        def order(self, *, name: str, is_buy: bool, sz: float, limit_px: float, order_type: dict[str, Any], reduce_only: bool) -> dict[str, Any]:
            legacy_calls.append({"name": name, "is_buy": is_buy, "sz": sz, "limit_px": limit_px, "tif": order_type["limit"]["tif"], "reduce_only": reduce_only})
            return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 9}}]}}}

    adapter._exchange = _LegacyExch()
    rec_alo = adapter.place_alo_order(order_alo)
    rec_ioc = adapter.place_ioc_order(order_ioc)
    assert _order_record_succeeded(rec_alo)
    assert _order_record_succeeded(rec_ioc)
    assert len(legacy_calls) == 2


# --------------------------------------------------------------------------- 2. VenueAdapter Protocol & Canonical Envelope


def test_venue_adapter_protocol_and_canonical_envelope() -> None:
    paper = PaperL2QueueAdapter(meta=_sample_meta(), books=_sample_books())
    testnet = TestnetExecutorVenueAdapter(_FakeInnerTestnetAdapter())

    assert isinstance(paper, VenueAdapter)
    assert isinstance(testnet, VenueAdapter)
    assert paper.mode == "paper_l2" and paper.is_agent_wallet is None
    assert testnet.mode == "testnet_live" and testnet.is_agent_wallet is True

    order = PlannedOrder(coin="BTC", side="buy", limit_px=100_000.0, sz=0.01, notional_usd=1000.0)
    env_rest = make_hl_status_envelope("paper_l2", order, {"resting": {"oid": 42}})
    env_fill = make_hl_status_envelope("paper_l2", order, {"filled": {"totalSz": "0.01", "avgPx": "100000", "oid": 42}})
    env_err = make_hl_status_envelope("paper_l2", order, {"error": POST_ONLY_CROSS_ERROR})

    statuses, err = extract_hl_order_statuses(env_rest["response"])
    assert err is None and statuses == [{"resting": {"oid": 42}}]
    assert _order_record_succeeded(env_rest) is True
    assert _order_record_succeeded(env_fill) is True
    assert _order_record_succeeded(env_err) is False
    assert _is_post_only_cross_rejection(env_err) is True
    assert _extract_ioc_filled_sz(env_fill) == (0.01, True)
    assert _extract_ioc_filled_sz(env_err) == (0.0, True)


# --------------------------------------------------------------------------- 3. PaperL2QueueAdapter


def test_paper_l2_post_only_cross_and_one_tick_passive_retry(tmp_path: Path) -> None:
    ledger = OrderLedger(tmp_path / "paper.sqlite3")
    paper = PaperL2QueueAdapter(meta=_sample_meta(), books=_sample_books(), ledger=ledger)

    # Buy crossing ask (100_010.0) is rejected with exact Hyperliquid post-only error
    crossing_buy = PlannedOrder(coin="BTC", side="buy", limit_px=100_010.0, sz=0.05, notional_usd=5000.5, tif="Alo")
    resp = paper.place_alo_order(crossing_buy)
    assert not _order_record_succeeded(resp)
    assert _is_post_only_cross_rejection(resp)
    assert len(paper.resting_orders) == 0

    # Pure-ALO batch guard rejects mixed IOC
    mixed_ioc = PlannedOrder(coin="BTC", side="buy", limit_px=100_010.0, sz=0.05, notional_usd=5000.5, tif="Ioc")
    with pytest.raises(ValueError, match="pure ALO"):
        paper.place_bulk_alo_orders([crossing_buy, mixed_ioc])

    # _submit_alo_orders 1-tick passive retry steps crossing buy down 1 tick -> accepted & resting!
    retry_resps = _submit_alo_orders(paper, [crossing_buy], meta=_sample_meta(), retry_post_only_cross=True)
    assert len(retry_resps) == 1
    assert _order_record_succeeded(retry_resps[0])
    assert len(paper.resting_orders) == 1
    resting = next(iter(paper.resting_orders.values()))
    assert resting.limit_px < 100_010.0

    # OrderLedger has the open resting order tracked
    open_recs = ledger.get_open_orders(venue="paper_l2")
    assert len(open_recs) == 1
    assert open_recs[0].state == OrderState.OPEN
    ledger.close()


def test_paper_l2_queue_depletion_partial_fill_and_trade_through(tmp_path: Path) -> None:
    ts0 = 1_750_000_000_000
    ledger = OrderLedger(tmp_path / "queue.sqlite3")
    paper = PaperL2QueueAdapter(
        initial_equity_usd=100_000.0,
        maker_fee_bps=1.5,
        meta=_sample_meta(),
        books=_sample_books(ts0),
        ledger=ledger,
    )

    # Place buy ALO at best_bid (100_000.0) for 0.10 BTC ($10,000), queue_ahead_usd = bid_usd1 = $5,000
    cloid = generate_cloid("hl_v21", "paper_core", "BTC", "buy", "c1")
    ord_buy = PlannedOrder(coin="BTC", side="buy", limit_px=100_000.0, sz=0.10, notional_usd=10_000.0, cloid=cloid)
    res = paper.place_alo_order(ord_buy)
    assert _order_record_succeeded(res)
    oid = res["response"]["response"]["data"]["statuses"][0]["resting"]["oid"]

    # 1. Print of $3,000 sell aggressor at 100_000 -> drains queue from $5,000 to $2,000, ZERO fill
    f1 = paper.advance_trades("BTC", [{"px": 100_000.0, "sz": 0.03, "side": "A", "time": ts0 + 100}])
    assert f1 == []
    assert paper.resting_orders[oid].queue_ahead_usd == pytest.approx(2_000.0)
    assert paper.positions.get("BTC", 0.0) == 0.0

    # 2. Same-side buyer print at 100_000 does NOT hit our resting bid
    f2 = paper.advance_trades("BTC", [{"px": 100_000.0, "sz": 0.10, "side": "B", "time": ts0 + 200}])
    assert f2 == []

    # 3. Print of $6,000 sell aggressor at 100_000 -> drains remaining $2,000 queue, fills $4,000 (0.04 BTC partial!)
    f3 = paper.advance_trades("BTC", [{"px": 100_000.0, "sz": 0.06, "side": "A", "time": ts0 + 300}])
    assert len(f3) == 1
    assert float(f3[0]["sz"]) == pytest.approx(0.04)
    assert float(f3[0]["px"]) == pytest.approx(100_000.0)
    assert fill_dedup_key(f3[0]).startswith("tid:")
    assert paper.positions["BTC"] == pytest.approx(0.04)
    assert paper.resting_orders[oid].remaining_sz == pytest.approx(0.06)
    rec_mid = ledger.get_order(cloid)
    assert rec_mid is not None and rec_mid.state == OrderState.PARTIALLY_FILLED
    assert rec_mid.filled_sz == pytest.approx(0.04)

    # 4. Trade-through strictly below our bid (99_990.0) fills remaining 0.06 BTC immediately at 100_000.0
    f4 = paper.advance_trades("BTC", [{"px": 99_990.0, "sz": 0.001, "side": "A", "time": ts0 + 400}])
    assert len(f4) == 1
    assert float(f4[0]["sz"]) == pytest.approx(0.06)
    assert oid not in paper.resting_orders
    assert paper.positions["BTC"] == pytest.approx(0.10)
    # Maker fees deducted: 1.5 bps on $10,000 = $1.50
    assert paper.fees_paid_usd == pytest.approx(1.50)
    assert paper.cash_usd == pytest.approx(100_000.0 - 1.50)

    rec_done = ledger.get_order(cloid)
    assert rec_done is not None and rec_done.state == OrderState.FILLED
    assert rec_done.filled_sz == pytest.approx(0.10)
    assert ledger.get_net_positions(venue="paper_l2")["BTC"] == pytest.approx(0.10)
    ledger.close()


def test_paper_l2_ioc_concave_impact_and_collar_partial_fill(tmp_path: Path) -> None:
    ts0 = 1_750_000_000_000
    ledger = OrderLedger(tmp_path / "ioc.sqlite3")
    books = {
        "ETH": L2TopBook(
            coin="ETH",
            best_bid=2_500.0,
            best_ask=2_500.0,
            bid_usd1=5_000.0,
            ask_usd1=5_000.0,
            top5_depth_usd=20_000.0,
            ts_ms=ts0,
            impact_eta=0.5,
            impact_coeff_bps=20.0,
        )
    }
    paper = PaperL2QueueAdapter(
        initial_equity_usd=100_000.0,
        taker_fee_bps=4.5,
        meta=_sample_meta(),
        books=books,
        ledger=ledger,
    )

    # 1. Touch worse than collar -> 0 fill
    o_miss = PlannedOrder(coin="ETH", side="buy", limit_px=2_499.0, sz=2.0, notional_usd=4_998.0, tif="Ioc")
    r_miss = paper.place_ioc_order(o_miss)
    assert not _order_record_succeeded(r_miss)
    assert _extract_ioc_filled_sz(r_miss) == (0.0, True)
    assert IOC_NO_MATCH_ERROR in json.dumps(r_miss)

    # 2. Touch inside collar, full-size impact exceeds collar -> exact partial fill inside collar!
    # Full order: 8 ETH ($20,000) => impact = 20 * (20000/20000)^0.5 = 20 bps => 2505.0
    # Collar at 10 bps => 2502.5 => max_fill_usd = 20000 * (10/20)^2 = $5,000 => 2.0 ETH partial!
    cloid_part = generate_cloid("hl_v21", "paper_core", "ETH", "buy", "ioc_part")
    o_part = PlannedOrder(coin="ETH", side="buy", limit_px=2_502.5, sz=8.0, notional_usd=20_020.0, tif="Ioc", cloid=cloid_part)
    r_part = paper.place_ioc_order(o_part)
    assert _order_record_succeeded(r_part)
    filled_sz, has_st = _extract_ioc_filled_sz(r_part)
    assert has_st is True
    assert filled_sz == pytest.approx(2.0)
    avg_px = float(r_part["response"]["response"]["data"]["statuses"][0]["filled"]["avgPx"])
    assert 2_500.0 < avg_px <= 2_502.5 + 1e-9
    assert paper.positions["ETH"] == pytest.approx(2.0)
    # Partial IOC remainder was cancelled in ledger (not stranded open)
    rec = ledger.get_order(cloid_part)
    assert rec is not None and rec.state == OrderState.CANCELLED and rec.filled_sz == pytest.approx(2.0)
    assert ledger.get_open_orders(venue="paper_l2") == []

    # 3. Full IOC sell within wide collar closes position cleanly
    o_close = PlannedOrder(coin="ETH", side="sell", limit_px=2_450.0, sz=2.0, notional_usd=4_900.0, tif="Ioc", reduce_only=True)
    r_close = paper.place_ioc_order(o_close)
    assert _order_record_succeeded(r_close)
    assert _extract_ioc_filled_sz(r_close)[0] == pytest.approx(2.0)
    assert "ETH" not in paper.positions
    assert paper.fees_paid_usd > 0.0
    ledger.close()


def test_paper_l2_modify_cancel_and_reconcile_unhedged_leg(tmp_path: Path) -> None:
    ts0 = 1_750_000_000_000
    ledger = OrderLedger(tmp_path / "mod.sqlite3")
    paper = PaperL2QueueAdapter(meta=_sample_meta(), books=_sample_books(ts0), ledger=ledger)

    # Place -> modify -> cancel
    o1 = PlannedOrder(coin="BTC", side="buy", limit_px=99_990.0, sz=0.05, notional_usd=4_999.5)
    r1 = paper.place_alo_order(o1)
    oid1 = r1["response"]["response"]["data"]["statuses"][0]["resting"]["oid"]

    o2 = PlannedOrder(coin="BTC", side="buy", limit_px=100_000.0, sz=0.06, notional_usd=6_000.0)
    mods = paper.modify_bulk_alo_orders([(oid1, o2)])
    assert len(mods) == 1 and _order_record_succeeded(mods[0])
    oid2 = mods[0]["response"]["response"]["data"]["statuses"][0]["resting"]["oid"]
    assert oid1 not in paper.resting_orders and oid2 in paper.resting_orders
    assert paper.resting_orders[oid2].queue_ahead_usd == pytest.approx(5_000.0)

    acct = paper.fetch_account(ts_ms=ts0)
    assert len(acct.open_orders) == 1 and acct.open_orders[0]["oid"] == oid2
    cancels = paper.cancel_all_open_orders(acct.open_orders, fast=True)
    assert cancelled_orders_count(cancels) == 1
    assert cancel_failed_coins(cancels, acct.open_orders) == set()
    assert len(paper.resting_orders) == 0
    assert ledger.get_open_orders(venue="paper_l2") == []

    # Open an unhedged long BTC leg and verify reconcile_unhedged_leg_imbalance runs natively on PaperL2QueueAdapter
    paper.place_ioc_order(
        PlannedOrder(coin="BTC", side="buy", limit_px=101_000.0, sz=0.05, notional_usd=5_050.0, tif="Ioc")
    )
    assert paper.positions["BTC"] == pytest.approx(0.05)

    recon = reconcile_unhedged_leg_imbalance(
        paper,
        _sample_meta(),
        {"BTC": 0.05, "ETH": -0.05},
        fetch_account_fn=lambda: paper.fetch_account(ts_ms=ts0),
        fetch_bbo_fn=paper.fetch_bbo,
        limits=RiskLimits(max_entry_oracle_dev_pct=1.0, ioc_chase_slippage_bps=10.0, max_ioc_slippage_bps=25.0),
        leg_chase_timeout_s=0.0,
        max_unhedged_leg_usd=25.0,
        initial_bbo=paper.fetch_bbo(["BTC", "ETH"]),
        sleep_fn=lambda _s: None,
    )
    assert recon["status"] in {"hedged", "chased_ioc", "unwound", "reconciled"}
    # Either ETH short leg was chased or BTC was unwound so net imbalance dropped near zero
    acct_after = paper.fetch_account(ts_ms=ts0)
    net_usd = sum(acct_after.position_notional_usd.values())
    assert abs(net_usd) < 250.0
    ledger.close()


# --------------------------------------------------------------------------- 4. TestnetExecutorVenueAdapter Security & Ledger


def test_testnet_venue_adapter_hard_pin_and_no_base_url_param() -> None:
    sig = inspect.signature(TestnetExecutorVenueAdapter.__init__)
    assert "base_url" not in sig.parameters

    # Rejects inner adapter pointing to mainnet
    bad_inner = _FakeInnerTestnetAdapter(api_url="https://api.hyperliquid.xyz")
    with pytest.raises(ValueError, match="hard-pinned"):
        TestnetExecutorVenueAdapter(bad_inner)

    # Rejects inner._exchange.base_url pointing to mainnet
    bad_exch_inner = _FakeInnerTestnetAdapter(api_url=TESTNET_API_URL, exchange_base_url="https://api.hyperliquid.xyz")
    with pytest.raises(ValueError, match="hard-pinned"):
        TestnetExecutorVenueAdapter(bad_exch_inner)


def test_testnet_venue_adapter_dual_writes_ledger_and_enforces_pure_alo(tmp_path: Path) -> None:
    ledger = OrderLedger(tmp_path / "testnet.sqlite3")
    inner = _FakeInnerTestnetAdapter()
    adapter = TestnetExecutorVenueAdapter(inner, ledger=ledger, strategy_id="xs_testnet")

    # Pure ALO batch guard
    o_alo = PlannedOrder(coin="BTC", side="buy", limit_px=100_000.0, sz=0.01, notional_usd=1000.0, tif="Alo")
    o_ioc = PlannedOrder(coin="ETH", side="sell", limit_px=2_490.0, sz=0.4, notional_usd=996.0, tif="Ioc")
    with pytest.raises(ValueError, match="pure ALO"):
        adapter.place_bulk_alo_orders([o_alo, o_ioc])
    assert len(inner.placed_alo) == 0

    # Place ALO -> deterministic cloid assigned & ORDER_SUBMITTED + ORDER_ACK_RESTING recorded
    rec_alo = adapter.place_alo_order(o_alo)
    assert _order_record_succeeded(rec_alo)
    assigned_cloid = inner.placed_alo[0].cloid
    assert assigned_cloid is not None and assigned_cloid.startswith("0x") and len(assigned_cloid) == 34
    ord_rec = ledger.get_order(assigned_cloid)
    assert ord_rec is not None and ord_rec.state == OrderState.OPEN and ord_rec.oid is not None

    # Cancel -> ORDER_CANCELLED recorded
    adapter.cancel_all_open_orders([{"coin": "BTC", "oid": ord_rec.oid, "cloid": assigned_cloid}], fast=True)
    ord_rec_c = ledger.get_order(assigned_cloid)
    assert ord_rec_c is not None and ord_rec_c.state == OrderState.CANCELLED

    # Place IOC -> filled recorded
    rec_ioc = adapter.place_ioc_order(o_ioc)
    assert _order_record_succeeded(rec_ioc)
    ioc_cloid = inner.placed_ioc[0].cloid
    assert ioc_cloid is not None
    ioc_rec = ledger.get_order(ioc_cloid)
    assert ioc_rec is not None and ioc_rec.state == OrderState.FILLED and ioc_rec.filled_sz == pytest.approx(0.4)

    # Rejected order -> ORDER_REJECTED recorded
    inner.reject_next_error = POST_ONLY_CROSS_ERROR
    rec_rej = adapter.place_alo_order(o_alo)
    assert not _order_record_succeeded(rec_rej)
    rej_cloid = inner.placed_alo[-1].cloid
    assert rej_cloid is not None
    rej_rec = ledger.get_order(rej_cloid)
    assert rej_rec is not None and rej_rec.state == OrderState.REJECTED
    ledger.close()


# --------------------------------------------------------------------------- 5. ExecutionCore Unified Pipeline


def test_execution_core_refuses_unknown_or_mainnet_venue() -> None:
    class _MainnetFake:
        mode = "mainnet_live"
        is_agent_wallet = True
        api_url = "https://api.hyperliquid.xyz"

        def place_alo_order(self, order: PlannedOrder) -> dict[str, Any]:
            return {}

        def place_bulk_alo_orders(self, orders: list[PlannedOrder]) -> list[dict[str, Any]]:
            return []

        def modify_bulk_alo_orders(self, modifications: list[tuple[int, PlannedOrder]]) -> list[dict[str, Any]]:
            return []

        def place_ioc_order(self, order: PlannedOrder) -> dict[str, Any]:
            return {}

        def cancel_all_open_orders(self, open_orders: list[dict[str, Any]], *, fast: bool = False) -> list[dict[str, Any]]:
            return []

        def set_leverage(self, coin: str, leverage: int, *, is_cross: bool) -> dict[str, Any]:
            return {}

    with pytest.raises(ValueError, match="unsupported venue mode"):
        ExecutionCore(adapter=_MainnetFake())  # type: ignore[arg-type]

    # Even if mode claims testnet_live, non-TESTNET_API_URL is refused fail-closed
    class _SpoofedTestnet(_MainnetFake):
        mode = "testnet_live"

    with pytest.raises(ValueError, match="hard-pinned"):
        ExecutionCore(adapter=_SpoofedTestnet())  # type: ignore[arg-type]


def test_execution_core_registry_parity_blocks_wlfi_across_paper_and_testnet(tmp_path: Path) -> None:
    ts0 = 1_750_000_000_000
    meta = _sample_meta()
    books = _sample_books(ts0)
    registry = _sample_registry()
    bbo = {c: (b.best_bid, b.best_ask, ts0) for c, b in books.items()}
    targets = {"BTC": 0.15, "ETH": -0.15, "WLFI": 0.10}

    # Paper execution core
    paper_ledger = OrderLedger(tmp_path / "paper_parity.sqlite3")
    paper_adapter = PaperL2QueueAdapter(initial_equity_usd=100_000.0, meta=meta, books=books, ledger=paper_ledger)
    paper_core = ExecutionCore(adapter=paper_adapter, registry=registry, ledger=paper_ledger, strategy_id="xs_alpha")
    paper_summary_path = tmp_path / "paper_ledger_summary.json"

    res_paper = paper_core.execute_rebalance(
        account=paper_adapter.fetch_account(ts_ms=ts0),
        target_weights=targets,
        meta=meta,
        bbo=bbo,
        limits=RiskLimits(),
        cycle_id="cycle_1",
        now_ms=ts0,
        summary_json_path=paper_summary_path,
    )

    # Testnet execution core
    tn_ledger = OrderLedger(tmp_path / "testnet_parity.sqlite3")
    tn_inner = _FakeInnerTestnetAdapter()
    tn_adapter = TestnetExecutorVenueAdapter(tn_inner, ledger=tn_ledger, strategy_id="xs_alpha")
    tn_core = ExecutionCore(adapter=tn_adapter, registry=registry, ledger=tn_ledger, strategy_id="xs_alpha")
    tn_acct = AccountSnapshot(
        equity_usd=100_000.0,
        free_margin_usd=100_000.0,
        positions_sz={},
        open_orders=[],
        observed_at_ms=ts0,
    )

    res_testnet = tn_core.execute_rebalance(
        account=tn_acct,
        target_weights=targets,
        meta=meta,
        bbo=bbo,
        limits=RiskLimits(),
        cycle_id="cycle_1",
        now_ms=ts0,
    )

    # Both paper and testnet rejected WLFI identically and placed identical eligible coins
    assert "WLFI" in res_paper["execution_core"]["registry_rejected"]
    assert res_paper["execution_core"]["registry_rejected"] == res_testnet["execution_core"]["registry_rejected"]
    # WLFI fails an entry threshold (OI): its target stays visible to EXEC-10, but no order is planned for it.
    for res in (res_paper, res_testnet):
        assert "WLFI" in res["entry_blocked_coins"]
        assert {o["order"]["coin"] for o in res["orders"]} == {"BTC", "ETH"}
    assert "surveillance_meta" in res_paper and "surveillance_meta" in res_testnet

    # Deterministic cloids match 1:1 between paper and testnet for the same cycle_id!
    paper_cloids = sorted(rec.cloid for rec in paper_ledger.get_open_orders(venue="paper_l2"))
    tn_cloids = sorted(rec.cloid for rec in tn_ledger.get_open_orders(venue="testnet_live"))
    assert len(paper_cloids) > 0 and paper_cloids == tn_cloids

    # Atomic read-only summary JSON was exported
    assert paper_summary_path.is_file()
    summary_doc = json.loads(paper_summary_path.read_text(encoding="utf-8"))
    assert summary_doc["open_orders_count"] == len(paper_cloids)

    # An entry threshold never zeroes a held coin; only a blacklisted / delisted one is unwound
    filtered_open, rej_open = paper_core.filter_targets_by_registry(targets, open_position_coins={"WLFI"}, ts_ms=ts0)
    assert filtered_open["WLFI"] == targets["WLFI"]
    assert "WLFI" in rej_open
    paper_core.eligibility_policy = EligibilityPolicy(blacklist=frozenset({"WLFI"}))
    filtered_bl, rej_bl = paper_core.filter_targets_by_registry(targets, open_position_coins={"WLFI"}, ts_ms=ts0)
    assert filtered_bl["WLFI"] == 0.0 and rej_bl["WLFI"] == "blacklisted"

    paper_ledger.close()
    tn_ledger.close()


def test_execution_core_boot_reconciliation_fail_closed_gate(tmp_path: Path) -> None:
    ts0 = 1_750_000_000_000
    meta = _sample_meta()
    books = _sample_books(ts0)
    bbo = {c: (b.best_bid, b.best_ask, ts0) for c, b in books.items()}

    ledger = OrderLedger(tmp_path / "boot_gate.sqlite3")
    paper = PaperL2QueueAdapter(initial_equity_usd=100_000.0, meta=meta, books=books, ledger=ledger)
    core = ExecutionCore(adapter=paper, registry=_sample_registry(), ledger=ledger, strategy_id="xs_boot")

    # Simulate an untracked exchange order on boot -> fail-closed halt!
    report = core.reconcile_on_boot(
        exchange_open_orders=[{"coin": "BTC", "oid": 99999, "side": "B", "limitPx": "99000", "sz": "0.1"}],
        exchange_positions={},
        now_ms=ts0,
    )
    assert report.ok is False
    assert core.boot_reconciled is True
    assert core.boot_halted is True

    # New entries must be completely blocked while boot_halted=True
    res_blocked = core.execute_rebalance(
        account=paper.fetch_account(ts_ms=ts0),
        target_weights={"BTC": 0.15, "ETH": -0.15},
        meta=meta,
        bbo=bbo,
        limits=RiskLimits(),
        cycle_id="boot_blocked",
        now_ms=ts0,
    )
    assert res_blocked["boot_reconciliation_halted"] is True
    assert res_blocked["execution_core"]["boot_halted"] is True
    assert res_blocked["orders"] == []
    assert len(paper.resting_orders) == 0

    # Existing held position CAN still be de-risked (reduce-only) while new ETH entry stays blocked
    acct_with_btc = AccountSnapshot(
        equity_usd=100_000.0,
        free_margin_usd=95_000.0,
        positions_sz={"BTC": 0.10},
        position_notional_usd={"BTC": 10_000.0},
        open_orders=[],
        observed_at_ms=ts0,
    )
    res_derisk = core.execute_rebalance(
        account=acct_with_btc,
        target_weights={"BTC": 0.0, "ETH": -0.15},
        meta=meta,
        bbo=bbo,
        limits=RiskLimits(),
        cycle_id="boot_derisk",
        now_ms=ts0,
    )
    assert res_derisk["boot_reconciliation_halted"] is True
    assert len(res_derisk["orders"]) > 0
    assert all(o["order"]["coin"] == "BTC" and o["order"]["reduce_only"] is True for o in res_derisk["orders"])

    # Clean boot reconciliation clears boot_halted
    ledger_clean = OrderLedger(tmp_path / "boot_clean.sqlite3")
    paper_clean = PaperL2QueueAdapter(initial_equity_usd=100_000.0, meta=meta, books=books, ledger=ledger_clean)
    core_clean = ExecutionCore(adapter=paper_clean, registry=_sample_registry(), ledger=ledger_clean)
    clean_rep = core_clean.reconcile_on_boot(exchange_open_orders=[], exchange_positions={}, now_ms=ts0)
    assert clean_rep.ok is True and core_clean.boot_halted is False

    ledger.close()
    ledger_clean.close()


def test_execution_core_cloids_factor_store_and_netting() -> None:
    fs = FactorStore()
    fs.update("BTC", ts_ms=1_750_000_000_000, rolling_beta_btc=1.0, sigma_1s_bps=4.2, top5_depth_usd=250_000.0)
    paper = PaperL2QueueAdapter(meta=_sample_meta(), books=_sample_books())
    core = ExecutionCore(adapter=paper, factor_store=fs, strategy_id="meta", namespace="hl_v21")

    snap = core.get_factor("BTC")
    assert snap is not None and snap.sigma_1s_bps == pytest.approx(4.2)

    o1 = PlannedOrder(coin="BTC", side="buy", limit_px=100_000.0, sz=0.05, notional_usd=5000.0, child_index=0)
    o2 = PlannedOrder(coin="BTC", side="buy", limit_px=99_990.0, sz=0.05, notional_usd=4999.5, child_index=1)
    stamped_a = core.attach_deterministic_cloids([o1, o2], cycle_id=42)
    stamped_b = core.attach_deterministic_cloids([o1, o2], cycle_id=42)
    assert [o.cloid for o in stamped_a] == [o.cloid for o in stamped_b]
    assert stamped_a[0].cloid != stamped_a[1].cloid
    assert stamped_a[0].cloid == generate_cloid("hl_v21", "meta", "BTC", "buy", 42, leg_index=0)

    # Pre-trade netting helper delegates cleanly to hl_portfolio_netting
    net_res = core.net_sleeve_intents(
        [
            SleeveOrderIntent("i1", "carry", "hypercore", "ETH", -10_000.0, 0.0, -10_000.0),
            SleeveOrderIntent("i2", "cta", "hypercore", "ETH", 4_000.0, 0.0, 4_000.0),
        ],
        mid_prices={"ETH": 2_500.0},
        external_fee_bps=2.5,
        batch_id="b1",
    )
    assert net_res["internal_matched_one_way_usd"] == pytest.approx(4_000.0)
    assert net_res["external_net_volume_usd"] == pytest.approx(6_000.0)
