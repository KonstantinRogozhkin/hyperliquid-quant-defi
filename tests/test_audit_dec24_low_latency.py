"""Regressions of the 2026-12-24 fund audit: low-latency paper runner and the market data bus."""

from __future__ import annotations

from typing import Any

import pytest

from hl_quant.apps.low_latency_daemon.shadow_ledger import _sync_paper_adapter_from_snapshot
from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner, LowLatencyRunnerConfig
from hl_quant.data.market_data_bus import BookSnapshot, MarketDataBus, MarketDataSnapshot
from hl_quant.domain.factors import FactorStore
from hl_quant.domain.instruments import InstrumentRegistry
from hl_quant.execution.adapters.paper_l2 import PaperL2QueueAdapter
from hl_quant.execution.core import ExecutionCore
from hl_quant.execution.envelopes import make_hl_status_envelope

COIN = "xyz:NVDA"
T0 = 1_798_000_000_000 + 20 * 60_000


def _snapshot(seq: int, ts_ms: int, *, book_ms: int, trades: list[dict[str, Any]] | None = None) -> MarketDataSnapshot:
    bid, ask = 100.00, 100.06
    book = BookSnapshot(
        coin=COIN, best_bid=bid, best_ask=ask, bid_sz1=1.0, ask_sz1=1.0, bid_usd1=bid, ask_usd1=ask,
        top5_depth_usd=5e4, mid_px=100.03, spread_bps=(ask - bid) / 100.03 * 1e4, imbalance5=0.0, ts_ms=book_ms,
    )
    return MarketDataSnapshot(
        seq=seq, ts_ms=ts_ms, bbo_by_coin={COIN: (bid, ask, book_ms)}, books_by_coin={COIN: book},
        recent_trades_by_coin={COIN: trades or []}, oracle_by_coin={}, funding_by_coin={}, stale_coins=(), ws_connected=True,
        reconnect_count=0, dropped_messages=0,
    )


class _Desk:
    def __init__(self, adapter: PaperL2QueueAdapter) -> None:
        self.adapter, self.registry, self.seq = adapter, InstrumentRegistry(), 0
        core = ExecutionCore(adapter=adapter, registry=self.registry, factor_store=FactorStore(), strategy_id="t", namespace="t")
        config = LowLatencyRunnerConfig(dry_run=False, min_quote_reprice_interval_ms=5_000.0)
        self.runner = LowLatencyExecutionRunner(config=config, execution_core=core, registry=self.registry, mm_coins=[COIN])

    def tick(self, ts_ms: int, *, book_ms: int | None = None, trades: list[dict[str, Any]] | None = None) -> None:
        self.seq += 1
        snap = _snapshot(self.seq, ts_ms, book_ms=book_ms if book_ms is not None else ts_ms, trades=trades)
        _sync_paper_adapter_from_snapshot(self.adapter, snap, self.registry)
        self.runner.on_snapshot(snap, now_ms=ts_ms)


def _trade(px: str, side: str, ts_ms: int, tid: int) -> dict[str, Any]:
    return {"coin": COIN, "px": px, "sz": "5000", "side": side, "time": ts_ms, "tid": tid}


def test_paper_quote_is_not_filled_by_trades_printed_before_it() -> None:
    desk = _Desk(PaperL2QueueAdapter())
    before = [_trade("99.0", "A", T0 + 1_500, 1), _trade("101.0", "B", T0 + 1_600, 2)]
    desk.tick(T0 + 2_000, book_ms=T0, trades=before)
    assert len(desk.adapter.resting_orders) == 2
    desk.tick(T0 + 2_250, book_ms=T0, trades=before)
    assert desk.adapter.fills == []
    desk.tick(T0 + 2_500, book_ms=T0, trades=[*before, _trade("99.0", "A", T0 + 2_300, 3)])
    assert [f["side"] for f in desk.adapter.fills] == ["B"]


def test_paper_maker_fee_follows_the_registry() -> None:
    desk = _Desk(PaperL2QueueAdapter())
    desk.tick(T0)
    desk.tick(T0 + 500, trades=[_trade("99.0", "A", T0 + 300, 1)])
    fill = desk.adapter.fills[0]
    maker_bps = desk.registry.resolve(COIN).maker_fee_bps
    assert maker_bps == pytest.approx(0.30)  # HIP-3 Growth, not the 1.5 bps of HyperCore
    assert float(fill["fee"]) == pytest.approx(float(fill["px"]) * float(fill["sz"]) * maker_bps / 1e4, rel=1e-3)


@pytest.mark.parametrize(("rejects", "orders"), [(False, 2), (True, 6)])
def test_rejected_leg_is_retried_after_the_reprice_interval(rejects: bool, orders: int) -> None:
    class Venue(PaperL2QueueAdapter):
        sent = 0

        def place_alo_order(self, order: Any) -> dict[str, Any]:
            self.sent += 1
            if rejects and order.side == "sell":
                return make_hl_status_envelope(self.mode, order, {"error": "Insufficient margin to place order"})
            return super().place_alo_order(order)

    venue = Venue()
    desk = _Desk(venue)
    for i in range(41):  # ten seconds of 250 ms ticks: 82 orders before the fix
        desk.tick(T0 + 250 * i)
    assert venue.sent == orders


def test_unsubscribed_coin_is_priced_by_all_mids_again() -> None:
    bus = MarketDataBus()
    bus.set_subscribed_coins(["WLD"])
    ctx = {"coin": "WLD", "ctx": {"oraclePx": "1.00", "markPx": "1.00", "funding": "0"}}
    bus.ingest_ws_message({"channel": "activeAssetCtx", "data": ctx}, now_ms=T0)
    bus.drop_coin_book("WLD")
    later = T0 + 6 * 3_600_000
    bus.ingest_ws_message({"channel": "allMids", "data": {"mids": {"WLD": "0.80"}}}, now_ms=later)
    assert bus.snapshot(now_ms=later).oracle_by_coin["WLD"] == pytest.approx(0.80)
