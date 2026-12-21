"""Receipts are only observable from their next bar. Missing data is never an observed zero."""

import pytest

from hl_quant.data.flow_capture import FlowBars, URLS


def sample():
    bars = FlowBars({"BTC": 0.01})
    for venue in URLS:
        bars.ingest(venue, 59_000, {})
    return bars


def test_capture_respects_receipt_clock_and_deduplicates_without_persisting_ids():
    bars = sample()
    trade = {"coin": "BTC", "time": 64_900, "tid": 5, "px": "100", "sz": "2", "side": "B"}
    for ts in (65_010, 65_015):
        bars.ingest("HL", ts, {"channel": "trades", "data": [trade, dict(trade, tid=4, time=58_000)]})
    bars.ingest(
        "OKX",
        65_100,
        {
            "arg": {"channel": "trades"},
            "data": [
                {"instId": "BTC-USDT-SWAP", "tradeId": "12", "ts": "65000", "px": "100", "sz": "5", "side": "sell"}
            ],
        },
    )
    bars.ingest(
        "BYBIT",
        65_200,
        {
            "topic": "publicTrade.BTCUSDT",
            "data": [{"s": "BTCUSDT", "i": "abc", "T": 65_100, "p": "101", "v": "2", "S": "Buy"}],
        },
    )
    assert bars.frames()[0].empty
    for venue in URLS:
        bars.ingest(venue, 70_000, {})
    flow, _ = bars.frames()
    assert set(flow.ts_ms) == {70_000}
    assert flow.set_index("venue").buy_usd.to_dict() == {"HL": 200.0, "BYBIT": 202.0, "OKX": 0.0}
    assert flow.set_index("venue").sell_usd.to_dict()["OKX"] == 5.0
    assert set(flow) == {"ts_ms", "coin", "venue", "close", "buy_usd", "sell_usd"}


def test_oi_needs_ack_and_close_and_liquidations_are_forced_order_side():
    bars = sample()
    bars.ingest("BYBIT", 59_001, {"op": "subscribe", "success": True})
    for minute in [120_000, 180_000]:
        bars.ingest(
            "BYBIT",
            minute - 1000,
            {"topic": "tickers.BTCUSDT", "ts": minute - 1100, "data": {"symbol": "BTCUSDT", "openInterest": "600"}},
        )
        bars.ingest(
            "HL",
            minute - 500,
            {
                "channel": "trades",
                "data": [{"coin": "BTC", "time": minute - 600, "tid": minute, "px": "98", "sz": "1", "side": "A"}],
            },
        )
    bars.ingest(
        "BYBIT",
        179_900,
        {
            "topic": "allLiquidation.BTCUSDT",
            "data": [
                {"s": "BTCUSDT", "p": "101", "v": "3", "S": "Sell"},
                {"s": "BTCUSDT", "p": "110", "v": "2", "S": "Buy"},
            ],
        },
    )
    for venue in URLS:
        bars.ingest(venue, 180_000, {})
    _, events = bars.frames()
    assert events.liq_buy_usd.tolist() == [0.0, 303.0]
    assert events.liq_sell_usd.tolist() == [0.0, 220.0]
    bars.ack = None
    assert bars.frames()[1].empty
    with pytest.raises(ValueError, match="rejected"):
        bars.ingest("BYBIT", 190_000, {"success": False})


def test_bars_only_keeps_aggressive_flow_without_trade_history():
    bars = FlowBars({"BTC": 0.01}, bars_only=True)
    for venue in URLS:
        bars.ingest(venue, 59_000, {})
    bars.ingest(
        "HL",
        62_000,
        {
            "channel": "trades",
            "data": [{"coin": "BTC", "time": 61_850, "tid": 15, "px": "100", "sz": "2", "side": "B"}],
        },
    )
    for venue in URLS:
        bars.ingest(venue, 65_000, {})
    assert bars.frames()[0].buy_usd.tolist() == [200.0]
    assert not bars.trades
