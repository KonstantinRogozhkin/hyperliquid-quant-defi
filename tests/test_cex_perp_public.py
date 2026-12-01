from __future__ import annotations

import httpx
import pytest

from hl_quant import cex_perp_public as cex
from hl_quant import hyperliquid as hl

H = cex.HOUR_MS
NOW = 1_795_000_000_000 - (1_795_000_000_000 % H)


def _client(base, handler):
    return cex.PublicGetClient(base, transport=httpx.MockTransport(handler), sleep=lambda _s: None)


def _q(request, key, default=None):
    value = request.url.params.get(key)
    return default if value is None else int(value)


def test_binance_funding_paginates_ascending():
    times = [NOW - (2500 - i) * 8 * H for i in range(2500)]

    def handler(request):
        lo, hi, lim = _q(request, "startTime"), _q(request, "endTime"), _q(request, "limit")
        page = [t for t in times if lo <= t <= hi][:lim]
        return httpx.Response(200, json=[{"symbol": "BTCUSDT", "fundingTime": t + 3, "fundingRate": "0.0001", "markPrice": "1"} for t in page])

    got = cex.collect_funding(_client(cex.BINANCE_FAPI, handler), "binance", "BTCUSDT", times[0], NOW, now_ms=NOW)
    assert got.notes["page_count"] == 3
    assert len(got.rows) == 2500
    assert got.provider == "binance" and got.dataset == "binance_funding"


def test_bybit_funding_pages_backwards():
    times = [NOW - i * 8 * H for i in range(450)]  # newest first, like the API

    def handler(request):
        lo, hi, lim = _q(request, "startTime"), _q(request, "endTime"), _q(request, "limit")
        page = [t for t in times if lo <= t <= hi][:lim]
        return httpx.Response(
            200,
            json={"retCode": 0, "retMsg": "OK", "result": {"list": [{"symbol": "BTCUSDT", "fundingRate": "0.00005", "fundingRateTimestamp": str(t)} for t in page]}},
        )

    got = cex.collect_funding(_client(cex.BYBIT_API, handler), "bybit", "BTCUSDT", times[-1], NOW, now_ms=NOW)
    assert got.notes["page_count"] == 3
    assert got.rows["time_ms"].is_monotonic_increasing
    assert len(got.rows) == 450


def test_bybit_error_code_is_terminal():
    def handler(request):
        return httpx.Response(200, json={"retCode": 10001, "retMsg": "params error", "result": {}})

    with pytest.raises(cex.CexDataError, match="10001"):
        cex.collect_funding(_client(cex.BYBIT_API, handler), "bybit", "BTCUSDT", NOW - H, NOW, now_ms=NOW)


def _kline_handler(venue):
    def handler(request):
        if venue == "binance":
            lo, hi, lim = _q(request, "startTime"), _q(request, "endTime"), _q(request, "limit")
            opens = list(range(lo - lo % H, hi + 1, H))[:lim]
            return httpx.Response(200, json=[[t, "1", "2", "0.5", "1.5", "10", t + H - 1] for t in opens])
        lo, hi, lim = _q(request, "start"), _q(request, "end"), _q(request, "limit")
        opens = sorted(range(lo - lo % H, hi + 1, H), reverse=True)[:lim]
        return httpx.Response(200, json={"retCode": 0, "result": {"list": [[str(t), "1", "2", "0.5", "1.5", "10", "15"] for t in opens]}})

    return handler


@pytest.mark.parametrize("venue,base", [("binance", cex.BINANCE_FAPI), ("bybit", cex.BYBIT_API)])
def test_klines_paginate_and_drop_open_bar(venue, base):
    start = NOW - 2000 * H
    observed = NOW + H // 2  # bar opening at NOW is still open
    got = cex.collect_klines_1h(_client(base, _kline_handler(venue)), venue, "BTCUSDT", start, NOW, now_ms=observed)
    assert len(got.rows) == 2000
    assert got.rows["open_time_ms"].is_monotonic_increasing
    assert int(got.rows["open_time_ms"].iloc[-1]) == NOW - H
    assert got.status == hl.STATUS_COMPLETE


def test_cex_run_publishes_with_its_provider(tmp_path):
    def handler(request):
        return httpx.Response(200, json=[{"symbol": "BTCUSDT", "fundingTime": NOW - H, "fundingRate": "0.0001"}])

    got = cex.collect_funding(_client(cex.BINANCE_FAPI, handler), "binance", "BTCUSDT", NOW - 2 * H, NOW, now_ms=NOW)
    result = hl.publish(got, tmp_path, base_url=cex.BINANCE_FAPI)
    assert hl.verify_run(result.run_dir)["provider"] == "binance"
    assert result.run_dir.parent.name == "binance_funding"


def test_binance_live_quotes_cache_bbo_vol_missing_and_intervals():
    with cex._BINANCE_FUNDING_INFO_LOCK:
        cex._BINANCE_FUNDING_INFO_CACHE.clear()

    calls = {"fundingInfo": 0, "t24_fail": True}

    def handler(request: httpx.Request) -> httpx.Response:
        p = request.url.path
        if p == "/fapi/v1/premiumIndex":
            return httpx.Response(200, json=[{"symbol": "BTCUSDT", "markPrice": "60000", "lastFundingRate": "0.0004", "nextFundingTime": 1795003200000}])
        if p == "/fapi/v1/fundingInfo":
            calls["fundingInfo"] += 1
            return httpx.Response(200, json=[{"symbol": "BTCUSDT", "fundingIntervalHours": 4}])
        if p == "/fapi/v1/ticker/bookTicker":
            return httpx.Response(200, json=[{"symbol": "BTCUSDT", "bidPrice": "59997", "askPrice": "60003"}])
        if p == "/fapi/v1/ticker/24hr":
            if calls["t24_fail"]:
                return httpx.Response(503, text="unavailable")
            return httpx.Response(200, json=[{"symbol": "BTCUSDT", "quoteVolume": "123456789"}])
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        q1 = cex.fetch_binance_live_quotes(client)
        assert q1["BTC"].vol_missing is True
        assert q1["BTC"].funding_interval_h == 4.0
        assert q1["BTC"].funding_rate_h == pytest.approx(0.0001)
        assert q1["BTC"].next_funding_ms == 1795003200000
        assert q1["BTC"].spread_bps == pytest.approx(1.0, abs=0.05)

        calls["t24_fail"] = False
        q2 = cex.fetch_binance_live_quotes(client)
        assert q2["BTC"].vol_missing is False
        assert q2["BTC"].day_vol_usd == pytest.approx(123456789.0)
        assert calls["fundingInfo"] == 1  # cached for 1800s


def test_bybit_and_okx_live_quotes_bulk_and_fallback():
    def bybit_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "retCode": 0,
                "result": {
                    "list": [
                        {
                            "symbol": "ETHUSDT",
                            "markPrice": "3000",
                            "fundingRate": "0.0002",
                            "fundingIntervalHour": "4",
                            "nextFundingTime": "1795003200000",
                            "bid1Price": "2999.5",
                            "ask1Price": "3000.5",
                            "turnover24h": "50000000",
                            "openInterestValue": "20000000",
                        }
                    ]
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(bybit_handler)) as client:
        bq = cex.fetch_bybit_live_quotes(client)
    assert bq["ETH"].funding_interval_h == 4.0
    assert bq["ETH"].next_funding_ms == 1795003200000

    # OKX bulk instId=ANY + open-interest
    def okx_bulk_handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/api/v5/market/tickers":
            return httpx.Response(200, json={"code": "0", "data": [{"instId": "BTC-USDT-SWAP", "last": "60000", "bidPx": "59995", "askPx": "60005", "volCcy24h": "1000"}]})
        if p == "/api/v5/public/funding-rate" and req.url.params.get("instId") == "ANY":
            return httpx.Response(200, json={"code": "0", "data": [{"instId": "BTC-USDT-SWAP", "fundingRate": "0.0008", "fundingTime": "1795000000000", "nextFundingTime": "1795028800000"}]})
        if p == "/api/v5/public/open-interest":
            return httpx.Response(200, json={"code": "0", "data": [{"instId": "BTC-USDT-SWAP", "oiCcy": "500"}]})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(okx_bulk_handler)) as client:
        oq = cex.fetch_okx_live_quotes(client)
    assert oq["BTC"].funding_interval_h == 8.0
    assert oq["BTC"].next_funding_ms == 1795028800000
    assert oq["BTC"].oi_usd == pytest.approx(500.0 * 60000.0)

    # OKX fallback to per-symbol when instId=ANY returns empty
    def okx_fallback_handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/api/v5/market/tickers":
            return httpx.Response(200, json={"code": "0", "data": [{"instId": "BTC-USDT-SWAP", "last": "60000", "bidPx": "59995", "askPx": "60005", "volCcy24h": "1000"}]})
        if p == "/api/v5/public/funding-rate":
            if req.url.params.get("instId") == "ANY":
                return httpx.Response(200, json={"code": "0", "data": []})
            return httpx.Response(200, json={"code": "0", "data": [{"instId": "BTC-USDT-SWAP", "fundingRate": "0.0004", "fundingTime": "1795000000000", "nextFundingTime": "1795014400000"}]})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(okx_fallback_handler)) as client:
        oq_fb = cex.fetch_okx_live_quotes(client)
    assert oq_fb["BTC"].funding_interval_h == 4.0
