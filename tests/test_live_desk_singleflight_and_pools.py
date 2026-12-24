"""LiveDeskService concurrency: singleflight, isolated executors and fair slow-venue marking.

All upstream calls are fakes (httpx.MockTransport / injected venue fetchers) — no network access.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

import httpx
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import live_desk as ld

ADDR = "0x1111111111111111111111111111111111111111"


def _q(venue: str, coin: str = "BTC", mark_px: float = 95_000.0) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=venue,
        coin=coin,
        raw_symbol=coin,
        mark_px=mark_px,
        funding_rate_h=0.0001,
        funding_apr_pct=10.0,
        day_vol_usd=20_000_000.0,
        oi_usd=10_000_000.0,
        spread_bps=1.0,
        oracle_px=mark_px,
        funding_interval_h=1.0,
    )


class _CountingDict(dict[str, Any]):
    """Counts singleflight lookups so a test can wait until every caller has joined."""

    def __init__(self) -> None:
        super().__init__()
        self.lookups = 0
        self._lock = threading.Lock()

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        with self._lock:
            self.lookups += 1
        return super().get(key, default)


def _account_transport(calls: dict[str, int], gate: threading.Event, *, fail: Callable[[], bool]) -> httpx.MockTransport:
    def handler(req: httpx.Request) -> httpx.Response:
        req_type = json.loads(req.content.decode("utf-8")).get("type")
        if req_type == "clearinghouseState":
            calls["ch"] += 1
            assert gate.wait(timeout=5.0)
            if fail():
                return httpx.Response(500, json={"error": "upstream"})
            return httpx.Response(
                200,
                json={
                    "marginSummary": {"accountValue": "1000.0", "totalMarginUsed": "0.0", "totalNtlPos": "0.0"},
                    "crossMaintenanceMarginUsed": "0.0",
                    "withdrawable": "1000.0",
                    "assetPositions": [],
                },
            )
        if req_type == "spotClearinghouseState":
            return httpx.Response(200, json={"balances": [{"coin": "USDC", "total": "1000.0", "hold": "0.0"}]})
        if req_type == "metaAndAssetCtxs":
            return httpx.Response(200, json=[{"universe": []}, []])
        if req_type == "userAbstraction":
            return httpx.Response(200, json="default")
        return httpx.Response(200, json=[])

    return httpx.MockTransport(handler)


def _run_concurrently(n: int, fn: Callable[[], Any]) -> tuple[list[threading.Thread], list[Any], list[BaseException]]:
    results: list[Any] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def _worker() -> None:
        try:
            res = fn()
            with lock:
                results.append(res)
        except BaseException as exc:  # noqa: BLE001 - collected for assertions
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(n)]
    for t in threads:
        t.start()
    return threads, results, errors


def _wait_until(pred: Callable[[], bool], timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.005)
    return pred()


def test_live_account_singleflight_dedups_concurrent_misses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ld, "live_cache_ttl_s", lambda: 4.0)
    calls = {"ch": 0}
    gate = threading.Event()
    svc = ld.LiveDeskService(
        http_client=httpx.Client(transport=_account_transport(calls, gate, fail=lambda: False))
    )
    inflight = _CountingDict()
    svc._singleflight_inflight = inflight
    try:
        n = 6
        threads, results, errors = _run_concurrently(n, lambda: svc.get_live_account(ADDR, network="mainnet"))
        # Every caller has looked up the in-flight entry (one leader + 5 joiners) before upstream answers.
        assert _wait_until(lambda: inflight.lookups >= n and calls["ch"] >= 1)
        gate.set()
        for t in threads:
            t.join(timeout=5.0)
        assert not errors
        assert len(results) == n
        assert calls["ch"] == 1  # one upstream fan-out instead of n
        assert {r["summary"]["perp_equity_usd"] for r in results} == {1000.0}
        assert dict(inflight) == {}  # no leaked in-flight entries
    finally:
        gate.set()
        svc.close()


def test_live_account_singleflight_propagates_errors_and_does_not_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ld, "live_cache_ttl_s", lambda: 4.0)
    calls = {"ch": 0}
    gate = threading.Event()
    failing = {"on": True}
    svc = ld.LiveDeskService(
        http_client=httpx.Client(transport=_account_transport(calls, gate, fail=lambda: failing["on"]))
    )
    inflight = _CountingDict()
    svc._singleflight_inflight = inflight
    try:
        n = 4
        threads, results, errors = _run_concurrently(n, lambda: svc.get_live_account(ADDR, network="mainnet"))
        assert _wait_until(lambda: inflight.lookups >= n and calls["ch"] >= 1)
        gate.set()
        for t in threads:
            t.join(timeout=5.0)
        assert results == []
        assert len(errors) == n
        assert all(isinstance(e, httpx.HTTPStatusError) for e in errors)
        assert calls["ch"] == 1
        assert dict(inflight) == {}

        # The failed computation is not cached or stuck: the next call recomputes and succeeds.
        failing["on"] = False
        res = svc.get_live_account(ADDR, network="mainnet")
        assert res["cache_hit"] is False
        assert calls["ch"] == 2
    finally:
        gate.set()
        svc.close()


def test_swr_background_refresh_does_not_starve_arb_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """All venue fetchers must run concurrently even while the SWR refresh is waiting on them.

    The barrier only opens when every fetcher runs at once on an arb pool sized exactly to the venue count;
    if the refresh itself occupied an arb worker (nested wait in the same executor) one fetcher would queue
    and the barrier would break.
    """
    venues = ("hyperliquid", "binance", "bybit")
    barrier = threading.Barrier(len(venues), timeout=1.0)
    counts = {"fetch": 0}
    count_lock = threading.Lock()

    def _make(name: str) -> Callable[[httpx.Client], dict[str, cds.DexMarketQuote]]:
        def _fetch(_c: httpx.Client) -> dict[str, cds.DexMarketQuote]:
            with count_lock:
                counts["fetch"] += 1
            barrier.wait()
            return {"BTC": _q(name)}

        return _fetch

    fetchers = {v: _make(v) for v in venues}
    monkeypatch.setattr(ld, "live_cache_ttl_s", lambda: 4.0)
    svc = ld.LiveDeskService(arb_workers=len(venues), arb_deadline_s=2.0)
    monkeypatch.setattr(svc, "_venue_fetchers", lambda: fetchers)
    try:
        first = svc.get_live_arb_spreads(min_day_vol_usd=0.0)
        assert first["cache_hit"] is False
        assert sorted(first["venues_ok"]) == sorted(venues)

        # Age the snapshot past the TTL (but inside the SWR window) so the next poll serves it and refreshes async.
        for key in ("arb_spreads:hl", "arb_spreads:venues_bundle"):
            ts, val = svc._cache[key]
            svc._cache[key] = (ts - 10.0, val)
        stale = svc.get_live_arb_spreads(min_day_vol_usd=0.0)
        assert stale["cache_hit"] is True

        assert _wait_until(
            lambda: counts["fetch"] >= 2 * len(venues) and not svc._arb_bg_refreshing.get("arb_spreads:hl", True)
        )
        refreshed_ts, refreshed = svc._cache["arb_spreads:hl"]
        assert time.monotonic() - refreshed_ts < 5.0
        assert refreshed["venues_failed"] == {}
        assert sorted(refreshed["venues_ok"]) == sorted(venues)
    finally:
        barrier.abort()
        svc.close()


def test_queued_venue_futures_are_not_marked_slow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only venues whose fetch actually ran past the deadline get the 45s cooldown, not ones queued behind them."""
    gate = threading.Event()

    def _blocking(name: str) -> Callable[[httpx.Client], dict[str, cds.DexMarketQuote]]:
        def _fetch(_c: httpx.Client) -> dict[str, cds.DexMarketQuote]:
            gate.wait(timeout=5.0)
            return {"BTC": _q(name)}

        return _fetch

    def _fast(name: str) -> Callable[[httpx.Client], dict[str, cds.DexMarketQuote]]:
        return lambda _c: {"BTC": _q(name)}

    # Two arb workers: binance + bybit start and hang; okx + hyperliquid stay queued for the whole deadline.
    fetchers = {
        "binance": _blocking("binance"),
        "bybit": _blocking("bybit"),
        "okx": _fast("okx"),
        "hyperliquid": _fast("hyperliquid"),
    }
    svc = ld.LiveDeskService(arb_workers=2, arb_deadline_s=0.4)
    monkeypatch.setattr(svc, "_venue_fetchers", lambda: fetchers)
    try:
        res = svc.get_live_arb_spreads(min_day_vol_usd=0.0)
        assert res["venues_failed"].get("binance") == "TimeoutError"
        assert res["venues_failed"].get("bybit") == "TimeoutError"
        assert res["venues_failed"].get("okx") == "TimeoutError"
        with svc._inflight_lock:
            slow = dict(svc._venue_slow_until)
        assert set(slow) == {"binance", "bybit"}  # okx never started -> no cooldown penalty

        gate.set()
        assert _wait_until(lambda: not svc._inflight_venues and not svc._venue_fetch_started)
        # Late completions populate the per-venue cache but keep the cooldown: the venue is still slow.
        with svc._inflight_lock:
            assert set(svc._venue_slow_until) == {"binance", "bybit"}
        assert {"binance", "bybit", "okx", "hyperliquid"} <= set(svc._venue_cache)
    finally:
        gate.set()
        svc.close()


def test_account_and_arb_use_separate_pools_and_close_shuts_all_down() -> None:
    svc = ld.LiveDeskService()
    pools = (svc._account_pool, svc._arb_pool, svc._bg_pool)
    assert len({id(p) for p in pools}) == 3
    # Default arb pool fits every venue fetcher at once plus headroom for depth/history lookups.
    assert svc._arb_pool._max_workers >= len(svc._venue_fetchers()) + 3
    assert svc._account_pool._max_workers >= 8
    svc._client()
    svc.close()
    for pool in pools:
        with pytest.raises(RuntimeError):
            pool.submit(lambda: None)
    assert svc._shared_client is None
    svc.close()  # idempotent
