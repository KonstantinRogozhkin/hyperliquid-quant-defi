"""Regression tests of the 2026-12-25 audit: live stops, live prices, live overlay and price history charts."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_live_arb_history as arb
from hl_quant import hl_position_spread as ps
from hl_quant import hl_scanner_pair_history as sp
from hl_quant.cross_dex_scanner import DexMarketQuote
from hl_quant.data.market_data_bus import MarketDataBus, MarketDataDaemon
from hl_quant.hl_live_marks import LiveMarks, build_live_overlay
from hl_quant.scheduler import WorkerScheduler, build_job_specs

HOUR_MS = 3_600_000
BOOK = "xs_funding_shock_paper"


def _write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


# --------------------------------------------------------------------------- livedata-1: a breach the mark does not show


def _pos(coin: str, qty: float, px: float, opened_ms: int) -> dict[str, Any]:
    return {
        "coin": coin, "qty": qty, "entry_px": px, "last_mark_px": px, "entry_btc_px": 100_000.0, "btc_beta": 1.0,
        "signed_notional_usd": qty * px, "opened_ms": opened_ms, "hours_held": 2.0,
    }


def _stop_worker(tmp_path: Path, now_ms: int, runs: list[int]) -> WorkerScheduler:
    def runner(cmd: list[str], env: dict[str, str], timeout: float) -> int:
        runs.append(now_ms)
        return 0

    job = next(j for j in build_job_specs() if j.name == BOOK)
    worker = WorkerScheduler(data_dir=tmp_path, jobs=[job], runner=runner, telegram_enabled=False, dependency_wait_s={})
    _write_json(
        worker.paper_dir / f"hl_{BOOK}" / "state.json",
        {
            "equity_usd": 50_000.0,
            "last_tick_ms": now_ms - 30 * 60_000,
            "positions": {
                "SOL": _pos("SOL", -10.0, 150.0, now_ms - 2 * HOUR_MS),
                "BTC": _pos("BTC", 0.015, 100_000.0, now_ms - 2 * HOUR_MS),
            },
        },
    )
    return worker


def _live_prices(worker: WorkerScheduler, now_ms: int, sol: float) -> None:
    prices = {"SOL": sol, "BTC": 100_000.0}
    _write_json(
        worker.paper_dir / "hl_live_marks" / "snapshot.json",
        {"ts_ms": now_ms - 500, "ws_connected": True, "books_by_coin": {}, "oracle_by_coin": prices},
    )


def test_breach_inside_the_mark_price_keeps_the_book_watched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now_ms = int(datetime(2027, 1, 5, 10, 33, tzinfo=timezone.utc).timestamp() * 1000)
    runs: list[int] = []
    worker = _stop_worker(tmp_path, now_ms, runs)
    mark = {"SOL": 151.0}

    def exchange_marks(_self: Any, now: int) -> LiveMarks:
        return LiveMarks(
            now_ms=now, snapshot_ts_ms=now, ws_connected=True, source="t", mids={"SOL": mark["SOL"], "BTC": 100_000.0}
        )

    monkeypatch.setattr(WorkerScheduler, "_exchange_marks", exchange_marks)
    _live_prices(worker, now_ms, 195.0)
    # The tick would close nothing at the mark, yet lock the book out for 10-15 minutes.
    assert worker.check_live_stops_once(now_ms=now_ms) == []
    assert runs == []
    # The mark catches up a pass later: the stop runs at once, no cooldown is in the way.
    mark["SOL"] = 195.0
    _live_prices(worker, now_ms + 15_000, 195.0)
    assert worker.check_live_stops_once(now_ms=now_ms + 15_000) == [BOOK]
    assert len(runs) == 1


def test_exchange_marks_are_read_only_on_a_breach_and_not_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_ms = int(datetime(2027, 1, 5, 10, 33, tzinfo=timezone.utc).timestamp() * 1000)
    runs: list[int] = []
    asked: list[int] = []
    worker = _stop_worker(tmp_path, now_ms, runs)
    monkeypatch.setattr(WorkerScheduler, "_exchange_marks", lambda _self, now: asked.append(now))
    _live_prices(worker, now_ms, 151.0)
    assert worker.check_live_stops_once(now_ms=now_ms) == [] and asked == []
    # The exchange does not answer: the stop still runs on the live price.
    _live_prices(worker, now_ms, 195.0)
    assert worker.check_live_stops_once(now_ms=now_ms) == [BOOK] and asked == [now_ms]


# --------------------------------------------------------------------------- livedata-2: pong is not market data


class _SilentSocket:
    """Sends quotes once, then answers pings only."""

    def __init__(self, opened: list[int]) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._opened = opened

    async def __aenter__(self) -> _SilentSocket:
        self._opened.append(1)
        self._queue.put_nowait(json.dumps({"channel": "allMids", "data": {"mids": {"BTC": str(50_000 + len(self._opened))}}}))
        return self

    async def __aexit__(self, *_exc: object) -> bool:
        return False

    async def send(self, raw: str) -> None:
        if json.loads(raw).get("method") == "ping":
            self._queue.put_nowait(json.dumps({"channel": "pong"}))

    async def recv(self) -> str:
        return await self._queue.get()


def test_daemon_reconnects_when_only_pings_are_answered() -> None:
    opened: list[int] = []
    bus = MarketDataBus()
    daemon = MarketDataDaemon(
        bus, ["BTC"], ping_interval_sec=1.0, max_silent_sec=1.5, flush_interval_sec=0.05, reconnect_base_sec=0.05,
        ws_connect_fn=lambda *_a, **_k: _SilentSocket(opened),
    )
    asyncio.run(daemon.run(duration_sec=2.6))
    assert len(opened) >= 2 and bus.reconnect_count >= 1


# --------------------------------------------------------------------------- livedata-3: page row older than the state


def _marks(prices: dict[str, float]) -> LiveMarks:
    return LiveMarks(now_ms=1_000_000, snapshot_ts_ms=999_500, ws_connected=True, source="t", mids=prices)


def _book_state(equity: float, mark: float, pnl: float) -> dict[str, Any]:
    pos = {"coin": "SOL", "side": "short", "qty": -10.0, "entry_px": 150.0, "last_mark_px": mark, "net_pnl_usd": pnl,
           "notional_usd": 10.0 * mark, "signed_notional_usd": -10.0 * mark}
    return {"equity_usd": equity, "starting_capital_usd": 50_000.0, "positions": {"SOL": pos}}


def test_overlay_keeps_the_result_of_a_tick_the_cached_page_has_not_seen(tmp_path: Path) -> None:
    # The page was built before the tick; the tick then booked -100 (a short, price 150 -> 160).
    base = {"portfolios": [{"id": "xs_funding_vr_paper", "equity_usd": 51_000.0, "pnl_usd": 1_000.0,
                            "open_pnl_usd": 0.0, "return_pct": 2.0}]}
    path = tmp_path / "hl_xs_funding_vr_paper" / "state.json"
    _write_json(path, _book_state(51_000.0, 150.0, 0.0))
    before = build_live_overlay(tmp_path, base, marks=_marks({"SOL": 161.0}))["portfolios"]["xs_funding_vr_paper"]
    _write_json(path, _book_state(50_900.0, 160.0, -100.0))
    after = build_live_overlay(tmp_path, base, marks=_marks({"SOL": 161.0}))["portfolios"]["xs_funding_vr_paper"]
    for row in (before, after):
        assert (row["equity_usd"], row["pnl_usd"], row["open_pnl_usd"]) == (50_890.0, 890.0, -110.0)
        assert row["return_pct"] == pytest.approx(1.78, abs=0.005)
    # Without live prices the row shows the tick itself.
    tick = build_live_overlay(tmp_path, base, marks=_marks({}))["portfolios"]["xs_funding_vr_paper"]
    assert tick["pnl_basis"] == "tick" and tick["equity_usd"] == 50_900.0


def test_overlay_of_the_fund_follows_its_own_tick(tmp_path: Path) -> None:
    base = {"portfolios": [{"id": "autopilot", "equity_usd": 249_000.0, "net_equity_usd": 249_000.0,
                            "pnl_usd": -1_000.0, "open_pnl_usd": None, "return_pct": -0.4}]}
    _write_json(
        tmp_path / "hl_autopilot" / "state.json",
        {"equity_usd": 249_200.0, "net_equity_usd": 249_200.0,
         "cta_state": {"positions_qty": {"BTC": -0.1}, "assets": {"BTC": {"mark_px": 50_000.0}}}},
    )
    row = build_live_overlay(tmp_path, base, marks=_marks({"BTC": 49_000.0}))["portfolios"]["autopilot"]
    assert (row["net_equity_usd"], row["equity_usd"], row["pnl_usd"]) == (249_300.0, 249_300.0, -700.0)


# --------------------------------------------------------------------------- gap-shared-quant-1: when a price was true

T0 = 1_796_436_000_000 // HOUR_MS * HOUR_MS
NOW = T0 + 38 * 60_000


def _price(ts_ms: int) -> float:
    """A price that grows by 1 a minute."""
    return 1_000.0 + (ts_ms - T0) / 60_000


def _bars(_client: Any, _symbol: str, start_ms: int, end_ms: int) -> dict[int, float]:
    """Hourly bars keyed by their open time, like every exchange returns them."""
    first = start_ms // HOUR_MS * HOUR_MS
    return {t: _price(min(t + HOUR_MS, end_ms)) for t in range(first, end_ms, HOUR_MS)}


@pytest.fixture
def rising_candles(monkeypatch: pytest.MonkeyPatch) -> None:
    ps.clear_cache()
    for venue in ("hl", "hyperliquid", "bybit"):
        monkeypatch.setitem(ps._FETCHERS, venue, _bars)
    yield
    ps.clear_cache()


def test_every_chart_point_carries_the_price_of_its_own_time(tmp_path: Path, rising_candles: None) -> None:
    opened = T0 - 3 * HOUR_MS + 52 * 60_000
    tick = T0 + 22 * 60_000
    pos = {"coin_a": "A", "coin_b": "B", "sign_a": 1.0, "opened_ms": opened, "last_px_a": _price(tick), "last_px_b": _price(tick)}
    _write_json(tmp_path / "hl_stat_arb_paper" / "state.json", {"last_tick_ms": tick, "positions": {"A/B": pos}})
    out = ps.build_position_spread_payload(tmp_path, "stat_arb_paper", "A/B", now_ms=NOW)
    assert out is not None
    points = {p["ts_ms"]: p["long_px"] for p in out["points"]}
    # The entry has no stored mark: the price at the start of its hour, 52 minutes before, never a later one.
    assert points.pop(opened) == pytest.approx(_price(T0 - 3 * HOUR_MS))
    assert out["entry_px_estimated"] is True
    assert points == pytest.approx({ts: _price(ts) for ts in points})
    assert {T0, tick, NOW} <= set(points)


def test_arb_and_scanner_charts_use_the_time_of_the_close(tmp_path: Path, rising_candles: None) -> None:
    def quote(dex: str) -> DexMarketQuote:
        return DexMarketQuote(dex, "SOL", "SOL", _price(NOW), 0.0, 0.0, 1e6, 1e6, 1.0)

    live = arb.build_live_arb_history_payload(
        coin="SOL", venue_key="bybit", leg_a_venue="hyperliquid", leg_a_label="HL", leg_a_quote=quote("hyperliquid"),
        leg_b_venue="bybit", leg_b_label="Bybit", leg_b_quote=quote("bybit"), short_a=True, now_ms=NOW,
        fetch_funding=lambda *_a: {},
    )
    _write_json(
        tmp_path / "hl_spot_perp_paper" / "snapshot.json",
        {"opportunities": [{"base_symbol": "SOL", "spot_pair": "@1", "direction": "forward"}]},
    )
    scan = sp.build_scanner_pair_payload(tmp_path, "spot_perp", "SOL", now_ms=NOW, fetch_funding=lambda *_a: {})
    assert scan is not None
    for payload in (live, scan):
        points = {p["ts_ms"]: p["long_px"] for p in payload["points"]}
        assert points == pytest.approx({ts: _price(ts) for ts in points})
        assert max(points) == NOW and T0 in points and len(points) == len(payload["points"])
