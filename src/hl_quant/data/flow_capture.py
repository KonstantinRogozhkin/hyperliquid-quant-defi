"""Read-only, receipt-time trade bars for the isolated flow study. Never stores participant IDs."""

from __future__ import annotations

import asyncio
from collections import defaultdict
import json
import math
from pathlib import Path
import time
from typing import Any

import httpx
import pandas as pd
import websockets

from hl_quant.hl_microstructure import parse_bbo_message, parse_l2_message

BOOK_FIELDS = ("recv_ms", "book_time_ms", "coin", "source", "best_bid", "best_ask", "bid_usd5", "ask_usd5")
TRADE_FIELDS = ("recv_ms", "trade_time_ms", "coin", "side", "px", "sz", "notional_usd", "tid")
MAX_RECORDING_ROWS = 250_000

COINS = ("BTC", "ETH", "SOL")
MINUTE = 60_000
URLS = {
    "HL": "wss://api.hyperliquid.xyz/ws",
    "BYBIT": "wss://stream.bybit.com/v5/public/linear",
    "OKX": "wss://ws.okx.com/ws/v5/public",
}


def subscriptions(venue: str) -> list[dict[str, Any]]:
    if venue == "HL":
        return [
            {"method": "subscribe", "subscription": {"coin": coin, "type": kind}}
            for coin in COINS
            for kind in ("trades", "bbo", "l2Book")
        ]
    if venue == "BYBIT":
        return [
            {
                "op": "subscribe",
                "args": [
                    f"{topic}.{coin}USDT" for coin in COINS for topic in ("publicTrade", "allLiquidation", "tickers")
                ],
            }
        ]
    return [{"op": "subscribe", "args": [{"channel": "trades", "instId": f"{c}-USDT-SWAP"} for c in COINS]}]


def contract_sizes() -> dict[str, float]:
    res = httpx.get("https://www.okx.com/api/v5/public/instruments", params={"instType": "SWAP"}, timeout=12)
    res.raise_for_status()
    sizes = {
        x["ctValCcy"]: float(x["ctVal"]) * float(x.get("ctMult") or 1)
        for x in res.json()["data"]
        if x["instId"] == x["ctValCcy"] + "-USDT-SWAP" and x["ctValCcy"] in COINS
    }
    if set(sizes) != set(COINS) or not all(math.isfinite(v) and v > 0 for v in sizes.values()):
        raise ValueError("Missing OKX base-asset contract sizes")
    return sizes


class FlowBars:
    """One uninterrupted subscription per venue. USDT notionals are used for within-venue ratios only."""

    def __init__(self, sizes: dict[str, float], bar_ms: int = 5000, *, bars_only: bool = False):
        if bar_ms < 1000 or MINUTE % bar_ms:
            raise ValueError("bar_ms must divide a minute and be at least one second")
        self.sizes = sizes
        self.bars_only = bars_only
        self.bar_ms = bar_ms
        self.bars: dict[tuple[str, str, int], list[float]] = {}
        self.oi: dict[tuple[str, int], float] = {}
        self.liq: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.first: dict[str, int] = {}
        self.last: dict[str, int] = {}
        self.ack: int | None = None
        self.seen: dict[int, set[tuple[str, str, str]]] = defaultdict(set)
        self.books: list[tuple[Any, ...]] = []
        self.trades: list[tuple[Any, ...]] = []

    def _append(self, rows: list[tuple[Any, ...]], row: tuple[Any, ...]) -> None:
        if self.bars_only:
            return
        if len(self.trades) + len(self.books) >= MAX_RECORDING_ROWS:
            raise ValueError("HL recording limit reached, use a shorter sample")
        rows.append(row)

    def write_recording(self, out: Path) -> None:
        """Only whitelisted fields. tid is the local sequence number after deduplication."""
        pd.DataFrame(self.books, columns=BOOK_FIELDS).to_parquet(out / "l2_ticks.parquet", index=False)
        pd.DataFrame(self.trades, columns=TRADE_FIELDS).to_parquet(out / "trades.parquet", index=False)

    def ingest(self, venue: str, now: int, msg: dict[str, Any]) -> None:
        if msg.get("event") == "error" or msg.get("success") is False:
            raise ValueError(f"{venue} rejected subscription")
        self.first.setdefault(venue, now)
        self.last[venue] = now
        if venue == "HL" and msg.get("channel") in ("l2Book", "bbo"):
            parse = parse_l2_message if msg["channel"] == "l2Book" else parse_bbo_message
            tick = parse(msg["data"], now)
            if tick is not None:
                tick["source"] = msg["channel"]
                self._append(self.books, tuple(tick[k] for k in BOOK_FIELDS))
            return
        end = (now // self.bar_ms + 1) * self.bar_ms
        minute = (now // MINUTE + 1) * MINUTE
        topic = msg.get("topic", "")
        if venue == "BYBIT" and msg.get("op") == "subscribe" and msg.get("success"):
            self.ack = now
        if topic.startswith("tickers."):
            data = msg["data"]
            if "openInterest" in data and 0 <= now - int(msg["ts"]) <= 5000:
                self.oi[data["symbol"].removesuffix("USDT"), minute] = float(data["openInterest"])
            return
        if topic.startswith("allLiquidation."):
            for x in msg["data"]:
                # Bybit S is the liquidated position side. A short liquidation forces a buy.
                self.liq[x["s"].removesuffix("USDT"), minute][{"Sell": 0, "Buy": 1}[x["S"]]] += float(x["p"]) * float(
                    x["v"]
                )
            return
        if not (
            msg.get("channel") == "trades"
            or topic.startswith("publicTrade.")
            or msg.get("arg", {}).get("channel") == "trades"
            and "data" in msg
        ):
            return
        for x in msg["data"]:
            if venue == "HL":
                coin, ts, uid = x["coin"], int(x["time"]), x["tid"]
                side, px, qty = {"B": 1, "A": 2}[x["side"]], float(x["px"]), float(x["sz"])
            elif venue == "BYBIT":
                coin, ts, uid = x["s"].removesuffix("USDT"), int(x["T"]), x["i"]
                side, px, qty = {"Buy": 1, "Sell": 2}[x["S"]], float(x["p"]), float(x["v"])
            else:
                coin, ts, uid = x["instId"].removesuffix("-USDT-SWAP"), int(x["ts"]), x["tradeId"]
                side, px, qty = {"buy": 1, "sell": 2}[x["side"]], float(x["px"]), float(x["sz"]) * self.sizes[coin]
            if not (
                self.first[venue] <= ts <= now and now - ts <= 5000 and px > 0 and qty > 0 and math.isfinite(px * qty)
            ):
                continue
            key = (venue, coin, str(uid))
            second = ts // 1000
            if key in self.seen[second]:
                continue
            self.seen[second].add(key)
            if venue == "HL":
                self._append(
                    self.trades, (now, ts, coin, "buy" if side == 1 else "sell", px, qty, px * qty, len(self.trades))
                )
            for old in list(self.seen):
                if old < now // 1000 - 5:
                    del self.seen[old]
            row = self.bars.setdefault((coin, venue, end), [0.0, 0.0, 0.0])
            row[0] = px
            row[side] += px * qty

    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        start = max(self.first[k] for k in URLS)
        stop = min(self.last[k] for k in URLS)
        flow = pd.DataFrame(
            [
                (coin, venue, ts, *values)
                for (coin, venue, ts), values in sorted(self.bars.items())
                if start <= ts - self.bar_ms and ts <= stop
            ],
            columns=["coin", "venue", "ts_ms", "close", "buy_usd", "sell_usd"],
        )
        events = []
        for (coin, ts), oi in sorted(self.oi.items()):
            mark = self.bars.get((coin, "HL", ts))
            if (
                mark
                and self.ack is not None
                and max(start, self.ack) <= ts - MINUTE
                and ts <= stop
                and math.isfinite(oi)
                and oi > 0
            ):
                events.append((coin, ts, mark[0], oi, *self.liq.get((coin, ts), [0.0, 0.0])))
        return flow, pd.DataFrame(
            events, columns=["coin", "ts_ms", "close", "open_interest", "liq_buy_usd", "liq_sell_usd"]
        )


async def capture(out: Path, seconds: int, bar_ms: int, *, bars_only: bool = False) -> None:
    if out.exists():
        raise FileExistsError(out)
    limit = 6 * 3600 if bars_only and bar_ms >= 5000 else 3600
    if not 60 <= seconds <= limit:
        raise ValueError(f"Use 60–{limit} seconds per recording")
    bars = FlowBars(contract_sizes(), bar_ms, bars_only=bars_only)

    async def reader(venue: str) -> None:
        async with websockets.connect(URLS[venue], open_timeout=12) as ws:
            for req in subscriptions(venue):
                await ws.send(json.dumps(req))
            async for raw in ws:
                bars.ingest(venue, time.time_ns() // 1_000_000, json.loads(raw))
            raise RuntimeError(f"{venue} stream ended early")

    # Abort the whole sample on disconnection. A missing subscription cannot imply zero liquidations.
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(reader(v)) for v in URLS]
        await asyncio.sleep(seconds)
        for task in tasks:
            task.cancel()
    flow, events = bars.frames()
    if set(flow.venue) != set(URLS) or bars.ack is None:
        raise ValueError("Incomplete capture")
    out.mkdir(parents=True, exist_ok=False)
    flow.to_parquet(out / "flow.parquet", index=False)
    events.to_parquet(out / "events.parquet", index=False)
    if not bars_only:
        bars.write_recording(out)
