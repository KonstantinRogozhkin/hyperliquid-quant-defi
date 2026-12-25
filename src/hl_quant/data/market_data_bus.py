"""Shared read-only Hyperliquid WebSocket MarketDataBus and cross-process IPC store (ADR-002).

Provides:
- Immutable millisecond-timestamped snapshots (:class:`BookSnapshot`, :class:`MarketDataSnapshot`).
- :class:`SharedMarketSnapshotStore`: atomic file-backed JSON IPC under
  ``data_root / "hl_market_data_bus" / "snapshot.json"`` with fast ``stat()`` cache and fail-soft
  corrupt-file handling (zero external dependencies — no Redis required).
- :class:`MarketDataBus`: single in-process hub parsing public Hyperliquid WebSocket channels
  (``bbo``, ``l2Book``, ``trades``, ``allMids``, ``activeAssetCtx``), maintaining bounded per-coin
  trade ring buffers, syncing :class:`~hl_quant.domain.factors.FactorStore`, pushing updates
  into any :class:`PaperBookSink` (``PaperL2QueueAdapter``), and fanning out to async subscribers
  with drop-oldest backpressure so slow consumers never stall the WebSocket loop.
- :class:`MarketDataDaemon`: single public read-only WebSocket consumer
  (``wss://api.hyperliquid.xyz/ws``, zero signing keys) with exponential backoff reconnect and
  periodic atomic snapshot flushing.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import asdict, dataclass
import inspect
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Protocol

from hl_quant.common.env import data_dir as env_data_dir, data_root as env_data_root
from hl_quant.domain.books import L2BookSnapshot, L2TopBook
from hl_quant.domain.factors import FactorStore
from hl_quant.hl_microstructure import SIDE_MAP

__all__ = [
    "HL_PUBLIC_WS_URL",
    "default_market_snapshot_path",
    "default_hot_market_snapshot_path",
    "load_fresh_bus_snapshot",
    "extract_mids_and_ctxs_from_bus",
    "BookSnapshot",
    "MarketDataSnapshot",
    "SharedMarketSnapshotStore",
    "MarketDataBus",
    "MarketDataDaemon",
]

HL_PUBLIC_WS_URL = "wss://api.hyperliquid.xyz/ws"


class PaperBookSink(Protocol):
    """What :meth:`MarketDataBus.sync_paper_adapter` needs; ``PaperL2QueueAdapter`` satisfies it (``data`` never imports ``execution``)."""

    def update_book(self, book: L2TopBook) -> None: ...

    def advance_trades(self, coin: str, trades: list[dict[str, Any]]) -> list[dict[str, Any]]: ...


# --------------------------------------------------------------------------- Helpers


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _opt_pos_float(val: Any) -> float | None:
    f = _opt_finite_float(val)
    return f if (f is not None and f > 0.0) else None


def _opt_nonneg_float(val: Any) -> float | None:
    f = _opt_finite_float(val)
    return f if (f is not None and f >= 0.0) else None


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return int(f)
    except (TypeError, ValueError):
        return default


def _normalize_side(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    u = s.upper()
    if u in SIDE_MAP:
        return SIDE_MAP[u]
    if u in {"BUY", "BID"}:
        return "buy"
    if u in {"SELL", "ASK", "S"}:
        return "sell"
    return s.lower()


def _extract_level_px_sz(level: Any) -> tuple[float, float] | None:
    if isinstance(level, Mapping):
        raw_px = level.get("px")
        raw_sz = level.get("sz")
    elif isinstance(level, (list, tuple)) and len(level) >= 2:
        raw_px, raw_sz = level[0], level[1]
    else:
        return None
    px = _opt_pos_float(raw_px)
    sz = _opt_nonneg_float(raw_sz)
    if px is None or sz is None:
        return None
    return px, sz


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, separators=(",", ":"), default=str), encoding="utf-8")
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def default_market_snapshot_path(data_root: Path) -> Path:
    """Return canonical cross-process snapshot path ``data_root / hl_market_data_bus / snapshot.json``."""
    return Path(data_root) / "hl_market_data_bus" / "snapshot.json"


def default_hot_market_snapshot_path(data_root: Path) -> Path:
    """Return compact subscribed-books snapshot path ``data_root / hl_market_data_bus / hot_snapshot.json``."""
    return Path(data_root) / "hl_market_data_bus" / "hot_snapshot.json"


# --------------------------------------------------------------------------- Immutable Snapshots


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Point-in-time top-of-book and top-5 L2 depth snapshot for one instrument."""

    coin: str
    best_bid: float
    best_ask: float
    bid_sz1: float
    ask_sz1: float
    bid_usd1: float
    ask_usd1: float
    top5_depth_usd: float
    mid_px: float
    spread_bps: float
    imbalance5: float
    ts_ms: int

    @property
    def microprice(self) -> float:
        tot = self.bid_sz1 + self.ask_sz1
        if tot > 0.0:
            return (self.best_bid * self.ask_sz1 + self.best_ask * self.bid_sz1) / tot
        return self.mid_px

    def to_l2_top_book(
        self,
        *,
        impact_eta: float = 0.5,
        impact_coeff_bps: float = 15.0,
    ) -> L2TopBook:
        """Convert to :class:`~hl_quant.domain.books.L2TopBook` for ``PaperL2QueueAdapter``."""
        return L2TopBook(
            coin=self.coin,
            best_bid=self.best_bid,
            best_ask=self.best_ask,
            bid_usd1=self.bid_usd1,
            ask_usd1=self.ask_usd1,
            top5_depth_usd=self.top5_depth_usd,
            ts_ms=self.ts_ms,
            impact_eta=impact_eta,
            impact_coeff_bps=impact_coeff_bps,
        )

    def to_mm_l2_snapshot(self) -> L2BookSnapshot:
        """Convert to :class:`~hl_quant.domain.books.L2BookSnapshot` for ``compute_as_quotes``."""
        return L2BookSnapshot(
            coin=self.coin,
            observed_ms=self.ts_ms,
            best_bid=self.best_bid,
            best_ask=self.best_ask,
            bid_sz1=self.bid_sz1,
            ask_sz1=self.ask_sz1,
            imbalance5=self.imbalance5,
            mid_px=self.mid_px,
            microprice=self.microprice,
            book_spread_bps=self.spread_bps,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> BookSnapshot:
        coin = str(raw.get("coin") or "").strip()
        best_bid = _opt_pos_float(raw.get("best_bid"))
        best_ask = _opt_pos_float(raw.get("best_ask"))
        if not coin or best_bid is None or best_ask is None or best_ask < best_bid:
            raise ValueError(f"Invalid BookSnapshot payload for coin={coin!r}")
        bid_sz1 = _opt_nonneg_float(raw.get("bid_sz1")) or 0.0
        ask_sz1 = _opt_nonneg_float(raw.get("ask_sz1")) or 0.0
        bid_usd1 = _opt_nonneg_float(raw.get("bid_usd1"))
        ask_usd1 = _opt_nonneg_float(raw.get("ask_usd1"))
        if bid_usd1 is None:
            bid_usd1 = best_bid * bid_sz1
        if ask_usd1 is None:
            ask_usd1 = best_ask * ask_sz1
        mid_px = _opt_pos_float(raw.get("mid_px")) or (0.5 * (best_bid + best_ask))
        spread_bps = _opt_nonneg_float(raw.get("spread_bps"))
        if spread_bps is None:
            spread_bps = ((best_ask - best_bid) / mid_px) * 1e4
        top5 = _opt_nonneg_float(raw.get("top5_depth_usd"))
        if top5 is None:
            top5 = min(bid_usd1, ask_usd1)
        imb5 = _opt_finite_float(raw.get("imbalance5")) or 0.0
        ts_ms = max(0, _safe_int(raw.get("ts_ms"), 0))
        return cls(
            coin=coin,
            best_bid=best_bid,
            best_ask=best_ask,
            bid_sz1=bid_sz1,
            ask_sz1=ask_sz1,
            bid_usd1=bid_usd1,
            ask_usd1=ask_usd1,
            top5_depth_usd=top5,
            mid_px=mid_px,
            spread_bps=spread_bps,
            imbalance5=imb5,
            ts_ms=ts_ms,
        )


@dataclass(frozen=True, slots=True)
class MarketDataSnapshot:
    """Consistent point-in-time multi-coin market data snapshot emitted by :class:`MarketDataBus`."""

    seq: int
    ts_ms: int
    bbo_by_coin: dict[str, tuple[float, float, int]]
    books_by_coin: dict[str, BookSnapshot]
    recent_trades_by_coin: dict[str, list[dict[str, Any]]]
    oracle_by_coin: dict[str, float]
    funding_by_coin: dict[str, float]
    stale_coins: tuple[str, ...]
    ws_connected: bool
    reconnect_count: int
    dropped_messages: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "seq": int(self.seq),
            "ts_ms": int(self.ts_ms),
            "bbo_by_coin": {c: [float(v[0]), float(v[1]), int(v[2])] for c, v in self.bbo_by_coin.items()},
            "books_by_coin": {c: bk.to_dict() for c, bk in self.books_by_coin.items()},
            "recent_trades_by_coin": {
                c: [dict(tr) for tr in trades] for c, trades in self.recent_trades_by_coin.items()
            },
            "oracle_by_coin": {c: float(v) for c, v in self.oracle_by_coin.items()},
            "funding_by_coin": {c: float(v) for c, v in self.funding_by_coin.items()},
            "stale_coins": list(self.stale_coins),
            "ws_connected": bool(self.ws_connected),
            "reconnect_count": int(self.reconnect_count),
            "dropped_messages": int(self.dropped_messages),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MarketDataSnapshot:
        if not isinstance(raw, Mapping):
            raise ValueError("MarketDataSnapshot payload must be a mapping")
        bbo_out: dict[str, tuple[float, float, int]] = {}
        raw_bbo = raw.get("bbo_by_coin")
        if isinstance(raw_bbo, Mapping):
            for coin, tup in raw_bbo.items():
                if isinstance(tup, (list, tuple)) and len(tup) >= 3:
                    bid = _opt_pos_float(tup[0])
                    ask = _opt_pos_float(tup[1])
                    ts = _safe_int(tup[2], 0)
                    if bid is not None and ask is not None and ask >= bid:
                        bbo_out[str(coin)] = (bid, ask, ts)

        books_out: dict[str, BookSnapshot] = {}
        raw_books = raw.get("books_by_coin")
        if isinstance(raw_books, Mapping):
            for coin, bk_raw in raw_books.items():
                if not isinstance(bk_raw, Mapping):
                    continue
                payload = dict(bk_raw)
                payload.setdefault("coin", str(coin))
                bk = BookSnapshot.from_dict(payload)
                books_out[bk.coin] = bk

        trades_out: dict[str, list[dict[str, Any]]] = {}
        raw_trades = raw.get("recent_trades_by_coin")
        if isinstance(raw_trades, Mapping):
            for coin, tr_list in raw_trades.items():
                if isinstance(tr_list, list):
                    trades_out[str(coin)] = [dict(tr) for tr in tr_list if isinstance(tr, Mapping)]

        oracle_out: dict[str, float] = {}
        raw_oracle = raw.get("oracle_by_coin")
        if isinstance(raw_oracle, Mapping):
            for coin, px in raw_oracle.items():
                f = _opt_pos_float(px)
                if f is not None:
                    oracle_out[str(coin)] = f

        funding_out: dict[str, float] = {}
        raw_funding = raw.get("funding_by_coin")
        if isinstance(raw_funding, Mapping):
            for coin, rate in raw_funding.items():
                f = _opt_finite_float(rate)
                if f is not None:
                    funding_out[str(coin)] = f

        raw_stale = raw.get("stale_coins")
        stale_coins = (
            tuple(str(c) for c in raw_stale if c) if isinstance(raw_stale, (list, tuple)) else ()
        )

        return cls(
            seq=max(0, _safe_int(raw.get("seq"), 0)),
            ts_ms=max(0, _safe_int(raw.get("ts_ms"), 0)),
            bbo_by_coin=bbo_out,
            books_by_coin=books_out,
            recent_trades_by_coin=trades_out,
            oracle_by_coin=oracle_out,
            funding_by_coin=funding_out,
            stale_coins=stale_coins,
            ws_connected=bool(raw.get("ws_connected", False)),
            reconnect_count=max(0, _safe_int(raw.get("reconnect_count"), 0)),
            dropped_messages=max(0, _safe_int(raw.get("dropped_messages"), 0)),
        )


# --------------------------------------------------------------------------- Cross-Process Atomic IPC Store


class SharedMarketSnapshotStore:
    """Atomic JSON file-backed cross-process IPC store with fast ``stat()`` cache."""

    def __init__(
        self,
        data_root: Path | None = None,
        *,
        path: Path | None = None,
        prefer_hot: bool = False,
    ) -> None:
        if path is not None:
            self.path: Path = Path(path)
        elif data_root is not None:
            p = Path(data_root)
            self.path = p if p.suffix == ".json" else default_market_snapshot_path(p)
        else:
            raise ValueError("SharedMarketSnapshotStore requires data_root or path")
        self.hot_path: Path = self.path.with_name("hot_snapshot.json")
        self.prefer_hot: bool = bool(prefer_hot)
        self._caches: dict[Path, tuple[tuple[int, int, int], MarketDataSnapshot]] = {}

    def _publish_to(self, target: Path, snapshot: MarketDataSnapshot) -> Path:
        out = _atomic_write_json(target, snapshot.to_dict())
        try:
            st = out.stat()
            self._caches[target] = ((st.st_mtime_ns, st.st_size, st.st_ino), snapshot)
        except OSError:
            self._caches.pop(target, None)
        return out

    def publish(self, snapshot: MarketDataSnapshot) -> Path:
        """Atomically persist full ``snapshot`` via temp-file-and-replace."""
        return self._publish_to(self.path, snapshot)

    def publish_hot(self, snapshot: MarketDataSnapshot) -> Path:
        """Atomically persist compact subscribed-coins ``snapshot`` to ``hot_snapshot.json``."""
        return self._publish_to(self.hot_path, snapshot)

    def _read_path(self, target: Path, *, max_age_ms: int | None, now_ms: int | None) -> MarketDataSnapshot | None:
        try:
            st = target.stat()
        except OSError:
            self._caches.pop(target, None)
            return None

        sig = (st.st_mtime_ns, st.st_size, st.st_ino)
        hit = self._caches.get(target)
        if hit is not None and hit[0] == sig:
            snap = hit[1]
        else:
            try:
                raw = json.loads(target.read_text(encoding="utf-8"))
                if not isinstance(raw, Mapping):
                    return None
                snap = MarketDataSnapshot.from_dict(raw)
            except (OSError, ValueError, TypeError, KeyError):
                self._caches.pop(target, None)
                return None
            self._caches[target] = (sig, snap)

        if max_age_ms is not None:
            ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
            if (ref_ms - snap.ts_ms) > int(max_age_ms):
                return None
        return snap

    def read_latest(
        self,
        *,
        max_age_ms: int | None = None,
        now_ms: int | None = None,
        prefer_hot: bool | None = None,
    ) -> MarketDataSnapshot | None:
        """Read latest persisted snapshot using ``stat()`` cache; returns ``None`` if missing, corrupt, or stale."""
        use_hot = self.prefer_hot if prefer_hot is None else bool(prefer_hot)
        if use_hot and self.hot_path != self.path:
            hot = self._read_path(self.hot_path, max_age_ms=max_age_ms, now_ms=now_ms)
            if hot is not None:
                return hot
        return self._read_path(self.path, max_age_ms=max_age_ms, now_ms=now_ms)


# --------------------------------------------------------------------------- In-Process Pub/Sub MarketDataBus


class MarketDataBus:
    """In-memory market data state & drop-oldest bounded async pub/sub hub."""

    def __init__(
        self,
        *,
        factor_store: FactorStore | None = None,
        snapshot_store: SharedMarketSnapshotStore | None = None,
        hot_snapshot_store: SharedMarketSnapshotStore | None = None,
        max_stale_ms: int = 10_000,
        max_trades_per_coin: int = 200,
        ignore_spot_index_mids: bool = False,
    ) -> None:
        self.factor_store: FactorStore | None = factor_store
        self.snapshot_store: SharedMarketSnapshotStore | None = snapshot_store
        self.hot_snapshot_store: SharedMarketSnapshotStore | None = hot_snapshot_store
        self.max_stale_ms: int = max(1, int(max_stale_ms))
        self.max_trades_per_coin: int = max(1, int(max_trades_per_coin))
        self.ignore_spot_index_mids: bool = bool(ignore_spot_index_mids)

        self._books: dict[str, BookSnapshot] = {}
        self._depth_cache: dict[str, tuple[float, float, float]] = {}  # coin -> (bid_usd5, ask_usd5, imbalance5)
        self._trades: dict[str, deque[dict[str, Any]]] = {}
        self._mids: dict[str, float] = {}
        self._oracle: dict[str, float] = {}
        self._funding: dict[str, float] = {}
        self._subscribers: set[asyncio.Queue[MarketDataSnapshot]] = set()
        self._subscribed_coins: set[str] | None = None

        self._seq: int = 0
        self._last_ts_ms: int = 0
        self._last_flushed_seq: int = -1
        self._last_hot_flushed_seq: int = -1
        self.ws_connected: bool = False
        self.reconnect_count: int = 0
        self.dropped_messages: int = 0

    @property
    def seq(self) -> int:
        return self._seq

    def subscribe(self, maxsize: int = 16) -> asyncio.Queue[MarketDataSnapshot]:
        """Register a bounded subscriber queue (drop-oldest backpressure prevents WS stalling)."""
        q: asyncio.Queue[MarketDataSnapshot] = asyncio.Queue(maxsize=max(1, int(maxsize)))
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[MarketDataSnapshot]) -> None:
        self._subscribers.discard(q)

    def set_subscribed_coins(self, coins: Sequence[str] | None) -> None:
        """Restrict per-coin book/trade/ctx ingestion to active coins (``None`` disables filtering)."""
        self._subscribed_coins = None if coins is None else {str(c).strip() for c in coins if str(c).strip()}

    def drop_coin_book(self, coin: str) -> None:
        """Remove a coin's cached book/depth/trades/funding/mid when dynamically unsubscribed."""
        self._books.pop(coin, None)
        self._depth_cache.pop(coin, None)
        self._trades.pop(coin, None)
        self._funding.pop(coin, None)
        self._mids.pop(coin, None)
        # No activeAssetCtx follows an unsubscribe: a kept oracle would shadow the live allMids price for good.
        self._oracle.pop(coin, None)
        if self._subscribed_coins is not None:
            self._subscribed_coins.discard(coin)

    def _store_book(
        self,
        coin: str,
        *,
        best_bid: float,
        best_ask: float,
        bid_sz1: float,
        ask_sz1: float,
        bid_usd1: float,
        ask_usd1: float,
        top5_depth_usd: float,
        mid_px: float,
        spread_bps: float,
        imb5: float,
        ts_ms: int,
    ) -> bool:
        self._books[coin] = BookSnapshot(
            coin=coin, best_bid=best_bid, best_ask=best_ask, bid_sz1=bid_sz1, ask_sz1=ask_sz1,
            bid_usd1=bid_usd1, ask_usd1=ask_usd1, top5_depth_usd=top5_depth_usd,
            mid_px=mid_px, spread_bps=spread_bps, imbalance5=imb5, ts_ms=ts_ms,
        )
        if self.factor_store is not None:
            self.factor_store.update(
                coin, ts_ms=ts_ms, bbo_spread_bps=spread_bps, top5_depth_usd=top5_depth_usd, source="market_data_bus",
            )
        return True

    def _ingest_l2_book(self, data: Mapping[str, Any], recv_ms: int) -> bool:
        coin = str(data.get("coin") or "").strip()
        levels = data.get("levels")
        if not coin or (self._subscribed_coins is not None and coin not in self._subscribed_coins) or not (isinstance(levels, list) and len(levels) >= 2 and levels[0] and levels[1]):
            return False
        raw_bids, raw_asks = levels[0][:5], levels[1][:5]
        if not (isinstance(raw_bids, list) and isinstance(raw_asks, list) and raw_bids and raw_asks):
            return False

        bids: list[tuple[float, float]] = []
        asks: list[tuple[float, float]] = []
        for lv in raw_bids:
            parsed = _extract_level_px_sz(lv)
            if parsed is None:
                return False
            bids.append(parsed)
        for lv in raw_asks:
            parsed = _extract_level_px_sz(lv)
            if parsed is None:
                return False
            asks.append(parsed)

        best_bid, bid_sz1 = bids[0]
        best_ask, ask_sz1 = asks[0]
        if best_ask < best_bid:
            return False

        mid_px = 0.5 * (best_bid + best_ask)
        spread_bps = ((best_ask - best_bid) / mid_px) * 1e4
        bid_usd1, ask_usd1 = best_bid * bid_sz1, best_ask * ask_sz1
        bid_usd5 = sum(px * sz for px, sz in bids)
        ask_usd5 = sum(px * sz for px, sz in asks)
        tot5 = bid_usd5 + ask_usd5
        imb5 = (bid_usd5 - ask_usd5) / tot5 if tot5 > 0.0 else 0.0
        raw_ts = _safe_int(data.get("time"), 0)
        self._depth_cache[coin] = (bid_usd5, ask_usd5, imb5)
        return self._store_book(
            coin, best_bid=best_bid, best_ask=best_ask, bid_sz1=bid_sz1, ask_sz1=ask_sz1,
            bid_usd1=bid_usd1, ask_usd1=ask_usd1, top5_depth_usd=min(bid_usd5, ask_usd5),
            mid_px=mid_px, spread_bps=spread_bps, imb5=imb5, ts_ms=raw_ts if raw_ts > 0 else recv_ms,
        )

    def _ingest_bbo(self, data: Mapping[str, Any], recv_ms: int) -> bool:
        coin = str(data.get("coin") or "").strip()
        bbo = data.get("bbo")
        if not coin or (self._subscribed_coins is not None and coin not in self._subscribed_coins) or not (isinstance(bbo, list) and len(bbo) >= 2 and bbo[0] and bbo[1]):
            return False
        bid_lv, ask_lv = _extract_level_px_sz(bbo[0]), _extract_level_px_sz(bbo[1])
        if bid_lv is None or ask_lv is None:
            return False
        best_bid, bid_sz1 = bid_lv
        best_ask, ask_sz1 = ask_lv
        if best_ask < best_bid:
            return False

        mid_px = 0.5 * (best_bid + best_ask)
        spread_bps = ((best_ask - best_bid) / mid_px) * 1e4
        bid_usd1, ask_usd1 = best_bid * bid_sz1, best_ask * ask_sz1
        cached = self._depth_cache.get(coin)
        if cached is not None:
            bid_usd5, ask_usd5, imb5 = max(bid_usd1, cached[0]), max(ask_usd1, cached[1]), cached[2]
        else:
            bid_usd5, ask_usd5 = bid_usd1, ask_usd1
            tot1 = bid_sz1 + ask_sz1
            imb5 = (bid_sz1 - ask_sz1) / tot1 if tot1 > 0.0 else 0.0
        raw_ts = _safe_int(data.get("time"), 0)
        return self._store_book(
            coin, best_bid=best_bid, best_ask=best_ask, bid_sz1=bid_sz1, ask_sz1=ask_sz1,
            bid_usd1=bid_usd1, ask_usd1=ask_usd1, top5_depth_usd=min(bid_usd5, ask_usd5),
            mid_px=mid_px, spread_bps=spread_bps, imb5=imb5, ts_ms=raw_ts if raw_ts > 0 else recv_ms,
        )

    def _ingest_trades(self, items: Sequence[Any], recv_ms: int) -> bool:
        updated = False
        for item in items:
            if not isinstance(item, Mapping):
                continue
            coin = str(item.get("coin") or "").strip()
            if not coin or (self._subscribed_coins is not None and coin not in self._subscribed_coins):
                continue
            px = _opt_pos_float(item.get("px"))
            sz = _opt_pos_float(item.get("sz"))
            if px is None or sz is None:
                continue
            raw_ts = _safe_int(item.get("time"), 0)
            trade_ts = raw_ts if raw_ts > 0 else recv_ms
            side = _normalize_side(item.get("side"))
            tid = _safe_int(item.get("tid"), 0)
            dq = self._trades.get(coin)
            if dq is None:
                dq = deque(maxlen=self.max_trades_per_coin)
                self._trades[coin] = dq
            dq.append(
                {
                    "recv_ms": recv_ms,
                    "trade_time_ms": trade_ts,
                    "time": trade_ts,
                    "coin": coin,
                    "side": side,
                    "px": px,
                    "sz": sz,
                    "notional_usd": px * sz,
                    "tid": tid,
                }
            )
            updated = True
        return updated

    def _ingest_all_mids(self, data: Mapping[str, Any]) -> bool:
        raw_mids = data["mids"] if isinstance(data.get("mids"), Mapping) else data
        if not isinstance(raw_mids, Mapping):
            return False
        updated = False
        for raw_coin, raw_px in raw_mids.items():
            coin = str(raw_coin or "").strip()
            if not coin or (self.ignore_spot_index_mids and coin.startswith("@")):
                continue
            px = _opt_pos_float(raw_px)
            if px is None or self._mids.get(coin) == px:
                continue
            # Keep allMids separate from authoritative activeAssetCtx oraclePx.
            self._mids[coin] = px
            updated = True
        return updated

    def _ingest_active_asset_ctx(self, data: Mapping[str, Any], recv_ms: int) -> bool:
        coin = str(data.get("coin") or "").strip()
        ctx = data["ctx"] if isinstance(data.get("ctx"), Mapping) else data
        if not coin or (self._subscribed_coins is not None and coin not in self._subscribed_coins) or not isinstance(ctx, Mapping):
            return False
        updated = False
        oracle_px = _opt_pos_float(ctx.get("oraclePx"))
        if oracle_px is None:
            oracle_px = _opt_pos_float(ctx.get("markPx"))
        if oracle_px is not None:
            self._oracle[coin] = oracle_px
            updated = True

        funding = _opt_finite_float(ctx.get("funding"))
        if funding is not None:
            self._funding[coin] = funding
            updated = True

        if self.factor_store is not None:
            imp = ctx.get("impactPxs")
            if isinstance(imp, Sequence) and not isinstance(imp, (str, bytes)) and len(imp) >= 2:
                imp_bid = _opt_pos_float(imp[0])
                imp_ask = _opt_pos_float(imp[1])
                if imp_bid is not None and imp_ask is not None and imp_ask >= imp_bid:
                    ref_px = oracle_px or (0.5 * (imp_bid + imp_ask))
                    imp_bps = ((imp_ask - imp_bid) / ref_px) * 1e4
                    self.factor_store.update(
                        coin,
                        ts_ms=recv_ms,
                        impact_spread_bps=round(imp_bps, 3),
                        source="market_data_bus",
                    )
                    updated = True
        return updated

    def _publish_to_subscribers(self, now_ms: int) -> None:
        if not self._subscribers:
            return
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                    self.dropped_messages += 1
                except asyncio.QueueEmpty:
                    pass
        snap = self.snapshot(now_ms=now_ms)
        for q in list(self._subscribers):
            try:
                q.put_nowait(snap)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    self.dropped_messages += 1
                    q.put_nowait(snap)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    self.dropped_messages += 1

    def ingest_ws_message(
        self,
        msg: dict[str, Any],
        *,
        now_ms: int | None = None,
    ) -> bool:
        """Parse one Hyperliquid public WebSocket message and fan out to subscribers."""
        if not isinstance(msg, Mapping):
            return False
        channel = msg.get("channel")
        data = msg.get("data")
        recv_ms = int(now_ms if now_ms is not None else time.time() * 1000)

        updated = False
        if channel == "l2Book" and isinstance(data, Mapping):
            updated = self._ingest_l2_book(data, recv_ms)
        elif channel == "bbo" and isinstance(data, Mapping):
            updated = self._ingest_bbo(data, recv_ms)
        elif channel == "trades" and isinstance(data, list):
            updated = self._ingest_trades(data, recv_ms)
        elif channel == "allMids" and isinstance(data, Mapping):
            updated = self._ingest_all_mids(data)
        elif channel == "activeAssetCtx" and isinstance(data, Mapping):
            updated = self._ingest_active_asset_ctx(data, recv_ms)

        if not updated:
            return False

        self._seq += 1
        if recv_ms > self._last_ts_ms:
            self._last_ts_ms = recv_ms
        self._publish_to_subscribers(recv_ms)
        return True

    def snapshot(self, *, now_ms: int | None = None, hot_only: bool = False) -> MarketDataSnapshot:
        """Build a consistent point-in-time :class:`MarketDataSnapshot` (compact when ``hot_only=True``)."""
        ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        bbo_by_coin = {c: (bk.best_bid, bk.best_ask, bk.ts_ms) for c, bk in self._books.items()}
        books_by_coin = dict(self._books)
        if hot_only:
            recent_trades: dict[str, list[dict[str, Any]]] = {}
            oracle_map = {c: self._oracle[c] if c in self._oracle else self._mids[c] for c in self._books if c in self._oracle or c in self._mids}
            funding_map = {c: self._funding[c] for c in self._books if c in self._funding}
        else:
            recent_trades = {c: [dict(tr) for tr in dq] for c, dq in self._trades.items()}
            oracle_map = {**self._mids, **self._oracle}
            funding_map = dict(self._funding)
        stale_coins = tuple(sorted(c for c, bk in self._books.items() if (ref_ms - bk.ts_ms) > self.max_stale_ms))
        return MarketDataSnapshot(
            seq=self._seq,
            ts_ms=ref_ms,
            bbo_by_coin=bbo_by_coin,
            books_by_coin=books_by_coin,
            recent_trades_by_coin=recent_trades,
            oracle_by_coin=oracle_map,
            funding_by_coin=funding_map,
            stale_coins=stale_coins,
            ws_connected=self.ws_connected,
            reconnect_count=self.reconnect_count,
            dropped_messages=self.dropped_messages,
        )

    def flush_hot_to_store(self, *, now_ms: int | None = None, force: bool = False) -> Path | None:
        """Persist compact subscribed-books snapshot to ``hot_snapshot.json`` when dirty."""
        if self.hot_snapshot_store is None and self.snapshot_store is None:
            return None
        if not force and self._seq == self._last_hot_flushed_seq:
            return None
        hot = self.snapshot(now_ms=now_ms, hot_only=True)
        out = (
            self.hot_snapshot_store.publish(hot)
            if self.hot_snapshot_store is not None
            else self.snapshot_store.publish_hot(hot)  # type: ignore[union-attr]
        )
        self._last_hot_flushed_seq = self._seq
        return out

    def flush_to_store(
        self,
        *,
        now_ms: int | None = None,
        force: bool = False,
        include_hot: bool = True,
    ) -> Path | None:
        """Persist latest snapshot atomically to attached :class:`SharedMarketSnapshotStore` when dirty."""
        if self.snapshot_store is None:
            return None
        if not force and self._seq == self._last_flushed_seq:
            return None
        out = self.snapshot_store.publish(self.snapshot(now_ms=now_ms))
        self._last_flushed_seq = self._seq
        if include_hot:
            self.flush_hot_to_store(now_ms=now_ms, force=force)
        return out

    def sync_paper_adapter(
        self,
        adapter: PaperBookSink,
        *,
        since_trade_ts_ms: int = 0,
    ) -> list[dict[str, Any]]:
        """Push current top-of-book depth and unseen trade prints into a :class:`PaperBookSink`."""
        for bk in self._books.values():
            adapter.update_book(bk.to_l2_top_book())

        cutoff = int(since_trade_ts_ms)
        all_fills: list[dict[str, Any]] = []
        for coin, dq in self._trades.items():
            if not dq:
                continue
            if cutoff <= 0:
                unseen = [dict(tr) for tr in dq]
            else:
                unseen = [
                    dict(tr)
                    for tr in dq
                    if _safe_int(tr.get("time", tr.get("trade_time_ms")), 0) > cutoff
                ]
            if unseen:
                all_fills.extend(adapter.advance_trades(coin, unseen))
        return all_fills


# --------------------------------------------------------------------------- Async WebSocket Daemon


class MarketDataDaemon:
    """Single read-only public Hyperliquid WebSocket daemon feeding :class:`MarketDataBus`."""

    def __init__(
        self,
        bus: MarketDataBus,
        coins: Sequence[str],
        *,
        ws_url: str = HL_PUBLIC_WS_URL,
        flush_interval_sec: float = 0.5,
        full_snapshot_interval_sec: float = 2.5,
        reconnect_base_sec: float = 1.0,
        reconnect_max_sec: float = 30.0,
        ping_interval_sec: float = 20.0,
        max_silent_sec: float = 30.0,
        stable_connection_sec: float = 30.0,
        subscribe_all_mids: bool = True,
        subscribe_active_asset_ctx: bool = False,
        ws_connect_fn: Callable[..., Any] | None = None,
        coin_refresh_fn: Callable[[], Sequence[str] | Awaitable[Sequence[str]]] | None = None,
        coin_refresh_interval_sec: float = 60.0,
    ) -> None:
        clean_url = str(ws_url or HL_PUBLIC_WS_URL).strip()
        if not clean_url.startswith("wss://"):
            raise ValueError(f"MarketDataDaemon requires a read-only wss:// URL, got {clean_url!r}")
        self.bus: MarketDataBus = bus
        self.coins: tuple[str, ...] = tuple(dict.fromkeys(str(c).strip() for c in coins if str(c).strip()))
        self.ws_url: str = clean_url
        self.flush_interval_sec: float = max(0.05, float(flush_interval_sec))
        self.full_snapshot_interval_sec: float = max(self.flush_interval_sec, float(full_snapshot_interval_sec))
        self.reconnect_base_sec: float = max(0.01, float(reconnect_base_sec))
        self.reconnect_max_sec: float = max(self.reconnect_base_sec, float(reconnect_max_sec))
        self.ping_interval_sec: float = max(1.0, float(ping_interval_sec))
        self.max_silent_sec: float = max(0.0, float(max_silent_sec))
        self.stable_connection_sec: float = max(0.0, float(stable_connection_sec))
        self.subscribe_all_mids: bool = bool(subscribe_all_mids)
        self.subscribe_active_asset_ctx: bool = bool(subscribe_active_asset_ctx)
        self._ws_connect_fn: Callable[..., Any] | None = ws_connect_fn
        self.coin_refresh_fn: Callable[[], Sequence[str] | Awaitable[Sequence[str]]] | None = coin_refresh_fn
        self.coin_refresh_interval_sec: float = max(0.05, float(coin_refresh_interval_sec))

    def _open_connection(self) -> Any:
        connect_fn = self._ws_connect_fn
        if connect_fn is None:
            import websockets

            connect_fn = websockets.connect
        return connect_fn(self.ws_url, ping_interval=20, ping_timeout=20, max_size=4 * 1024 * 1024)

    async def _send_coin_sub(self, ws: Any, coin: str, *, method: str = "subscribe") -> None:
        channels = ("bbo", "l2Book", "trades", "activeAssetCtx") if self.subscribe_active_asset_ctx else ("bbo", "l2Book", "trades")
        for sub_type in channels:
            await ws.send(json.dumps({"method": method, "subscription": {"type": sub_type, "coin": coin}}))

    async def _send_subscriptions(self, ws: Any) -> None:
        if self.subscribe_all_mids:
            await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "allMids"}}))
        for coin in self.coins:
            await self._send_coin_sub(ws, coin, method="subscribe")

    async def _refresh_coins(self, ws: Any | None) -> None:
        if self.coin_refresh_fn is None:
            return
        try:
            raw = self.coin_refresh_fn()
            if inspect.isawaitable(raw):
                raw = await raw
        except Exception:
            return
        new_coins = tuple(dict.fromkeys(str(c).strip() for c in raw if str(c).strip()))
        if not new_coins or new_coins == self.coins:
            return
        old_set, new_set = set(self.coins), set(new_coins)
        self.bus.set_subscribed_coins(new_coins)
        for coin in self.coins:
            if coin not in new_set:
                self.bus.drop_coin_book(coin)
                if ws is not None:
                    await self._send_coin_sub(ws, coin, method="unsubscribe")
        for coin in new_coins:
            if coin not in old_set and ws is not None:
                await self._send_coin_sub(ws, coin, method="subscribe")
        self.coins = new_coins

    async def _sleep_interruptible(self, delay_sec: float, stop_event: asyncio.Event, deadline: float | None) -> None:
        wait_s = min(max(0.0, float(delay_sec)), max(0.0, deadline - time.monotonic())) if deadline is not None else max(0.0, float(delay_sec))
        if wait_s <= 0.0 or stop_event.is_set():
            return
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=wait_s)
        except asyncio.TimeoutError:
            pass

    async def run(self, stop_event: asyncio.Event | None = None, *, duration_sec: float | None = None) -> dict[str, Any]:
        """Run the async WebSocket receive/reconnect/flush loop until ``stop_event`` or ``duration_sec``."""
        ev = stop_event if stop_event is not None else asyncio.Event()
        started = time.monotonic()
        deadline = (started + float(duration_sec)) if duration_sec is not None else None
        backoff = self.reconnect_base_sec
        messages_ingested = 0
        flushes = 0
        last_flush = started
        last_full_flush: float | None = None

        def _maybe_flush(now_m: float) -> None:
            nonlocal flushes, last_flush, last_full_flush
            if (now_m - last_flush) < self.flush_interval_sec:
                return
            need_full = last_full_flush is None or (now_m - last_full_flush) >= self.full_snapshot_interval_sec
            if need_full:
                if self.bus.flush_to_store() is not None:
                    flushes += 1
                    last_full_flush = now_m
            elif self.bus.flush_hot_to_store() is not None:
                flushes += 1
            last_flush = now_m

        def _should_stop() -> bool:
            return ev.is_set() or (deadline is not None and time.monotonic() >= deadline)

        try:
            while not _should_stop():
                connected_at: float | None = None
                try:
                    conn_obj = self._open_connection()
                    if inspect.isawaitable(conn_obj) and not isinstance(conn_obj, AbstractAsyncContextManager):
                        conn_obj = await conn_obj
                    async with conn_obj as ws:
                        self.bus.ws_connected = True
                        connected_at = time.monotonic()
                        await self._refresh_coins(None)
                        self.bus.set_subscribed_coins(self.coins)
                        await self._send_subscriptions(ws)
                        if last_full_flush is None and self.bus.flush_to_store(force=True) is not None:
                            flushes += 1
                            last_full_flush = time.monotonic()
                            last_flush = last_full_flush
                        last_ping = time.monotonic()
                        last_data_mono = last_ping
                        last_coin_refresh = last_ping

                        while not _should_stop():
                            now_mono = time.monotonic()
                            # Only quotes count as life: a socket that still answers pings may have lost its feed.
                            if self.max_silent_sec > 0.0 and (now_mono - last_data_mono) >= self.max_silent_sec:
                                raise asyncio.TimeoutError(
                                    f"MarketDataDaemon: no market data for >= {self.max_silent_sec:.1f}s; reconnecting"
                                )
                            if (now_mono - last_ping) >= self.ping_interval_sec:
                                await ws.send(json.dumps({"method": "ping"}))
                                last_ping = now_mono
                            if self.coin_refresh_fn is not None and (now_mono - last_coin_refresh) >= self.coin_refresh_interval_sec:
                                await self._refresh_coins(ws)
                                last_coin_refresh = now_mono

                            _maybe_flush(now_mono)

                            recv_timeout = min(self.flush_interval_sec, 0.5)
                            if deadline is not None:
                                rem = deadline - time.monotonic()
                                if rem <= 0.0:
                                    break
                                recv_timeout = min(recv_timeout, max(0.01, rem))

                            try:
                                raw = await asyncio.wait_for(ws.recv(), timeout=recv_timeout)
                            except asyncio.TimeoutError:
                                raw = None  # nothing yet: skipped below, silence is checked on the next pass

                            if isinstance(raw, bytes):
                                raw_text = raw.decode("utf-8", errors="replace")
                            elif isinstance(raw, str):
                                raw_text = raw
                            elif isinstance(raw, Mapping):
                                raw_text = ""
                            else:
                                continue

                            if isinstance(raw, Mapping):
                                msg = dict(raw)
                            else:
                                try:
                                    msg = json.loads(raw_text)
                                except ValueError:
                                    continue

                            if isinstance(msg, dict) and self.bus.ingest_ws_message(msg):
                                messages_ingested += 1
                                last_data_mono = time.monotonic()

                            _maybe_flush(time.monotonic())
                except asyncio.CancelledError:
                    raise
                except Exception:
                    self.bus.ws_connected = False
                    if self.bus.flush_to_store(force=True) is not None:
                        flushes += 1
                    if _should_stop():
                        break
                    self.bus.reconnect_count += 1
                    # A socket that drops soon after connecting is not a recovery: keep backing off, or a bad
                    # subscription would reconnect every second for ever.
                    if connected_at is not None and time.monotonic() - connected_at >= self.stable_connection_sec:
                        backoff = self.reconnect_base_sec
                    await self._sleep_interruptible(backoff, ev, deadline)
                    backoff = min(self.reconnect_max_sec, backoff * 2.0)
                finally:
                    self.bus.ws_connected = False
        finally:
            self.bus.ws_connected = False
            if self.bus.flush_to_store(force=True) is not None:
                flushes += 1

        return {
            "ws_url": self.ws_url, "coins": list(self.coins), "duration_sec": round(time.monotonic() - started, 3),
            "seq": self.bus.seq, "messages_ingested": messages_ingested, "reconnect_count": self.bus.reconnect_count,
            "dropped_messages": self.bus.dropped_messages, "flushes": flushes,
        }


# --------------------------------------------------------------------------- Shared Bus Snapshot Readers


_BUS_MAP_KEYS: tuple[str, ...] = (
    "bbo_by_coin", "books_by_coin", "oracle_by_coin", "funding_by_coin",
    "mids_by_coin", "mids", "ctxs_by_coin", "asset_ctxs",
)


def load_fresh_bus_snapshot(
    data_root: Path | None = None,
    *,
    max_age_s: float = 30.0,
    now_ms: int | None = None,
) -> dict[str, Any] | None:
    """Load and validate a fresh shared ``MarketDataBus`` snapshot dict (``None`` if missing/stale/corrupt)."""
    if max_age_s < 0.0:
        return None
    candidates: list[Path] = []
    if data_root is not None:
        root = Path(data_root)
        candidates = [root] if root.suffix == ".json" else [
            default_market_snapshot_path(root),
            default_market_snapshot_path(root / "paper"),
        ]
    else:
        for raw_env in (env_data_root(), env_data_dir()):
            if raw_env:
                env_root = Path(raw_env)
                candidates.extend((default_market_snapshot_path(env_root), default_market_snapshot_path(env_root / "paper")))

    ref_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    seen: set[Path] = set()
    for path in candidates:
        if path in seen or not path.is_file():
            seen.add(path)
            continue
        seen.add(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(raw, dict) or _safe_int(raw.get("ts_ms"), 0) <= 0:
            continue
        if any(raw.get(k) is not None and not isinstance(raw.get(k), Mapping) for k in _BUS_MAP_KEYS):
            continue
        if ((ref_ms - _safe_int(raw.get("ts_ms"), 0)) / 1000.0) > float(max_age_s):
            continue
        return raw
    return None


def _first_val(fn: Callable[[Any], float | None], *vals: Any) -> float | None:
    for v in vals:
        out = fn(v)
        if out is not None:
            return out
    return None


def extract_mids_and_ctxs_from_bus(
    snapshot: dict[str, Any],
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Extract normalized per-coin mids and funding/OI/mark/oracle context dicts from a bus snapshot."""
    if not isinstance(snapshot, Mapping):
        return {}, {}

    def _m(key: str) -> Mapping[str, Any]:
        v = snapshot.get(key)
        return v if isinstance(v, Mapping) else {}

    books, bbo, oracle_map, funding_map = _m("books_by_coin"), _m("bbo_by_coin"), _m("oracle_by_coin"), _m("funding_by_coin")
    mids_raw = _m("mids_by_coin") or _m("mids")
    ctxs_raw = _m("ctxs_by_coin") or _m("asset_ctxs")
    mark_map, oi_map, vol_map = _m("mark_by_coin"), _m("oi_by_coin"), _m("day_vol_by_coin")
    snap_ts_ms = max(0, _safe_int(snapshot.get("ts_ms"), 0))

    coins = list(dict.fromkeys(str(c).strip() for src in (books, bbo, mids_raw, ctxs_raw, oracle_map, funding_map, mark_map, oi_map, vol_map) for c in src if str(c or "").strip()))

    mids: dict[str, float] = {}
    ctxs: dict[str, dict[str, Any]] = {}
    for coin in coins:
        bk = books[coin] if isinstance(books.get(coin), Mapping) else {}
        rc = ctxs_raw[coin] if isinstance(ctxs_raw.get(coin), Mapping) else {}
        bbo_e = bbo.get(coin)
        best_bid, best_ask = _opt_pos_float(bk.get("best_bid")), _opt_pos_float(bk.get("best_ask"))
        coin_ts = max(0, _safe_int(bk.get("ts_ms"), 0))
        if (best_bid is None or best_ask is None) and isinstance(bbo_e, (list, tuple)) and len(bbo_e) >= 2:
            bb, ba = _opt_pos_float(bbo_e[0]), _opt_pos_float(bbo_e[1])
            if bb is not None and ba is not None and ba >= bb:
                best_bid, best_ask = bb, ba
                if coin_ts <= 0 and len(bbo_e) >= 3:
                    coin_ts = max(0, _safe_int(bbo_e[2], 0))

        bbo_mid = (0.5 * (best_bid + best_ask)) if (best_bid and best_ask and best_ask >= best_bid) else None
        mid_px = _first_val(_opt_pos_float, bk.get("mid_px"), bbo_mid, mids_raw.get(coin), rc.get("midPx"), rc.get("mid_px"), mark_map.get(coin), rc.get("markPx"), rc.get("mark_px"), oracle_map.get(coin))
        mark_px = _first_val(_opt_pos_float, mark_map.get(coin), rc.get("markPx"), rc.get("mark_px"), mid_px, oracle_map.get(coin))
        oracle_px = _first_val(_opt_pos_float, oracle_map.get(coin), rc.get("oraclePx"), rc.get("oracle_px"), mark_px)
        funding = _first_val(_opt_finite_float, funding_map.get(coin), rc.get("funding"), rc.get("funding_rate_h"))
        oi_usd = _first_val(_opt_nonneg_float, oi_map.get(coin), rc.get("oi_usd"))
        if oi_usd is None and mark_px is not None:
            raw_oi = _opt_nonneg_float(rc.get("openInterest"))
            if raw_oi is not None:
                oi_usd = raw_oi * mark_px
        day_vol_usd = _first_val(_opt_nonneg_float, vol_map.get(coin), rc.get("day_vol_usd"), rc.get("dayNtlVlm"))

        spread_bps = _first_val(_opt_nonneg_float, bk.get("spread_bps"), (((best_ask - best_bid) / bbo_mid) * 1e4) if (bbo_mid and best_bid and best_ask) else None, rc.get("spread_bps"))
        if spread_bps is None:
            imp = rc.get("impactPxs")
            if isinstance(imp, Sequence) and not isinstance(imp, (str, bytes)) and len(imp) >= 2:
                ib, ia = _opt_pos_float(imp[0]), _opt_pos_float(imp[1])
                if ib and ia and ia >= ib:
                    spread_bps = ((ia - ib) / (0.5 * (ia + ib))) * 1e4

        if mid_px is not None:
            mids[coin] = mid_px
        if mid_px is None and mark_px is None and oracle_px is None and funding is None:
            continue

        entry: dict[str, Any] = {"coin": coin, "ts_ms": coin_ts or snap_ts_ms}
        for k, v in (("mid_px", mid_px), ("mark_px", mark_px), ("oracle_px", oracle_px), ("funding", funding), ("funding_rate_h", funding), ("oi_usd", oi_usd), ("day_vol_usd", day_vol_usd), ("spread_bps", spread_bps), ("best_bid", best_bid), ("best_ask", best_ask), ("top5_depth_usd", _opt_nonneg_float(bk.get("top5_depth_usd")))):
            if v is not None:
                entry[k] = v
        if "only_isolated" in rc:
            entry["only_isolated"] = bool(rc.get("only_isolated"))
        if "max_leverage" in rc:
            entry["max_leverage"] = max(1, _safe_int(rc.get("max_leverage"), 10))
        ctxs[coin] = entry

    return mids, ctxs
