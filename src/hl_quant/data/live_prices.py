"""Prices of one market-data snapshot, and whether each of them is live. Moved out of ``hl_live_marks``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import opt_finite_float

# The daemon rewrites the full snapshot every 2.5 s while the feed moves; older than this means it
# stopped, lost the socket or the process is gone.
SNAPSHOT_MAX_AGE_MS = 15_000
# A subscribed coin's order book must have updated this recently for its mid to count as live.
COIN_MAX_AGE_MS = 20_000
# The same for its mid or oracle price: the exchange resends them unchanged, allMids every 5-12 s and contexts every second.
PRICE_MAX_AGE_MS = 60_000


class LivePriceMissing(RuntimeError):
    """A price that a check cannot do without is not live."""


@dataclass(frozen=True)
class LiveMarks:
    """Prices read from one daemon snapshot, with what is needed to judge if each one is live."""

    now_ms: int
    snapshot_ts_ms: int | None = None
    ws_connected: bool = False
    source: str | None = None
    book_mid: dict[str, tuple[float, int]] = field(default_factory=dict)
    mids: dict[str, float] = field(default_factory=dict)
    mid_ts: dict[str, int] | None = None  # when each of ``mids`` was last received; ``None``: all read just now

    @property
    def snapshot_age_ms(self) -> int | None:
        return None if self.snapshot_ts_ms is None else max(0, self.now_ms - self.snapshot_ts_ms)

    @property
    def available(self) -> bool:
        """The snapshot is fresh and the daemon's socket is connected."""
        age = self.snapshot_age_ms
        return age is not None and age <= SNAPSHOT_MAX_AGE_MS and self.ws_connected

    def require(self, coin: str) -> float:
        """The live price of ``coin``; ``LivePriceMissing`` when the daemon is down or has no price for it."""
        px, live = self.price(coin)
        if px is None or not live:
            raise LivePriceMissing(coin)
        return px

    def price(self, coin: str) -> tuple[float | None, bool]:
        """``(price, is_live)``; a price that is not live is returned as ``(None, False)``."""
        if not self.available:
            return None, False
        book = self.book_mid.get(coin)
        if book is not None and book[0] > 0.0 and (self.now_ms - book[1]) <= COIN_MAX_AGE_MS:
            return book[0], True
        mid = self.mids.get(coin)
        if mid is not None and mid > 0.0 and (
            self.mid_ts is None or (self.now_ms - self.mid_ts.get(coin, 0)) <= PRICE_MAX_AGE_MS
        ):
            return mid, True
        return None, False

    def status(self) -> dict[str, Any]:
        age = self.snapshot_age_ms
        if self.source is None:
            state = "missing"
        elif not self.ws_connected:
            state = "disconnected"
        elif age is None or age > SNAPSHOT_MAX_AGE_MS:
            state = "stale"
        else:
            state = "live"
        return {
            "state": state,
            "live": state == "live",
            "snapshot_age_s": None if age is None else round(age / 1000.0, 1),
            "max_age_s": SNAPSHOT_MAX_AGE_MS / 1000.0,
            "coins": len(set(self.book_mid) | set(self.mids)),
        }


def _parse_snapshot(raw: dict[str, Any], *, now_ms: int, source: str) -> LiveMarks:
    book_mid: dict[str, tuple[float, int]] = {}
    for coin, book in dict_or_empty(raw.get("books_by_coin")).items():
        if not isinstance(book, dict):
            continue
        bid = opt_finite_float(book.get("best_bid"))
        ask = opt_finite_float(book.get("best_ask"))
        mid = opt_finite_float(book.get("mid_px"))
        if (mid is None or mid <= 0.0) and bid and ask and bid > 0.0 and ask >= bid:
            mid = (bid + ask) / 2.0
        ts = opt_finite_float(book.get("ts_ms"))
        if mid is not None and mid > 0.0 and ts is not None:
            book_mid[str(coin)] = (float(mid), int(ts))
    mids: dict[str, float] = {}
    for coin, value in dict_or_empty(raw.get("oracle_by_coin")).items():
        px = opt_finite_float(value)
        if px is not None and px > 0.0:
            mids[str(coin)] = float(px)
    # Absent only in a snapshot of the previous release, which the daemon replaces seconds after a deploy.
    raw_ts = raw.get("price_ts_by_coin")
    mid_ts = {str(c): int(opt_finite_float(t) or 0) for c, t in raw_ts.items()} if isinstance(raw_ts, dict) else None
    ts_ms = opt_finite_float(raw.get("ts_ms"))
    return LiveMarks(
        now_ms=now_ms,
        snapshot_ts_ms=None if ts_ms is None else int(ts_ms),
        ws_connected=bool(raw.get("ws_connected")),
        source=source,
        book_mid=book_mid,
        mids=mids,
        mid_ts=mid_ts,
    )
