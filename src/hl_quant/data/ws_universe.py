"""Keep coin names the exchange does not list out of the public WebSocket subscriptions.

Hyperliquid closes the whole socket when a subscription names an unknown coin, so one wrong name in a
paper book used to cut the live prices of every other coin. The filter reads the listed perps from the
public Info API and fails open: while a listing cannot be read, its coins are kept.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
import sys
import time

import httpx

from hl_quant.common.degradation import note_degraded
from hl_quant.common.http import make_client

INFO_URL = "https://api.hyperliquid.xyz/info"
# The daemon awaits the refresh between messages, and its snapshot counts as stale after 15 s.
REFRESH_BUDGET_SEC = 6.0


def fetch_listed_perps(client: httpx.Client, dexs: set[str]) -> dict[str, frozenset[str]]:
    """``dex -> its perp names`` (``""`` is the main dex); a dex that does not exist maps to an empty set.

    A listing that could not be read is left out. Delisted coins stay in: the socket still accepts them.
    """
    listed: dict[str, frozenset[str]] = {}
    real: set[str] | None = None
    if dexs - {""}:
        try:
            r = client.post(INFO_URL, json={"type": "perpDexs"})
            r.raise_for_status()
            real = {str(d["name"]) for d in r.json() if isinstance(d, dict) and d.get("name")}
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            note_degraded(__name__, "perp_dexs", exc)
    for dex in sorted(dexs):
        if dex and real is not None and dex not in real:
            listed[dex] = frozenset()
            continue
        try:
            r = client.post(INFO_URL, json={"type": "meta", "dex": dex} if dex else {"type": "meta"})
            r.raise_for_status()
            names = frozenset(str(u["name"]) for u in r.json()["universe"])
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            note_degraded(__name__, "dex_meta", exc)
            continue
        if names:
            listed[dex] = names
    return listed


def _dex_of(coin: str) -> str:
    return coin.split(":", 1)[0] if ":" in coin else ""


def _is_perp_name(coin: str) -> bool:
    return not coin.startswith(("@", "#")) and "/" not in coin


class ListedCoins:
    """Async ``coin_refresh_fn`` for the daemon: the wanted coins without the ones Hyperliquid does not list."""

    def __init__(
        self,
        wanted: Callable[[], Sequence[str]],
        *,
        fetch: Callable[[set[str]], dict[str, frozenset[str]]] | None = None,
        ttl_sec: float = 600.0,
    ) -> None:
        self._wanted = wanted
        self._fetch = fetch or self._fetch_http
        self._ttl_sec = ttl_sec
        self._listed: dict[str, frozenset[str]] = {}
        self._read_at: dict[str, float] = {}
        self.dropped: tuple[str, ...] = ()

    @staticmethod
    def _fetch_http(dexs: set[str]) -> dict[str, frozenset[str]]:
        with make_client(timeout=3.0) as client:
            return fetch_listed_perps(client, dexs)

    def resolve(self) -> list[str]:
        coins = list(self._wanted())
        now = time.monotonic()
        dexs = {_dex_of(c) for c in coins if _is_perp_name(c)}
        due = {d for d in dexs if d not in self._read_at or now - self._read_at[d] >= self._ttl_sec}
        if due:
            fresh = self._fetch(due)
            self._listed.update(fresh)
            self._read_at.update(dict.fromkeys(fresh, now))
        dropped = tuple(
            c for c in coins if _is_perp_name(c) and _dex_of(c) in self._listed and c not in self._listed[_dex_of(c)]
        )
        if dropped != self.dropped:
            print(f"[market-data] not listed on Hyperliquid, not subscribed: {list(dropped)}", file=sys.stderr, flush=True)
            self.dropped = dropped
        return [c for c in coins if c not in dropped]

    async def __call__(self) -> list[str]:
        return await asyncio.wait_for(asyncio.to_thread(self.resolve), REFRESH_BUDGET_SEC)
