"""Price risk of the coins the XS baskets hold right now.

The live returns of three XS baskets can look unrelated while their current books hold the same coins on
the same side. So the fund also measures the books it holds: today's coin weights on past daily closes.
The closes live in ``hl_benchmarks/coin_closes.json``. The fund's tick refreshes them once per UTC day; the
minute risk watch and the virtual portfolios only read them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
from typing import Any

import numpy as np

from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.num import as_float
from hl_quant.hl_portfolio_netting import risk_underlying

COIN_CLOSES = Path("hl_benchmarks") / "coin_closes.json"
WINDOWS_DAYS = (30, 90)
MIN_RETURNS = 30
# A coin without a month of closes is treated as a volatile alt, never as a calm one.
UNKNOWN_DAILY_VOL = 0.08
MAX_AGE_DAYS = 7
MAX_FETCH_PER_TICK = 25
DAYS_PER_YEAR = 365.0


@dataclass(frozen=True)
class CoinRisk:
    """Daily returns per coin, aligned on the last ``max(WINDOWS_DAYS)`` completed UTC days."""

    returns: Mapping[str, np.ndarray] = field(default_factory=dict)

    def daily_vol(self, coin: str) -> float:
        """The higher of the 30- and 90-day volatility: a quiet month must not hide a jumpy coin."""
        series = self.returns.get(coin)
        return UNKNOWN_DAILY_VOL if series is None else _worst_rms(series)

    def book_vol_pct(self, book: Mapping[str, float]) -> float:
        """Annual volatility (%) of a signed coin book, given as shares of NAV."""
        known = [coin for coin in book if coin in self.returns]
        # Days before a listing count as flat here; the 30-day window is always complete, so it still binds.
        path = sum((float(book[c]) * np.nan_to_num(self.returns[c]) for c in known), np.zeros(max(WINDOWS_DAYS)))
        # Unknown coins get no credit for hedging one another or the rest of the book.
        unknown = sum(abs(float(w)) for coin, w in book.items() if coin not in self.returns) * UNKNOWN_DAILY_VOL
        return 100.0 * math.sqrt(DAYS_PER_YEAR) * (_worst_rms(path) + unknown)


def cap_usage(delta: float, cap: float) -> float:
    """How much of its cap a delta uses. A closed cap is over at any delta."""
    return abs(delta) / cap if cap > 0 else (float("inf") if delta else 0.0)


def _worst_rms(series: np.ndarray) -> float:
    out = 0.0
    for days in WINDOWS_DAYS:
        tail = series[-days:]
        tail = tail[np.isfinite(tail)]
        if tail.size >= MIN_RETURNS:
            out = max(out, float(np.sqrt(np.mean(tail**2))))
    return out


def load_coin_risk(root: Path, now_ms: int) -> CoinRisk:
    """Read the stored closes. A coin with a short, broken or stale history is left out (so it counts as unknown)."""
    stored = dict_or_empty(dict_or_empty(read_json_safe(root / COIN_CLOSES)).get("closes"))
    today = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).date()
    size = max(WINDOWS_DAYS)
    out: dict[str, np.ndarray] = {}
    for symbol, rows in stored.items():
        by_day = {str(r.get("date")): as_float(r.get("close")) for r in rows if isinstance(r, dict)} if isinstance(rows, list) else {}
        # The window ends on the coin's last completed day, at most a week back.
        age = next((n for n in range(1, MAX_AGE_DAYS + 1) if by_day.get(str(today - timedelta(days=n)), 0.0) > 0), None)
        if age is None:
            continue
        # All coins share one calendar, so a late coin cannot shift against the others.
        closes = np.array([by_day.get(str(today - timedelta(days=n)), 0.0) for n in range(size + 1, 0, -1)])
        with np.errstate(divide="ignore", invalid="ignore"):
            rets = np.where((closes[1:] > 0) & (closes[:-1] > 0), closes[1:] / closes[:-1] - 1.0, np.nan)
        if np.count_nonzero(np.isfinite(rets)) >= MIN_RETURNS:
            out[risk_underlying(symbol)] = rets
    return CoinRisk(out)


def held_symbols(root: Path, folders: Iterable[str]) -> list[str]:
    """Symbols with an open position in the given child books."""
    out: dict[str, None] = {}
    for folder in folders:
        child = dict_or_empty(read_json_safe(root / folder / "state.json"))
        for key, pos in dict_or_empty(child.get("positions")).items():
            if isinstance(pos, dict) and (as_float(pos.get("qty")) or as_float(pos.get("notional_usd"))):
                out[str(pos.get("coin") or key)] = None
    return list(out)


def refresh_coin_closes(
    root: Path,
    symbols: Iterable[str],
    fetch: Callable[[tuple[str, ...], int], dict[str, list[dict[str, Any]]]],
    *,
    now_ms: int,
) -> None:
    """Fetch the closes missing for yesterday. Coins that cannot be read keep their last stored history.

    ``fetch(symbols, days)`` returns completed daily ``{date, close}`` bars per symbol.
    """
    path = root / COIN_CLOSES
    stored = dict_or_empty(dict_or_empty(read_json_safe(path)).get("closes"))
    today = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).date()
    last = {s: str(rows[-1].get("date")) for s, rows in stored.items() if isinstance(rows, list) and rows}
    stale = [s for s in dict.fromkeys(symbols) if last.get(s, "") < str(today - timedelta(days=1))]
    if not stale:
        return
    fresh = fetch(tuple(stale[:MAX_FETCH_PER_TICK]), max(WINDOWS_DAYS) + 1)
    if not fresh:
        return
    oldest = str(today - timedelta(days=MAX_AGE_DAYS))
    kept: dict[str, Any] = {s: rows for s, rows in stored.items() if last.get(s, "") >= oldest}
    write_json_atomic(path, {"updated_ms": now_ms, "closes": {**kept, **fresh}})
