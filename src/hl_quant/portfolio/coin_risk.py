"""Price risk of the coins the XS baskets hold right now.

The live returns of three XS baskets can look unrelated while their current books hold the same coins on
the same side. So the fund also measures the books it holds: today's coin weights on past daily closes.
The closes live in ``hl_benchmarks/coin_closes.json``; the benchmark closes the tick already collects fill in
for coins missing there. The fund's tick refreshes the file once per UTC day; the minute risk watch and the
virtual portfolios only read it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import math
from pathlib import Path
from typing import Any

import numpy as np

from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.num import as_float
from hl_quant.hl_portfolio_netting import risk_underlying

COIN_CLOSES = Path("hl_benchmarks") / "coin_closes.json"
BENCHMARK_CLOSES = Path("hl_benchmarks") / "daily_closes.json"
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
        path = np.zeros(0)
        if known:
            days = np.column_stack([self.returns[coin] for coin in known])
            # End on the last day every coin has: a day not fetched yet must not pass for a calm one.
            # Gaps and the days before a listing do count as flat.
            end = min(int(np.flatnonzero(np.isfinite(days[:, i]))[-1]) for i in range(len(known))) + 1
            path = np.nan_to_num(days[:end]) @ np.array([float(book[coin]) for coin in known])
        # Unknown coins get no credit for hedging one another or the rest of the book.
        unknown = sum(abs(float(w)) for coin, w in book.items() if coin not in self.returns) * UNKNOWN_DAILY_VOL
        return 100.0 * math.sqrt(DAYS_PER_YEAR) * (_worst_rms(path) + unknown)


def coin_cap(daily_vol: float, flat_cap: float, risk_cap: float) -> float:
    """Largest net delta of one coin, as a share of NAV. ``risk_cap`` limits delta times daily volatility; 0 disables it."""
    return min(flat_cap, risk_cap / max(daily_vol, 1e-6)) if risk_cap > 0.0 else flat_cap


def cap_usage(delta: float, cap: float) -> float:
    """How much of its cap a delta uses. A closed cap is over at any delta."""
    return abs(delta) / cap if cap > 0 else (float("inf") if delta else 0.0)


def _worst_rms(series: np.ndarray) -> float:
    """Volatility over the last 30 and 90 days that have a price, whichever is higher."""
    seen = series[np.isfinite(series)]
    return max((float(np.sqrt(np.mean(seen[-days:] ** 2))) for days in WINDOWS_DAYS if seen.size), default=0.0)


def _last_day(rows: Any) -> str:
    last = rows[-1] if isinstance(rows, list) and rows else None
    return str(last.get("date") or "") if isinstance(last, dict) else ""


def stored_closes(root: Path) -> dict[str, Any]:
    """Coin closes plus the benchmark ones; for a coin in both files the fresher history wins."""
    out = dict(dict_or_empty(dict_or_empty(read_json_safe(root / BENCHMARK_CLOSES)).get("benchmarks")))
    for symbol, rows in dict_or_empty(dict_or_empty(read_json_safe(root / COIN_CLOSES)).get("closes")).items():
        if _last_day(rows) >= _last_day(out.get(symbol)):
            out[symbol] = rows
    return out


def load_coin_risk(root: Path, now_ms: int) -> CoinRisk:
    """Read the stored closes. A coin with a short, broken or stale history is left out (so it counts as unknown)."""
    stored = stored_closes(root)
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
    """Symbols with an open position in the given child books, hedges of the Micro-Alpha book included."""
    out: dict[str, None] = {}
    for folder in folders:
        child = dict_or_empty(read_json_safe(root / folder / "state.json"))
        for book in ("positions", "settlement_positions"):
            for key, pos in dict_or_empty(child.get(book)).items():
                if not isinstance(pos, dict) or pos.get("status") == "resting_alo":
                    continue
                if any(as_float(pos.get(size)) for size in ("qty", "notional_usd", "signed_notional_usd")):
                    out[str(pos.get("coin") or key)] = None
                    if pos.get("beta_hedged") and pos.get("hedge_coin"):
                        out[str(pos["hedge_coin"])] = None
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
    doc = dict_or_empty(read_json_safe(path))
    own = dict_or_empty(doc.get("closes"))
    tried = {str(s): as_float(ms) for s, ms in dict_or_empty(doc.get("tried_ms")).items()}
    today = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).date()
    stored = stored_closes(root)
    stale = [s for s in dict.fromkeys(symbols) if _last_day(stored.get(s)) < str(today - timedelta(days=1))]
    if not stale:
        return
    # Longest-waiting first, so coins that keep failing cannot hold every slot.
    batch = sorted(stale, key=lambda s: tried.get(s, 0.0))[:MAX_FETCH_PER_TICK]
    fresh = fetch(tuple(batch), max(WINDOWS_DAYS) + 1)
    oldest = str(today - timedelta(days=MAX_AGE_DAYS))
    kept = {s: rows for s, rows in own.items() if _last_day(rows) >= oldest}
    write_json_atomic(
        path,
        {
            "updated_ms": now_ms,
            "closes": {**kept, **fresh},
            "tried_ms": {s: now_ms if s in batch else tried.get(s, 0.0) for s in stale},
        },
    )


def roll_coin_closes(
    source_root: Path, target_root: Path, day_closes: Mapping[str, list[float]], start_ms: int, days: int
) -> None:
    """Extend a simulation's own copy of the closes by the ``days`` UTC days it has completed since ``start_ms``.

    Without them every coin turns stale a week into the simulation and is sized as an unknown, 8%-a-day coin.
    A simulated coin gets its simulated closes (``day_closes``, the start's day first); for any other the
    history moves forward and keeps its volatility.
    """
    start = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc).date()
    rolled: dict[str, list[dict[str, Any]]] = {}
    for coin, raw in stored_closes(source_root).items():
        rows = [r for r in raw if isinstance(r, dict) and r.get("date")] if isinstance(raw, list) else []
        if coin in day_closes:
            past = [r for r in rows if str(r["date"]) < str(start)]
            done = enumerate(day_closes[coin][:days])
            rolled[coin] = past + [{"date": str(start + timedelta(days=i)), "close": px} for i, px in done]
        else:
            rolled[coin] = [{**r, "date": str(date.fromisoformat(str(r["date"])[:10]) + timedelta(days=days))} for r in rows]
    write_json_atomic(target_root / COIN_CLOSES, {"closes": rolled})
