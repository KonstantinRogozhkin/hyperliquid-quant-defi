"""What the models of the promoted pool see, and which part of their live record counts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.num import as_float

if TYPE_CHECKING:
    from hl_quant.promoted_evaluation import SignalResult

# The day's coins of the pool's models, next to model_tracker.json; the market fetch loads their history.
MODEL_UNIVERSE_FILE = "model_universe.json"
DAY_MS = 24 * 3_600_000


def daily_model_universe(state_dir: Path | None, eligible_coins: Sequence[str], now_ms: int) -> list[str]:
    """Coins the models see today: every coin that passed the book's filters since the previous UTC midnight.

    Those filters (24h volume near the floor, spread, stop cooldown) change the set on more than half of the
    hourly ticks, and each change re-ranks every model and opens or closes its fixed pairs. They limit what
    the book trades, not what the models look at: the caller drops the coins that do not pass now.
    """
    if state_dir is None:
        return list(eligible_coins)
    path = state_dir / MODEL_UNIVERSE_FILE
    doc = read_json_safe(path) or {}
    today = now_ms // DAY_MS
    passed = {c: int(as_float(ts)) for c, ts in dict_or_empty(doc.get("last_passed_ms")).items()}
    passed.update(dict.fromkeys(eligible_coins, now_ms))
    passed = {c: ts for c, ts in passed.items() if ts >= (today - 1) * DAY_MS}
    coins = doc.get("coins") if doc.get("day") == today else None
    if not coins:
        coins = sorted(passed)
    write_json_atomic(path, {"day": today, "coins": coins, "last_passed_ms": passed})
    return [str(c) for c in coins]


def defer_broken_sandbox(signals: Iterable[SignalResult]) -> list[SignalResult]:
    """Most models failing in one tick is a broken sandbox, not broken models.

    Three such ticks would quarantine all of them until their code changes. Their records wait for the next
    tick instead, as they do when the time budget runs out.
    """
    out = list(signals)
    failed = sum(1 for s in out if s.error)
    if failed > max(3, sum(1 for s in out if not s.deferred) // 2):
        return [replace(s, error=None, deferred="sandbox") if s.error else s for s in out]
    return out


def unit_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """The ensemble gives each model an equal share of capital; the tracker follows it at its own size."""
    gross = sum(abs(w) for w in weights.values())
    return {c: w / gross for c, w in weights.items()}


def hours_in_market(ret_hist: Sequence[float], dt_hist: Sequence[float]) -> list[float]:
    """Length of each step with a return (gaps count as 2h). An hour without a position proves nothing."""
    return [min(dt, 2.0) for ret, dt in zip(ret_hist, dt_hist, strict=False) if ret != 0.0 and dt > 0.0]


def risk_scale(r: np.ndarray) -> float:
    """Newey-West with a sample variance floor so negative autocorrelation never boosts admission."""
    centered = r - r.mean()
    variance = float(np.var(r, ddof=1))
    lags = min(len(r) - 1, max(1, int(4 * (len(r) / 100) ** (2 / 9))))
    extra = sum(
        2 * (1 - k / (lags + 1)) * float(centered[k:] @ centered[:-k]) / len(r)
        for k in range(1, lags + 1)
    )
    return math.sqrt(variance + max(0.0, extra))
