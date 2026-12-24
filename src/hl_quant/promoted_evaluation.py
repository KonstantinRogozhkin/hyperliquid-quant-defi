"""Bounded, stateless dispatch for the promoted pool. Only the caller owns the tracker."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import time
from typing import TYPE_CHECKING

import numpy as np

from hl_quant import strategy_sandbox as ss

if TYPE_CHECKING:
    from hl_quant.alpha_families import WideMarket
    from hl_quant.hl_promoted_alpha_pool import PromotedAlphaEntry


MS_PER_HOUR = 3_600_000
HISTORY_ANCHOR_HOURS = 168
MIN_HISTORY_HOURS = 672  # the longest model lookback fits in it


@dataclass(frozen=True, slots=True)
class SignalResult:
    weights: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    deferred: str | None = None


def anchor_history(market: WideMarket) -> WideMarket:
    """Start the history on a fixed weekly boundary (UTC epoch weeks) when enough hours remain after it.

    Models with memory (previous portfolio with an EMA or a deadband) begin from flat at the first row. A window that
    slides every hour hands them another "previous portfolio" every hour, and the live book churns for no reason.
    """
    week_ms = HISTORY_ANCHOR_HOURS * MS_PER_HOUR
    anchor_ms = -(-int(market.hours[0]) // week_ms) * week_ms
    start = int(np.searchsorted(np.asarray(market.hours), anchor_ms))
    if start == 0 or len(market.hours) - start < MIN_HISTORY_HOURS:
        return market
    return ss.slice_market(market, len(market.hours), start_idx=start)


def evaluate_signals(
    entries: Sequence[PromotedAlphaEntry],
    market: WideMarket | None,
    prices: Mapping[str, float],
    *,
    min_assets: int,
    timeout: float,
    budget: float,
) -> Iterator[SignalResult]:
    """Return results in registry order, with a single wall clock budget for all sandbox processes."""
    if market is None or len(market.hours) < 25 or len(prices) < max(4, min_assets):
        for _ in entries:
            yield SignalResult(deferred="market")
        return

    market = anchor_history(market)
    valid = np.array([prices.get(c, 0.0) > 0.0 for c in market.coins], dtype=bool)
    deadline = time.monotonic() + budget

    def evaluate(entry: PromotedAlphaEntry) -> SignalResult:
        remaining = deadline - time.monotonic()
        if remaining < 1.0:
            return SignalResult(deferred="budget")
        try:
            # Each invocation keeps its own isolated child and temporary directory. Only read the last bar.
            frame, _ = ss.run_strategy_on_wide_market(
                entry.source, market, config=entry.config, timeout_seconds=min(timeout, remaining)
            )
            values = frame.loc[market.hours[-1]].reindex(market.coins).to_numpy(dtype=float, copy=True)
            if not np.isfinite(values[valid]).all():
                return SignalResult(error="non_finite_signal")
            values[~valid] = 0.0
            values[valid] -= float(values[valid].mean())
            gross = float(np.sum(np.abs(values)))
            if gross <= 1e-6:
                return SignalResult()
            return SignalResult({
                str(coin): float(weight)
                for coin, weight in zip(market.coins, values / gross, strict=True)
                if abs(weight) > 1e-6
            })
        except (ss.StrategySandboxError, ValueError, KeyError, IndexError) as exc:
            if remaining < timeout and str(exc) == f"strategy execution timed out after {remaining:.1f}s":
                return SignalResult(deferred="budget")
            return SignalResult(error=f"{type(exc).__name__}:{exc}")

    if not entries:
        return

    with ss.shared_wide_market_npz(market):
        if len(entries) < 2 or budget < 2 * timeout:
            yield from map(evaluate, entries)
        else:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="pool-sandbox") as executor:
                yield from executor.map(evaluate, entries)
