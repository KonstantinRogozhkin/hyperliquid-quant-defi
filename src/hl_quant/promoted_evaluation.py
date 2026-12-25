"""Bounded, stateless dispatch for the promoted pool. Only the caller owns the tracker."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import time
from typing import TYPE_CHECKING

import numpy as np

from hl_quant import strategy_sandbox as ss
from hl_quant.alpha.history_window import anchored_start

if TYPE_CHECKING:
    from hl_quant.alpha_families import WideMarket
    from hl_quant.hl_promoted_alpha_pool import PromotedAlphaEntry


@dataclass(frozen=True, slots=True)
class SignalResult:
    weights: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    deferred: str | None = None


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

    if start := anchored_start(market.hours):
        market = ss.slice_market(market, len(market.hours), start_idx=start)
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
            # Research judged the model on the size it returns: scaling a 0.05 book up to 1.0 multiplies its
            # drawdown by twenty. Only leverage above 1.0 is taken away.
            weights = zip(market.coins, values / max(1.0, gross), strict=True)
            return SignalResult({str(coin): float(w) for coin, w in weights if abs(w) > 1e-6})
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
