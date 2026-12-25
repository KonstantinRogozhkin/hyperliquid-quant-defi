"""Keep the global circuit breaker evaluated while Testnet is down, and distrust an old evaluation."""

from __future__ import annotations

from collections.abc import Mapping
import logging
from pathlib import Path
import time
from typing import Any

from hl_quant.common.num import as_float
from hl_quant.log_safety import safe_exc_summary

_logger = logging.getLogger(__name__)

# The breaker is evaluated every 7-8 minutes. A file older than this says nothing about the present, so it stops
# entries instead of vouching for them.
MAX_EVALUATION_AGE_MS = 45 * 60_000
STALE_EVALUATION = "stale_circuit_breaker_evaluation"
# The market stress scan (every 15 minutes) stopped: the breaker is evaluated on time, but on old data.
H6_FEED_STALE = "h6_feed_stale"


def evaluation_is_stale(latch: Mapping[str, Any], now_ms: int | None) -> bool:
    """Whether ``circuit_breaker.json`` was last evaluated too long before ``now_ms`` (missing time = stale)."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    return ts_ms - as_float(latch.get("evaluated_at_ms")) > MAX_EVALUATION_AGE_MS


def h6_feed_gap(snapshot: Any, now_ms: int) -> str:
    """Why the H6 rows of an on-chain snapshot say nothing about the present; empty when they are fresh.

    ``h6_ts_ms`` is newer than ``ts_ms`` when only the market part of the scan succeeded.
    """
    if not isinstance(snapshot, Mapping):
        return "unreadable"
    seen_ms = max(as_float(snapshot.get("ts_ms")), as_float(snapshot.get("h6_ts_ms")))
    if seen_ms <= 0:
        return "no_timestamp"
    age_ms = now_ms - seen_ms
    return f"age={age_ms / 60_000:.0f}min" if age_ms > MAX_EVALUATION_AGE_MS else ""


def tripped_only_by(latch: Mapping[str, Any], codes: frozenset[str]) -> bool:
    """Whether every recorded reason of a trip is one of ``codes`` (a trip without reasons never is)."""
    reasons = latch.get("reasons") or []
    return bool(codes and reasons) and all(isinstance(r, dict) and r.get("code") in codes for r in reasons)


def refresh_circuit_breaker(data_root: Path, *, now_ms: int | None = None) -> None:
    """Evaluate the breaker without any network read, so a Testnet outage cannot freeze the other signals.

    H6 stress and the Autopilot NAV guard do not depend on Testnet. The two Testnet monitors call this before
    their first request (a hung one is killed by the job timeout), the paper MM tick on every run, a paper book
    only when the evaluation it finds is stale. A corrupt latch keeps entries halted by itself and must not stop
    the caller, so it is only logged here.
    """
    from hl_quant.hl_circuit_breaker import evaluate_global_circuit_breaker

    try:
        evaluate_global_circuit_breaker(data_root, now_ms=now_ms)
    except (OSError, ValueError, RecursionError) as exc:
        _logger.warning("circuit_breaker_evaluation_failed: %s", safe_exc_summary(exc))
