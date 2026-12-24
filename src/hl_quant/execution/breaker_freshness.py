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


def evaluation_is_stale(latch: Mapping[str, Any], now_ms: int | None) -> bool:
    """Whether ``circuit_breaker.json`` was last evaluated too long before ``now_ms`` (missing time = stale)."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    return ts_ms - as_float(latch.get("evaluated_at_ms")) > MAX_EVALUATION_AGE_MS


def evaluate_before_testnet(data_root: Path) -> None:
    """Evaluate the breaker ahead of a Testnet read, so an outage there cannot freeze the other signals.

    H6 stress and the Autopilot NAV guard do not depend on Testnet. A corrupt latch keeps entries halted by
    itself and must not stop the caller's own monitoring, so it is only logged here; the evaluation after the
    read still raises.
    """
    from hl_quant.hl_circuit_breaker import evaluate_global_circuit_breaker

    try:
        evaluate_global_circuit_breaker(data_root)
    except (OSError, ValueError, RecursionError) as exc:
        _logger.warning("circuit_breaker_evaluation_failed: %s", safe_exc_summary(exc))
