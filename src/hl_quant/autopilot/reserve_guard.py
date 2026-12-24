"""Independent reserve admission for the paper fund. No wallet or transaction access."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import httpx

from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.hl_hyperevm_defi import fetch_stable_peg_usdt0_per_usdc

CASH = "uninvested_cash"
PEG_LIMIT_BPS = 50.0
PEG_TTL_MS = 300_000
SNAPSHOT_TTL_MS = 300 * 60_000
QUOTE_FILE = "hl_autopilot/reserve_peg.json"


@dataclass(frozen=True)
class ReserveGuard:
    reason: str
    observed_ms: int
    deviation_bps: float | None

    @property
    def blocked(self) -> bool:
        return self.reason != "ok"

    def public(self) -> dict[str, Any]:
        return {
            "blocked": self.blocked,
            "reason": self.reason,
            "observed_ms": self.observed_ms,
            "usdt0_per_usdc_deviation_bps": self.deviation_bps,
        }

    @classmethod
    def from_snapshot(cls, market: dict[str, Any] | None, now_ms: int) -> ReserveGuard | None:
        """The fund tick's own verdict for ``now_ms``, published with its market snapshot; ``None`` without one.

        The portfolio job may run on that snapshot up to three hours later. The minute quotes of that moment are gone
        by then, and the protocol snapshots may be newer than it.
        """
        doc = dict_or_empty((market or {}).get("reserve_guard"))
        if as_int(doc.get("as_of_ms")) != now_ms or not doc.get("reason"):
            return None
        deviation = as_float(doc.get("usdt0_per_usdc_deviation_bps"), math.nan)
        return cls(str(doc["reason"]), as_int(doc.get("observed_ms")), deviation if math.isfinite(deviation) else None)


def sample_peg(root: Path, client: httpx.Client, now_ms: int | None = None) -> None:
    """A failed RPC must never turn into a new observation at par."""
    path = root / QUOTE_FILE
    price, _, source = fetch_stable_peg_usdt0_per_usdc(client, include_dislocated=True)
    if not source or source.startswith("fallback") or not math.isfinite(price) or price <= 0:
        # Retain the original timestamp for transient failures, including across restart.
        if not path.exists():
            write_json_atomic(path, {"observed_ms": 0})
        return
    # Timestamp the completed observation, not the RPC start. A portfolio may still be
    # processing the preceding tick when the independent minute sampler publishes.
    if now_ms is None:
        now_ms = int(time.time() * 1000)
    previous = read_json_safe(path) or {}
    previous_ms = as_int(previous.get("observed_ms"))
    if previous_ms > now_ms:
        return
    if previous_ms == now_ms and abs((price - 1) * 10_000) <= PEG_LIMIT_BPS:
        # A duplicate cannot clear an alert or confirm recovery twice.
        return
    # Keep flat samples in the same atomic file copied by freeze_inputs. Never nest
    # histories or recompute a recovery flag from a different pair of observations.
    history = _peg_history(previous)
    if 0 < previous_ms < now_ms:
        history.append({k: previous.get(k) for k in ("observed_ms", "deviation_bps", "confirm_recovery")})
    deviation = round((price - 1) * 10_000, 4)
    prior_bad = abs(as_float(previous.get("deviation_bps"))) > PEG_LIMIT_BPS
    write_json_atomic(
        path,
        {
            "observed_ms": now_ms,
            "deviation_bps": deviation,
            "confirm_recovery": prior_bad and abs(deviation) <= PEG_LIMIT_BPS,
            "history": history[-6:],
        },
    )


def _peg_history(quote: dict[str, Any]) -> list[dict[str, Any]]:
    rows = quote.get("history")
    return [row for row in rows[-6:] if isinstance(row, dict)] if isinstance(rows, list) else []


def reserve_guard(root: Path, now_ms: int) -> ReserveGuard:
    """Use the worker's minute quote and the slower HyperEVM scan (its own peg reading and both snapshots' age).

    Nothing here watches an LTV or a protocol outage: no scan measures them, so there is no signal to read. Looped
    lots are kept in check by their borrow rate instead (``portfolio.yield_stack_mix``).
    """
    quote = read_json_safe(root / QUOTE_FILE) or {}
    stamp = as_int(quote.get("observed_ms"))
    if stamp > now_ms:
        # Select by time only. An unhealthy as-of quote must never be skipped in
        # favour of a healthy older one. The original TTL and all gates apply below.
        quote = max(
            (row for row in _peg_history(quote) if 0 < as_int(row.get("observed_ms")) <= now_ms),
            key=lambda row: as_int(row["observed_ms"]),
            default=quote,
        )
        stamp = as_int(quote.get("observed_ms"))
    deviation = as_float(quote.get("deviation_bps"), math.nan)
    if not math.isfinite(deviation) or stamp <= 0 or not 0 <= now_ms - stamp <= PEG_TTL_MS:
        return ReserveGuard("peg_unavailable", stamp, None)
    if abs(deviation) > PEG_LIMIT_BPS:
        return ReserveGuard("peg_deviation", stamp, deviation)
    if quote.get("confirm_recovery"):
        return ReserveGuard("confirm_recovery", stamp, deviation)
    evm = read_json_safe(root / "hl_hyperevm_defi/snapshot.json") or {}
    stack = read_json_safe(root / "hl_hyperevm_yield_stack/snapshot.json") or {}
    for doc in (evm, dict_or_empty(stack.get("inputs"))):
        observed = as_int(doc.get("observed_at_ms"))
        if observed <= 0 or not 0 <= now_ms - observed <= SNAPSHOT_TTL_MS:
            return ReserveGuard("protocol_data_stale", stamp, deviation)
    chain = dict_or_empty(evm.get("chain")) or evm
    if abs(as_float(chain.get("usdt0_peg_discount_bps"))) > PEG_LIMIT_BPS:
        return ReserveGuard("protocol_alert", stamp, deviation)
    return ReserveGuard("ok", stamp, deviation)
