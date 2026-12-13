"""Independent reserve admission for the paper fund. No wallet or transaction access."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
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


def sample_peg(root: Path, client: httpx.Client, now_ms: int) -> None:
    """A failed RPC must never turn into a new observation at par."""
    path = root / QUOTE_FILE
    price, _, source = fetch_stable_peg_usdt0_per_usdc(client, include_dislocated=True)
    if not source or source.startswith("fallback") or not math.isfinite(price) or price <= 0:
        # Retain the original timestamp for transient failures, including across restart.
        if not path.exists():
            write_json_atomic(path, {"observed_ms": 0})
        return
    previous = read_json_safe(path) or {}
    deviation = round((price - 1) * 10_000, 4)
    prior_bad = abs(as_float(previous.get("deviation_bps"))) > PEG_LIMIT_BPS
    write_json_atomic(
        path,
        {
            "observed_ms": now_ms,
            "deviation_bps": deviation,
            "confirm_recovery": prior_bad and abs(deviation) <= PEG_LIMIT_BPS,
        },
    )


def reserve_guard(root: Path, now_ms: int) -> ReserveGuard:
    """Use the worker's minute quote and separate, slower protocol health signals."""
    quote = read_json_safe(root / QUOTE_FILE) or {}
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
    frontier = read_json_safe(root / "hl_frontier_history/latest_summary.json") or {}
    for doc in (evm, dict_or_empty(stack.get("inputs"))):
        observed = as_int(doc.get("observed_at_ms"))
        if observed <= 0 or not 0 <= now_ms - observed <= SNAPSHOT_TTL_MS:
            return ReserveGuard("protocol_data_stale", stamp, deviation)
    chain = dict_or_empty(evm.get("chain")) or evm
    if abs(as_float(chain.get("usdt0_peg_discount_bps"))) > PEG_LIMIT_BPS:
        return ReserveGuard("protocol_alert", stamp, deviation)
    if any(
        doc.get("peg_healthy") is False or doc.get("evm_healthy") is False or doc.get("ltv_breach") is True
        for doc in (frontier, evm, chain, stack)
    ):
        return ReserveGuard("protocol_alert", stamp, deviation)
    return ReserveGuard("ok", stamp, deviation)
