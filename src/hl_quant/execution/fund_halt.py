"""Which trips of the global circuit breaker stop the live paper fund and its paper books.

The breaker also watches the separate Testnet account. Its problems stop Testnet only (owner's decision of
2026-12-24); every other reason stops new risk in the fund and in the books alike. The evaluation writes that
view into ``circuit_breaker.json`` as ``fund``: the shared latch cannot tell the two apart, because a Testnet
halt keeps a long-gone market stress among its reasons until the operator clears it, and a Testnet price
divergence replaces the reasons of a running market pause.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hl_quant.common.num import as_float
from hl_quant.execution.breaker_freshness import H6_FEED_STALE, STALE_EVALUATION, refresh_circuit_breaker

TESTNET_ACCOUNT_CODES: frozenset[str] = frozenset(
    {
        "reconciliation_drift",
        "drawdown_kill_switch",
        "corrupt_drawdown_pct",
        "capital_floor_breach",
        "mark_oracle_divergence",
    }
)
# These end by themselves: the stale feed with the next scan, the others after the pause. Any other latched
# reason waits for the operator.
_FEED_CODES: frozenset[str] = frozenset({H6_FEED_STALE})
_SELF_CLEARING_CODES: frozenset[str] = _FEED_CODES | {"h6_critical_stress", "nav_guard_triggered", "cooldown_active"}


def _has_code(reason: object, codes: frozenset[str]) -> bool:
    return isinstance(reason, Mapping) and reason.get("code") in codes


def fund_view(latch: Mapping[str, Any]) -> dict[str, Any]:
    """The latch as the fund and its books see it (a trip without reasons stops them too)."""
    reasons = latch.get("reasons") or []
    left = [r for r in reasons if not _has_code(r, TESTNET_ACCOUNT_CODES)]
    own = latch.get("fund")
    if not (isinstance(own, dict) and isinstance(own.get("tripped"), bool) and isinstance(own.get("reasons"), list)):
        own = {}  # written by hand or before Dec 24, 2026
    else:
        # It knows which market reasons have ended. What it does not know is a latch set by hand: that one counts.
        by_hand = [r for r in left if not _has_code(r, _SELF_CLEARING_CODES) and r not in own["reasons"]]
        left = [*own["reasons"], *by_hand]
    tripped = bool(own.get("tripped")) or (bool(latch.get("tripped")) and (bool(left) or not reasons))
    return {**latch, **own, "tripped": tripped, "reasons": left}


def fund_section(
    prev: Mapping[str, Any], observed: Sequence[dict[str, str]], *, ts_ms: int, cooldown_ms: int, same_cfg: bool
) -> dict[str, Any]:
    """The ``fund`` part of a new evaluation: ``observed`` signals of this moment, else what is still in force."""
    before = fund_view(prev)
    was_tripped = bool(before.get("tripped"))
    latched = bool(prev.get("manual_ack_required")) or prev.get("severity") in ("halted", "halt")
    held = [r for r in before["reasons"] if was_tripped and latched and not _has_code(r, _SELF_CLEARING_CODES)]
    live = [r for r in observed if not _has_code(r, TESTNET_ACCOUNT_CODES)]
    until = int(as_float(before.get("cooldown_until_ms"))) if was_tripped and same_cfg else 0
    if any(not _has_code(r, _FEED_CODES) for r in live):
        until = ts_ms + cooldown_ms
    elif until > ts_ms:
        held = [r for r in before["reasons"] if not _has_code(r, _FEED_CODES)]
    else:
        until = 0
    reasons = [*held, *(r for r in live if r not in held)]
    tripped = bool(reasons) or until > 0 or (was_tripped and latched and not before["reasons"])
    since = int(as_float(before.get("tripped_at_ms"))) if was_tripped else 0
    return {
        "tripped": tripped,
        "reasons": reasons,
        "tripped_at_ms": (since or ts_ms) if tripped else 0,
        "cooldown_until_ms": until,
    }


def fund_entry_halt(data_root: Path, now_ms: int) -> str:
    """Why the fund's paper books may not open or grow positions now; empty when they may.

    A book calls this once per tick. An evaluation that went stale is renewed here first: the jobs that keep it
    fresh belong to Testnet and the paper MM, and their outage says nothing about the market.
    """
    from hl_quant.hl_circuit_breaker import is_entries_halted

    halted, reason = is_entries_halted(data_root, now_ms=now_ms, fund=True)
    if halted and reason == STALE_EVALUATION:
        refresh_circuit_breaker(data_root, now_ms=now_ms)
        halted, reason = is_entries_halted(data_root, now_ms=now_ms, fund=True)
    return (reason or "halted") if halted else ""
