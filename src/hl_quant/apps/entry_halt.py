"""One read of the circuit breaker per tick of a paper book, and its trace in the book's own state.

While the breaker stops the fund, a book opens nothing and grows nothing; exits, stops, trims, funding and
marks run as usual. The rule itself lives in ``hl_quant.execution.fund_halt``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hl_quant.diagnostics.telemetry.recording import record_gate_rejection
from hl_quant.execution.fund_halt import fund_entry_halt


def halt_note(prev_state: Mapping[str, Any], reason: str, ts_ms: int) -> dict[str, Any]:
    """The ``entry_halt`` part of a state that a book rebuilds from scratch on every tick; empty without a halt."""
    if not reason:
        return {}
    prev = prev_state.get("entry_halt")
    since = prev.get("since_ms") if isinstance(prev, Mapping) else None
    return {"entry_halt": {"reason": reason, "since_ms": since if isinstance(since, int) else ts_ms}}


def stop_entries(state: dict[str, Any], state_dir: Path, ts_ms: int) -> bool:
    """Whether the book may not open or grow positions on this tick. The reason goes into ``state``."""
    reason = fund_entry_halt(state_dir.parent, ts_ms)
    note = halt_note(state, reason, ts_ms)
    state.pop("entry_halt", None)
    if not reason:
        return False
    state.update(note)
    record_gate_rejection(state, ts_ms=ts_ms, symbol="ALL", apr_pct=None, reason="circuit_breaker", detail=reason)
    return True
