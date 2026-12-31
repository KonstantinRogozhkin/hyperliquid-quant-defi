"""What the last rebalances did to each sleeve, so the next one does not undo it.

Two questions of the Autopilot's rebalance: was this sleeve bought, sold or cut by a risk limit only hours ago,
and did the model move its targets or did prices move the holdings. The booking stage answers both for the journal
and the decision stage for the gate, from the same functions.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from hl_quant.common.io import dict_or_empty
from hl_quant.common.num import as_float, as_int

logger = logging.getLogger(__name__)

_CASH_RESERVES = frozenset({"tier0_lending_reserve", "uninvested_cash"})
_RESERVES = _CASH_RESERVES | {"hlp_savings_reserve", "hyperevm_yield_stack"}
# A sleeve is not traded back within this many hours of the trade it would undo.
REVERSAL_GUARD_HOURS = 6.0
# Weight change (share of NAV) that counts as a trade of the sleeve.
MIN_SLEEVE_TRADE_WEIGHT = 0.005
# ``trigger_reason`` of a leftover sold between rebalances. It is a row of ``rebalances.parquet`` because the holdings
# change there, but not a rebalance: it moves neither the cooldown clock nor the rebalance counters.
TAIL_SWEEP_TRIGGER = "tail_sweep"


def without_tail_sweeps(journal: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``rebalances.parquet`` that are rebalances."""
    if "trigger_reason" not in journal.columns:
        return journal
    return journal[journal["trigger_reason"] != TAIL_SWEEP_TRIGGER]


def _weights(raw: Any) -> dict[str, Any] | None:
    return json.loads(raw) if isinstance(raw, str) and raw.startswith("{") else None


def funded_intervals(tick_ms: Sequence[float], journal: pd.DataFrame | None, sleeve: str) -> list[bool]:
    """Whether ``sleeve`` held money while the interval that ends at each tick ran, by the rebalance journal.

    A rebalance is booked after its tick's interval, so it counts from the next one. Without a readable journal
    every interval counts as funded.
    """
    held: list[tuple[int, bool]] = []
    if journal is not None and {"tick_ms", "before_weights_json", "after_weights_json"} <= set(journal.columns):
        for row in journal.dropna(subset=["tick_ms"]).sort_values("tick_ms").to_dict("records"):
            before, after = (_weights(row[k]) for k in ("before_weights_json", "after_weights_json"))
            if before is None or after is None:
                continue  # rows from before the weights were journaled
            if not held:
                held.append((0, as_float(before.get(sleeve)) > 0.0))
            held.append((int(row["tick_ms"]), as_float(after.get(sleeve)) > 0.0))
    if not held:
        return [True] * len(tick_ms)
    booked = [ms for ms, _ in held]
    return [held[max(0, bisect_left(booked, t) - 1)][1] for t in tick_ms]


def recent_sleeve_trades(
    state: dict[str, Any], *, last_rebal_ms: int, now_ms: int = 0, journal: Path | None = None
) -> dict[str, dict[str, int]]:
    """When each sleeve was last bought, sold by a planned rebalance and cut by a risk limit (``buy`` / ``sell`` / ``trim``).

    Times are kept per sleeve: a risk cut does not move the portfolio's cooldown clock, so the last deltas and that
    clock can describe two different trades. A checkpoint from before the times were kept has only those two, and an
    older one only the last row of ``journal`` (``rebalances.parquet``), read within 12 hours of that rebalance.
    """
    known = state.get("sleeve_trade_ms")
    if isinstance(known, dict):
        return {str(k): {side: as_int(ms) for side, ms in v.items()} for k, v in known.items() if isinstance(v, dict)}
    deltas = dict_or_empty(state.get("last_rebalance_deltas"))
    recent = last_rebal_ms > 0 and now_ms - last_rebal_ms < 12 * 3_600_000
    if not deltas and recent and journal is not None and journal.is_file():
        try:
            last = without_tail_sweeps(pd.read_parquet(journal)).iloc[-1]
            before = json.loads(str(last.get("before_weights_json") or "{}"))
            after = json.loads(str(last.get("after_weights_json") or "{}"))
            deltas = {k: as_float(after.get(k)) - as_float(before.get(k)) for k in set(before) | set(after)}
        except Exception as exc:
            # Intentional broad catch: best-effort history of a legacy ledger (pandas/pyarrow errors) must not abort the tick.
            logger.debug("last rebalance lookup skipped: %s", exc)
    return book_sleeve_trades({}, deltas, ts_ms=last_rebal_ms, trim=False)


def book_sleeve_trades(
    known: dict[str, dict[str, int]], deltas: dict[str, Any], *, ts_ms: int, trim: bool
) -> dict[str, dict[str, int]]:
    """``known`` trade times with one more rebalance; ``trim`` when a risk limit made the sales, not the plan.

    The cash a risk cut frees is not a purchase of Tier-0: recorded as one, it would keep the next plan from
    using that cash.
    """
    out = {k: dict(v) for k, v in known.items()}
    for k, raw in deltas.items():
        delta = as_float(raw)
        if abs(delta) < MIN_SLEEVE_TRADE_WEIGHT or ts_ms <= 0 or (trim and k in _CASH_RESERVES):
            continue
        side = "buy" if delta > 0.0 else ("trim" if trim and k not in _RESERVES else "sell")
        out.setdefault(k, {})[side] = ts_ms
    return out


def traded_within(traded: dict[str, int], side: str, now_ms: int, hours: float) -> bool:
    at = as_int(traded.get(side))
    return at > 0 and (now_ms - at) < hours * 3_600_000.0


def rotation_shift_pct(
    state: dict[str, Any],
    before: dict[str, float],
    after: dict[str, float],
    *,
    target_jump_pct: float | None,
    nav_drift_pct: float | None,
) -> tuple[float | None, float | None]:
    """``(target jump, market drift)`` of a rotation in % of NAV, both since the last executed rebalance.

    A target that moved while the cooldown ran has already settled when the trade comes due, so the change over
    the last tick (the two fallbacks, for a ledger without a rebalance) would show no shift.
    """

    def _half_l1(weights: dict[str, float], base: dict[str, Any]) -> float:
        keys = set(before) | set(after) | set(base)
        return round(0.5 * sum(abs(weights.get(k, 0.0) - as_float(base.get(k))) for k in sorted(keys)) * 100.0, 2)

    last_target = dict_or_empty(state.get("last_target_weights"))
    last_post = dict_or_empty(state.get("last_post_rebal_weights"))
    return (
        _half_l1(after, last_target) if last_target else target_jump_pct,
        _half_l1(before, last_post) if last_post else nav_drift_pct,
    )


def is_regime_shift(target_jump_pct: float | None, nav_drift_pct: float | None, *, deadband_pct: float) -> bool:
    """True when the model moved its targets, rather than prices moving the holdings."""
    return (
        target_jump_pct is not None
        and target_jump_pct >= deadband_pct
        and (nav_drift_pct is None or target_jump_pct > nav_drift_pct * 1.25)
    )
