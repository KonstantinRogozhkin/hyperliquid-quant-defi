"""Rebuild XS paper positions from ``trades.parquet`` and reconcile them with ``state.json``.

Every fill in :mod:`hl_quant.apps.xsec.fills` writes one row, so replaying the rows must reproduce
the held quantities. Rows carry ``qty_delta`` (signed coin units) since the field was added; older
rows are replayed from ``notional_usd / price`` and their action.

Builds before c159816 (prod until 2026-12-09 ~03:00 UTC) wrote same-side trims as ``REBALANCE``
without ``is_trim``. Those rows are classified by their fee split when they have one
(``exit_fee_usd`` > 0 marks a trim). The earliest builds wrote no fee split at all, so those rows
are ambiguous: :func:`repair_legacy_resize_rows` infers their direction from the next ``CLOSE`` or
the held position and only applies a direction when exactly one assignment reconciles.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import product
import math
from typing import Any

from hl_quant.common.num import as_float

# A resize row's notional is |target - round(held, 2)| rounded to cents again, so it can be off by up
# to two half-cents. The bound is converted to coin units at each row's own price.
ROW_ROUNDING_USD = 0.01
QTY_EPSILON = 1e-9
MAX_AMBIGUOUS_ROWS_PER_SEGMENT = 16
LEGACY_REPAIR_TAG = "legacy_resize_direction"


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _side_sign(row: Mapping[str, Any]) -> float:
    return 1.0 if str(row.get("side") or "").strip().lower() == "long" else -1.0


def _row_qty(row: Mapping[str, Any]) -> float:
    price = as_float(row.get("price"), 0.0)
    return abs(as_float(row.get("notional_usd"), 0.0)) / price if price > 0.0 else 0.0


def legacy_resize_direction(row: Mapping[str, Any]) -> str | None:
    """Return ``trim``/``add`` for a pre-``is_trim`` ``REBALANCE`` row, ``None`` when unknown."""
    if str(row.get("action")) != "REBALANCE" or not _missing(row.get("is_trim")):
        return None
    if as_float(row.get("exit_fee_usd"), 0.0) > 0.0 or as_float(row.get("exit_slippage_usd"), 0.0) > 0.0:
        return "trim"
    if as_float(row.get("entry_fee_usd"), 0.0) > 0.0 or as_float(row.get("entry_slippage_usd"), 0.0) > 0.0:
        return "add"
    return None


def is_ambiguous_legacy_resize(row: Mapping[str, Any]) -> bool:
    return (
        str(row.get("action")) == "REBALANCE"
        and _missing(row.get("is_trim"))
        and legacy_resize_direction(row) is None
    )


def row_qty_uncertainty(row: Mapping[str, Any]) -> float:
    """Largest quantity error a row's cent-rounded notional can hide, in coin units."""
    if not _missing(row.get("qty_delta")):
        return 0.0
    price = as_float(row.get("price"), 0.0)
    return ROW_ROUNDING_USD / price if price > 0.0 else math.inf


def _close_end_qty(row: Mapping[str, Any]) -> float:
    """Signed quantity a CLOSE row removed: the whole held leg at the closing mark."""
    explicit = row.get("qty_delta")
    if not _missing(explicit):
        return -as_float(explicit, 0.0)
    return _side_sign(row) * _row_qty(row)


def signed_qty_delta(row: Mapping[str, Any], held_qty: float = 0.0) -> float:
    """Position change in coin units implied by one trade row."""
    action = str(row.get("action"))
    explicit = row.get("qty_delta")
    if not _missing(explicit):
        return as_float(explicit, 0.0)
    if action == "CLOSE":
        return -held_qty
    qty = _row_qty(row)
    sign = _side_sign(row)
    if action == "OPEN":
        return sign * qty - held_qty
    if action == "PARTIAL_CLOSE":
        return -sign * qty
    if action == "REBALANCE":
        trim = row.get("is_trim")
        if _missing(trim):
            return -sign * qty if legacy_resize_direction(row) == "trim" else sign * qty
        return -sign * qty if bool(trim) else sign * qty
    return 0.0


def _ordered(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    # Stable sort keeps a flip's CLOSE before its OPEN within one tick.
    return sorted(rows, key=lambda r: int(as_float(r.get("ts_ms"), 0.0)))


def replay_positions(rows: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Return signed held quantity per coin after replaying ``rows`` in time order."""
    qty: dict[str, float] = {}
    for row in _ordered(rows):
        coin = str(row.get("coin") or "")
        if not coin:
            continue
        nxt = qty.get(coin, 0.0) + signed_qty_delta(row, qty.get(coin, 0.0))
        if str(row.get("action")) == "CLOSE":
            qty.pop(coin, None)
        else:
            qty[coin] = nxt
    return qty


@dataclass(frozen=True, slots=True)
class PositionMismatch:
    coin: str
    replayed_qty: float
    held_qty: float
    diff_qty: float
    tolerance_qty: float


def reconcile_positions(
    rows: Iterable[Mapping[str, Any]],
    positions: Mapping[str, Mapping[str, Any]],
) -> list[PositionMismatch]:
    """Compare the replayed ledger with held ``state.json`` positions; empty means reconciled.

    A CLOSE resets a coin to exactly zero, so the tolerance is the rounding uncertainty of the rows
    since the coin's last CLOSE, each converted at its own price.
    """
    rows_l = list(rows)
    replayed = replay_positions(rows_l)
    open_uncertainty: dict[str, float] = {}
    for row in _ordered(rows_l):
        coin = str(row.get("coin") or "")
        if str(row.get("action")) == "CLOSE":
            open_uncertainty.pop(coin, None)
        else:
            open_uncertainty[coin] = open_uncertainty.get(coin, 0.0) + row_qty_uncertainty(row)
    held = {str(c): as_float(p.get("qty"), 0.0) for c, p in positions.items() if isinstance(p, Mapping)}
    out: list[PositionMismatch] = []
    for coin in sorted(set(replayed) | set(held)):
        a, b = replayed.get(coin, 0.0), held.get(coin, 0.0)
        diff = abs(a - b)
        tol = open_uncertainty.get(coin, 0.0) + QTY_EPSILON * max(abs(a), abs(b), 1.0)
        if diff > tol:
            out.append(PositionMismatch(coin, a, b, diff, tol))
    return out


@dataclass(slots=True)
class LegacyRepairReport:
    relabelled_by_fees: int = 0
    inferred: int = 0
    unresolved: list[dict[str, Any]] = field(default_factory=list)


def _mark(row: dict[str, Any], direction: str) -> None:
    row["action"] = "PARTIAL_CLOSE" if direction == "trim" else "REBALANCE"
    row["is_trim"] = direction == "trim"
    row["ledger_repair"] = LEGACY_REPAIR_TAG


def repair_legacy_resize_rows(
    rows: Iterable[Mapping[str, Any]],
    positions: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], LegacyRepairReport]:
    """Return rows with legacy same-side trims relabelled ``PARTIAL_CLOSE`` and a report.

    Rows keep their original order and every other field. Fee-split rows are relabelled
    directly. Rows without a fee split are resolved per position segment (``OPEN`` up to its
    ``CLOSE``, or to the held position): a direction is applied only when exactly one assignment
    of the segment's ambiguous rows reproduces the segment end quantity within the summed rounding
    uncertainty of the segment's rows and its closing row, each at its own price.
    """
    out = [dict(r) for r in rows]
    report = LegacyRepairReport()
    for row in out:
        direction = legacy_resize_direction(row)
        if direction is not None:
            _mark(row, direction)
            report.relabelled_by_fees += 1

    order = sorted(range(len(out)), key=lambda i: int(as_float(out[i].get("ts_ms"), 0.0)))
    by_coin: dict[str, list[int]] = {}
    for i in order:
        by_coin.setdefault(str(out[i].get("coin") or ""), []).append(i)

    for coin, idxs in by_coin.items():
        segment: list[int] = []
        segments: list[tuple[list[int], float | None, float]] = []
        for i in idxs:
            action = str(out[i].get("action"))
            if action == "OPEN" and segment:
                segments.append((segment, None, 0.0))
                segment = []
            segment.append(i)
            if action == "CLOSE":
                # The closing row's notional is the whole held leg at the closing mark.
                segments.append((segment[:-1], _close_end_qty(out[i]), row_qty_uncertainty(out[i])))
                segment = []
        if segment:
            held = positions.get(coin)
            segments.append((segment, as_float(held.get("qty"), 0.0) if isinstance(held, Mapping) else 0.0, 0.0))
        for seg, end_qty, end_uncertainty in segments:
            ambiguous = [i for i in seg if is_ambiguous_legacy_resize(out[i])]
            if not ambiguous:
                continue
            unresolved = {"coin": coin, "ts_ms": [int(as_float(out[i].get("ts_ms"))) for i in ambiguous]}
            if end_qty is None or len(ambiguous) > MAX_AMBIGUOUS_ROWS_PER_SEGMENT:
                report.unresolved.append({**unresolved, "reason": "no_end_constraint" if end_qty is None else "too_many"})
                continue
            base = 0.0
            for i in seg:
                if i not in ambiguous:
                    base += signed_qty_delta(out[i], base)
            sign = {i: _side_sign(out[i]) * _row_qty(out[i]) for i in ambiguous}
            tol_qty = (
                sum(row_qty_uncertainty(out[i]) for i in seg)
                + end_uncertainty
                + QTY_EPSILON * max(abs(end_qty), 1.0)
            )
            fits = [
                combo
                for combo in product((1.0, -1.0), repeat=len(ambiguous))
                if abs(base + sum(c * sign[i] for c, i in zip(combo, ambiguous, strict=True)) - end_qty) <= tol_qty
            ]
            if len(fits) != 1:
                report.unresolved.append({**unresolved, "reason": "no_fit" if not fits else "multiple_fits"})
                continue
            for c, i in zip(fits[0], ambiguous, strict=True):
                _mark(out[i], "add" if c > 0 else "trim")
                report.inferred += 1
    return out, report
