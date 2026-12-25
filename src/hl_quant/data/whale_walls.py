"""Liquidation walls and HLP skew of the last complete scan, kept while a scan cannot read enough accounts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Same share as ``run_hl_liquidation_and_funding_alpha.py``: above it "no walls" is not a finding.
MAX_FAILED_SHARE = 0.20
# Readers check the age of the snapshot, not of its rows, so older walls may not be carried into a new one.
MAX_KEEP_MS = 60 * 60_000


def walls_to_publish(
    rows: list[dict[str, Any]],
    prev_snapshot: Mapping[str, Any] | None,
    *,
    whales_failed: int,
    whales_scanned: int,
    now_ms: int,
) -> list[dict[str, Any]]:
    """``rows`` of this scan, or the previous ``h2_events`` (with their own ``ts_ms``) when it is incomplete.

    Without a recent previous scan the walls that were found are published: they are real, only not all of them.
    """
    if whales_failed <= MAX_FAILED_SHARE * whales_scanned:
        return rows
    kept = [
        r
        for r in (prev_snapshot or {}).get("h2_events") or []
        if isinstance(r, dict) and 0 <= now_ms - int(r.get("ts_ms") or 0) <= MAX_KEEP_MS
    ]
    return kept or rows


def hlp_skew_to_publish(
    rows: list[dict[str, Any]], prev_snapshot: dict[str, Any] | None, *, inventory_read: bool, now_ms: int
) -> list[dict[str, Any]]:
    """``rows`` of this scan, or the previous ``h5_events`` (with their own ``ts_ms``) when a vault did not answer."""
    if inventory_read:
        return rows
    return [
        r
        for r in (prev_snapshot or {}).get("h5_events") or []
        if isinstance(r, dict) and 0 <= now_ms - int(r.get("ts_ms") or 0) <= MAX_KEEP_MS
    ]
