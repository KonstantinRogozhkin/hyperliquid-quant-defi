"""Answers the question the canary exists for: how often both legs fill as makers, and what a pair really costs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
import math
from typing import Any


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% interval of a share; honest for the small samples of the first weeks."""
    if n <= 0:
        return None
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _share(hits: int, n: int) -> dict[str, Any]:
    interval = wilson_interval(hits, n)
    return {
        "hits": hits,
        "n": n,
        "share_pct": round(100.0 * hits / n, 1) if n else None,
        "interval_95_pct": [round(100.0 * x, 1) for x in interval] if interval else None,
    }


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def summarize(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(events)
    results = [r for r in rows if r.get("event") == "pair_result" and r.get("outcome") != "no_data"]
    # Halt exits cross at once by design, so they say nothing about resting orders.
    rested = [r for r in results if r.get("reason") in {"paper_opened", "paper_closed"}]
    venues = sorted({leg["venue"] for r in rested for leg in r["legs"]})
    filled = [r for r in rested if r.get("cost_bps") is not None]
    compared = [r for r in filled if r.get("paper_cost_bps") is not None]
    skipped = Counter(str(r.get("reason")) for r in rows if r.get("event") == "signal_skipped")
    return {
        "pair_sessions": len(rested),
        "pairs_opened": sum(r["action"] == "open" for r in filled),
        "pairs_closed": sum(r["action"] == "close" for r in filled),
        "outcomes": dict(sorted(Counter(str(r["outcome"]) for r in rested).items())),
        "both_legs_maker": _share(sum(r["outcome"] == "maker_maker" for r in rested), len(rested)),
        "opens_missed": _share(
            sum(r["outcome"] == "missed" for r in rested), sum(r["action"] == "open" for r in rested)
        ),
        "maker_share_by_venue": {
            v: _share(sum(leg["how"] == "maker" for r in rested for leg in r["legs"] if leg["venue"] == v), len(rested)) for v in venues
        },
        "mean_cost_bps": _mean([r["cost_bps"] for r in filled]),
        "mean_paper_cost_bps": _mean([r["paper_cost_bps"] for r in compared]),
        "mean_cost_minus_paper_bps": _mean([r["cost_bps"] - r["paper_cost_bps"] for r in compared]),
        "slip_over_limit": sum(bool(r.get("slip_over_limit")) for r in filled),
        "signals_skipped": dict(sorted(skipped.items())),
    }
