"""Public view of the dry-run canary for the strategy page: how paper orders would have filled at real size.

Reads the summary the canary job writes. The journal itself, with prices and quantities of single orders, stays on
the server.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hl_quant.common.io import read_json_safe
from hl_quant.common.num import as_float

# Strategy page -> folder of the canary that follows it.
_CANARY_DIR = {"cex_dex_paper": "hl_cex_dex_canary_dry"}
_VENUES = ("hyperliquid", "bybit")


def _count(value: Any) -> int:
    return max(0, int(as_float(value)))


def _share(raw: Any) -> dict[str, Any]:
    row = raw if isinstance(raw, Mapping) else {}
    interval = row.get("interval_95_pct")
    ok = isinstance(interval, list) and len(interval) == 2
    return {
        "hits": _count(row.get("hits")),
        "n": _count(row.get("n")),
        "share_pct": _number(row.get("share_pct")),
        "interval_95_pct": [as_float(x) for x in interval] if ok and interval is not None else None,
    }


def _number(value: Any) -> float | None:
    return None if value is None or isinstance(value, bool) else as_float(value)


def read_execution_dry_run(data_root: Path, strategy_id: str) -> dict[str, Any] | None:
    """Summary of the dry run behind ``strategy_id``; ``None`` when it has none or has not run yet."""
    folder = _CANARY_DIR.get(strategy_id)
    state = read_json_safe(data_root / folder / "state.json") if folder else None
    if not state or state.get("mode") != "dry_run":
        return None
    summary = state.get("summary")
    summary = summary if isinstance(summary, Mapping) else {}
    by_venue = summary.get("maker_share_by_venue")
    by_venue = by_venue if isinstance(by_venue, Mapping) else {}
    pairs = state.get("pairs")
    return {
        "last_tick_ms": _count(state.get("last_tick_ms")),
        "halted": bool(state.get("halted")),
        "halt_reason": str(state.get("halt_reason") or "").split(":", 1)[0],
        "open_pairs": len(pairs) if isinstance(pairs, Mapping) else 0,
        "sessions": _count(summary.get("pair_sessions")),
        "pairs_opened": _count(summary.get("pairs_opened")),
        "pairs_closed": _count(summary.get("pairs_closed")),
        "both_legs_maker": _share(summary.get("both_legs_maker")),
        "opens_missed": _share(summary.get("opens_missed")),
        "maker_share_by_venue": {venue: _share(by_venue.get(venue)) for venue in _VENUES},
        "mean_cost_bps": _number(summary.get("mean_cost_bps")),
        "mean_paper_cost_bps": _number(summary.get("mean_paper_cost_bps")),
        "mean_cost_minus_paper_bps": _number(summary.get("mean_cost_minus_paper_bps")),
    }
