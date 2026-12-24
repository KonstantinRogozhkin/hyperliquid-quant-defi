"""Round-trip quotes and yields of the Pendle PT series the Yield Stack holds or may buy (``portfolio.pt_series``)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import time
from typing import Any

import httpx

from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.data.issuer_prices import fetch_pt_round_trip_usd
from hl_quant.data.pendle_pt import MIN_PENDLE_PT_LIQUIDITY_USD, MIN_PENDLE_PT_TTM_DAYS
from hl_quant.portfolio.pt_series import PT_SERIES_FILE, REFRESH_MS, half_round_trip_bps, next_series_row
from hl_quant.portfolio.yield_stack_feed import pt_marks
from hl_quant.portfolio.yield_stack_mix import MS_PER_DAY, series_mark

# Size of the quote when the fund neither holds the issuer nor wants to: about a tenth of the stack.
_DEFAULT_LOT_USD = 10_000.0
_FORGET_MS = 14 * MS_PER_DAY


def _lot_sizes(state: Mapping[str, Any], rows: Any, now_ms: int) -> dict[str, tuple[dict[str, Any], float]]:
    """``PT -> (its row, dollars to quote)`` of every series held or open to new money.

    A held series is quoted at the size of the lot, any other at what the last target would put into its issuer.
    """
    stack_usd = as_float(dict_or_empty(state.get("sleeve_allocations_usd")).get("hyperevm_yield_stack"))
    lots, held = dict_or_empty(state.get("yield_stack_held_lots")), dict_or_empty(state.get("yield_stack_held_mix"))
    last_mix = dict_or_empty(dict_or_empty(state.get("risk_telemetry")).get("yield_stack_mix"))
    target = dict_or_empty(last_mix.get("target_fractions"))
    out: dict[str, tuple[dict[str, Any], float]] = {}
    for row in rows if isinstance(rows, list) else ():
        marks = pt_marks([row])
        if not marks or not marks[0].pt:
            continue
        issuer = str(row.get("issuer_group") or "")
        holds = as_float(held.get(issuer)) > 0.0 and series_mark(marks, dict_or_empty(lots.get(issuer))) is not None
        buyable = (
            as_float(row.get("liquidity_usd")) >= MIN_PENDLE_PT_LIQUIDITY_USD
            and marks[0].maturity_ms - now_ms >= MIN_PENDLE_PT_TTM_DAYS * MS_PER_DAY
        )
        if holds or buyable:
            share = as_float((held if holds else target).get(issuer))
            out[marks[0].pt] = {**row, "apr_pct": marks[0].apr_pct}, stack_usd * share or _DEFAULT_LOT_USD
    return out


def sample_pt_series(root: Path, client: httpx.Client, now_ms: int | None = None) -> str | None:
    """Refresh the series read longest ago, if it is due; returns its PT.

    One series per call: the thread that calls this also reads the prices the depeg stop waits for.
    """
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    state = read_json_safe(portfolio_store(root).state) or {}
    snapshot = read_json_safe(root / "hl_hyperevm_yield_stack" / "snapshot.json") or {}
    sizes = _lot_sizes(state, dict_or_empty(snapshot.get("inputs")).get("pendle_pt_marks"), now_ms)
    path = root / PT_SERIES_FILE
    known = dict_or_empty((read_json_safe(path) or {}).get("series"))
    due = {
        pt: seen
        for pt in sizes
        if now_ms - (seen := as_int(dict_or_empty(known.get(pt)).get("observed_ms"))) >= REFRESH_MS
    }
    if not due:
        return None
    pt = min(due, key=lambda k: (due[k], -sizes[k][1]))
    row, usd = sizes[pt]
    back = fetch_pt_round_trip_usd(client, pt, usd)
    reading = next_series_row(
        dict_or_empty(known.get(pt)),
        apr_pct=as_float(row["apr_pct"]),
        swap_bps=None if back is None else half_round_trip_bps(usd, back),
        lot_usd=usd,
        now_ms=now_ms,
    )
    reading |= {"issuer": str(row.get("issuer_group") or ""), "symbol": row.get("symbol"), "chain": row.get("chain")}
    # A snapshot without a series keeps its row for a while: Pendle may be down, and a week of yields is worth keeping.
    kept = {k: r for k, r in known.items() if now_ms - as_int(dict_or_empty(r).get("observed_ms")) < _FORGET_MS}
    write_json_atomic(path, {"series": {**kept, pt: reading}})
    return pt
