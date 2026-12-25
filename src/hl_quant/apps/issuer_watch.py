"""Ten-minute reading of the stablecoins behind the Yield Stack's Pendle PTs (``portfolio.issuer_peg``)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import time
from typing import Any

import httpx

from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.data.issuer_prices import fetch_llama_prices, fetch_pendle_prices, fetch_pt_sale_usd
from hl_quant.portfolio.issuer_peg import (
    ISSUER_PRICE_FILE,
    SAMPLE_INTERVAL_MS,
    IssuerPegs,
    held_issuers,
    needs_sale_quote,
    next_reading,
)
from hl_quant.portfolio.yield_stack_feed import pt_marks
from hl_quant.portfolio.yield_stack_mix import MS_PER_YEAR, pt_price, series_mark

# Size of the sale quote for an issuer the live fund does not hold itself (a virtual portfolio may).
_DEFAULT_LOT_USD = 10_000.0


def _series_by_issuer(rows: Any, lots: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The PT series to price per issuer: the one the fund holds, otherwise the deepest pool."""
    out: dict[str, dict[str, Any]] = {}
    for row in rows if isinstance(rows, (list, tuple)) else ():
        if not isinstance(row, dict) or not row.get("pt") or not row.get("asset"):
            continue
        issuer = str(row.get("issuer_group") or "")
        lot = dict_or_empty(lots.get(issuer))
        rank = (bool(lot) and series_mark(pt_marks([row]), lot) is not None, as_float(row.get("liquidity_usd")))
        if issuer and (issuer not in out or rank > out[issuer]["_rank"]):
            out[issuer] = {**row, "_rank": rank}
    return out


def _sale_price(client: httpx.Client, series: dict[str, Any], lot_usd: float, decimals: int, now_ms: int) -> float | None:
    """What a dollar of the stablecoin's face fetches when the lot's PT is sold now."""
    years = (as_int(series.get("maturity_ms")) - now_ms) / MS_PER_YEAR
    model = pt_price(as_float(series.get("net_apr_pct")), years)
    amount = lot_usd / model
    usd = fetch_pt_sale_usd(client, str(series["pt"]), amount, decimals=decimals)
    price = usd / (amount * model) if usd is not None else None
    # A quote well above par is a wrong unit or a broken route, not a price.
    return round(price, 6) if price is not None and price <= 1.05 else None


def sample_issuer_prices(root: Path, client: httpx.Client, now_ms: int | None = None) -> list[str]:
    """Take one reading of every issuer with a PT; returns the held issuers now due to be sold.

    Readings closer together than the interval are skipped: a restart must not turn one bad price into two.
    """
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    path = root / ISSUER_PRICE_FILE
    previous = read_json_safe(path) or {}
    if 0 <= now_ms - as_int(previous.get("observed_ms")) < SAMPLE_INTERVAL_MS * 0.8:
        return []
    state = read_json_safe(portfolio_store(root).state) or {}
    lots = dict_or_empty(state.get("yield_stack_held_lots"))
    mix = dict_or_empty(state.get("yield_stack_held_mix"))
    stack_usd = as_float(dict_or_empty(state.get("sleeve_allocations_usd")).get("hyperevm_yield_stack"))
    snapshot = read_json_safe(root / "hl_hyperevm_yield_stack" / "snapshot.json") or {}
    marks = dict_or_empty(snapshot.get("inputs")).get("pendle_pt_marks")
    series = _series_by_issuer(marks, lots)
    before = dict_or_empty(previous.get("issuers"))
    held = held_issuers(state)
    for issuer, row in before.items():
        # Pendle's hourly market list may fail, or leave out a drained pool. A coin is read on from its last row: the
        # stop must not wait for the list.
        if issuer not in series and (issuer in held or not marks) and dict_or_empty(row).get("asset"):
            series[issuer] = row
    if not series:
        return []
    assets = {issuer: str(row["asset"]).lower() for issuer, row in series.items()}
    market = fetch_llama_prices(client, assets.values(), now_ms=now_ms)
    pendle = fetch_pendle_prices(client, assets.values())
    rows: dict[str, dict[str, Any]] = {}
    for issuer, asset in assets.items():
        seen = market.get(asset) or {}
        feeds = seen.get("price"), pendle.get(asset)
        old = dict_or_empty(before.get(issuer))
        decimals = as_int(seen.get("decimals") or old.get("decimals") or 18)
        sale = None
        if needs_sale_quote(*feeds) and series[issuer].get("pt"):
            lot_usd = stack_usd * as_float(mix.get(issuer)) or _DEFAULT_LOT_USD
            sale = _sale_price(client, series[issuer], lot_usd, decimals, now_ms)
        rows[issuer] = {
            **next_reading(old, market=feeds[0], pendle=feeds[1], sale=sale, now_ms=now_ms),
            "asset": asset,
            "decimals": decimals,
            **{key: series[issuer].get(key) for key in ("pt", "net_apr_pct", "maturity_ms")},
        }
    doc = {"observed_ms": now_ms, "issuers": rows}
    write_json_atomic(path, doc)
    return IssuerPegs.read(doc, stopped={}, now_ms=now_ms).due_stops(held)
