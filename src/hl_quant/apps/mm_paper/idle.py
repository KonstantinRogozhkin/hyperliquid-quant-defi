"""Settle open paper inventory on a tick that has no coin to quote."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
from pathlib import Path
from typing import Any

import httpx

from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant.apps.mm_paper.refs import fetch_mm_funding_apr_by_coin
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.log_safety import safe_exc_summary

logger = logging.getLogger(__name__)

_INFO_URL = "https://api.hyperliquid.xyz/info"


def settle_held_inventory(
    data_root: Path,
    client: httpx.Client,
    *,
    out_subdir: str,
    params: mm.ASParams,
    hip3_markets: Sequence[Any] | None,
    growth_mode_by_coin: Mapping[str, bool] | None = None,
    deployer_fee_scale_by_coin: Mapping[str, float] | None = None,
) -> dict[str, Any] | None:
    """Mark, accrue funding on and unwind inventory left in coins the universe no longer offers.

    The queue tick does that for every dropped coin, but an empty selection used to return before it: the mark
    aged for hours while the file looked fresh. Only the books of the held coins are passed on, so the tick
    cannot fall back to quoting anything else. Returns ``None`` when nothing is held or no book could be read.
    """
    doc = dict_or_empty(read_json_safe(data_root / out_subdir / "summary.json"))
    held = tuple(
        str(coin)
        for coin, row in dict_or_empty(doc.get("summaries")).items()
        if isinstance(row, dict) and abs(float(row.get("inventory_usd") or 0.0)) > 1e-6
    )
    books: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
    for coin in held:
        try:
            resp = client.post(_INFO_URL, json={"type": "l2Book", "coin": coin})
            resp.raise_for_status()
            bids, asks = (
                [(float(lv["px"]), float(lv["sz"])) for lv in side[:5] if float(lv["px"]) > 0.0]
                for side in resp.json()["levels"]
            )
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            logger.warning("mm_idle_book_fetch_failed coin=%s: %s", coin, safe_exc_summary(exc))
            continue
        if bids and asks:
            books[coin] = (bids, asks)
    if not books:
        return None
    return mm.run_mm_paper_queue_tick(
        data_root,
        client=client,
        coins=(),
        snapshots=books,
        out_subdir=out_subdir,
        params=params,
        funding_apr_by_coin=fetch_mm_funding_apr_by_coin(client, coins=tuple(books), hip3_markets=hip3_markets) or None,
        growth_mode_by_coin=growth_mode_by_coin,
        deployer_fee_scale_by_coin=deployer_fee_scale_by_coin,
    )
