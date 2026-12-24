"""The liquid-staking price a kHYPE pool is compared with when no redemption rate is at hand."""

from __future__ import annotations

from typing import Any

# The LST anchor stands in for the staking redemption rate, which only grows. A pool that once traded at a premium
# would hold it too high for good, so a price no pool confirms for this long stops being an anchor.
LST_ANCHOR_MAX_AGE_MS = 7 * 86_400_000


def _qualified_lst_price(rows: Any, field: str) -> float | None:
    """Highest plausible ``field`` among the liquid LST pools of a scan."""
    prices = [
        float(row.get(field) or row.get("pool_price_in_quote") or 0.0)
        for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict)
        and float(row.get("onchain_tvl_usd") or 0.0) >= 500_000.0
        and float(row.get("slippage_25k_bps") or 9999.0) <= 5.0
    ]
    return max((v for v in prices if 0.80 <= v <= 1.50), default=None)


def previous_lst_anchor(prev_doc: Any, now_ms: int) -> dict[str, float] | None:
    """``{ratio, observed_ms}`` carried from the last snapshot, or ``None`` once no pool has confirmed it for a week."""
    if not isinstance(prev_doc, dict):
        return None
    kept = prev_doc.get("lst_nav_anchor")
    if isinstance(kept, dict):
        ratio, observed_ms = float(kept.get("ratio") or 0.0), int(kept.get("observed_ms") or 0)
    else:  # a snapshot from before the anchor carried its time: the week starts there
        ratio = _qualified_lst_price(prev_doc.get("lst_depeg_arb"), "nav_anchor_price") or 0.0
        observed_ms = int(prev_doc.get("observed_at_ms") or 0)
    if not 0.80 <= ratio <= 1.50 or now_ms - observed_ms > LST_ANCHOR_MAX_AGE_MS:
        return None
    return {"ratio": ratio, "observed_ms": observed_ms}


def next_lst_anchor(prev: dict[str, float] | None, rows: Any, now_ms: int) -> dict[str, float] | None:
    """The anchor to keep: a pool price at or above it renews it, anything lower leaves it to age."""
    best = _qualified_lst_price(rows, "pool_price_in_quote")
    if best is not None and (prev is None or best >= prev["ratio"]):
        return {"ratio": best, "observed_ms": now_ms}
    return prev
