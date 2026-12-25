"""What a Boros market or position refers to: its reference venue, and whether it is a two-venue spread."""

from __future__ import annotations

from typing import Any

from hl_quant.hl_boros_fixed_funding import classify_boros_market_venue, is_boros_spread_market_meta


def _is_spread_market_row(mkt: dict[str, Any]) -> bool:
    return is_boros_spread_market_meta(
        explicit_flag=mkt.get("is_spread_market"),
        name=mkt.get("name"),
        symbol=mkt.get("symbol"),
    )


def _resolve_boros_venue(mkt_or_pos: dict[str, Any]) -> str:
    """Resolve canonical Boros market venue (``hyperliquid``, ``lighter``, ``gate``, ``binance``, ``okx``, ``bybit``, ``kucoin``, ``spread``, or ``""``)."""
    explicit = str(mkt_or_pos.get("venue") or "").strip().lower()
    if explicit in {"hyperliquid", "lighter", "gate", "binance", "okx", "bybit", "kucoin", "spread"}:
        return explicit
    is_spread = _is_spread_market_row(mkt_or_pos)
    is_hl = bool(mkt_or_pos.get("is_hyperliquid", False))
    if not is_hl and not is_spread:
        nm = str(mkt_or_pos.get("name") or "").lower()
        sy = str(mkt_or_pos.get("symbol") or "").lower()
        if "hyperliquid" in nm or "hyperliquid" in sy or sy.startswith("hl-"):
            is_hl = True
    return classify_boros_market_venue(
        is_spread=is_spread,
        is_hl=is_hl,
        name=mkt_or_pos.get("name"),
        symbol=mkt_or_pos.get("symbol"),
    )
