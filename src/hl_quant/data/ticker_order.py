"""Which coins to ask a venue about first when it quotes only a bounded number of tickers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


def hl_priority_coins(hl_q: Mapping[str, Any]) -> list[str]:
    """Hyperliquid's 15 largest |funding| (>= 18% APR), then its 20 most traded coins."""
    by_apr = sorted(hl_q, key=lambda c: -abs(float(hl_q[c].funding_apr_pct or 0.0)))[:15]
    by_vol = sorted(hl_q, key=lambda c: -float(hl_q[c].day_vol_usd or 0.0))[:20]
    return list(dict.fromkeys([*(c for c in by_apr if abs(float(hl_q[c].funding_apr_pct or 0.0)) >= 18.0), *by_vol]))


def ticker_order(hl_q: Mapping[str, Any], held: Iterable[str] = ()) -> list[str]:
    """Every Hyperliquid coin: ``held`` ones first (a held pair must never drop out), then by priority and volume."""
    by_volume = sorted(hl_q, key=lambda c: -float(hl_q[c].day_vol_usd or 0.0))
    return [c for c in dict.fromkeys([*held, *hl_priority_coins(hl_q), *by_volume]) if c in hl_q]
