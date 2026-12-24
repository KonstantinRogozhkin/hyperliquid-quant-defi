"""Prices behind the Yield Stack's stablecoins: DefiLlama, Pendle, and what a PT sells for right now.

Read-only GET requests without a key. A sale quote is a calculation for a burn address: nothing is signed or sent.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import httpx

from hl_quant.common.degradation import warn_degraded
from hl_quant.common.num import as_float, as_int

DEFILLAMA_PRICES_URL = "https://coins.llama.fi/prices/current/"
PENDLE_PRICES_URL = "https://api-v2.pendle.finance/core/v1/prices/assets"
PENDLE_CONVERT_URL = "https://api-v2.pendle.finance/core/v2/sdk/{chain_id}/convert"
_LLAMA_CHAINS: dict[int, str] = {1: "ethereum", 42161: "arbitrum", 8453: "base", 999: "hyperliquid", 143: "monad"}
_USDC: dict[int, str] = {
    1: "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
    42161: "0xaf88d065e77c8cc2239327c5edb3a432268e5831",
    8453: "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913",
    143: "0x754704bc059f8c67012fed69bc8a327a5aafb603",
}
_NOBODY = "0x000000000000000000000000000000000000dEaD"
MAX_PRICE_AGE_S = 3_600


def split_asset(asset: str) -> tuple[int, str]:
    """``(chain id, address)`` of Pendle's ``1-0xabc`` form."""
    chain, _, address = asset.partition("-")
    return as_int(chain), address.strip().lower()


def _llama_id(asset: str) -> str | None:
    chain_id, address = split_asset(asset)
    chain = _LLAMA_CHAINS.get(chain_id)
    return f"{chain}:{address}" if chain and address else None


def fetch_llama_prices(client: httpx.Client, assets: Iterable[str], *, now_ms: int) -> dict[str, dict[str, float]]:
    """``asset -> {price, decimals}`` from DefiLlama; an asset it has no recent price for is left out."""
    ids = {a: i for a in assets if (i := _llama_id(a))}
    if not ids:
        return {}
    try:
        r = client.get(DEFILLAMA_PRICES_URL + ",".join(sorted(set(ids.values()))))
        r.raise_for_status()
        coins = r.json()["coins"]
        rows = {str(k).lower(): v for k, v in coins.items() if isinstance(v, dict)}
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        warn_degraded(__name__, "defillama_prices", exc)
        return {}
    out: dict[str, dict[str, float]] = {}
    for asset, llama_id in ids.items():
        row = rows.get(llama_id) or {}
        price = as_float(row.get("price"))
        if price > 0.0 and now_ms / 1000.0 - as_float(row.get("timestamp")) <= MAX_PRICE_AGE_S:
            out[asset] = {"price": price, "decimals": as_float(row.get("decimals"), 18.0)}
    return out


def fetch_pendle_prices(client: httpx.Client, assets: Iterable[str]) -> dict[str, float]:
    """``asset -> price`` from Pendle's own feed."""
    wanted = sorted({a.lower() for a in assets})
    if not wanted:
        return {}
    try:
        r = client.get(PENDLE_PRICES_URL, params={"ids": ",".join(wanted)})
        r.raise_for_status()
        prices = {str(k).lower(): as_float(v) for k, v in r.json()["prices"].items()}
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        warn_degraded(__name__, "pendle_prices", exc)
        return {}
    return {a: prices[a] for a in wanted if prices.get(a, 0.0) > 0.0}


def _swap_quote(client: httpx.Client, chain_id: int, token_in: str, amount: int, token_out: str) -> int | None:
    """Raw units of ``token_out`` the pool and the aggregators pay for ``amount`` of ``token_in`` now."""
    params: dict[str, Any] = {
        "receiver": _NOBODY,
        "slippage": "0.03",
        "tokensIn": token_in,
        "amountsIn": str(amount),
        "tokensOut": token_out,
        "enableAggregator": "true",
    }
    try:
        r = client.get(PENDLE_CONVERT_URL.format(chain_id=chain_id), params=params)
        r.raise_for_status()
        outputs = r.json()["routes"][0]["outputs"]
        paid = int(next(o for o in outputs if str(o["token"]).lower() == token_out)["amount"])
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, StopIteration) as exc:
        warn_degraded(__name__, "pendle_swap_quote", exc)
        return None
    return paid if paid > 0 else None


def fetch_pt_sale_usd(client: httpx.Client, pt: str, pt_amount: float, *, decimals: int = 18) -> float | None:
    """USDC the pool and the aggregators pay for ``pt_amount`` of a PT now, swap costs included."""
    chain_id, address = split_asset(pt)
    usdc = _USDC.get(chain_id)
    if usdc is None or not address or pt_amount <= 0.0:
        return None
    paid = _swap_quote(client, chain_id, address, int(pt_amount * 10**decimals), usdc)
    return None if paid is None else paid / 1e6


def fetch_pt_round_trip_usd(client: httpx.Client, pt: str, usd: float) -> float | None:
    """USDC left of ``usd`` after buying a PT and selling the same amount, both at the pools' present prices."""
    chain_id, address = split_asset(pt)
    usdc = _USDC.get(chain_id)
    if usdc is None or not address or usd <= 0.0:
        return None
    bought = _swap_quote(client, chain_id, usdc, int(usd * 1e6), address)
    sold = _swap_quote(client, chain_id, address, bought, usdc) if bought else None
    return None if sold is None else sold / 1e6
