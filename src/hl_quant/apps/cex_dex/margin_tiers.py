"""Maintenance-margin tiers of the CEX legs, read from the venues' public (keyless) endpoints once a day.

Binance (``leverageBracket`` needs a signed request) and Deribit (``get_instruments`` has no maintenance rate)
publish none: their legs stay on ``lifecycle.FALLBACK_LEG_MMR``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import httpx

from hl_quant import cex_perp_public as cex
from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float

REFRESH_MS = 86_400_000
RETRY_MS = 3_600_000  # after a failure: a dead endpoint costs one timeout an hour, not one per tick and pair
_TIMEOUT_S = 4.0
_KEEP_UP_TO_USD = 250_000.0  # far above a slot: the higher tiers would only bloat the cache
_NO_CEILING = 1e15

# (largest notional of the tier in USD, maintenance margin as a share of the notional), smallest tier first.
Tiers = list[tuple[float, float]]


def _get(client: httpx.Client, url: str, **params: str) -> Any:
    resp = client.get(url, params=params, timeout=_TIMEOUT_S)
    resp.raise_for_status()
    return resp.json()


def _clean(rows: Iterable[tuple[Any, Any]]) -> Tiers:
    """Sorted tiers up to ``_KEEP_UP_TO_USD``; ``[]`` if they make no sense: a bad answer must not liquidate a pair."""
    tiers = sorted((as_float(ceiling), as_float(rate)) for ceiling, rate in rows)
    below = sum(ceiling < _KEEP_UP_TO_USD for ceiling, _ in tiers)
    tiers = tiers[: below + 1]
    rates = [rate for _, rate in tiers]
    usable = tiers and tiers[0][0] > 0.0 and all(0.0 < r <= 0.5 for r in rates) and rates == sorted(rates)
    return tiers if usable else []


def _bybit(client: httpx.Client, symbol: str, _token_px: float) -> dict[str, Tiers]:
    rows = _get(client, f"{cex.BYBIT_API}/v5/market/risk-limit", category="linear", symbol=symbol)["result"]["list"]
    return {symbol: _clean((r["riskLimitValue"], r["maintenanceMargin"]) for r in rows if r["symbol"] == symbol)}


def _okx(client: httpx.Client, symbol: str, token_px: float) -> dict[str, Tiers]:
    base = f"{cex.OKX_API}/api/v5/public"
    inst = _get(client, f"{base}/instruments", instType="SWAP", instId=symbol)["data"][0]
    contract_usd = as_float(inst["ctVal"]) * (as_float(inst.get("ctMult")) or 1.0) * token_px
    rows = _get(
        client, f"{base}/position-tiers", instType="SWAP", tdMode="isolated", instFamily=symbol.removesuffix("-SWAP")
    )["data"]
    return {symbol: _clean((as_float(r["maxSz"]) * contract_usd, r["mmr"]) for r in rows)}


def _gate(client: httpx.Client, symbol: str, _token_px: float) -> dict[str, Tiers]:
    rows = _get(client, f"{cex.GATE_API}/risk_limit_tiers", contract=symbol)
    return {symbol: _clean((r["risk_limit"], r["maintenance_rate"]) for r in rows)}


def _bitget(client: httpx.Client, symbol: str, _token_px: float) -> dict[str, Tiers]:
    url = f"{cex.BITGET_API}/query-position-lever"
    rows = _get(client, url, symbol=symbol, productType="USDT-FUTURES")["data"]
    return {symbol: _clean((r["endUnit"], r["keepMarginRate"]) for r in rows)}


def _mexc(client: httpx.Client, symbol: str, token_px: float) -> dict[str, Tiers]:
    row = _get(client, f"{cex.MEXC_API}/detail", symbol=symbol)["data"]
    contract_usd = as_float(row["contractSize"]) * token_px
    levels = row.get("riskLimitCustom") or [{"maxVol": row["riskBaseVol"], "mmr": row["maintenanceMarginRate"]}]
    return {symbol: _clean((as_float(r["maxVol"]) * contract_usd, r["mmr"]) for r in levels)}


def _kraken(client: httpx.Client, _symbol: str, _token_px: float) -> dict[str, Tiers]:
    out: dict[str, Tiers] = {}
    for row in _get(client, f"{cex.KRAKEN_FUTURES_API}/v3/instruments")["instruments"]:
        levels = row.get("marginLevels") or []
        if str(row.get("symbol")).startswith("PF_") and levels:
            # Kraken gives the floor of a level: it ends where the next one starts.
            ceilings = [lv.get("numNonContractUnits") for lv in levels[1:]] + [_NO_CEILING]
            out[row["symbol"]] = _clean(
                (top, lv.get("maintenanceMargin")) for top, lv in zip(ceilings, levels, strict=True)
            )
    return out


def _phemex(client: httpx.Client, _symbol: str, _token_px: float) -> dict[str, Tiers]:
    data = _get(client, f"{cex.PHEMEX_API}/public/products")["data"]
    tables = {row["index_id"]: row["items"] for row in data["leverageMargins"]}
    return {
        row["symbol"]: _clean((i["notionalValueRv"], i["maintenanceMarginRateRr"]) for i in tables[row["leverageMargin"]])
        for row in data["perpProductsV2"]
        if row.get("settleCurrency") == "USDT" and row.get("leverageMargin") in tables
    }


_FETCHERS: dict[str, Callable[[httpx.Client, str, float], dict[str, Tiers]]] = {
    "bybit": _bybit,
    "okx": _okx,
    "gate": _gate,
    "bitget": _bitget,
    "mexc": _mexc,
    "kraken_futures": _kraken,
    "phemex": _phemex,
}


class CexMarginTiers:
    """Daily disk cache of the tiers. An old answer outlives a failed refresh: rates change rarely."""

    def __init__(self, client: httpx.Client | None, path: Path, *, now_ms: int) -> None:
        self._client = client
        self._path = path
        self._now_ms = now_ms
        self._doc: dict[str, Any] | None = None

    def should_know(self, venue: str) -> bool:
        """True when the venue publishes tiers and this run may ask for them: no rate then means a failure."""
        return self._client is not None and venue in _FETCHERS

    def rate(self, venue: str, symbol: str, *, coin: str, mark_px: float, notional_usd: float) -> float | None:
        """Maintenance margin rate of a leg of this size, ``None`` if the venue has never told it.

        ``mark_px`` is the venue's price of one Hyperliquid coin (1,000 tokens for ``kPEPE``).
        """
        if venue not in _FETCHERS or not symbol:
            return None
        if self._doc is None:
            self._doc = read_json_safe(self._path, {})
        entry = self._doc.setdefault(venue, {"retry_ms": 0, "symbols": {}})
        due_ms = max(entry["retry_ms"], (entry["symbols"].get(symbol) or {}).get("next_ms", 0))
        if self._client is not None and self._now_ms >= due_ms:
            kilo = cex.is_hl_kilo_coin(coin) and not symbol.upper().startswith("1000")
            self._refresh(self._client, venue, symbol, mark_px / 1_000.0 if kilo else mark_px)
        tiers = (entry["symbols"].get(symbol) or {}).get("tiers") or []
        return next((rate for ceiling, rate in tiers if notional_usd <= ceiling), tiers[-1][1] if tiers else None)

    def _refresh(self, client: httpx.Client, venue: str, symbol: str, token_px: float) -> None:
        assert self._doc is not None
        entry = self._doc[venue]
        try:
            fetched = {symbol: [], **_FETCHERS[venue](client, symbol, token_px)}
        except Exception as exc:  # whatever a venue answers, the tick has to mark and close pairs
            note_degraded(__name__, f"{venue}.margin_tiers", exc)
            entry["retry_ms"] = self._now_ms + RETRY_MS
            fetched = {}
        for sym, tiers in fetched.items():
            known = (entry["symbols"].get(sym) or {}).get("tiers") or []
            entry["symbols"][sym] = {"next_ms": self._now_ms + REFRESH_MS, "tiers": tiers or known}
        try:
            write_json_atomic(self._path, self._doc, indent=None)
        except OSError as exc:
            note_degraded(__name__, "margin_tiers.cache_write", exc)
