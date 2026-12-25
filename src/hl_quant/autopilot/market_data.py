"""Hyperliquid ``/info`` access with retry, HyperCore daily closes and local funding APR map.

Extracted verbatim from ``hl_quant.hl_autopilot`` (now a re-export facade)."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any
import httpx

from hl_quant.log_safety import safe_exc_summary
from hl_quant.alpha.cta.crisis_cta import CTA_UNIVERSE as CTA_UNIVERSE
from hl_quant.common.io import dict_or_empty, read_json_safe
from hl_quant.common.num import as_float
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.autopilot.config import HL_INFO_URL, logger


def _metamodel_position_gross(pos: dict[str, Any]) -> float:
    """|HL| + sum |per-venue CEX legs| (``cex_weight`` is a signed net; legacy fallback only)."""
    legs = pos.get("cex_legs")
    if isinstance(legs, dict) and legs:
        cex_gross = sum(abs(as_float(w)) for w in legs.values())
    else:
        cex_gross = abs(as_float(pos.get("cex_weight")))
    return abs(as_float(pos.get("hl_weight"))) + cex_gross


# --------------------------------------------------------------------------- Crisis-Alpha CTA Sleeve


def _post_info_with_retry(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    *,
    max_attempts: int = 3,
    base_delay_s: float = 0.5,
    deadline_s: float | None = None,
) -> httpx.Response | None:
    """POST to Hyperliquid Info API with bounded retries on HTTP 429/5xx or transport errors.

    No retry starts after ``deadline_s`` (``time.monotonic()``): the client retries on its own underneath.
    """
    last_resp: httpx.Response | None = None
    for attempt in range(max_attempts):
        try:
            resp = client.post(url, json=payload)
            last_resp = resp
            if resp.status_code not in (429, 500, 502, 503, 504):
                return resp
        except httpx.HTTPError:
            pass
        if deadline_s is not None and time.monotonic() >= deadline_s:
            break
        if attempt + 1 < max_attempts:
            time.sleep(base_delay_s * (attempt + 1))
    return last_resp


def builder_venues(symbols: Iterable[str]) -> list[str]:
    return sorted({symbol.partition(":")[0] for symbol in symbols if ":" in symbol and not symbol.startswith(":")})


def fetch_mid_prices(
    client: httpx.Client, info_url: str, venues: Iterable[str], *, max_attempts: int = 3
) -> dict[str, float]:
    """An allMids response covers one DEX. Keep other venues usable on partial failure."""
    prices: dict[str, float] = {}
    for venue in ("", *venues):
        request = {"type": "allMids"}
        if venue:
            request["dex"] = venue
        try:
            response = _post_info_with_retry(client, info_url, request, max_attempts=max_attempts)
            if response is None or response.status_code != 200:
                continue
            payload = response.json()
            if not isinstance(payload, dict):
                continue
            for key, value in payload.items():
                if not isinstance(key, str) or (key.partition(":")[0] if ":" in key else "") != venue:
                    continue
                price = as_float(value)
                if price > 0:
                    prices[key] = price
        except Exception as exc:
            # Per-venue enrichment is best effort, including for injected transports.
            logger.warning("autopilot_live_marks_fetch_failed: %s", safe_exc_summary(exc))
    return prices


def fetch_hypercore_daily_closes_with_dates(
    client: httpx.Client,
    coins: tuple[str, ...] = CTA_UNIVERSE,
    *,
    lookback_days: int = 90,
    now_ms: int | None = None,
    info_url: str = HL_INFO_URL,
    deadline_s: float | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch daily ``[{date, close}]`` bars from HyperCore ``candleSnapshot`` for CTA & benchmarks.

    No coin is asked for after ``deadline_s`` (``time.monotonic()``); the ones left out are simply missing.
    """
    end_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    start_ms = end_ms - (lookback_days + 5) * 86_400_000
    out: dict[str, list[dict[str, Any]]] = {}
    for coin in coins:
        if deadline_s is not None and time.monotonic() >= deadline_s:
            logger.warning("autopilot_daily_candles_deadline: read %d of %d coins", len(out), len(coins))
            break
        try:
            r = _post_info_with_retry(
                client,
                info_url,
                {
                    "type": "candleSnapshot",
                    "req": {"coin": coin, "interval": "1d", "startTime": start_ms, "endTime": end_ms},
                },
                deadline_s=deadline_s,
            )
            if r is None or r.status_code != 200:
                continue
            bars = r.json() or []
            if not isinstance(bars, list):
                continue
            pts: list[dict[str, Any]] = []
            for b in bars:
                if not isinstance(b, dict):
                    continue
                c_px = as_float(b.get("c"))
                close_ms = int(as_float(b.get("T"))) if b.get("T") is not None else 0
                open_ms = int(as_float(b.get("t")))
                # Drop today's still-forming 1d candle (`T > end_ms`) so 20d vol & TSMOM use completed UTC days.
                if close_ms > end_ms:
                    continue
                t_ms = close_ms or open_ms
                if c_px > 0 and t_ms > 0:
                    d_str = datetime.fromtimestamp(t_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                    pts.append({"date": d_str, "close": c_px})
            if pts:
                out[coin] = pts[-lookback_days:]
        except Exception as exc:
            # Intentional broad catch: best-effort paper-tick enrichment; an injected httpx client/transport may raise anything.
            logger.warning("autopilot_daily_candles_fetch_failed coin=%s: %s", coin, safe_exc_summary(exc))
            continue
    return out


def fetch_hypercore_daily_closes(
    client: httpx.Client,
    coins: tuple[str, ...] = CTA_UNIVERSE,
    *,
    lookback_days: int = 60,
    now_ms: int | None = None,
    info_url: str = HL_INFO_URL,
) -> dict[str, list[float]]:
    """Fetch strictly completed daily closes (up to ``lookback_days``) from HyperCore ``candleSnapshot``."""
    dated = fetch_hypercore_daily_closes_with_dates(
        client, coins, lookback_days=lookback_days, now_ms=now_ms, info_url=info_url
    )
    return {c: [float(p["close"]) for p in pts] for c, pts in dated.items() if pts}


def _load_local_funding_apr_map(data_root: Path | None) -> dict[str, float]:
    """Load latest per-coin funding APR (%) from local desk snapshots without network calls."""
    if data_root is None:
        return {}
    out: dict[str, float] = {}
    sp_snap = read_json_safe(data_root / "hl_spot_perp_paper" / "snapshot.json") or {}
    for row in (sp_snap.get("opportunities") or []):
        if isinstance(row, dict) and row.get("base_symbol") and "funding_apr_pct" in row:
            out[str(row["base_symbol"]).upper()] = as_float(row.get("funding_apr_pct"))
    hip3_snap = (
        read_json_safe(data_root / "hl_hip3_arb" / "snapshot.json")
        or read_json_safe(data_root / "hl_hip3" / "snapshot.json")
        or {}
    )
    for m in (hip3_snap.get("top_tradfi_markets") or []):
        if isinstance(m, dict):
            fs = str(m.get("full_symbol") or "")
            bs = str(m.get("base_symbol") or "").upper()
            f_apr = as_float(m.get("funding_apr_pct"))
            if fs:
                out[fs] = f_apr
            if bs and bs not in out:
                out[bs] = f_apr
    oc_snap = read_json_safe(data_root / "hl_onchain_events" / "latest_snapshot.json") or {}
    if isinstance(oc_snap.get("funding_rates_apr_pct"), dict):
        for c_k, v_apr in oc_snap["funding_rates_apr_pct"].items():
            ck_str = str(c_k)
            if ck_str and ck_str not in out:
                out[ck_str] = as_float(v_apr)
    # The lists above cover what their books trade. The fund's own tick reads the rate of every perp.
    tick = dict_or_empty(read_json_safe(portfolio_store(data_root).tick_snapshot))
    for c_k, v_apr in dict_or_empty(dict_or_empty(tick.get("market")).get("funding")).items():
        out.setdefault(str(c_k), as_float(v_apr))
    return out
