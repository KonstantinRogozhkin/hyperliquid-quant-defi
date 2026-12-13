from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant.common.num import as_int, opt_finite_float


class _HttpxVenueGetAdapter:
    """Minimal ``PublicGetClient.get`` adapter backed by an existing ``httpx.Client``."""

    __slots__ = ("_client", "_base_url")

    def __init__(self, client: httpx.Client, base_url: str) -> None:
        self._client = client
        self._base_url = base_url.rstrip("/")

    def get(self, path: str, params: dict[str, Any]) -> Any:
        url = f"{self._base_url}{path}" if path.startswith("/") else f"{self._base_url}/{path}"
        resp = self._client.get(url, params=params)
        if resp.status_code != 200:
            raise cex.CexDataError(f"{path} rejected with HTTP {resp.status_code}")
        return resp.json()


def _fetch_hl_settled_funding_events(
    client: httpx.Client,
    coin: str,
    start_ms: int,
    end_ms: int,
    *,
    info_url: str = cds.HL_INFO_URL,
) -> list[tuple[int, float]] | None:
    """Fetch realized Hyperliquid ``fundingHistory`` events in ``[start_ms, end_ms]``."""
    if end_ms < start_ms or not coin:
        return None
    events: dict[int, float] = {}
    cursor = int(start_ms)
    try:
        for _ in range(4):
            resp = client.post(
                info_url,
                json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": int(end_ms)},
            )
            if resp.status_code != 200:
                return None
            rows = resp.json()
            if not isinstance(rows, list):
                return None
            if not rows:
                break
            max_t = cursor
            for item in rows:
                if not isinstance(item, dict) or "fundingRate" not in item:
                    continue
                t_val = as_int(item.get("time"), -1)
                r_val = opt_finite_float(item.get("fundingRate"))
                if r_val is not None and start_ms <= t_val <= end_ms:
                    events[t_val] = r_val
                if t_val > max_t:
                    max_t = t_val
            if len(rows) < 500 or max_t <= cursor or max_t >= end_ms:
                break
            cursor = max_t + 1
    except Exception:
        return None
    return sorted(events.items()) if events else None


def _fetch_cex_settled_funding_events(
    client: httpx.Client,
    venue: str,
    raw_symbol: str,
    start_ms: int,
    end_ms: int,
    *,
    now_ms: int,
) -> list[tuple[int, float]] | None:
    """Fetch realized historical CEX settlement coupons in ``[start_ms, end_ms]``."""
    if end_ms < start_ms or not raw_symbol:
        return None
    v_low = str(venue or "").strip().lower()
    if v_low == "gate":
        try:
            resp = client.get(
                f"{cex.GATE_API}/funding_rate",
                params={
                    "contract": raw_symbol,
                    "from": int(start_ms // 1000),
                    "to": int(end_ms // 1000),
                    "limit": 500,
                },
            )
            if resp.status_code != 200 or not isinstance(resp.json(), list):
                return None
            out_g: list[tuple[int, float]] = []
            for item in resp.json():
                if not isinstance(item, dict):
                    continue
                t_sec = as_int(item.get("t"), -1)
                r_val = opt_finite_float(item.get("r"))
                t_ms_v = t_sec * 1000 if t_sec > 0 else -1
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    out_g.append((t_ms_v, r_val))
            out_g.sort(key=lambda kv: kv[0])
            return out_g if out_g else None
        except Exception:
            return None
    if v_low == "bitget":
        events_b: dict[int, float] = {}
        prev_oldest_b: int | None = None
        for page_no in range(1, 4):
            try:
                resp = client.get(
                    f"{cex.BITGET_API}/history-fund-rate",
                    params={
                        "productType": "USDT-FUTURES",
                        "symbol": raw_symbol,
                        "pageSize": 100,
                        "pageNo": page_no,
                    },
                )
                if resp.status_code != 200 or not isinstance(resp.json(), dict):
                    break
                rows_bg = resp.json().get("data")
            except Exception:
                break
            if not isinstance(rows_bg, list) or not rows_bg:
                break
            oldest_ms_b: int | None = None
            for item in rows_bg:
                if not isinstance(item, dict):
                    continue
                t_ms_v = as_int(item.get("fundingTime"), -1)
                if t_ms_v > 0:
                    oldest_ms_b = t_ms_v if oldest_ms_b is None else min(oldest_ms_b, t_ms_v)
                r_val = opt_finite_float(item.get("fundingRate"))
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    events_b[t_ms_v] = r_val
            if (
                len(rows_bg) < 100
                or oldest_ms_b is None
                or oldest_ms_b <= start_ms
                or (prev_oldest_b is not None and oldest_ms_b >= prev_oldest_b)
            ):
                break
            prev_oldest_b = oldest_ms_b
        out_b = sorted(events_b.items())
        return out_b if out_b else None
    if v_low == "mexc":
        events_m: dict[int, float] = {}
        prev_oldest_m: int | None = None
        for page_num in range(1, 4):
            try:
                resp = client.get(
                    f"{cex.MEXC_API}/funding_rate/history",
                    params={"symbol": raw_symbol, "page_num": page_num, "page_size": 100},
                )
                if resp.status_code != 200 or not isinstance(resp.json(), dict):
                    break
                rlist = (resp.json().get("data") or {}).get("resultList")
            except Exception:
                break
            if not isinstance(rlist, list) or not rlist:
                break
            oldest_ms_m: int | None = None
            for item in rlist:
                if not isinstance(item, dict):
                    continue
                t_ms_v = as_int(item.get("settleTime"), -1)
                if t_ms_v > 0:
                    oldest_ms_m = t_ms_v if oldest_ms_m is None else min(oldest_ms_m, t_ms_v)
                r_val = opt_finite_float(item.get("fundingRate"))
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    events_m[t_ms_v] = r_val
            if (
                len(rlist) < 100
                or oldest_ms_m is None
                or oldest_ms_m <= start_ms
                or (prev_oldest_m is not None and oldest_ms_m >= prev_oldest_m)
            ):
                break
            prev_oldest_m = oldest_ms_m
        out_m = sorted(events_m.items())
        return out_m if out_m else None
    if v_low == "kraken_futures":
        try:
            resp = client.get(
                f"{cex.KRAKEN_FUTURES_API}/v4/historicalfundingrates",
                params={"symbol": raw_symbol},
            )
            if resp.status_code != 200 or not isinstance(resp.json(), dict):
                return None
            rates_k = resp.json().get("rates")
            if not isinstance(rates_k, list):
                return None
            out_k: list[tuple[int, float]] = []
            for item in rates_k:
                if not isinstance(item, dict):
                    continue
                ts_raw = str(item.get("timestamp") or "").strip()
                if not ts_raw:
                    continue
                try:
                    dt_k = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                    t_ms_v = int(dt_k.timestamp() * 1000)
                except Exception:
                    continue
                r_val = opt_finite_float(item.get("relativeFundingRate"))
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    out_k.append((t_ms_v, r_val))
            out_k.sort(key=lambda kv: kv[0])
            return out_k if out_k else None
        except Exception:
            return None
    if v_low == "deribit_usdc":
        try:
            resp = client.get(
                f"{cex.DERIBIT_API}/get_funding_rate_history",
                params={
                    "instrument_name": raw_symbol,
                    "start_timestamp": int(start_ms),
                    "end_timestamp": int(end_ms),
                },
            )
            if resp.status_code != 200 or not isinstance(resp.json(), dict):
                return None
            rows_d = resp.json().get("result")
            if not isinstance(rows_d, list):
                return None
            out_d: list[tuple[int, float]] = []
            for item in rows_d:
                if not isinstance(item, dict):
                    continue
                t_ms_v = as_int(item.get("timestamp"), -1)
                r_val = opt_finite_float(item.get("interest_1h"))
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    out_d.append((t_ms_v, r_val))
            out_d.sort(key=lambda kv: kv[0])
            return out_d if out_d else None
        except Exception:
            return None
    if v_low == "phemex":
        phemex_sym = str(raw_symbol).strip()
        if not phemex_sym.startswith("."):
            phemex_sym = f".{phemex_sym}" if phemex_sym.endswith("FR8H") else f".{phemex_sym}FR8H"
        events_p: dict[int, float] = {}
        cursor_start = int(start_ms)
        cursor_end = int(end_ms)
        for _ in range(3):
            if cursor_start > cursor_end:
                break
            try:
                resp = client.get(
                    f"{cex.PHEMEX_API}/api-data/public/data/funding-rate-history",
                    params={
                        "symbol": phemex_sym,
                        "start": cursor_start,
                        "end": cursor_end,
                        "limit": 100,
                    },
                )
                if resp.status_code != 200 or not isinstance(resp.json(), dict):
                    break
                rows_p = (resp.json().get("data") or {}).get("rows")
            except Exception:
                break
            if not isinstance(rows_p, list) or not rows_p:
                break
            page_min_t: int | None = None
            page_max_t: int | None = None
            for item in rows_p:
                if not isinstance(item, dict):
                    continue
                t_ms_v = as_int(item.get("fundingTime"), -1)
                if t_ms_v > 0:
                    page_min_t = t_ms_v if page_min_t is None else min(page_min_t, t_ms_v)
                    page_max_t = t_ms_v if page_max_t is None else max(page_max_t, t_ms_v)
                r_val = opt_finite_float(item.get("fundingRate"))
                if r_val is not None and start_ms <= t_ms_v <= end_ms:
                    events_p[t_ms_v] = r_val
            if len(rows_p) < 100 or page_min_t is None or page_max_t is None:
                break
            gap_start = max(0, page_min_t - cursor_start)
            gap_end = max(0, cursor_end - page_max_t)
            if gap_start <= gap_end:
                next_start = page_max_t + 1
                if next_start <= cursor_start or next_start > cursor_end:
                    break
                cursor_start = next_start
            else:
                next_end = page_min_t - 1
                if next_end >= cursor_end or next_end < cursor_start:
                    break
                cursor_end = next_end
        out_p = sorted(events_p.items())
        return out_p if out_p else None
    base_urls = {
        "binance": cex.BINANCE_FAPI,
        "bybit": cex.BYBIT_API,
        "okx": cex.OKX_API,
    }
    base_url = base_urls.get(v_low)
    if not base_url:
        return None
    try:
        adapter = _HttpxVenueGetAdapter(client, base_url)
        collected = cex.collect_funding(
            adapter,  # type: ignore[arg-type]
            str(venue).lower(),
            raw_symbol,
            int(start_ms),
            int(end_ms),
            now_ms=int(now_ms),
            max_pages=4,
        )
        df = collected.rows
        if df is None or df.empty:
            return None
        out: list[tuple[int, float]] = []
        for row in df.itertuples(index=False):
            t_val = as_int(getattr(row, "time_ms", -1), -1)
            r_val = opt_finite_float(getattr(row, "funding_rate", None))
            if r_val is not None and start_ms <= t_val <= end_ms:
                out.append((t_val, r_val))
        out.sort(key=lambda kv: kv[0])
        return out if out else None
    except Exception:
        return None


def _resolve_discrete_coupon_sum(
    events: list[tuple[int, float]] | None,
    *,
    expected_crossings: int,
    fallback_coupon_rate: float,
) -> float:
    """Resolve total settled coupon rate for ``expected_crossings`` using historical events + pre-settlement fallback."""
    if expected_crossings <= 0:
        return 0.0
    if events:
        # Take at most the ``expected_crossings`` latest settled events in (eff_start_ms, ts_ms]
        # so millisecond timestamp jitter at an already-booked boundary cannot double-count.
        used = events[-expected_crossings:]
        hist_sum = sum(r for _, r in used)
        missing = expected_crossings - len(used)
        return hist_sum + (float(missing) * fallback_coupon_rate if missing > 0 else 0.0)
    return float(expected_crossings) * fallback_coupon_rate
