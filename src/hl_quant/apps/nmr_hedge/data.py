"""Read-only public market data loader and cache for Bybit (3.3y) and Binance (6.3y) 4h panels."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
import time
from typing import Any

import httpx
import pandas as pd

from hl_quant.apps.nmr_hedge.config import ALL_ASSETS, MAJOR_ASSETS
from hl_quant.common.degradation import note_degraded
from hl_quant.common.http import make_client

BYBIT_API = "https://api.bybit.com"
BINANCE_FAPI = "https://fapi.binance.com"
BINANCE_SPOT = "https://api.binance.com"
HYPERLIQUID_INFO_API = "https://api.hyperliquid.xyz/info"
FOUR_HOURS_MS = 4 * 3_600_000


@dataclass(frozen=True)
class MarketPanel:
    """Aligned 4h OHLC + funding panel with UTC DatetimeIndex and columns ``ALL_ASSETS``."""

    dataset_name: str
    open_4h: pd.DataFrame
    high_4h: pd.DataFrame
    low_4h: pd.DataFrame
    close_4h: pd.DataFrame
    funding_4h: pd.DataFrame
    notes: tuple[str, ...] = ()
    hl_funding_4h: pd.DataFrame | None = None

    @property
    def start_utc(self) -> str:
        return str(self.close_4h.index[0].strftime("%Y-%m-%d"))

    @property
    def end_utc(self) -> str:
        return str(self.close_4h.index[-1].strftime("%Y-%m-%d"))

    @property
    def n_bars(self) -> int:
        return int(len(self.close_4h))

    def to_frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Serialize into ``(ohlc_df, funding_df)`` long-format parquets."""
        ohlc_rows: list[pd.DataFrame] = []
        fund_rows: list[pd.DataFrame] = []
        open_ms = ((pd.DatetimeIndex(self.close_4h.index) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")).to_numpy(dtype="int64")
        for c in ALL_ASSETS:
            ohlc_rows.append(
                pd.DataFrame(
                    {
                        "open_ms": open_ms,
                        "asset": c,
                        "open": self.open_4h[c].to_numpy(dtype=float),
                        "high": self.high_4h[c].to_numpy(dtype=float),
                        "low": self.low_4h[c].to_numpy(dtype=float),
                        "close": self.close_4h[c].to_numpy(dtype=float),
                    }
                )
            )
            fund_rows.append(
                pd.DataFrame(
                    {
                        "open_ms": open_ms,
                        "asset": c,
                        "funding_rate": self.funding_4h[c].to_numpy(dtype=float),
                    }
                )
            )
        return pd.concat(ohlc_rows, ignore_index=True), pd.concat(fund_rows, ignore_index=True)

    @classmethod
    def from_frames(
        cls,
        dataset_name: str,
        ohlc_df: pd.DataFrame,
        funding_df: pd.DataFrame,
        *,
        hl_funding_df: pd.DataFrame | None = None,
        notes: tuple[str, ...] = (),
    ) -> MarketPanel:
        def _piv(df: pd.DataFrame, col: str) -> pd.DataFrame:
            p = df.pivot_table(index="open_ms", columns="asset", values=col, aggfunc="last").sort_index()
            p.index = pd.to_datetime(p.index, unit="ms", utc=True)
            return p.reindex(columns=list(ALL_ASSETS))

        o = _piv(ohlc_df, "open")
        h = _piv(ohlc_df, "high")
        lo = _piv(ohlc_df, "low")
        c = _piv(ohlc_df, "close")
        f = funding_df.pivot_table(index="open_ms", columns="asset", values="funding_rate", aggfunc="sum").sort_index()
        f.index = pd.to_datetime(f.index, unit="ms", utc=True)
        # Keep only timestamps where EVERY asset has observed OHLC bars (never forward-fill missing candles).
        valid = (
            o.notna().all(axis=1)
            & h.notna().all(axis=1)
            & lo.notna().all(axis=1)
            & c.notna().all(axis=1)
            & (c > 0.0).all(axis=1)
        )
        idx = c.index[valid]
        hl_piv: pd.DataFrame | None = None
        if hl_funding_df is not None and not hl_funding_df.empty:
            hl_piv = _pivot_hl_funding_4h(hl_funding_df, pd.DatetimeIndex(idx))
        return cls(
            dataset_name=dataset_name,
            open_4h=o.reindex(idx),
            high_4h=h.reindex(idx),
            low_4h=lo.reindex(idx),
            close_4h=c.reindex(idx),
            funding_4h=f.reindex(idx).reindex(columns=list(ALL_ASSETS)).fillna(0.0),
            notes=notes,
            hl_funding_4h=hl_piv,
        )


def _pivot_hl_funding_4h(hl_fund_df: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Align actual Hyperliquid 4h funding while leaving pre-listing and trailing missing dates as NaN."""
    piv = hl_fund_df.pivot_table(index="open_ms", columns="asset", values="funding_rate", aggfunc="sum").sort_index()
    piv.index = pd.to_datetime(piv.index, unit="ms", utc=True)
    aligned = piv.reindex(idx).reindex(columns=list(MAJOR_ASSETS)).astype(float)
    for coin in MAJOR_ASSETS:
        col = aligned[coin]
        if col.notna().any():
            first_ts = col.first_valid_index()
            last_ts = col.last_valid_index()
            if first_ts is not None and last_ts is not None:
                # Only fill zeros strictly inside the observed [first_ts, last_ts] span;
                # never synthesize zeros past the last cached Hyperliquid timestamp.
                inside_mask = (aligned.index >= first_ts) & (aligned.index <= last_ts)
                aligned.loc[inside_mask, coin] = col.loc[inside_mask].fillna(0.0)
    return aligned


def _fetch_hyperliquid_funding_4h(
    client: httpx.Client,
    coin: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    """Fetch paginated hourly Hyperliquid fundingHistory and bucket into 4h sums."""
    rows: list[tuple[int, float]] = []
    cursor = max(0, int(start_ms))
    for _ in range(100):
        resp = client.post(
            HYPERLIQUID_INFO_API,
            json={"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": int(end_ms)},
        )
        resp.raise_for_status()
        items = resp.json()
        if not isinstance(items, list) or not items:
            break
        last_ts = cursor
        for it in items:
            if not isinstance(it, dict):
                continue
            ts = int(it["time"])
            last_ts = max(last_ts, ts)
            if start_ms <= ts <= end_ms:
                bucket = (ts // FOUR_HOURS_MS) * FOUR_HOURS_MS
                rows.append((bucket, float(it["fundingRate"])))
        if len(items) < 500 or last_ts >= end_ms or last_ts <= cursor:
            break
        cursor = last_ts + 1
        time.sleep(0.06)
    if not rows:
        return pd.DataFrame(columns=["open_ms", "funding_rate"])
    df = pd.DataFrame(rows, columns=["open_ms", "funding_rate"])
    grouped = df.groupby("open_ms", as_index=False)["funding_rate"].sum()
    return pd.DataFrame(grouped).sort_values("open_ms")


def _load_or_fetch_hl_funding_df(
    hl_fund_path: Path | None,
    *,
    start_ms: int,
    end_ms: int,
    refresh: bool = False,
    client: httpx.Client | None = None,
) -> pd.DataFrame | None:
    if not refresh and hl_fund_path is not None and hl_fund_path.is_file():
        try:
            cached = pd.read_parquet(hl_fund_path)
            if not cached.empty and "asset" in cached.columns and "open_ms" in cached.columns:
                min_fresh_ms = int(end_ms) - 2 * FOUR_HOURS_MS
                all_fresh = all(
                    (not (sub := cached[cached["asset"] == a]).empty)
                    and int(sub["open_ms"].max()) >= min_fresh_ms
                    for a in MAJOR_ASSETS
                )
                if all_fresh:
                    return cached
        except (OSError, ValueError) as exc:
            note_degraded(__name__, f"read_{hl_fund_path.name}", exc)

    owns = client is None
    http = client or make_client(timeout=20.0, retries=3)
    parts: list[pd.DataFrame] = []
    try:
        for asset in MAJOR_ASSETS:
            f = _fetch_hyperliquid_funding_4h(http, asset, start_ms, end_ms)
            if not f.empty:
                f["asset"] = asset
                parts.append(f)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        note_degraded(__name__, "fetch_hl_funding_4h", exc)
        return None
    finally:
        if owns:
            http.close()

    if not parts:
        return None
    hl_df = pd.concat(parts, ignore_index=True)
    if hl_fund_path is not None:
        hl_fund_path.parent.mkdir(parents=True, exist_ok=True)
        hl_df.to_parquet(hl_fund_path, index=False)
    return hl_df


def _date_to_ms(date_str: str) -> int:
    dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _bybit_result_list(payload: Any, *, endpoint: str) -> list[Any]:
    if not isinstance(payload, dict):
        raise RuntimeError(f"Bybit {endpoint} returned non-object JSON")
    ret_code = payload.get("retCode")
    if ret_code != 0:
        raise RuntimeError(f"Bybit {endpoint} API error retCode={ret_code}: {payload.get('retMsg')}")
    result = payload.get("result")
    items = result.get("list") if isinstance(result, dict) else None
    if not isinstance(items, list):
        raise RuntimeError(f"Bybit {endpoint} missing result.list")
    return items


def _fetch_bybit_klines_4h(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows: list[tuple[int, float, float, float, float]] = []
    cursor_end = end_ms
    for _ in range(25):
        resp = client.get(
            f"{BYBIT_API}/v5/market/kline",
            params={"category": "linear", "symbol": symbol, "interval": "240", "start": str(start_ms), "end": str(cursor_end), "limit": "1000"},
        )
        resp.raise_for_status()
        items = _bybit_result_list(resp.json(), endpoint="bybit_v5")
        if not items:
            break
        min_ts = cursor_end
        for it in items:
            ts = int(it[0])
            min_ts = min(min_ts, ts)
            if start_ms <= ts <= end_ms:
                rows.append((ts, float(it[1]), float(it[2]), float(it[3]), float(it[4])))
        if len(items) < 1000 or min_ts <= start_ms:
            break
        cursor_end = min_ts - 1
        time.sleep(0.06)
    if not rows:
        return pd.DataFrame(columns=["open_ms", "open", "high", "low", "close"])
    df = pd.DataFrame(rows, columns=["open_ms", "open", "high", "low", "close"])
    return df.drop_duplicates(subset=["open_ms"]).sort_values("open_ms").reset_index(drop=True)


def _fetch_bybit_funding_4h(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows: list[tuple[int, float]] = []
    cursor_end = end_ms
    for _ in range(50):
        resp = client.get(
            f"{BYBIT_API}/v5/market/funding/history",
            params={"category": "linear", "symbol": symbol, "startTime": str(start_ms), "endTime": str(cursor_end), "limit": "200"},
        )
        resp.raise_for_status()
        items = _bybit_result_list(resp.json(), endpoint="bybit_v5")
        if not items:
            break
        min_ts = cursor_end
        for it in items:
            ts = int(it["fundingRateTimestamp"])
            min_ts = min(min_ts, ts)
            if start_ms <= ts <= end_ms:
                bucket = (ts // FOUR_HOURS_MS) * FOUR_HOURS_MS
                rows.append((bucket, float(it["fundingRate"])))
        if len(items) < 200 or min_ts <= start_ms:
            break
        cursor_end = min_ts - 1
        time.sleep(0.06)
    if not rows:
        return pd.DataFrame(columns=["open_ms", "funding_rate"])
    df = pd.DataFrame(rows, columns=["open_ms", "funding_rate"])
    grouped = df.groupby("open_ms", as_index=False)["funding_rate"].sum()
    return pd.DataFrame(grouped).sort_values("open_ms")


def _fetch_binance_klines_4h(
    client: httpx.Client,
    base_url: str,
    path: str,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    rows: list[tuple[int, float, float, float, float]] = []
    cursor = start_ms
    for _ in range(30):
        # Binance Spot /api/v3/klines caps limit at 1000 (Futures allows 1500); 1000 is valid for both.
        resp = client.get(
            f"{base_url}{path}",
            params={"symbol": symbol, "interval": "4h", "startTime": str(cursor), "endTime": str(end_ms), "limit": "1000"},
        )
        resp.raise_for_status()
        items = resp.json()
        if not isinstance(items, list) or not items:
            break
        for it in items:
            ts = int(it[0])
            if start_ms <= ts <= end_ms:
                rows.append((ts, float(it[1]), float(it[2]), float(it[3]), float(it[4])))
        last_ts = int(items[-1][0])
        if len(items) < 1000 or last_ts >= end_ms or last_ts <= cursor:
            break
        cursor = last_ts + FOUR_HOURS_MS
        time.sleep(0.06)
    if not rows:
        return pd.DataFrame(columns=["open_ms", "open", "high", "low", "close"])
    df = pd.DataFrame(rows, columns=["open_ms", "open", "high", "low", "close"])
    return df.drop_duplicates(subset=["open_ms"]).sort_values("open_ms").reset_index(drop=True)


def _fetch_binance_funding_4h(client: httpx.Client, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows: list[tuple[int, float]] = []
    cursor = start_ms
    for _ in range(40):
        resp = client.get(
            f"{BINANCE_FAPI}/fapi/v1/fundingRate",
            params={"symbol": symbol, "startTime": str(cursor), "endTime": str(end_ms), "limit": "1000"},
        )
        resp.raise_for_status()
        items = resp.json()
        if not isinstance(items, list) or not items:
            break
        for it in items:
            ts = int(it["fundingTime"])
            if start_ms <= ts <= end_ms:
                bucket = (ts // FOUR_HOURS_MS) * FOUR_HOURS_MS
                rows.append((bucket, float(it["fundingRate"])))
        last_ts = int(items[-1]["fundingTime"])
        if len(items) < 1000 or last_ts >= end_ms or last_ts <= cursor:
            break
        cursor = last_ts + 1
        time.sleep(0.06)
    if not rows:
        return pd.DataFrame(columns=["open_ms", "funding_rate"])
    df = pd.DataFrame(rows, columns=["open_ms", "funding_rate"])
    grouped = df.groupby("open_ms", as_index=False)["funding_rate"].sum()
    return pd.DataFrame(grouped).sort_values("open_ms")


def _drop_open_bar(ohlc_df: pd.DataFrame, now_ms: int) -> pd.DataFrame:
    return ohlc_df[ohlc_df["open_ms"] + FOUR_HOURS_MS <= now_ms].copy()


def fetch_bybit_multiyear_panel(
    cache_dir: Path,
    *,
    start_date: str = "2023-09-05",
    refresh: bool = False,
    client: httpx.Client | None = None,
) -> MarketPanel:
    """Fetch & cache full Bybit Linear Perp 4h OHLC + exact funding for NMR/BTC/ETH/SOL."""
    ohlc_path = cache_dir / "bybit_3y_ohlc_4h.parquet"
    fund_path = cache_dir / "bybit_3y_funding_4h.parquet"
    hl_fund_path = cache_dir / "bybit_3y_hl_funding_4h.parquet"
    notes = ("Bybit Linear Perp 4h OHLC + exact Bybit 4h/8h funding (NMRUSDT listed 2023-09-04).",)
    now_ms = int(time.time() * 1000)
    start_ms = _date_to_ms(start_date)
    if not refresh and ohlc_path.is_file() and fund_path.is_file():
        ohlc_cached = pd.read_parquet(ohlc_path)
        fund_cached = pd.read_parquet(fund_path)
        end_ms = int(ohlc_cached["open_ms"].max()) + FOUR_HOURS_MS if not ohlc_cached.empty else now_ms
        hl_df = _load_or_fetch_hl_funding_df(hl_fund_path, start_ms=start_ms, end_ms=end_ms, refresh=False, client=client)
        return MarketPanel.from_frames("bybit_3y", ohlc_cached, fund_cached, hl_funding_df=hl_df, notes=notes)

    owns = client is None
    http = client or make_client(timeout=20.0, retries=3)
    ohlc_parts: list[pd.DataFrame] = []
    fund_parts: list[pd.DataFrame] = []
    try:
        for asset in ALL_ASSETS:
            sym = f"{asset}USDT"
            k = _drop_open_bar(_fetch_bybit_klines_4h(http, sym, start_ms, now_ms), now_ms)
            k["asset"] = asset
            ohlc_parts.append(k)
            f = _fetch_bybit_funding_4h(http, sym, start_ms, now_ms)
            f["asset"] = asset
            fund_parts.append(f)
        hl_df = _load_or_fetch_hl_funding_df(hl_fund_path, start_ms=start_ms, end_ms=now_ms, refresh=True, client=http)
    finally:
        if owns:
            http.close()

    ohlc_df = pd.concat(ohlc_parts, ignore_index=True)
    fund_df = pd.concat(fund_parts, ignore_index=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ohlc_df.to_parquet(ohlc_path, index=False)
    fund_df.to_parquet(fund_path, index=False)
    return MarketPanel.from_frames("bybit_3y", ohlc_df, fund_df, hl_funding_df=hl_df, notes=notes)


def fetch_binance_multiyear_panel(
    cache_dir: Path,
    *,
    start_date: str = "2020-09-15",
    refresh: bool = False,
    client: httpx.Client | None = None,
) -> MarketPanel:
    """Fetch & cache Binance 6.3y 4h panel: Perp BTC/ETH/SOL + Spot NMR (Perp funding from 2023-06-22)."""
    ohlc_path = cache_dir / "binance_6y_ohlc_4h.parquet"
    fund_path = cache_dir / "binance_6y_funding_4h.parquet"
    hl_fund_path = cache_dir / "binance_6y_hl_funding_4h.parquet"
    notes = (
        "Binance Perp 4h OHLC+funding for BTC/ETH/SOL (2020-09..present).",
        "NMR uses Binance Spot 4h OHLC pre-2023-06-22 (funding=0) and Binance Perp 4h OHLC+funding from 2023-06-22 onward.",
    )
    now_ms = int(time.time() * 1000)
    start_ms = _date_to_ms(start_date)
    if not refresh and ohlc_path.is_file() and fund_path.is_file():
        ohlc_cached = pd.read_parquet(ohlc_path)
        fund_cached = pd.read_parquet(fund_path)
        end_ms = int(ohlc_cached["open_ms"].max()) + FOUR_HOURS_MS if not ohlc_cached.empty else now_ms
        hl_df = _load_or_fetch_hl_funding_df(hl_fund_path, start_ms=start_ms, end_ms=end_ms, refresh=False, client=client)
        return MarketPanel.from_frames("binance_6y", ohlc_cached, fund_cached, hl_funding_df=hl_df, notes=notes)

    nmr_perp_start_ms = _date_to_ms("2023-06-22")
    owns = client is None
    http = client or make_client(timeout=20.0, retries=3)
    ohlc_parts: list[pd.DataFrame] = []
    fund_parts: list[pd.DataFrame] = []
    try:
        for asset in MAJOR_ASSETS:
            sym = f"{asset}USDT"
            k = _drop_open_bar(_fetch_binance_klines_4h(http, BINANCE_FAPI, "/fapi/v1/klines", sym, start_ms, now_ms), now_ms)
            k["asset"] = asset
            ohlc_parts.append(k)
            f = _fetch_binance_funding_4h(http, sym, start_ms, now_ms)
            f["asset"] = asset
            fund_parts.append(f)
        # NMR spot OHLC strictly pre-listing, spliced with NMR perpetual OHLC+funding from 2023-06-22 onward.
        k_nmr_spot = _drop_open_bar(_fetch_binance_klines_4h(http, BINANCE_SPOT, "/api/v3/klines", "NMRUSDT", start_ms, min(now_ms, nmr_perp_start_ms - 1)), now_ms)
        k_nmr_perp = _drop_open_bar(_fetch_binance_klines_4h(http, BINANCE_FAPI, "/fapi/v1/klines", "NMRUSDT", max(start_ms, nmr_perp_start_ms), now_ms), now_ms)
        k_nmr = pd.concat([k_nmr_spot, k_nmr_perp], ignore_index=True).drop_duplicates(subset=["open_ms"], keep="last").sort_values("open_ms")
        k_nmr["asset"] = "NMR"
        ohlc_parts.append(k_nmr)
        f_nmr = _fetch_binance_funding_4h(http, "NMRUSDT", max(start_ms, nmr_perp_start_ms), now_ms)
        f_nmr["asset"] = "NMR"
        fund_parts.append(f_nmr)
        hl_df = _load_or_fetch_hl_funding_df(hl_fund_path, start_ms=start_ms, end_ms=now_ms, refresh=True, client=http)
    finally:
        if owns:
            http.close()

    ohlc_df = pd.concat(ohlc_parts, ignore_index=True)
    fund_df = pd.concat(fund_parts, ignore_index=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ohlc_df.to_parquet(ohlc_path, index=False)
    fund_df.to_parquet(fund_path, index=False)
    return MarketPanel.from_frames("binance_6y", ohlc_df, fund_df, hl_funding_df=hl_df, notes=notes)


def fetch_live_bybit_panel(
    *,
    lookback_days: int = 450,
    client: httpx.Client | None = None,
) -> MarketPanel:
    """Fast read-only fetch of recent closed Bybit 4h bars + funding (+ real HL funding) for live ticks."""
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - int(lookback_days * 86_400_000)
    owns = client is None
    http = client or make_client(timeout=15.0, retries=3)
    ohlc_parts: list[pd.DataFrame] = []
    fund_parts: list[pd.DataFrame] = []
    hl_df: pd.DataFrame | None = None
    try:
        for asset in ALL_ASSETS:
            sym = f"{asset}USDT"
            k = _drop_open_bar(_fetch_bybit_klines_4h(http, sym, start_ms, now_ms), now_ms)
            k["asset"] = asset
            ohlc_parts.append(k)
            f = _fetch_bybit_funding_4h(http, sym, start_ms, now_ms)
            f["asset"] = asset
            fund_parts.append(f)
        hl_df = _load_or_fetch_hl_funding_df(None, start_ms=start_ms, end_ms=now_ms, refresh=True, client=http)
    finally:
        if owns:
            http.close()
    return MarketPanel.from_frames(
        "bybit_live",
        pd.concat(ohlc_parts, ignore_index=True),
        pd.concat(fund_parts, ignore_index=True),
        hl_funding_df=hl_df,
        notes=("Live closed Bybit Linear Perp 4h bars + settled funding + actual Hyperliquid funding.",),
    )


def fetch_live_bybit_tickers(client: httpx.Client | None = None) -> dict[str, dict[str, Any]]:
    """Read-only live Bybit ticker snapshot for display alongside signal advice."""
    owns = client is None
    http = client or make_client(timeout=10.0, retries=2)
    out: dict[str, dict[str, Any]] = {}
    try:
        for asset in ALL_ASSETS:
            sym = f"{asset}USDT"
            try:
                resp = http.get(f"{BYBIT_API}/v5/market/tickers", params={"category": "linear", "symbol": sym})
                resp.raise_for_status()
                tk = ((resp.json().get("result") or {}).get("list") or [{}])[0]
                last_px = float(tk.get("lastPrice") or 0.0)
                if math.isfinite(last_px) and last_px > 0.0:
                    out[asset] = {
                        "symbol": sym,
                        "last_price": last_px,
                        "funding_rate": float(tk.get("fundingRate") or 0.0),
                        "open_interest_usd": float(tk.get("openInterestValue") or 0.0),
                        "turnover_24h_usd": float(tk.get("turnover24h") or 0.0),
                    }
            except (httpx.HTTPError, ValueError) as exc:
                note_degraded(__name__, f"bybit_live_ticker_{sym}", exc)
    finally:
        if owns:
            http.close()
    return out
