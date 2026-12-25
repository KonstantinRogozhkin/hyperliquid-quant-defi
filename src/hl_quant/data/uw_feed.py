"""Standalone Unusual Whales daily REST feed with immutable write-once vintage archive.

Zero external repository dependencies. Reads ``UW_API_KEY`` (fallback
``UNUSUAL_WHALES_API_TOKEN``) strictly from environment variables and never logs,
serializes, or echoes credentials.

Stores compact artifacts under ``<data_root>/hl_uw_feed/``:
- ``greek_exposure.parquet``: daily dealer greek exposure for the 10 crypto-proxy equities.
- ``borrow.parquet``: daily short borrow fee & share availability for HIP-3 US equities.
- ``earnings_dates.parquet``: earnings announcement dates & estimates for HIP-3 US equities.
- ``vintage/{greek_exposure,borrow}/{YYYY-MM-DD}.parquet``: immutable write-once snapshots.
- ``vintage/manifest.json``: SHA-256 index of immutable vintage files.
- ``snapshot.json``: compact read-only lookup consumed by ``hl_hip3_paper``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta, timezone
import hashlib
import logging
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.common.env import uw_api_key
from hl_quant.common.http import make_client
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.num import as_float
from hl_quant.data.uw_feed_extras import (
    DARKPOOL_COLS as _DARKPOOL_COLS,
    INSIDER_COLS as _INSIDER_COLS,
    OPTIONS_VOL_COLS as _OPTIONS_VOL_COLS,
    parse_darkpool_rows as _parse_darkpool_rows,
    parse_insider_rows as _parse_insider_rows,
    parse_options_vol_rows as _parse_options_vol_rows,
)
from hl_quant.domain.instruments import (
    COMMODITY_AND_PREIPO_24X7_BASES,
    CRYPTO_24X7_BASES,
    KRX_EQUITY_BASES,
)

logger = logging.getLogger("hl_quant.hl_uw_feed")

UW_BASE_URL = "https://api.unusualwhales.com/api"
UW_FEED_SCHEMA = "hl_uw_feed_v1"
UW_FEED_DIR_NAME = "hl_uw_feed"
DARKPOOL_PAGE_ROWS = 500  # the most prints one ``/darkpool/{ticker}`` response holds
# Covers a long weekend plus a missed daily sync.
MAX_BORROW_QUOTE_AGE_DAYS = 7

CRYPTO_PROXY_TICKERS: tuple[str, ...] = (
    "COIN",
    "MSTR",
    "MARA",
    "RIOT",
    "CLSK",
    "HOOD",
    "IREN",
    "CIFR",
    "HUT",
    "CRCL",
)

CRYPTO_ETF_TICKERS: tuple[str, ...] = ("IBIT", "FBTC", "ETHA")
MACRO_ETF_TICKERS: tuple[str, ...] = ("SPY", "QQQ")
CRYPTO_AND_MACRO_ETF_TICKERS: tuple[str, ...] = CRYPTO_ETF_TICKERS + MACRO_ETF_TICKERS

DEFAULT_HIP3_US_EQUITIES: tuple[str, ...] = (
    "NVDA",
    "GOOGL",
    "MU",
    "SNDK",
    "AAPL",
    "TSLA",
    "NBIS",
    "CRCL",
    "META",
    "INTC",
    "MSTR",
    "AMZN",
    "AMD",
    "MSFT",
    "PLTR",
    "IREN",
    "CRWV",
    "ORCL",
    "COIN",
    "MRVL",
    "AVGO",
    "HOOD",
    "NET",
    "MRNA",
    "BABA",
    "LITE",
    "NFLX",
    "LLY",
    "RKLB",
    "COST",
    "BE",
    "HIMS",
)

# Nasdaq listings of 2026 that the HIP-3 books trade: SpaceX, Anthropic and the SK hynix ADS. The collision list below
# is also the universe filter of the forward-paper tracks, so they stay in it, and the sync adds only their borrow and
# earnings dates, which the entry blackout reads.
HIP3_BOOK_LISTINGS_2026: tuple[str, ...] = ("SPCX", "ANT", "SKHY")

# Explicit symbol-collision guard: e.g. xyz:GOLD / xyz:CL are commodities on Hyperliquid
# while GOLD / CL are Barrick Gold / Colgate-Palmolive equities in Unusual Whales.
_STATIC_NON_US_EQUITIES: frozenset[str] = frozenset(
    {
        "GOLD",
        "CL",
        "SILVER",
        "BRENTOIL",
        "SP500",
        "XYZ100",
        "SOXL",
        "SOXS",
        "SKHX",
        "SKHY",
        "SMSN",
        "EWY",
        "KORU",
        "DRAM",
        "SPCX",
        "ANT",
        "UNITREE",
        "SHAZ",
        "KIOXIA",
        "ZHIPU",
        "CXMT",
    }
)

NON_US_EQUITY_COLLISIONS: frozenset[str] = frozenset(
    _STATIC_NON_US_EQUITIES
    | {str(s).upper() for s in CRYPTO_24X7_BASES}
    | {str(s).upper() for s in COMMODITY_AND_PREIPO_24X7_BASES}
    | {str(s).upper() for s in KRX_EQUITY_BASES}
)

_GREEK_COLS: tuple[str, ...] = (
    "ticker",
    "date",
    "call_gamma",
    "put_gamma",
    "call_delta",
    "put_delta",
    "call_charm",
    "put_charm",
    "call_vanna",
    "put_vanna",
    "fetched_at_utc",
)

_BORROW_COLS: tuple[str, ...] = (
    "ticker",
    "date",
    "n_obs",
    "fee_rate_last",
    "fee_rate_mean",
    "fee_rate_max",
    "rebate_rate_last",
    "short_shares_available_last",
    "short_shares_available_min",
    "fetched_at_utc",
)

_EARNINGS_COLS: tuple[str, ...] = (
    "ticker",
    "report_date",
    "report_time",
    "actual_eps",
    "street_mean_est",
    "expected_move_perc",
    "ending_fiscal_quarter",
    "fetched_at_utc",
)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _norm_date(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        cand = s[:10]
        try:
            date.fromisoformat(cand)
            return cand
        except ValueError:
            return None
    return None


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rolling_z(s: pd.Series, win: int = 90, min_periods: int = 30, clip: float = 4.0) -> pd.Series:
    mu = s.rolling(win, min_periods=min_periods).mean()
    sd = s.rolling(win, min_periods=min_periods).std().replace(0.0, np.nan)
    return ((s - mu) / sd).clip(-clip, clip)


def resolve_uw_api_key(environ: dict[str, str] | None = None) -> str:
    """Resolve the Unusual Whales API token from env without logging or exposing it."""
    return uw_api_key(environ)


def resolve_uw_ticker_universe(
    data_root: Path,
    *,
    max_tickers: int = 40,
) -> tuple[list[str], list[str]]:
    """Return ``(crypto_proxy_tickers, hip3_equity_tickers)`` filtered for symbol collisions."""
    proxy = list(CRYPTO_PROXY_TICKERS)
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(sym: Any) -> None:
        s = str(sym or "").strip().upper()
        if not s or not s.isalpha() or len(s) > 6:
            return
        if s in NON_US_EQUITY_COLLISIONS or s in seen:
            return
        seen.add(s)
        ordered.append(s)

    for s in CRYPTO_PROXY_TICKERS:
        _add(s)
    for s in DEFAULT_HIP3_US_EQUITIES:
        _add(s)

    snap_path = data_root / "hl_hip3_arb" / "snapshot.json"
    if snap_path.is_file():
        snap = read_json_safe(snap_path)
        if isinstance(snap, dict):
            for key in ("top_tradfi_markets", "cross_builder_opps"):
                items = snap.get(key)
                if not isinstance(items, list):
                    continue
                for item in items:
                    if isinstance(item, dict):
                        _add(item.get("base_symbol"))

    cap = max(len(proxy), int(max_tickers))
    return proxy, ordered[:cap]


def _uw_get_json(
    client: Any,
    path: str,
    *,
    token: str,
    params: dict[str, Any] | None = None,
    retries: int = 3,
    base_url: str = UW_BASE_URL,
) -> Any:
    url = f"{base_url.rstrip('/')}/{path.lstrip('/')}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    for attempt in range(max(1, retries)):
        resp = client.get(url, headers=headers, params=params)
        status = int(getattr(resp, "status_code", 200))
        if status == 429 and attempt < retries - 1:
            time.sleep(1.0 * (2**attempt))
            continue
        if status == 404:
            return None
        resp.raise_for_status()
        return resp.json()
    return None


def _extract_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
    return []


def _parse_greek_rows(ticker: str, payload: Any, fetched_at_utc: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in _extract_rows(payload):
        dt = _norm_date(row.get("date"))
        if dt is None:
            continue
        out.append(
            {
                "ticker": ticker,
                "date": dt,
                "call_gamma": _opt_float(row.get("call_gamma")),
                "put_gamma": _opt_float(row.get("put_gamma")),
                "call_delta": _opt_float(row.get("call_delta")),
                "put_delta": _opt_float(row.get("put_delta")),
                "call_charm": _opt_float(row.get("call_charm")),
                "put_charm": _opt_float(row.get("put_charm")),
                "call_vanna": _opt_float(row.get("call_vanna")),
                "put_vanna": _opt_float(row.get("put_vanna")),
                "fetched_at_utc": fetched_at_utc,
            }
        )
    return out


def _parse_borrow_rows(ticker: str, payload: Any, fetched_at_utc: str) -> list[dict[str, Any]]:
    buckets: dict[str, list[tuple[str, float | None, float | None, float | None]]] = {}
    for row in _extract_rows(payload):
        ts_raw = str(row.get("timestamp") or row.get("date") or "").strip()
        dt = _norm_date(ts_raw)
        if dt is None:
            continue
        fee = _opt_float(row.get("fee_rate"))
        rebate = _opt_float(row.get("rebate_rate"))
        avail = _opt_float(row.get("short_shares_available"))
        buckets.setdefault(dt, []).append((ts_raw, fee, rebate, avail))

    out: list[dict[str, Any]] = []
    for dt, obs in sorted(buckets.items()):
        obs.sort(key=lambda x: x[0])
        fees = [x[1] for x in obs if x[1] is not None]
        rebates = [x[2] for x in obs if x[2] is not None]
        avails = [x[3] for x in obs if x[3] is not None]
        out.append(
            {
                "ticker": ticker,
                "date": dt,
                "n_obs": len(obs),
                "fee_rate_last": fees[-1] if fees else None,
                "fee_rate_mean": (sum(fees) / len(fees)) if fees else None,
                "fee_rate_max": max(fees) if fees else None,
                "rebate_rate_last": rebates[-1] if rebates else None,
                "short_shares_available_last": avails[-1] if avails else None,
                "short_shares_available_min": min(avails) if avails else None,
                "fetched_at_utc": fetched_at_utc,
            }
        )
    return out


def _parse_earnings_rows(ticker: str, payload: Any, fetched_at_utc: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in _extract_rows(payload):
        dt = _norm_date(row.get("report_date"))
        if dt is None:
            continue
        out.append(
            {
                "ticker": ticker,
                "report_date": dt,
                "report_time": str(row.get("report_time") or "unknown").strip().lower(),
                "actual_eps": _opt_float(row.get("actual_eps")),
                "street_mean_est": _opt_float(row.get("street_mean_est")),
                "expected_move_perc": _opt_float(row.get("expected_move_perc")),
                "ending_fiscal_quarter": _norm_date(row.get("ending_fiscal_quarter")),
                "fetched_at_utc": fetched_at_utc,
            }
        )
    return out


def _darkpool_day_prints(
    fetch: Callable[[str, dict[str, Any] | None], Any],
    ticker: str,
    first_page: list[dict[str, Any]],
    *,
    deadline: float,
    pace_sec: float,
) -> tuple[list[dict[str, Any]], bool]:
    """All prints of the day of ``first_page`` and whether the start of the day was reached.

    The endpoint returns the newest 500 prints, which for a large stock is only the end of the session, so the older
    ones are paged with ``older_than`` until a page comes back short.
    """
    def _print_id(row: dict[str, Any]) -> str:
        return str(row.get("tracking_id") or (row.get("executed_at"), row.get("price"), row.get("size")))

    prints = {_print_id(r): r for r in first_page}
    page = first_page
    while len(page) >= DARKPOOL_PAGE_ROWS:
        oldest = min((str(r["executed_at"]) for r in page if r.get("executed_at")), default="")
        day = _norm_date(oldest)
        if day is None or time.monotonic() >= deadline:
            return list(prints.values()), False
        # One second of overlap: several prints share a second, and the known ones are dropped by their id.
        cursor_ms = int(pd.Timestamp(oldest).timestamp() * 1000.0) + 1000
        try:
            page = _extract_rows(fetch(f"/darkpool/{ticker}", {"date": day, "older_than": cursor_ms}))
        except Exception as exc:
            logger.debug("UW darkpool page failed for %s: %s", ticker, type(exc).__name__)
            return list(prints.values()), False
        known = len(prints)
        prints.update({_print_id(r): r for r in page})
        if len(prints) == known:  # nothing older came back
            return list(prints.values()), len(page) < DARKPOOL_PAGE_ROWS
        if pace_sec > 0.0:
            time.sleep(pace_sec)
    return list(prints.values()), True


def _upsert_parquet(existing_path: Path, new_rows: list[dict[str, Any]], cols: tuple[str, ...], keys: list[str]) -> pd.DataFrame:
    prev = pd.DataFrame(columns=list(cols))
    if existing_path.is_file():
        try:
            prev = pd.read_parquet(existing_path)
        except Exception as exc:
            logger.warning("Failed reading existing UW parquet %s: %s", existing_path, exc)
            prev = pd.DataFrame(columns=list(cols))
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        combined = pd.concat([prev, new_df], ignore_index=True) if not prev.empty else new_df
        for c in cols:
            if c not in combined.columns:
                combined[c] = None
        combined = combined[list(cols)].drop_duplicates(subset=keys, keep="last")
        combined = combined.sort_values(keys).reset_index(drop=True)
        _write_parquet_atomic(combined, existing_path)
        return combined
    for c in cols:
        if c not in prev.columns:
            prev[c] = None
    return prev[list(cols)] if not prev.empty else prev


def _write_immutable_vintage(
    feed_dir: Path,
    dataset: str,
    run_date: str,
    df: pd.DataFrame,
    manifest: dict[str, Any],
) -> bool:
    """Write a daily vintage snapshot once; never overwrite an existing file."""
    if df.empty:
        return False
    v_path = feed_dir / "vintage" / dataset / f"{run_date}.parquet"
    if v_path.exists():
        return False
    _write_parquet_atomic(df, v_path)
    rel = f"{dataset}/{run_date}.parquet"
    manifest.setdefault("files", {})[rel] = {
        "sha256": _sha256_file(v_path),
        "rows": int(len(df)),
        "tickers": int(df["ticker"].nunique()) if "ticker" in df.columns else 0,
    }
    return True


def compute_cp_gex_series(
    greek_df: pd.DataFrame,
    *,
    as_of_utc: pd.Timestamp | None = None,
    lag_days: int = 1,
    ffill_limit: int = 4,
    tickers: Sequence[str] = CRYPTO_PROXY_TICKERS,
) -> pd.DataFrame:
    """Compute strictly causal daily crypto-proxy dealer gamma z-score and 3d EMA."""
    if greek_df.empty:
        return pd.DataFrame(columns=["cp_gex_z", "cp_gex_ema3", "n_tickers"])
    df = greek_df.copy()
    if "ticker" not in df.columns or "date" not in df.columns:
        return pd.DataFrame(columns=["cp_gex_z", "cp_gex_ema3", "n_tickers"])
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce").dt.floor("D")
    df = df.dropna(subset=["date"])
    wanted = {str(t).upper() for t in tickers}
    df = df[df["ticker"].isin(wanted)]
    if df.empty:
        return pd.DataFrame(columns=["cp_gex_z", "cp_gex_ema3", "n_tickers"])
    df = df.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")
    # Drop any source rows that cannot possibly be known by as_of_utc under lag_days.
    if as_of_utc is not None:
        cutoff = pd.Timestamp(as_of_utc).tz_convert("UTC") if pd.Timestamp(as_of_utc).tzinfo else pd.Timestamp(as_of_utc, tz="UTC")
        max_src_day = cutoff.floor("D") - pd.Timedelta(days=int(lag_days))
        df = df[df["date"] <= max_src_day]
    if df.empty:
        return pd.DataFrame(columns=["cp_gex_z", "cp_gex_ema3", "n_tickers"])

    cg = df.pivot(index="date", columns="ticker", values="call_gamma").astype(float)
    pg = df.pivot(index="date", columns="ticker", values="put_gamma").astype(float)
    gex_wide = cg.add(pg, fill_value=0.0).sort_index()
    norm = pd.DataFrame(index=gex_wide.index, columns=gex_wide.columns, dtype=float)
    for col in gex_wide.columns:
        s = gex_wide[col].astype(float)
        med60 = s.abs().rolling(60, min_periods=20).median().replace(0.0, np.nan)
        norm[col] = _rolling_z(s / med60, win=90, min_periods=30, clip=4.0)

    n_tickers = norm.notna().sum(axis=1).astype(int)
    gex_med = norm.median(axis=1, skipna=True)
    raw = pd.DataFrame({"cp_gex_z": gex_med, "n_tickers": n_tickers}, index=gex_wide.index)
    raw.index = raw.index + pd.Timedelta(days=int(lag_days))

    if as_of_utc is not None:
        end_day = cutoff.floor("D")
        full_idx = pd.date_range(raw.index.min(), end_day, freq="D", tz="UTC")
    else:
        full_idx = pd.date_range(raw.index.min(), raw.index.max(), freq="D", tz="UTC")
    out = raw.reindex(full_idx).ffill(limit=int(ffill_limit))
    out["cp_gex_ema3"] = out["cp_gex_z"].ewm(span=3, min_periods=1).mean().clip(-1.0, 1.0)
    out["n_tickers"] = out["n_tickers"].fillna(0).astype(int)
    return out


def _build_snapshot(
    *,
    now: datetime,
    now_ms: int,
    status: str,
    tickers_fetched: int,
    errors_count: int,
    vintage_files_written: int,
    greek_df: pd.DataFrame,
    borrow_df: pd.DataFrame,
    earnings_df: pd.DataFrame,
    equity_tickers: Sequence[str],
    vintage_audit: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    now_d = now.date()
    win_lo = (now_d - timedelta(days=14)).isoformat()
    win_hi = (now_d + timedelta(days=45)).isoformat()

    latest_borrow: dict[str, dict[str, Any]] = {}
    if not borrow_df.empty:
        b_sorted = borrow_df.sort_values(["ticker", "date"])
        for tk, grp in b_sorted.groupby("ticker"):
            last = grp.iloc[-1]
            fee = _opt_float(last.get("fee_rate_last"))
            avail = _opt_float(last.get("short_shares_available_last"))
            latest_borrow[str(tk).upper()] = {
                "fee_rate_last": round(fee, 4) if fee is not None else None,
                "fee_rate_pct": round(fee, 4) if fee is not None else None,
                "short_shares_available_last": avail,
                "borrow_date": _norm_date(last.get("date")),
            }

    earnings_map: dict[str, list[str]] = {}
    if not earnings_df.empty:
        sub = earnings_df[(earnings_df["report_date"] >= win_lo) & (earnings_df["report_date"] <= win_hi)]
        for tk, grp in sub.groupby("ticker"):
            dates = sorted({str(d) for d in grp["report_date"].dropna().tolist()})
            if dates:
                earnings_map[str(tk).upper()] = dates

    by_ticker: dict[str, dict[str, Any]] = {}
    all_tks = sorted({str(t).upper() for t in equity_tickers} | set(latest_borrow) | set(earnings_map))
    for tk in all_tks:
        b = latest_borrow.get(tk, {})
        by_ticker[tk] = {
            "fee_rate_last": b.get("fee_rate_last"),
            "fee_rate_pct": b.get("fee_rate_pct"),
            "short_shares_available_last": b.get("short_shares_available_last"),
            "borrow_date": b.get("borrow_date"),
            "earnings_dates": earnings_map.get(tk, []),
        }

    gex_summary: dict[str, Any] = {
        "as_of_date": None,
        "cp_gex_z": None,
        "cp_gex_ema3": None,
        "n_tickers": 0,
    }
    gex_panel = compute_cp_gex_series(greek_df, as_of_utc=pd.Timestamp(now), lag_days=1)
    valid_gex = gex_panel.dropna(subset=["cp_gex_z"])
    if not valid_gex.empty:
        last_dt = valid_gex.index[-1]
        last_row = valid_gex.iloc[-1]
        gex_summary = {
            "as_of_date": last_dt.strftime("%Y-%m-%d"),
            "cp_gex_z": round(float(last_row["cp_gex_z"]), 4),
            "cp_gex_ema3": round(float(last_row["cp_gex_ema3"]), 4),
            "n_tickers": int(last_row["n_tickers"]),
        }

    etf_gex: dict[str, Any] = {
        "crypto_etf_gex_z": None,
        "crypto_etf_gex_ema3": None,
        "macro_etf_gex_z": None,
        "macro_etf_gex_ema3": None,
        "by_etf": {},
    }
    for key_prefix, tk_group in (
        ("crypto_etf", CRYPTO_ETF_TICKERS),
        ("macro_etf", MACRO_ETF_TICKERS),
    ):
        ep = compute_cp_gex_series(greek_df, as_of_utc=pd.Timestamp(now), lag_days=1, tickers=tk_group)
        ev = ep.dropna(subset=["cp_gex_z"])
        if not ev.empty:
            row = ev.iloc[-1]
            etf_gex[f"{key_prefix}_gex_z"] = round(float(row["cp_gex_z"]), 4)
            etf_gex[f"{key_prefix}_gex_ema3"] = round(float(row["cp_gex_ema3"]), 4)
    by_etf: dict[str, dict[str, Any]] = {}
    for etf in CRYPTO_AND_MACRO_ETF_TICKERS:
        ep = compute_cp_gex_series(greek_df, as_of_utc=pd.Timestamp(now), lag_days=1, tickers=(etf,))
        ev = ep.dropna(subset=["cp_gex_z"])
        if not ev.empty:
            last_dt = ev.index[-1]
            row = ev.iloc[-1]
            by_etf[etf] = {
                "as_of_date": last_dt.strftime("%Y-%m-%d"),
                "gex_z": round(float(row["cp_gex_z"]), 4),
                "gex_ema3": round(float(row["cp_gex_ema3"]), 4),
            }
    etf_gex["by_etf"] = by_etf

    return {
        "schema": UW_FEED_SCHEMA,
        "status": status,
        "updated_at_utc": _iso_utc(now),
        "updated_at_ms": now_ms,
        "tickers_fetched": int(tickers_fetched),
        "errors_count": int(errors_count),
        "vintage_files_written": int(vintage_files_written),
        "vintage_audit": vintage_audit if vintage_audit is not None else {},
        "crypto_proxy_gex": gex_summary,
        "etf_gex": etf_gex,
        "by_ticker": by_ticker,
    }


def run_uw_feed_sync(
    data_root: Path,
    *,
    now_utc: datetime | None = None,
    max_tickers: int = 40,
    pace_sec: float = 0.18,
    http_client: Any = None,
    endpoint_fetcher: Callable[[str, dict[str, Any] | None], Any] | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Fetch daily Unusual Whales data, persist parquets + immutable vintage snapshots + lookup JSON."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_ms = int(now.timestamp() * 1000.0)
    run_date = now.strftime("%Y-%m-%d")
    fetched_at_utc = _iso_utc(now)

    token = resolve_uw_api_key(environ)
    if not token and endpoint_fetcher is None:
        return {
            "schema": UW_FEED_SCHEMA,
            "status": "skipped_no_api_key",
            "updated_at_utc": fetched_at_utc,
            "updated_at_ms": now_ms,
            "tickers_fetched": 0,
            "errors_count": 0,
            "vintage_files_written": 0,
        }

    feed_dir = data_root / UW_FEED_DIR_NAME
    feed_dir.mkdir(parents=True, exist_ok=True)
    proxy_tickers, equity_tickers = resolve_uw_ticker_universe(data_root, max_tickers=max_tickers)

    greek_path = feed_dir / "greek_exposure.parquet"
    borrow_path = feed_dir / "borrow.parquet"
    earnings_path = feed_dir / "earnings_dates.parquet"

    # Decide cold vs warm timeframe per ticker for greek_exposure.
    existing_greek_counts: dict[str, int] = {}
    if greek_path.is_file():
        try:
            g_prev = pd.read_parquet(greek_path, columns=["ticker", "date"])
            existing_greek_counts = {
                str(k).upper(): int(v)
                for k, v in g_prev.groupby("ticker")["date"].nunique().to_dict().items()
            }
        except Exception:
            existing_greek_counts = {}

    greek_rows: list[dict[str, Any]] = []
    borrow_rows: list[dict[str, Any]] = []
    earnings_rows: list[dict[str, Any]] = []
    opt_vol_rows: list[dict[str, Any]] = []
    darkpool_rows: list[dict[str, Any]] = []
    insider_rows: list[dict[str, Any]] = []
    errors_count = 0
    tickers_ok: set[str] = set()

    own_client = http_client is None and endpoint_fetcher is None
    # ``_uw_get_json`` owns 429 exponential backoff; disable transport-level retries to avoid 9x amplification.
    client = http_client or (make_client(timeout=20.0, retries=0) if own_client else None)
    try:
        def _fetch(path: str, params: dict[str, Any] | None = None) -> Any:
            if endpoint_fetcher is not None:
                return endpoint_fetcher(path, params)
            return _uw_get_json(client, path, token=token, params=params)

        greek_tickers = list(dict.fromkeys([*proxy_tickers, *CRYPTO_AND_MACRO_ETF_TICKERS]))
        for tk in greek_tickers:
            tf = "1y" if existing_greek_counts.get(tk, 0) < 150 else "3m"
            try:
                payload = _fetch(f"/stock/{tk}/greek-exposure", {"timeframe": tf})
                rows = _parse_greek_rows(tk, payload, fetched_at_utc)
                if rows:
                    greek_rows.extend(rows)
                    tickers_ok.add(tk)
            except Exception as exc:
                errors_count += 1
                logger.warning("UW greek_exposure failed for %s: %s", tk, type(exc).__name__)
            if pace_sec > 0.0 and endpoint_fetcher is None:
                time.sleep(pace_sec)

        for tk in [*equity_tickers, *HIP3_BOOK_LISTINGS_2026]:
            try:
                payload = _fetch(f"/shorts/{tk}/data", None)
                rows = _parse_borrow_rows(tk, payload, fetched_at_utc)
                if rows:
                    borrow_rows.extend(rows)
                    tickers_ok.add(tk)
            except Exception as exc:
                errors_count += 1
                logger.warning("UW borrow failed for %s: %s", tk, type(exc).__name__)
            if pace_sec > 0.0 and endpoint_fetcher is None:
                time.sleep(pace_sec)

            try:
                payload = _fetch(f"/earnings/{tk}", None)
                rows = _parse_earnings_rows(tk, payload, fetched_at_utc)
                if rows:
                    earnings_rows.extend(rows)
                    tickers_ok.add(tk)
            except Exception as exc:
                errors_count += 1
                logger.warning("UW earnings failed for %s: %s", tk, type(exc).__name__)
            if pace_sec > 0.0 and endpoint_fetcher is None:
                time.sleep(pace_sec)

        # Additive Goal-100 UW endpoints (live-only, guarded by dedicated wall-clock budget).
        if endpoint_fetcher is None:
            extra_deadline = time.monotonic() + 120.0
            darkpool_first: dict[str, list[dict[str, Any]]] = {}
            for tk in equity_tickers:
                if time.monotonic() >= extra_deadline:
                    break
                for ep, params, parser, bucket in (
                    (f"/stock/{tk}/options-volume", {"limit": 10}, _parse_options_vol_rows, opt_vol_rows),
                    (f"/stock/{tk}/insider-buy-sells", None, _parse_insider_rows, insider_rows),
                ):
                    try:
                        payload = _fetch(ep, params)
                        rows = parser(tk, payload, fetched_at_utc)
                        if rows:
                            bucket.extend(rows)
                    except Exception as exc:
                        logger.debug("UW optional endpoint %s failed for %s: %s", ep, tk, type(exc).__name__)
                    if pace_sec > 0.0:
                        time.sleep(pace_sec)
                try:
                    darkpool_first[tk] = _extract_rows(_fetch(f"/darkpool/{tk}", None))
                except Exception as exc:
                    logger.debug("UW optional endpoint darkpool failed for %s: %s", tk, type(exc).__name__)
                if pace_sec > 0.0:
                    time.sleep(pace_sec)
            # Every ticker has its first page now; the rest of the budget goes to the days longer than one page.
            cut_off: list[str] = []
            for tk, first_page in darkpool_first.items():
                prints, complete = _darkpool_day_prints(_fetch, tk, first_page, deadline=extra_deadline, pace_sec=pace_sec)
                darkpool_rows.extend(_parse_darkpool_rows(tk, prints, fetched_at_utc))
                if not complete:
                    cut_off.append(tk)
            if cut_off:
                logger.warning("UW darkpool: only the newest prints of the day for %d tickers: %s", len(cut_off), ", ".join(cut_off))
    finally:
        if own_client and client is not None:
            client.close()

    greek_df = _upsert_parquet(greek_path, greek_rows, _GREEK_COLS, ["ticker", "date"])
    borrow_df = _upsert_parquet(borrow_path, borrow_rows, _BORROW_COLS, ["ticker", "date"])
    earnings_df = _upsert_parquet(earnings_path, earnings_rows, _EARNINGS_COLS, ["ticker", "report_date"])
    if opt_vol_rows:
        _upsert_parquet(feed_dir / "options_volume.parquet", opt_vol_rows, _OPTIONS_VOL_COLS, ["ticker", "date"])
    if darkpool_rows:
        _upsert_parquet(feed_dir / "darkpool.parquet", darkpool_rows, _DARKPOOL_COLS, ["ticker", "date"])
    if insider_rows:
        _upsert_parquet(feed_dir / "insider.parquet", insider_rows, _INSIDER_COLS, ["ticker", "filing_date"])

    manifest_path = feed_dir / "vintage" / "manifest.json"
    raw_manifest = read_json_safe(manifest_path) if manifest_path.is_file() else None
    manifest: dict[str, Any] = raw_manifest if isinstance(raw_manifest, dict) else {"schema": "hl_uw_vintage_v1", "files": {}}
    written = 0
    if _write_immutable_vintage(feed_dir, "greek_exposure", run_date, greek_df, manifest):
        written += 1
    if _write_immutable_vintage(feed_dir, "borrow", run_date, borrow_df, manifest):
        written += 1
    if written > 0 or not manifest_path.is_file():
        manifest["updated_at_utc"] = fetched_at_utc
        write_json_atomic(manifest_path, manifest)

    vintage_audit = audit_uw_vintage_revisions(feed_dir, greek_df, borrow_df)
    status = "ok" if errors_count == 0 else ("degraded" if tickers_ok else "error")
    snapshot = _build_snapshot(
        now=now,
        now_ms=now_ms,
        status=status,
        tickers_fetched=len(tickers_ok),
        errors_count=errors_count,
        vintage_files_written=written,
        greek_df=greek_df,
        borrow_df=borrow_df,
        earnings_df=earnings_df,
        equity_tickers=[*equity_tickers, *HIP3_BOOK_LISTINGS_2026],
        vintage_audit=vintage_audit,
    )
    if status == "error":
        # Nothing was fetched: keep the time of the last good sync, or the 96h age limit of
        # ``load_uw_snapshot`` would accept the same old borrow rates and earnings dates for ever.
        previous = read_json_safe(feed_dir / "snapshot.json") or {}
        snapshot["updated_at_ms"] = int(as_float(previous.get("updated_at_ms"), 0.0))
        snapshot["updated_at_utc"] = previous.get("updated_at_utc")
        snapshot["last_attempt_at_utc"] = fetched_at_utc
    write_json_atomic(feed_dir / "snapshot.json", snapshot)
    return snapshot


def load_uw_snapshot(
    data_root: Path,
    *,
    now_ms: int,
    max_age_hours: float = 96.0,
) -> dict[str, Any] | None:
    """Load ``<data_root>/hl_uw_feed/snapshot.json`` if present, valid, and not stale."""
    path = data_root / UW_FEED_DIR_NAME / "snapshot.json"
    if not path.is_file():
        return None
    doc = read_json_safe(path)
    if not isinstance(doc, dict):
        return None
    updated_ms = int(as_float(doc.get("updated_at_ms"), 0.0))
    if updated_ms <= 0:
        return None
    age_h = (int(now_ms) - updated_ms) / 3_600_000.0
    if age_h > float(max_age_hours):
        return None
    return doc


def check_earnings_blackout(
    snapshot: dict[str, Any] | None,
    base_symbol: str,
    ts_ms: int,
    *,
    days_before: int = 2,
    days_after: int = 1,
) -> tuple[bool, str | None]:
    """Return ``(True, detail)`` when UTC date of ``ts_ms`` is inside ``[report_date - days_before, report_date + days_after]``."""
    if not isinstance(snapshot, dict):
        return False, None
    by_ticker = snapshot.get("by_ticker")
    if not isinstance(by_ticker, dict):
        return False, None
    entry = by_ticker.get(str(base_symbol or "").strip().upper())
    if not isinstance(entry, dict):
        return False, None
    dates = entry.get("earnings_dates")
    if not isinstance(dates, list) or not dates:
        return False, None
    cur_day = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).date()
    lo = -max(0, int(days_before))
    hi = max(0, int(days_after))
    for raw in dates:
        norm = _norm_date(raw)
        if norm is None:
            continue
        rep_day = date.fromisoformat(norm)
        offset = (cur_day - rep_day).days
        if lo <= offset <= hi:
            return True, f"report_date={norm},offset={offset:+d}d"
    return False, None


def get_borrow_fee_pct(
    snapshot: dict[str, Any] | None,
    base_symbol: str,
) -> float | None:
    """Return annualized US equity short borrow fee (%) from ``snapshot`` or ``None``."""
    if not isinstance(snapshot, dict):
        return None
    by_ticker = snapshot.get("by_ticker")
    if not isinstance(by_ticker, dict):
        return None
    entry = by_ticker.get(str(base_symbol or "").strip().upper())
    if not isinstance(entry, dict):
        return None
    # A sync can succeed for other tickers while this one keeps its old quote.
    borrow_day, synced_day = _norm_date(entry.get("borrow_date")), _norm_date(snapshot.get("updated_at_utc"))
    if borrow_day and synced_day:
        age = datetime.fromisoformat(synced_day) - datetime.fromisoformat(borrow_day)
        if age > timedelta(days=MAX_BORROW_QUOTE_AGE_DAYS):
            return None
    val = _opt_float(entry.get("fee_rate_pct"))
    if val is None:
        val = _opt_float(entry.get("fee_rate_last"))
    return val


def _audit_one_vintage_dataset(
    vintage_dir: Path,
    current_df: pd.DataFrame,
    cols: tuple[str, ...],
    *,
    tol: float = 1e-9,
) -> dict[str, Any]:
    empty = {
        "vintage_days": 0,
        "matched_rows": 0,
        "changed_rows": 0,
        "revision_rate_pct": 0.0,
        "max_abs_diff": 0.0,
    }
    if not vintage_dir.is_dir():
        return empty
    files = sorted(p for p in vintage_dir.glob("*.parquet") if p.is_file())
    if not files:
        return empty
    if current_df.empty or "ticker" not in current_df.columns or "date" not in current_df.columns:
        return {**empty, "vintage_days": len(files)}

    frames: list[pd.DataFrame] = []
    keep_cols = ["ticker", "date", *[c for c in cols if c in current_df.columns]]
    for fp in files:
        try:
            vdf = pd.read_parquet(fp)
            if vdf.empty or "ticker" not in vdf.columns or "date" not in vdf.columns:
                continue
            avail = [c for c in keep_cols if c in vdf.columns]
            if len(avail) <= 2:
                continue
            sub = vdf[avail].copy()
            sub["ticker"] = sub["ticker"].astype(str).str.upper()
            sub["date"] = sub["date"].astype(str).str[:10]
            frames.append(sub)
        except Exception as exc:
            logger.debug("Skipping unreadable vintage parquet %s: %s", fp, exc)

    if not frames:
        return {**empty, "vintage_days": len(files)}

    # Keep earliest archived vintage per (ticker, date).
    arch = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["ticker", "date"], keep="first")
    cur = current_df[keep_cols].copy()
    cur["ticker"] = cur["ticker"].astype(str).str.upper()
    cur["date"] = cur["date"].astype(str).str[:10]
    cur = cur.drop_duplicates(subset=["ticker", "date"], keep="last")

    merged = arch.merge(cur, on=["ticker", "date"], how="inner", suffixes=("_v", "_c"))
    matched = int(len(merged))
    if matched == 0:
        return {**empty, "vintage_days": len(files)}

    changed_mask = np.zeros(matched, dtype=bool)
    max_diff = 0.0
    for c in cols:
        cv, cc = f"{c}_v", f"{c}_c"
        if cv not in merged.columns or cc not in merged.columns:
            continue
        av = pd.to_numeric(merged[cv], errors="coerce").to_numpy(dtype=float)
        ac = pd.to_numeric(merged[cc], errors="coerce").to_numpy(dtype=float)
        both_na = np.isnan(av) & np.isnan(ac)
        one_na = np.isnan(av) ^ np.isnan(ac)
        diff = np.where(both_na | one_na, 0.0, np.abs(av - ac))
        if diff.size:
            local_max = float(np.nanmax(diff))
            if math.isfinite(local_max):
                max_diff = max(max_diff, local_max)
        changed_mask |= one_na | (diff > tol)

    changed = int(changed_mask.sum())
    rev_pct = round((changed / matched) * 100.0, 4) if matched > 0 else 0.0
    return {
        "vintage_days": int(len(files)),
        "matched_rows": matched,
        "changed_rows": changed,
        "revision_rate_pct": rev_pct,
        "max_abs_diff": round(max_diff, 8),
    }


def audit_uw_vintage_revisions(
    feed_dir: Path,
    greek_df: pd.DataFrame,
    borrow_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Compare earliest immutable vintage snapshots against current tables to detect vendor revisions."""
    vintage_root = feed_dir / "vintage"
    return {
        "greek_exposure": _audit_one_vintage_dataset(
            vintage_root / "greek_exposure",
            greek_df,
            ("call_gamma", "put_gamma"),
        ),
        "borrow": _audit_one_vintage_dataset(
            vintage_root / "borrow",
            borrow_df,
            ("fee_rate_last", "short_shares_available_last"),
        ),
    }


def _fallback_vintage_counts(feed_dir: Path) -> dict[str, dict[str, Any]]:
    """Derive vintage day counts from ``vintage/manifest.json`` when snapshot predates ``vintage_audit``."""
    out: dict[str, dict[str, Any]] = {}
    manifest = read_json_safe(feed_dir / "vintage" / "manifest.json")
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict):
        return out
    for ds in ("greek_exposure", "borrow"):
        count = sum(1 for k in files if str(k).startswith(f"{ds}/"))
        out[ds] = {
            "vintage_days": int(count),
            "matched_rows": 0,
            "changed_rows": 0,
            "revision_rate_pct": 0.0,
            "max_abs_diff": 0.0,
        }
    return out


def build_uw_feed_view(
    data_root: Path,
    *,
    now_utc: datetime | None = None,
    max_borrow_fee_pct: float = 15.0,
    days_before: int = 2,
    days_after: int = 1,
) -> dict[str, Any]:
    """Read-only API projection of Unusual Whales feed health, vintage audit, and HIP-3 guards."""
    feed_dir = data_root / UW_FEED_DIR_NAME
    snap_path = feed_dir / "snapshot.json"
    raw = read_json_safe(snap_path) if snap_path.is_file() else None
    if not isinstance(raw, dict):
        return {
            "schema": UW_FEED_SCHEMA,
            "status": "unconfigured",
            "updated_at_utc": None,
            "tickers_fetched": 0,
            "errors_count": 0,
            "crypto_proxy_gex": None,
            "etf_gex": None,
            "vintage_audit": {},
            "active_earnings_blackouts": [],
            "hard_to_borrow_tickers": [],
            "upcoming_earnings": [],
        }

    now_day = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).date()
    lo = -max(0, int(days_before))
    hi = max(0, int(days_after))
    by_ticker_raw = raw.get("by_ticker")
    by_ticker: dict[str, Any] = by_ticker_raw if isinstance(by_ticker_raw, dict) else {}

    active_blackouts: list[dict[str, Any]] = []
    upcoming: list[dict[str, Any]] = []
    htb: list[dict[str, Any]] = []

    for tk_raw, info in by_ticker.items():
        if not isinstance(info, dict):
            continue
        tk = str(tk_raw).upper()
        fee = _opt_float(info.get("fee_rate_pct"))
        if fee is None:
            fee = _opt_float(info.get("fee_rate_last"))
        if fee is not None and fee >= float(max_borrow_fee_pct):
            htb.append(
                {
                    "ticker": tk,
                    "fee_rate_pct": round(fee, 2),
                    "borrow_date": _norm_date(info.get("borrow_date")),
                }
            )
        dates = info.get("earnings_dates")
        if not isinstance(dates, list):
            continue
        for raw_d in dates:
            norm = _norm_date(raw_d)
            if norm is None:
                continue
            offset = (now_day - date.fromisoformat(norm)).days
            days_until = (date.fromisoformat(norm) - now_day).days
            if lo <= offset <= hi:
                active_blackouts.append({"ticker": tk, "report_date": norm, "offset_days": int(offset)})
            elif max(0, int(days_before)) < days_until <= 14:
                upcoming.append({"ticker": tk, "report_date": norm, "offset_days": int(days_until)})

    active_blackouts.sort(key=lambda r: (r["offset_days"], r["ticker"]))
    upcoming.sort(key=lambda r: (r["offset_days"], r["ticker"]))
    htb.sort(key=lambda r: (-r["fee_rate_pct"], r["ticker"]))

    v_audit = raw.get("vintage_audit")
    if not isinstance(v_audit, dict) or not v_audit:
        v_audit = _fallback_vintage_counts(feed_dir)

    return {
        "schema": str(raw.get("schema") or UW_FEED_SCHEMA),
        "status": str(raw.get("status") or "unknown"),
        "updated_at_utc": raw.get("updated_at_utc"),
        "tickers_fetched": int(as_float(raw.get("tickers_fetched"), 0.0)),
        "errors_count": int(as_float(raw.get("errors_count"), 0.0)),
        "crypto_proxy_gex": raw.get("crypto_proxy_gex") if isinstance(raw.get("crypto_proxy_gex"), dict) else None,
        "etf_gex": raw.get("etf_gex") if isinstance(raw.get("etf_gex"), dict) else None,
        "vintage_audit": v_audit,
        "active_earnings_blackouts": active_blackouts,
        "hard_to_borrow_tickers": htb[:10],
        "upcoming_earnings": upcoming[:6],
    }
