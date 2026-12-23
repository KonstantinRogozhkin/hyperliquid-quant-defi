"""Additive Goal-100 Unusual Whales dataset schemas and parsers (options volume, darkpool, insider, skew)."""

from __future__ import annotations

from datetime import date
from typing import Any

OPTIONS_VOL_COLS: tuple[str, ...] = (
    "ticker",
    "date",
    "call_volume",
    "put_volume",
    "call_open_interest",
    "put_open_interest",
    "bullish_premium",
    "bearish_premium",
    "avg_30_day_call_volume",
    "avg_30_day_put_volume",
    "avg_7_day_call_volume",
    "avg_7_day_put_volume",
    "fetched_at_utc",
)

DARKPOOL_COLS: tuple[str, ...] = (
    "ticker",
    "date",
    "n_prints",
    "total_size",
    "total_premium",
    "net_ask_bid_premium",
    "ask_share",
    "fetched_at_utc",
)

INSIDER_COLS: tuple[str, ...] = (
    "ticker",
    "filing_date",
    "purchases",
    "sells",
    "purchases_notional",
    "sells_notional",
    "fetched_at_utc",
)

SKEW_COLS: tuple[str, ...] = (
    "ticker",
    "date",
    "rr25_cm30",
    "rr25_cm60",
    "iv_30",
    "iv_60",
    "fetched_at_utc",
)


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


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


def _extract_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
    return []


def parse_options_vol_rows(ticker: str, payload: Any, fetched_at_utc: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in _extract_rows(payload):
        dt = _norm_date(row.get("date"))
        if dt is None:
            continue
        out.append(
            {
                "ticker": ticker,
                "date": dt,
                "call_volume": _opt_float(row.get("call_volume")),
                "put_volume": _opt_float(row.get("put_volume")),
                "call_open_interest": _opt_float(row.get("call_open_interest")),
                "put_open_interest": _opt_float(row.get("put_open_interest")),
                "bullish_premium": _opt_float(row.get("bullish_premium")),
                "bearish_premium": _opt_float(row.get("bearish_premium")),
                "avg_30_day_call_volume": _opt_float(row.get("avg_30_day_call_volume")),
                "avg_30_day_put_volume": _opt_float(row.get("avg_30_day_put_volume")),
                "avg_7_day_call_volume": _opt_float(row.get("avg_7_day_call_volume")),
                "avg_7_day_put_volume": _opt_float(row.get("avg_7_day_put_volume")),
                "fetched_at_utc": fetched_at_utc,
            }
        )
    return out


def parse_darkpool_rows(ticker: str, payload: Any, fetched_at_utc: str) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, float]] = {}
    for row in _extract_rows(payload):
        dt = _norm_date(row.get("executed_at") or row.get("date"))
        if dt is None:
            continue
        b = buckets.setdefault(dt, {"n": 0.0, "size": 0.0, "prem": 0.0, "ask_prem": 0.0, "bid_prem": 0.0})
        sz = _opt_float(row.get("size")) or 0.0
        pr = _opt_float(row.get("premium")) or 0.0
        px = _opt_float(row.get("price"))
        nbbo_ask = _opt_float(row.get("nbbo_ask"))
        nbbo_bid = _opt_float(row.get("nbbo_bid"))
        b["n"] += 1.0
        b["size"] += sz
        b["prem"] += pr
        if px is not None and nbbo_ask is not None and nbbo_bid is not None and nbbo_ask >= nbbo_bid:
            mid = 0.5 * (nbbo_ask + nbbo_bid)
            if px >= mid:
                b["ask_prem"] += pr
            else:
                b["bid_prem"] += pr
    out: list[dict[str, Any]] = []
    for dt, b in sorted(buckets.items()):
        tot_side = b["ask_prem"] + b["bid_prem"]
        out.append(
            {
                "ticker": ticker,
                "date": dt,
                "n_prints": b["n"],
                "total_size": b["size"],
                "total_premium": b["prem"],
                "net_ask_bid_premium": b["ask_prem"] - b["bid_prem"],
                "ask_share": (b["ask_prem"] / tot_side) if tot_side > 0.0 else 0.5,
                "fetched_at_utc": fetched_at_utc,
            }
        )
    return out


def parse_insider_rows(ticker: str, payload: Any, fetched_at_utc: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in _extract_rows(payload):
        dt = _norm_date(row.get("filing_date") or row.get("transaction_date"))
        if dt is None:
            continue
        out.append(
            {
                "ticker": ticker,
                "filing_date": dt,
                "purchases": _opt_float(row.get("purchases")),
                "sells": _opt_float(row.get("sells")),
                "purchases_notional": _opt_float(row.get("purchases_notional") or row.get("total_purchases")),
                "sells_notional": _opt_float(row.get("sells_notional") or row.get("total_sells")),
                "fetched_at_utc": fetched_at_utc,
            }
        )
    return out


def parse_skew_rows(ticker: str, payload: Any, fetched_at_utc: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in _extract_rows(payload):
        dt = _norm_date(row.get("date"))
        if dt is None:
            continue
        rr30 = _opt_float(row.get("rr25_cm30") if row.get("rr25_cm30") is not None else row.get("skew_30d"))
        rr60 = _opt_float(row.get("rr25_cm60") if row.get("rr25_cm60") is not None else row.get("skew_60d"))
        out.append(
            {
                "ticker": ticker,
                "date": dt,
                "rr25_cm30": rr30,
                "rr25_cm60": rr60,
                "iv_30": _opt_float(row.get("iv_30") or row.get("volatility_30d")),
                "iv_60": _opt_float(row.get("iv_60") or row.get("volatility_60d")),
                "fetched_at_utc": fetched_at_utc,
            }
        )
    return out
