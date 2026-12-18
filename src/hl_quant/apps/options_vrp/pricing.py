"""Black-Scholes pricing, Deribit option parser, realized volatility, and public chain fetchers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
import re
from typing import Any

import httpx

from hl_quant.apps.options_vrp.config import DERIBIT_BOOK_SUMMARY_URL, HL_INFO_URL
from hl_quant.common.degradation import note_degraded

_DERIBIT_OPT_RE = re.compile(r"^([A-Z]+)-(\d{1,2}[A-Z]{3}\d{2})-(\d+(?:\.\d+)?)-([CP])$")
_MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}
MS_PER_DAY = 86_400_000.0
SECONDS_PER_YEAR = 365.0 * 86_400.0
HOURS_PER_YEAR = 8_760.0


@dataclass(frozen=True, slots=True)
class ParsedOption:
    instrument_name: str
    underlying: str
    expiry_ms: int
    strike: float
    option_type: str  # "C" | "P"


@dataclass(frozen=True, slots=True)
class OptionQuote:
    instrument_name: str
    underlying: str
    expiry_ms: int
    strike: float
    option_type: str
    underlying_price: float
    mark_iv_pct: float
    mark_price_usd: float
    bid_price_usd: float | None
    ask_price_usd: float | None
    open_interest: float
    dte_days: float
    delta: float


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price_and_delta(
    spot: float,
    strike: float,
    t_years: float,
    sigma: float,
    option_type: str,
    r: float = 0.0,
) -> tuple[float, float]:
    """Return ``(price_usd, delta)`` for a European call/put under Black-Scholes."""
    s = max(0.0, float(spot))
    k = max(1e-9, float(strike))
    is_call = option_type.upper() == "C"
    if t_years <= 1e-8 or sigma <= 1e-6 or s <= 0.0:
        intrinsic = max(0.0, s - k) if is_call else max(0.0, k - s)
        if is_call:
            delta = 1.0 if s > k else 0.0
        else:
            delta = -1.0 if s < k else 0.0
        return intrinsic, delta
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = math.exp(-r * t_years)
    if is_call:
        return s * _norm_cdf(d1) - k * disc * _norm_cdf(d2), _norm_cdf(d1)
    return k * disc * _norm_cdf(-d2) - s * _norm_cdf(-d1), _norm_cdf(d1) - 1.0


def parse_deribit_instrument(name: str) -> ParsedOption | None:
    """Parse Deribit option name like ``BTC-20DEC26-43500-P`` into UTC 08:00 expiry metadata."""
    m = _DERIBIT_OPT_RE.match(str(name).strip().upper())
    if not m:
        return None
    und, d_str, k_str, opt_t = m.groups()
    mon = _MONTHS.get(d_str[-5:-2])
    if mon is None:
        return None
    try:
        day = int(d_str[:-5])
        year = 2000 + int(d_str[-2:])
        exp_dt = datetime(year, mon, day, 8, 0, tzinfo=timezone.utc)
        strike = float(k_str)
    except ValueError:
        return None
    if strike <= 0.0:
        return None
    return ParsedOption(
        instrument_name=str(name).strip().upper(),
        underlying=und,
        expiry_ms=int(exp_dt.timestamp() * 1000),
        strike=strike,
        option_type=opt_t,
    )


def compute_realized_vol_pct(hourly_closes: list[float], *, lookback_hours: int = 72) -> float | None:
    """Return annualized realized volatility (%) from trailing hourly close prices."""
    valid = [float(p) for p in hourly_closes[-(lookback_hours + 1) :] if p and p > 0.0 and math.isfinite(float(p))]
    if len(valid) < 12:
        return None
    rets = [math.log(valid[i] / valid[i - 1]) for i in range(1, len(valid)) if valid[i - 1] > 0.0]
    if len(rets) < 10:
        return None
    mean_r = sum(rets) / len(rets)
    var = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)
    return round(math.sqrt(max(0.0, var) * HOURS_PER_YEAR) * 100.0, 2)


def build_option_quotes(
    raw_rows: list[dict[str, Any]],
    *,
    now_ms: int,
    min_dte_days: float = 0.0,
    max_dte_days: float = 365.0,
) -> list[OptionQuote]:
    """Convert raw Deribit ``get_book_summary_by_currency`` rows into typed USD quotes with BS delta."""
    out: list[OptionQuote] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        parsed = parse_deribit_instrument(str(row.get("instrument_name") or ""))
        if parsed is None:
            continue
        dte_days = (parsed.expiry_ms - now_ms) / MS_PER_DAY
        if not (min_dte_days <= dte_days <= max_dte_days):
            continue
        und_px = float(row.get("underlying_price") or 0.0)
        mark_iv = float(row.get("mark_iv") or 0.0)
        mark_coin = float(row.get("mark_price") or 0.0)
        if und_px <= 0.0 or mark_iv <= 0.0 or mark_coin < 0.0:
            continue
        # Deribit linear/inverse option book summary reports prices in underlying coin units.
        mark_usd = mark_coin * und_px
        bid_raw = row.get("bid_price")
        ask_raw = row.get("ask_price")
        bid_usd = float(bid_raw) * und_px if isinstance(bid_raw, (int, float)) and bid_raw > 0 else None
        ask_usd = float(ask_raw) * und_px if isinstance(ask_raw, (int, float)) and ask_raw > 0 else None
        _, delta = bs_price_and_delta(und_px, parsed.strike, dte_days / 365.0, mark_iv / 100.0, parsed.option_type)
        out.append(
            OptionQuote(
                instrument_name=parsed.instrument_name,
                underlying=parsed.underlying,
                expiry_ms=parsed.expiry_ms,
                strike=parsed.strike,
                option_type=parsed.option_type,
                underlying_price=und_px,
                mark_iv_pct=round(mark_iv, 2),
                mark_price_usd=round(mark_usd, 4),
                bid_price_usd=round(bid_usd, 4) if bid_usd is not None else None,
                ask_price_usd=round(ask_usd, 4) if ask_usd is not None else None,
                open_interest=float(row.get("open_interest") or 0.0),
                dte_days=round(dte_days, 3),
                delta=round(delta, 4),
            )
        )
    return out


def fetch_deribit_option_chain(
    client: httpx.Client,
    currency: str,
    *,
    now_ms: int,
    url: str = DERIBIT_BOOK_SUMMARY_URL,
) -> list[OptionQuote]:
    """Fetch live public Deribit option book summary for one currency (BTC / ETH)."""
    resp = client.get(url, params={"currency": currency.upper(), "kind": "option"}, timeout=15.0)
    resp.raise_for_status()
    payload = resp.json()
    rows = payload.get("result") if isinstance(payload, dict) else None
    return build_option_quotes(rows if isinstance(rows, list) else [], now_ms=now_ms)


def fetch_hl_hourly_closes(
    client: httpx.Client,
    coin: str,
    *,
    now_ms: int,
    lookback_hours: int = 78,
    info_url: str = HL_INFO_URL,
) -> list[float]:
    """Fetch trailing hourly candle closes from Hyperliquid public info API."""
    start_ms = now_ms - int(lookback_hours * 3_600_000)
    resp = client.post(
        info_url,
        json={"type": "candleSnapshot", "req": {"coin": coin.upper(), "interval": "1h", "startTime": start_ms, "endTime": now_ms}},
        timeout=15.0,
    )
    resp.raise_for_status()
    rows = resp.json()
    if not isinstance(rows, list):
        return []
    closes: list[float] = []
    for row in rows:
        if isinstance(row, dict) and row.get("c") is not None:
            try:
                val = float(row["c"])
                if math.isfinite(val) and val > 0.0:
                    closes.append(val)
            except (TypeError, ValueError) as exc:
                note_degraded(__name__, "hl_closes.parse", exc)
                continue
    return closes
