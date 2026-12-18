"""Pendle Boros Open API Scanner & Fixed-Rate Funding Arbitrage Monitor for Hyperliquid.

100% read-only client over ``https://api-boros.pendle.finance/apis/v1/markets`` (with full
``resumeToken`` cursor pagination) combined with live Hyperliquid Core/HIP-3 & Lighter funding:

- Tracks all active (``timeToMaturity > 0``) Hyperliquid single-venue markets
  (e.g. ``Hyperliquid BTC/ETH/HYPE 25 Dec 2026``, ``Hyperliquid xyz:BRENTOIL``) and
  **Cross-Venue Spread Markets** (e.g. ``Hyperliquid ETH - Gate ETHUSDT``).
- Computes executable fixed-vs-floating dislocations (``bestBid - floatingApr`` for locking
  fixed short funding, or ``floatingApr - bestAsk`` for paying fixed to receive floating),
  exact bid-ask maturity-scaled cost in bps, and 3-leg fixed-rate lock APR vs Lighter.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import math
import time
from typing import Any

import httpx
from hl_quant.common.http import make_client

from hl_quant import cross_dex_scanner as cds
from hl_quant.common.io import dict_or_empty

BOROS_MARKETS_URL = "https://api-boros.pendle.finance/apis/v1/markets"
BOROS_ASSETS_URL = "https://api-boros.pendle.finance/apis/v1/assets"
BOROS_ORDERBOOK_URL = "https://api-boros.pendle.finance/apis/v1/markets/order-book"
GATE_FUTURES_CONTRACTS_URL = "https://api.gateio.ws/api/v4/futures/usdt/contracts"
GATE_FUNDING_HISTORY_URL = "https://api.gateio.ws/api/v4/futures/usdt/funding_rate"
BINANCE_FUNDING_HISTORY_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
OKX_FUNDING_HISTORY_URL = "https://www.okx.com/api/v5/public/funding-rate-history"
HL_INFO_URL = "https://api.hyperliquid.xyz/info"
SOLO_CEX_MIN_OI_USD = 500_000.0
SOLO_CEX_MIN_VOLUME_24H_USD = 50_000.0

_DEFAULT_COLLATERAL_SYMBOLS: dict[int, str] = {
    1: "WBTC",
    2: "WETH",
    3: "USDT0",
    4: "BNB",
    5: "HYPE",
}
_COLLATERAL_UNDERLYINGS: dict[int, str] = {
    1: "BTC",
    2: "ETH",
    4: "BNB",
    5: "HYPE",
}


@dataclass(frozen=True, slots=True)
class BorosActiveMarket:
    market_id: int
    name: str
    symbol: str
    underlying: str
    is_spread_market: bool
    is_hyperliquid: bool
    maturity_ts: int
    days_to_maturity: float
    mark_apr_pct: float
    mid_apr_pct: float
    best_bid_apr_pct: float | None
    best_ask_apr_pct: float | None
    floating_apr_pct: float
    boros_bid_ask_apr_pct: float | None
    maturity_spread_cost_bps: float | None  # (ask - bid) * (ttm / 365) * 1e4 / 100
    fixed_minus_float_bid_pct: float | None  # best_bid - floating (positive = Boros pays MORE fixed than live float!)
    float_minus_fixed_ask_pct: float | None  # floating - best_ask (positive = cheap to pay fixed & earn higher float!)
    notional_oi: float
    volume_24h: float
    recommended_action: str
    lighter_live_apr_pct: float | None = None
    locked_hl_minus_lt_apr_pct: float | None = None
    is_actionable: bool = True
    collateral_symbol: str = ""
    dynamic_lock_hurdle_apr_pct: float = 2.0
    floating_reference_source: str = "boros_api"
    spread_floating_apr_pct: float | None = None
    ewma_72h_floating_apr_pct: float | None = None
    ewma_7d_floating_apr_pct: float | None = None
    hl_ewma_72h_floating_apr_pct: float | None = None
    gate_ewma_72h_floating_apr_pct: float | None = None
    max_leverage: float | None = None
    est_margin_ratio: float | None = None
    venue: str = ""
    margin_floor_pct: float | None = None
    t_thresh_days: float | None = None
    k_im: float | None = None
    taker_fee_bps: float | None = None
    settle_fee_apr_pct: float | None = None
    est_im_ratio_short: float | None = None
    est_im_ratio_long: float | None = None
    safe_margin_ratio: float | None = None
    ewma_14d_floating_apr_pct: float | None = None
    bid_vwap_25k_apr_pct: float | None = None
    ask_vwap_25k_apr_pct: float | None = None
    l2_half_spread_apr_pct: float | None = None
    collateral_usd_px: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_boros_spread_market_meta(
    *,
    explicit_flag: object = None,
    name: object = "",
    symbol: object = "",
) -> bool:
    """Return True iff a Pendle Boros market is a cross-venue spread market.

    Trusts an explicit boolean ``isSpreadMarket`` / ``is_spread_market`` field whenever present
    so solo Gate markets (e.g. ``GATE-BTCUSDT-25DEC2026`` with ``isSpreadMarket=False``) are
    never misclassified as HL-Gate spread markets. Only falls back to name/symbol heuristics
    when the flag is absent (``None``).
    """
    if explicit_flag is not None:
        return bool(explicit_flag)
    name_u = str(name or "").upper()
    sym_u = str(symbol or "").upper()
    if "SPREAD" in name_u or "SPREAD" in sym_u or sym_u.startswith("SPR-"):
        return True
    has_gate = "GATE" in name_u or "GATE" in sym_u
    has_hl = (
        "HYPERLIQUID" in name_u
        or "HYPERLIQUID" in sym_u
        or "HL-" in sym_u
        or "-HL" in sym_u
        or "HL " in name_u
        or name_u.startswith("HL-")
    )
    return has_gate and has_hl


def classify_boros_market_venue(
    *,
    is_spread: bool,
    is_hl: bool,
    name: object = "",
    symbol: object = "",
    funding_rate_symbol: object = "",
) -> str:
    """Classify Boros market venue (``hyperliquid``, ``lighter``, ``gate``, ``binance``, ``okx``, ``bybit``, ``kucoin``, ``spread``, or ``""``)."""
    if is_spread:
        return "spread"
    if is_hl:
        return "hyperliquid"
    blob = f"{name or ''} {symbol or ''} {funding_rate_symbol or ''}".upper()
    if "LIGHTER" in blob or "LT-" in blob or "-LT-" in blob:
        return "lighter"
    if "GATE" in blob:
        return "gate"
    if "BINANCE" in blob or "BN-" in blob or "-BN-" in blob:
        return "binance"
    if "OKX" in blob:
        return "okx"
    if "BYBIT" in blob or "BB-" in blob or "-BB-" in blob:
        return "bybit"
    if "KUCOIN" in blob or "KC-" in blob or "-KC-" in blob:
        return "kucoin"
    return ""


def _extract_boros_margin_details(
    raw: dict[str, Any],
    *,
    days_to_maturity: float = 0.0,
    mark_apr_frac: float = 0.0,
) -> dict[str, float | None]:
    """Extract true on-chain Boros IM, fee parameters, and 3x-buffered ``safe_margin_ratio``.

    Verified against Pendle Boros ``/v1/simulations/place-order-anonymous``:
      ``est_im_short = max(|markApr|, marginFloor) * max(TTM_yr, tThresh_yr) * kIM``
      ``est_im_long  = est_im_short + max(0, markApr) * TTM_yr``
      ``safe_margin_ratio = max(3.0 * max(est_im_short, est_im_long), 0.025)``
    """
    im = raw.get("imData") or {}
    md = raw.get("metadata") or {}
    cfg_raw = raw.get("config") or {}
    ext_cfg = raw.get("extConfig") or {}

    max_lev_val = _f(md.get("maxLeverage"), 0.0)
    max_lev = round(max_lev_val, 4) if max_lev_val > 0.0 else None

    k_im_raw = _f(cfg_raw.get("kIM"), 0.0)
    k_im_val = (k_im_raw / 1e18) if k_im_raw > 10.0 else k_im_raw
    if k_im_val <= 0.0 and max_lev_val > 0.0:
        k_im_val = 1.0 / max_lev_val
    k_im = round(k_im_val, 6) if k_im_val > 0.0 else None

    mf_raw = _f(im.get("marginFloor"), 0.0)
    margin_floor = (mf_raw / 100.0) if mf_raw > 1.5 else mf_raw
    margin_floor_pct = round(margin_floor * 100.0, 4) if margin_floor > 0.0 else None

    t_thresh_sec = _f(cfg_raw.get("tThresh"), 0.0)
    t_thresh_days_val = (t_thresh_sec / 86_400.0) if t_thresh_sec > 0.0 else 0.0
    t_thresh_days = round(t_thresh_days_val, 3) if t_thresh_days_val > 0.0 else None

    taker_raw = _f(cfg_raw.get("takerFee"), 0.0)
    taker_frac = (taker_raw / 1e18) if taker_raw > 1.0 else taker_raw
    taker_fee_bps = round(taker_frac * 1e4, 4) if taker_frac > 0.0 else None

    settle_raw = _f(ext_cfg.get("settleFeeRate"), 0.0)
    settle_frac = (settle_raw / 1e18) if settle_raw > 1.0 else settle_raw
    settle_fee_apr_pct = round(settle_frac * 100.0, 4) if settle_frac > 0.0 else None

    ttm_d = max(0.0, _f(days_to_maturity, 0.0))
    ttm_yr = ttm_d / 365.0
    eff_ttm_yr = max(ttm_yr, t_thresh_days_val / 365.0)
    eff_rate = max(abs(_f(mark_apr_frac, 0.0)), margin_floor)

    est_im_short: float | None = None
    est_im_long: float | None = None
    safe_margin_ratio: float | None = None
    if k_im is not None and eff_rate > 0.0 and eff_ttm_yr > 0.0:
        im_s = eff_rate * eff_ttm_yr * k_im
        im_l = im_s + max(0.0, _f(mark_apr_frac, 0.0)) * ttm_yr
        est_im_short = round(min(1.0, max(0.0, im_s)), 6)
        est_im_long = round(min(1.0, max(0.0, im_l)), 6)
        safe_margin_ratio = round(min(1.0, max(0.025, 3.0 * max(im_s, im_l))), 4)
    elif k_im is not None or max_lev is not None:
        # Fallback when marginFloor/markApr/TTM are all absent (e.g. minimal offline fixtures)
        candidates = [x for x in (k_im, (1.0 / max_lev) if max_lev else None) if x is not None and x > 0.0]
        if candidates:
            safe_margin_ratio = round(min(1.0, max(0.025, max(candidates))), 4)

    return {
        "max_leverage": max_lev,
        "margin_floor_pct": margin_floor_pct,
        "t_thresh_days": t_thresh_days,
        "k_im": k_im,
        "taker_fee_bps": taker_fee_bps,
        "settle_fee_apr_pct": settle_fee_apr_pct,
        "est_im_ratio_short": est_im_short,
        "est_im_ratio_long": est_im_long,
        "safe_margin_ratio": safe_margin_ratio,
        "est_margin_ratio": safe_margin_ratio,
    }


def _extract_boros_margin_params(
    raw: dict[str, Any],
    *,
    days_to_maturity: float = 0.0,
    mark_apr_frac: float = 0.0,
) -> tuple[float | None, float | None]:
    """Extract ``(max_leverage, safe_margin_ratio)`` from raw Boros ``imData`` / ``metadata`` / ``config``."""
    det = _extract_boros_margin_details(
        raw,
        days_to_maturity=days_to_maturity,
        mark_apr_frac=mark_apr_frac,
    )
    return det["max_leverage"], det["safe_margin_ratio"]


@dataclass(frozen=True, slots=True)
class BorosScannerSnapshot:
    observed_at_ms: int
    total_markets_scanned: int
    active_markets_count: int
    hl_and_spread_count: int
    markets: list[BorosActiveMarket]

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_at_ms": self.observed_at_ms,
            "total_markets_scanned": self.total_markets_scanned,
            "active_markets_count": self.active_markets_count,
            "hl_and_spread_count": self.hl_and_spread_count,
            "markets": [m.to_dict() for m in self.markets],
        }


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


MIN_ACTIONABLE_VOLUME_24H_USD = 10_000.0  # < $10k traded in 24h -> quotes are indications, not executable size
MIN_ACTIONABLE_OI_USD = 100_000.0  # < $100k open interest -> too thin to hedge a real position
# Perp hedge round trip (HL taker ~4.5 bps in + out) amortized over the Boros term when judging a fixed lock.
DEFAULT_PERP_ROUND_TRIP_COST_BPS = 9.0


def compute_boros_ttm_lock_hurdle_apr(
    days_to_maturity: float,
    *,
    base_edge_apr_pct: float = 2.0,
    perp_rt_cost_bps: float = DEFAULT_PERP_ROUND_TRIP_COST_BPS,
    boros_fee_bps: float = 10.0,
    jump_buffer_apr_pct: float = 0.75,
) -> float:
    """Compute time-to-maturity-aware fixed-funding lock hurdle APR (%) for Pendle Boros.

    Models bounded-payoff near-expiry dynamics (arXiv:2607.17991, arXiv:2604.10005):
    as ``days_to_maturity`` shrinks, remaining floating settlement variance compresses as
    ``sqrt(days / 28)``, while amortized entry/exit fee drag ``((perp_rt + boros_fee) * 365 / days)``
    and discrete hourly settlement jump risk ``jump_buffer * sqrt(7 / days)`` rise sharply.
    """
    days = _f(days_to_maturity, 0.0)
    if days <= 0.0:
        return 999.0
    eff_days = max(0.5, days)
    amortized_cost_apr = ((max(0.0, perp_rt_cost_bps) + max(0.0, boros_fee_bps)) / 100.0) * (365.0 / eff_days)
    var_scaled_base = max(0.0, base_edge_apr_pct) * math.sqrt(min(eff_days, 28.0) / 28.0)
    jump_term = max(0.0, jump_buffer_apr_pct) * min(3.0, math.sqrt(7.0 / max(eff_days, 1.0)))
    return round(max(var_scaled_base, amortized_cost_apr) + jump_term, 3)


def _opt_pct(v: object) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x * 100.0 if math.isfinite(x) else None


def fetch_boros_collateral_assets(
    client: httpx.Client,
    *,
    assets_url: str = BOROS_ASSETS_URL,
) -> dict[int, tuple[str, float]]:
    """Fetch collateral token symbols and USD prices (``tokenId -> (symbol, usd_price)``).

    Boros denominates ``notionalOI`` and ``volume24h`` in each market's collateral token
    (e.g. ``tokenId=1`` WBTC in BTC, ``tokenId=2`` WETH in ETH, ``tokenId=3`` USDT0 in USD,
    ``tokenId=5`` HYPE in HYPE), so USD thresholds require converting coin-margined markets.
    """
    body: Any = None
    for attempt in range(2):
        try:
            resp = client.get(assets_url)
            resp.raise_for_status()
            body = resp.json()
            break
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response is not None else 0
            if 400 <= status_code < 500 and status_code not in (408, 429):
                break
            if attempt == 0:
                time.sleep(0.2)
        except Exception:
            if attempt == 0:
                time.sleep(0.2)
    if body is None:
        return {}
    out: dict[int, tuple[str, float]] = {}
    for item in (body.get("results") if isinstance(body, dict) else None) or []:
        if not isinstance(item, dict):
            continue
        try:
            tid = int(item.get("tokenId", -1))
        except (TypeError, ValueError):
            continue
        if tid <= 0:
            continue
        px = _f(item.get("usdPrice"))
        if px <= 0:
            continue
        raw_sym = str(item.get("symbol") or item.get("id") or _DEFAULT_COLLATERAL_SYMBOLS.get(tid, ""))
        sym = "USDT0" if tid == 3 or "USD" in raw_sym.upper() else raw_sym.upper()
        out[tid] = (sym, px)
    return out


def fetch_gate_funding_apr_pct(
    client: httpx.Client,
    *,
    url: str = GATE_FUTURES_CONTRACTS_URL,
    timeout_s: float = 10.0,
) -> dict[str, float]:
    """Fetch live Gate.io USDT perpetual funding APR (%) keyed by normalized base coin.

    Gate.io returns per-interval funding rates (default 8h = 3 periods/day), so
    ``apr_pct = rate * (86400 / interval_s) * 365 * 100`` (``rate * 3 * 365 * 100`` for 8h).
    Falls back gracefully to ``{}`` on any HTTP/parse failure.
    """
    try:
        try:
            resp = client.get(url, timeout=timeout_s)
        except TypeError:
            resp = client.get(url)
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return {}
    if not isinstance(payload, list):
        return {}

    out: dict[str, float] = {}
    for item in payload:
        if not isinstance(item, dict) or item.get("in_delisting"):
            continue
        raw_name = str(item.get("name") or "").strip().upper()
        if not raw_name or "_" not in raw_name:
            continue
        base, quote = raw_name.split("_", 1)
        if quote != "USDT" or not base:
            continue
        rate_raw = item.get("funding_rate")
        rate = _opt_pct(rate_raw)
        if rate is None:
            rate = _opt_pct(item.get("funding_rate_indicative"))
        if rate is None:
            continue
        # _opt_pct multiplied by 100 already; multiply by periods_per_day * 365.
        interval_s = _f(item.get("funding_interval"), 28_800.0)
        periods_per_day = (86_400.0 / interval_s) if interval_s > 0.0 else 3.0
        apr_pct = rate * periods_per_day * 365.0
        if math.isfinite(apr_pct):
            out[base] = round(apr_pct, 4)
    return out


def compute_funding_ewma_apr_pct(
    rates_apr_pct: Sequence[float],
    *,
    tau_hours: float = 72.0,
    step_hours: float = 1.0,
) -> float | None:
    """Compute exact finite-sample normalized (``adjust=True``) time-constant EWMA APR (%).

    Using ``adjust=True`` normalization eliminates the ~37% initial-observation anchor bias that
    ``adjust=False`` suffers when the sample window equals ``tau_hours`` (e.g. 336h for 14d EWMA).
    """
    clean = [float(x) for x in rates_apr_pct if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))]
    if not clean:
        return None
    tau = max(1.0, _f(tau_hours, 72.0))
    step = max(0.25, _f(step_hours, 1.0))
    decay = math.exp(-step / tau)
    num = 0.0
    den = 0.0
    for val in clean:
        num = decay * num + val
        den = decay * den + 1.0
    if den <= 0.0:
        return None
    return round(num / den, 4)


def fetch_hl_funding_ewma_apr_pct(
    client: httpx.Client,
    coin: str,
    *,
    now_ms: int | None = None,
    lookback_hours: int = 168,
    info_url: str = HL_INFO_URL,
    timeout_s: float = 10.0,
) -> tuple[float | None, float | None]:
    """Fetch Hyperliquid hourly fundingHistory and return ``(ewma_72h_apr_pct, ewma_7d_apr_pct)``."""
    end_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    start_ms = max(0, end_ms - max(24, int(lookback_hours)) * 3_600_000)
    try:
        try:
            resp = client.post(
                info_url,
                json={"type": "fundingHistory", "coin": str(coin).upper(), "startTime": start_ms, "endTime": end_ms},
                timeout=timeout_s,
            )
        except TypeError:
            resp = client.post(
                info_url,
                json={"type": "fundingHistory", "coin": str(coin).upper(), "startTime": start_ms, "endTime": end_ms},
            )
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None, None
    if not isinstance(payload, list) or not payload:
        return None, None
    rows = sorted(
        (r for r in payload if isinstance(r, dict)),
        key=lambda r: _f(r.get("time"), 0.0),
    )
    aprs: list[float] = []
    for row in rows:
        fr = _opt_pct(row.get("fundingRate"))
        if fr is not None:
            aprs.append(fr * 8_760.0)
    if not aprs:
        return None, None
    return (
        compute_funding_ewma_apr_pct(aprs, tau_hours=72.0, step_hours=1.0),
        compute_funding_ewma_apr_pct(aprs, tau_hours=168.0, step_hours=1.0),
    )


def fetch_gate_funding_ewma_apr_pct(
    client: httpx.Client,
    coin: str,
    *,
    limit: int = 24,
    funding_interval_s: float | None = None,
    url: str = GATE_FUNDING_HISTORY_URL,
    timeout_s: float = 10.0,
) -> tuple[float | None, float | None]:
    """Fetch Gate.io USDT funding history and return ``(ewma_72h_apr_pct, ewma_7d_apr_pct)``.

    Honors explicit per-contract ``funding_interval_s`` (seconds) or infers the median step
    duration from adjacent timestamps (defaulting to 8.0h) so 1h/4h/8h contracts annualize accurately.
    """
    contract = f"{str(coin).upper()}_USDT"
    try:
        try:
            resp = client.get(url, params={"contract": contract, "limit": max(3, int(limit))}, timeout=timeout_s)
        except TypeError:
            resp = client.get(url, params={"contract": contract, "limit": max(3, int(limit))})
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return None, None
    if not isinstance(payload, list) or not payload:
        return None, None
    rows = sorted(
        (r for r in payload if isinstance(r, dict)),
        key=lambda r: _f(r.get("t"), 0.0),
    )
    step_hours = 8.0
    if funding_interval_s is not None and math.isfinite(float(funding_interval_s)) and float(funding_interval_s) > 0.0:
        step_hours = max(0.5, min(24.0, float(funding_interval_s) / 3_600.0))
    else:
        row_interval_s = next(
            (_f(r.get("funding_interval"), 0.0) for r in rows if _f(r.get("funding_interval"), 0.0) > 0.0),
            0.0,
        )
        if row_interval_s > 0.0:
            step_hours = max(0.5, min(24.0, row_interval_s / 3_600.0))
        else:
            ts_list = [_f(r.get("t"), 0.0) for r in rows if _f(r.get("t"), 0.0) > 0.0]
            dts_h: list[float] = []
            for idx in range(len(ts_list) - 1):
                dt_raw = ts_list[idx + 1] - ts_list[idx]
                if dt_raw <= 0.0:
                    continue
                # Normalize millisecond timestamps (> 1e11) vs second timestamps
                dt_sec = (dt_raw / 1_000.0) if ts_list[idx] > 1e11 else dt_raw
                dt_h = dt_sec / 3_600.0
                if 0.25 <= dt_h <= 24.0:
                    dts_h.append(dt_h)
            if dts_h:
                dts_h.sort()
                step_hours = max(0.5, min(24.0, dts_h[len(dts_h) // 2]))
    periods_per_day = 24.0 / step_hours
    aprs: list[float] = []
    for row in rows:
        fr = _opt_pct(row.get("r"))
        if fr is not None:
            aprs.append(fr * periods_per_day * 365.0)
    if not aprs:
        return None, None
    return (
        compute_funding_ewma_apr_pct(aprs, tau_hours=72.0, step_hours=step_hours),
        compute_funding_ewma_apr_pct(aprs, tau_hours=168.0, step_hours=step_hours),
    )


def _infer_step_hours(ts_list: Sequence[float], default_hours: float = 8.0) -> float:
    dts_h: list[float] = []
    for idx in range(len(ts_list) - 1):
        dt_raw = ts_list[idx + 1] - ts_list[idx]
        if dt_raw <= 0.0:
            continue
        dt_sec = (dt_raw / 1_000.0) if ts_list[idx] > 1e11 else dt_raw
        dt_h = dt_sec / 3_600.0
        if 0.25 <= dt_h <= 24.0:
            dts_h.append(dt_h)
    if dts_h:
        dts_h.sort()
        return max(0.5, min(24.0, dts_h[len(dts_h) // 2]))
    return default_hours


def fetch_hl_funding_ewma_14d_apr_pct(
    client: httpx.Client,
    coin: str,
    *,
    now_ms: int | None = None,
    lookback_hours: int = 1008,
    info_url: str = HL_INFO_URL,
    timeout_s: float = 10.0,
) -> tuple[float | None, float | None, float | None]:
    """Fetch Hyperliquid hourly fundingHistory up to ``3*tau`` (1008h) and return ``(ewma_72h, ewma_7d, ewma_14d)``."""
    end_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    eff_lb = max(336, int(lookback_hours))
    cur_start = max(0, end_ms - eff_lb * 3_600_000)
    by_ts: dict[int, dict[str, Any]] = {}
    pagination_failed = False
    max_pages = max(3, int(math.ceil(eff_lb / 450.0)) + 1)
    for _ in range(max_pages):
        if cur_start >= end_ms:
            break
        try:
            try:
                resp = client.post(
                    info_url,
                    json={"type": "fundingHistory", "coin": str(coin).upper(), "startTime": cur_start, "endTime": end_ms},
                    timeout=timeout_s,
                )
            except TypeError:
                resp = client.post(
                    info_url,
                    json={"type": "fundingHistory", "coin": str(coin).upper(), "startTime": cur_start, "endTime": end_ms},
                )
            resp.raise_for_status()
            payload = resp.json()
        except Exception:
            pagination_failed = True
            break
        if not isinstance(payload, list) or not payload:
            break
        max_ts_page = cur_start
        added = 0
        for row in payload:
            if not isinstance(row, dict):
                continue
            ts_v = int(_f(row.get("time"), 0.0))
            if ts_v > 0:
                if ts_v not in by_ts:
                    added += 1
                by_ts[ts_v] = row
                if ts_v > max_ts_page:
                    max_ts_page = ts_v
        if len(payload) < 500 or added == 0 or max_ts_page <= cur_start:
            break
        cur_start = max_ts_page + 1
    if pagination_failed or not by_ts:
        return None, None, None
    max_ts_all = max(by_ts.keys())
    if (end_ms - max_ts_all) > 6 * 3_600_000:
        return None, None, None
    rows = [by_ts[k] for k in sorted(by_ts.keys())]
    aprs = [fr * 8_760.0 for row in rows if (fr := _opt_pct(row.get("fundingRate"))) is not None]
    if not aprs:
        return None, None, None
    return (
        compute_funding_ewma_apr_pct(aprs, tau_hours=72.0, step_hours=1.0),
        compute_funding_ewma_apr_pct(aprs, tau_hours=168.0, step_hours=1.0),
        compute_funding_ewma_apr_pct(aprs, tau_hours=336.0, step_hours=1.0),
    )


def _row_ts_sec(row: dict[str, Any], ts_key: str) -> float:
    raw = _f(row.get(ts_key), 0.0)
    if raw <= 0.0:
        return 0.0
    return (raw / 1_000.0) if raw > 1e11 else raw


def fetch_cex_funding_ewma_14d_apr_pct(
    client: httpx.Client,
    venue: str,
    coin: str,
    *,
    limit: int = 1000,
    lookback_hours: float = 1008.0,
    timeout_s: float = 8.0,
) -> tuple[float | None, float | None, float | None]:
    """Fetch Gate.io / Binance / OKX funding history covering ``lookback_hours`` (336h) and return ``(ewma_72h, ewma_7d, ewma_14d)``.

    Uses a 360-record window for Gate/Binance (covering >=14d even for 1h contracts) and paginates
    OKX ``funding-rate-history`` via ``after`` (max 100/page, up to 4 pages) until the full 336h
    window is covered. Suppresses 7d / 14d outputs when the returned history spans less than 75%
    of the requested horizon so truncated boundary spikes cannot masquerade as long-term EWMAs.
    """
    v = str(venue or "").strip().lower()
    sym_u = str(coin or "").strip().upper()
    if not sym_u:
        return None, None, None
    eff_limit = max(6, int(limit))
    target_span_sec = max(24.0, float(lookback_hours)) * 3_600.0
    rows: list[dict[str, Any]] = []
    ts_key = "t"
    rate_key = "r"
    try:
        if v == "gate":
            resp = client.get(
                GATE_FUNDING_HISTORY_URL,
                params={"contract": f"{sym_u}_USDT", "limit": min(1000, eff_limit)},
                timeout=timeout_s,
            )
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, list):
                rows = [r for r in payload if isinstance(r, dict)]
        elif v == "binance":
            resp = client.get(
                BINANCE_FUNDING_HISTORY_URL,
                params={"symbol": f"{sym_u}USDT", "limit": min(1000, eff_limit)},
                timeout=timeout_s,
            )
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, list):
                rows = [r for r in payload if isinstance(r, dict)]
            ts_key, rate_key = "fundingTime", "fundingRate"
        elif v == "okx":
            ts_key, rate_key = "fundingTime", "fundingRate"
            page_limit = min(100, eff_limit)
            seen_ts: set[int] = set()
            after_cursor: str | None = None
            max_pages = max(1, min(6, (eff_limit + page_limit - 1) // page_limit))
            for _ in range(max_pages):
                params: dict[str, Any] = {"instId": f"{sym_u}-USDT-SWAP", "limit": page_limit}
                if after_cursor is not None:
                    params["after"] = after_cursor
                resp = client.get(OKX_FUNDING_HISTORY_URL, params=params, timeout=timeout_s)
                resp.raise_for_status()
                payload = resp.json()
                data = payload.get("data") if isinstance(payload, dict) else None
                if not isinstance(data, list) or not data:
                    break
                page_rows = [r for r in data if isinstance(r, dict)]
                oldest_raw: int | None = None
                added = 0
                for r in page_rows:
                    ts_raw = int(_f(r.get(ts_key), 0.0))
                    if ts_raw > 0:
                        if oldest_raw is None or ts_raw < oldest_raw:
                            oldest_raw = ts_raw
                        if ts_raw in seen_ts:
                            continue
                        seen_ts.add(ts_raw)
                    rows.append(r)
                    added += 1
                if added == 0 or len(page_rows) < page_limit or oldest_raw is None:
                    break
                cur_ts_secs = [_row_ts_sec(r, ts_key) for r in rows if _row_ts_sec(r, ts_key) > 0.0]
                if cur_ts_secs and (max(cur_ts_secs) - min(cur_ts_secs)) >= target_span_sec:
                    break
                after_cursor = str(oldest_raw)
        else:
            return None, None, None
    except Exception:
        return None, None, None
    if not rows:
        return None, None, None
    # Deduplicate by normalized timestamp and sort chronologically
    dedup_by_ts: dict[float, dict[str, Any]] = {}
    for r in rows:
        ts_s = _row_ts_sec(r, ts_key)
        if ts_s > 0.0:
            dedup_by_ts[ts_s] = r
    if dedup_by_ts:
        rows = [dedup_by_ts[k] for k in sorted(dedup_by_ts.keys())]
    else:
        rows.sort(key=lambda r: _f(r.get(ts_key), 0.0))
    ts_list = [_f(r.get(ts_key), 0.0) for r in rows if _f(r.get(ts_key), 0.0) > 0.0]
    row_iv_s = next((_f(r.get("funding_interval"), 0.0) for r in rows if _f(r.get("funding_interval"), 0.0) > 0.0), 0.0)
    step_hours = max(0.5, min(24.0, row_iv_s / 3_600.0)) if row_iv_s > 0.0 else _infer_step_hours(ts_list, 8.0)
    ts_secs = [_row_ts_sec(r, ts_key) for r in rows if _row_ts_sec(r, ts_key) > 0.0]
    span_hours = ((max(ts_secs) - min(ts_secs)) / 3_600.0) if len(ts_secs) >= 2 else 0.0
    periods_per_day = 24.0 / step_hours
    aprs = [fr * periods_per_day * 365.0 for row in rows if (fr := _opt_pct(row.get(rate_key))) is not None]
    if not aprs:
        return None, None, None
    ew72 = compute_funding_ewma_apr_pct(aprs, tau_hours=72.0, step_hours=step_hours) if (span_hours >= 24.0 or len(ts_secs) < 2) else None
    ew7d = compute_funding_ewma_apr_pct(aprs, tau_hours=168.0, step_hours=step_hours) if (span_hours >= 126.0 or len(ts_secs) < 2) else None
    ew14d = (
        compute_funding_ewma_apr_pct(aprs, tau_hours=336.0, step_hours=step_hours)
        if (span_hours >= min(252.0, 0.75 * float(lookback_hours)) or len(ts_secs) < 2)
        else None
    )
    return ew72, ew7d, ew14d


def _walk_boros_l2_side(
    ia_list: Sequence[Any],
    sz_list: Sequence[Any],
    *,
    tick_size: float,
    collateral_usd_px: float,
    target_usd: float,
) -> float | None:
    """Walk one Boros L2 orderbook side using ``collateral_usd_px`` (verified unit convention)."""
    if not ia_list or not sz_list or collateral_usd_px <= 0.0 or target_usd <= 0.0:
        return None
    filled = 0.0
    weighted = 0.0
    for ia_raw, sz_raw in zip(ia_list, sz_list, strict=False):
        ia_v = _f(ia_raw, math.nan)
        sz_v = _f(sz_raw, math.nan)
        if not (math.isfinite(ia_v) and math.isfinite(sz_v)) or sz_v <= 0.0:
            continue
        apr_pct = ia_v * tick_size * 100.0
        sz_units = (sz_v / 1e18) if sz_v > 1e9 else sz_v
        lvl_usd = sz_units * collateral_usd_px
        take = min(lvl_usd, target_usd - filled)
        if take > 0.0:
            weighted += take * apr_pct
            filled += take
        if filled >= target_usd * 0.999:
            break
    if filled < target_usd * 0.999:
        return None
    return round(weighted / filled, 4)


def fetch_boros_orderbook_vwap(
    client: httpx.Client,
    market_id: int,
    *,
    collateral_usd_px: float,
    target_notional_usd: float = 25_000.0,
    tick_size: float = 0.0001,
    url: str = BOROS_ORDERBOOK_URL,
    timeout_s: float = 4.0,
) -> tuple[float | None, float | None, float | None]:
    """Fetch Boros L2 orderbook (+AMM) and return ``(bid_vwap_25k_apr, ask_vwap_25k_apr, l2_half_spread_apr)``.

    When fine ``tickSize=0.0001`` truncates AMM depth at 50 levels (``0.5%`` APR band) and fails to
    fill ``target_notional_usd`` on either side, automatically queries coarser ``tickSize=0.001``
    (``5%`` APR band) to capture deeper AMM liquidity without losing fine top-of-book resolution.
    """
    if market_id <= 0 or collateral_usd_px <= 0.0 or not math.isfinite(collateral_usd_px):
        return None, None, None

    def _fetch_one(eff_tick: float) -> tuple[float | None, float | None]:
        try:
            try:
                resp = client.get(
                    url,
                    params={"marketId": int(market_id), "tickSize": eff_tick, "includeAmm": "true"},
                    timeout=timeout_s,
                )
            except TypeError:
                resp = client.get(
                    url,
                    params={"marketId": int(market_id), "tickSize": eff_tick, "includeAmm": "true"},
                )
            if getattr(resp, "status_code", 0) != 200:
                return None, None
            doc = resp.json()
        except Exception:
            return None, None
        if not isinstance(doc, dict):
            return None, None
        long_side = dict_or_empty(doc.get("long"))
        short_side = dict_or_empty(doc.get("short"))
        b_vw = _walk_boros_l2_side(
            long_side.get("ia") or (),
            long_side.get("sz") or (),
            tick_size=eff_tick,
            collateral_usd_px=collateral_usd_px,
            target_usd=target_notional_usd,
        )
        a_vw = _walk_boros_l2_side(
            short_side.get("ia") or (),
            short_side.get("sz") or (),
            tick_size=eff_tick,
            collateral_usd_px=collateral_usd_px,
            target_usd=target_notional_usd,
        )
        return b_vw, a_vw

    bid_vwap, ask_vwap = _fetch_one(tick_size)
    if (bid_vwap is None or ask_vwap is None) and tick_size < 0.001:
        coarse_bid, coarse_ask = _fetch_one(0.001)
        if bid_vwap is None:
            bid_vwap = coarse_bid
        if ask_vwap is None:
            ask_vwap = coarse_ask
    half_spread: float | None = None
    if bid_vwap is not None and ask_vwap is not None:
        half_spread = round(max(0.0, 0.5 * (ask_vwap - bid_vwap)), 4)
    return bid_vwap, ask_vwap, half_spread


def _resolve_collateral_usd(
    raw: dict[str, Any],
    data: dict[str, Any],
    underlying: str,
    collateral_assets: dict[int, tuple[str, float]] | None,
) -> tuple[str, float]:
    has_tid_key = "tokenId" in raw
    raw_tid = raw.get("tokenId")
    if raw_tid is None:
        hint_sym = str(raw.get("collateralSymbol") or data.get("collateralSymbol") or "").strip().upper()
        if hint_sym in {"USD", "USDC", "USDT", "USDT0"}:
            return hint_sym, 1.0
        # Synthetic USD-denominated dicts in offline callers omit tokenId and collateral_assets;
        # live Boros payloads (collateral_assets provided or explicit tokenId=None) fail closed.
        if not has_tid_key and collateral_assets is None:
            return "", 1.0
        return "", 0.0
    try:
        tid = int(raw_tid)
    except (TypeError, ValueError):
        return "", 0.0
    if collateral_assets and tid in collateral_assets:
        sym, px = collateral_assets[tid]
        if px > 0 and math.isfinite(px):
            return sym, px
    sym = _DEFAULT_COLLATERAL_SYMBOLS.get(tid, "")
    if tid == 3:
        return sym or "USDT0", 1.0
    mark_px = _f(data.get("assetMarkPrice"))
    if tid in _COLLATERAL_UNDERLYINGS and _COLLATERAL_UNDERLYINGS[tid] == underlying.upper() and mark_px > 0:
        return sym, mark_px
    # Unpriced non-USD coin-margined collateral fails closed (0.0 -> non-actionable) rather than assuming $1.00!
    return sym, 0.0


def parse_boros_market(
    raw: dict[str, Any],
    *,
    lighter_quotes: dict[str, cds.DexMarketQuote] | None = None,
    hl_quotes: dict[str, cds.DexMarketQuote] | None = None,
    gate_quotes: dict[str, float] | None = None,
    hl_ewma_72h_quotes: dict[str, float] | None = None,
    hl_ewma_7d_quotes: dict[str, float] | None = None,
    gate_ewma_72h_quotes: dict[str, float] | None = None,
    gate_ewma_7d_quotes: dict[str, float] | None = None,
    collateral_assets: dict[int, tuple[str, float]] | None = None,
    min_volume_24h_usd: float = MIN_ACTIONABLE_VOLUME_24H_USD,
    min_oi_usd: float = MIN_ACTIONABLE_OI_USD,
    perp_round_trip_cost_bps: float = DEFAULT_PERP_ROUND_TRIP_COST_BPS,
) -> BorosActiveMarket | None:
    """Parse one raw Boros API market JSON object into a normalized active market row.

    A fixed-rate "Lock" is only recommended when the executable Boros bid beats the live floating APR
    by more than the perp-hedge round-trip cost amortized over the remaining term.
    """
    d = raw.get("data") or {}
    ttm_sec = _f(d.get("timeToMaturity"))
    if ttm_sec <= 0:
        return None
    im = raw.get("imData") or {}
    md = raw.get("metadata") or {}
    name = str(im.get("name") or "")
    sym = str(im.get("symbol") or "")
    under = str(md.get("underlyingSymbol") or "").upper()
    name_u = name.upper()
    sym_u = sym.upper()
    is_spread = is_boros_spread_market_meta(explicit_flag=md.get("isSpreadMarket"), name=name, symbol=sym)
    is_gate_spread = is_spread and ("GATE" in name_u or "GATE" in sym_u)
    is_hl = "hyperliquid" in name.lower() or "hyperliquid" in str(md.get("fundingRateSymbol") or "").lower()
    venue = classify_boros_market_venue(
        is_spread=is_spread,
        is_hl=is_hl,
        name=name,
        symbol=sym,
        funding_rate_symbol=md.get("fundingRateSymbol"),
    )

    days = ttm_sec / 86_400.0
    mark_opt = _opt_pct(d.get("markApr"))
    mid_opt = _opt_pct(d.get("midApr"))
    float_opt = _opt_pct(d.get("floatingApr"))
    mark_pct = mark_opt if mark_opt is not None else (mid_opt if mid_opt is not None else 0.0)
    mid_pct = mid_opt if mid_opt is not None else mark_pct
    float_pct = float_opt if float_opt is not None else mid_pct
    bid_pct = _opt_pct(d.get("bestBid"))
    ask_pct = _opt_pct(d.get("bestAsk"))
    margin_det = _extract_boros_margin_details(
        raw,
        days_to_maturity=days,
        mark_apr_frac=mark_pct / 100.0,
    )
    max_lev_boros = margin_det["max_leverage"]
    est_margin_ratio_boros = margin_det["est_margin_ratio"]

    floating_reference_source = "boros_api"
    spread_floating_apr_pct: float | None = None
    if is_gate_spread and (is_hl or "HL" in name_u or "HL" in sym_u) and hl_quotes and gate_quotes:
        hl_q = hl_quotes.get(under)
        gate_float = gate_quotes.get(under)
        if hl_q is not None and gate_float is not None:
            hl_float = _f(getattr(hl_q, "funding_apr_pct", hl_q))
            spread_float = hl_float - _f(gate_float)
            spread_floating_apr_pct = round(spread_float, 4)
            contaminated_by_solo_hl = abs(float_pct - hl_float) < 0.75 and abs(_f(gate_float)) >= 1.0
            if float_opt is None or contaminated_by_solo_hl:
                float_pct = spread_float
                floating_reference_source = "hl_minus_gate_live"

    ba_apr = max(0.0, ask_pct - bid_pct) if (bid_pct is not None and ask_pct is not None) else None
    mat_cost_bps = (ba_apr * (days / 365.0) * 100.0) if ba_apr is not None else None  # 1% APR over 1 year = 100 bps
    fixed_minus_float = (bid_pct - float_pct) if bid_pct is not None else None
    float_minus_fixed = (float_pct - ask_pct) if ask_pct is not None else None

    hedge_cost_apr_pct = (perp_round_trip_cost_bps / 100.0) * (365.0 / days) if days > 0 else math.inf
    if bid_pct is None and ask_pct is None:
        action = "No executable quotes (Monitor)"
    elif is_spread:
        if days >= 7.0 and fixed_minus_float is not None and (fixed_minus_float - hedge_cost_apr_pct) >= 2.0:
            action = "Short Boros Spread (Lock Fixed > Float)"
        elif days >= 7.0 and float_minus_fixed is not None and (float_minus_fixed - hedge_cost_apr_pct) >= 2.0:
            action = "Long Boros Spread (Pay Cheap Fixed)"
        else:
            action = "Watch Spread"
    else:
        lock_beats_float = fixed_minus_float is not None and (fixed_minus_float - hedge_cost_apr_pct) > 0.0
        rev_net_locked_ok = ask_pct is not None and (-ask_pct - hedge_cost_apr_pct) >= 6.0
        # Locking negative fixed carry for weeks/months insures against floating mean-reversion; only skip if
        # current floating carry is dramatically (>10% APR) deeper than the fixed ask.
        rev_not_deeply_inferior = float_minus_fixed is None or (float_pct >= (ask_pct or 0.0) - 10.0)
        if bid_pct is not None and bid_pct >= 6.0 and days >= 7.0 and lock_beats_float:
            action = f"Short Perp + Short Boros (Lock {bid_pct:+.2f}%)"
        elif ask_pct is not None and ask_pct <= -10.0 and days >= 7.0 and rev_net_locked_ok and rev_not_deeply_inferior:
            action = f"Long Perp + Long Boros (Lock {-ask_pct:+.2f}%)"
        elif days >= 7.0 and float_minus_fixed is not None and (float_minus_fixed - hedge_cost_apr_pct) >= 3.0:
            action = "Long Boros YU (Float > Ask)"
        else:
            action = "Monitor"

    # Never recommend trading a market nobody trades: quoted APRs on a zero-volume / dust-OI book
    # are stale indications, not executable prices. Coin-margined markets report OI/volume in
    # collateral units (WBTC, WETH, BNB, HYPE), so convert to USD before applying USD floors.
    collateral_sym, collateral_usd_px = _resolve_collateral_usd(raw, d, under, collateral_assets)
    oi_usd = _f(d.get("notionalOI")) * collateral_usd_px
    vol_usd = _f(d.get("volume24h")) * collateral_usd_px
    is_solo_cex = (not is_spread) and venue in {"gate", "binance", "okx"}
    eff_min_oi = max(min_oi_usd, SOLO_CEX_MIN_OI_USD) if is_solo_cex else min_oi_usd
    eff_min_vol = max(min_volume_24h_usd, SOLO_CEX_MIN_VOLUME_24H_USD) if is_solo_cex else min_volume_24h_usd
    has_liq_fields = "volume24h" in d or "notionalOI" in d  # absent fields are unknown, not zero
    illiquid = has_liq_fields and (vol_usd < eff_min_vol or oi_usd < eff_min_oi)
    is_actionable = (not illiquid) and (bid_pct is not None or ask_pct is not None)
    if illiquid:
        action = f"Illiquid (vol24h ${vol_usd:,.0f}, OI ${oi_usd:,.0f}) - no action"

    lt_apr: float | None = None
    locked_vs_lt: float | None = None
    if not is_spread and is_hl and lighter_quotes and under in lighter_quotes:
        lt_apr = round(lighter_quotes[under].funding_apr_pct, 2)
        # If Short HL Perp + Long Lighter + Short Boros HL Fixed -> receive Boros bid fixed, pay Lighter float
        if bid_pct is not None:
            locked_vs_lt = round(bid_pct - lt_apr, 2)

    hl_ew72 = hl_ewma_72h_quotes.get(under) if hl_ewma_72h_quotes else None
    hl_ew7d = hl_ewma_7d_quotes.get(under) if hl_ewma_7d_quotes else None
    gate_ew72 = gate_ewma_72h_quotes.get(under) if gate_ewma_72h_quotes else None
    gate_ew7d = gate_ewma_7d_quotes.get(under) if gate_ewma_7d_quotes else None
    ewma_72h_float: float | None = _opt_pct(d.get("ewma72hFloatingApr"))
    ewma_7d_float: float | None = _opt_pct(d.get("ewma7dFloatingApr"))
    if is_gate_spread and (is_hl or "HL" in name_u or "HL" in sym_u):
        if hl_ew72 is not None and gate_ew72 is not None:
            ewma_72h_float = round(float(hl_ew72) - float(gate_ew72), 4)
        if hl_ew7d is not None and gate_ew7d is not None:
            ewma_7d_float = round(float(hl_ew7d) - float(gate_ew7d), 4)
    elif is_hl and not is_spread:
        if hl_ew72 is not None:
            ewma_72h_float = round(float(hl_ew72), 4)
        if hl_ew7d is not None:
            ewma_7d_float = round(float(hl_ew7d), 4)

    return BorosActiveMarket(
        market_id=int(raw.get("marketId") or 0),
        name=name,
        symbol=sym,
        underlying=under,
        is_spread_market=is_spread,
        is_hyperliquid=is_hl,
        maturity_ts=int(im.get("maturity") or 0),
        days_to_maturity=round(days, 1),
        mark_apr_pct=round(mark_pct, 2),
        mid_apr_pct=round(mid_pct, 2),
        best_bid_apr_pct=round(bid_pct, 2) if bid_pct is not None else None,
        best_ask_apr_pct=round(ask_pct, 2) if ask_pct is not None else None,
        floating_apr_pct=round(float_pct, 2),
        boros_bid_ask_apr_pct=round(ba_apr, 2) if ba_apr is not None else None,
        maturity_spread_cost_bps=round(mat_cost_bps, 2) if mat_cost_bps is not None else None,
        fixed_minus_float_bid_pct=round(fixed_minus_float, 2) if fixed_minus_float is not None else None,
        float_minus_fixed_ask_pct=round(float_minus_fixed, 2) if float_minus_fixed is not None else None,
        notional_oi=round(oi_usd, 2),
        volume_24h=round(vol_usd, 2),
        recommended_action=action,
        lighter_live_apr_pct=lt_apr,
        locked_hl_minus_lt_apr_pct=locked_vs_lt,
        is_actionable=is_actionable,
        collateral_symbol=collateral_sym,
        dynamic_lock_hurdle_apr_pct=compute_boros_ttm_lock_hurdle_apr(
            days, perp_rt_cost_bps=perp_round_trip_cost_bps
        ),
        floating_reference_source=floating_reference_source,
        spread_floating_apr_pct=spread_floating_apr_pct,
        ewma_72h_floating_apr_pct=ewma_72h_float,
        ewma_7d_floating_apr_pct=ewma_7d_float,
        hl_ewma_72h_floating_apr_pct=round(float(hl_ew72), 4) if hl_ew72 is not None else None,
        gate_ewma_72h_floating_apr_pct=round(float(gate_ew72), 4) if gate_ew72 is not None else None,
        max_leverage=max_lev_boros,
        est_margin_ratio=est_margin_ratio_boros,
        venue=venue,
        margin_floor_pct=margin_det["margin_floor_pct"],
        t_thresh_days=margin_det["t_thresh_days"],
        k_im=margin_det["k_im"],
        taker_fee_bps=margin_det["taker_fee_bps"],
        settle_fee_apr_pct=margin_det["settle_fee_apr_pct"],
        est_im_ratio_short=margin_det["est_im_ratio_short"],
        est_im_ratio_long=margin_det["est_im_ratio_long"],
        safe_margin_ratio=margin_det["safe_margin_ratio"],
        ewma_14d_floating_apr_pct=_opt_pct(d.get("ewma14dFloatingApr")),
        collateral_usd_px=round(collateral_usd_px, 6) if collateral_usd_px > 0.0 else None,
    )


def fetch_boros_active_markets(
    client: httpx.Client,
    *,
    markets_url: str = BOROS_MARKETS_URL,
    assets_url: str = BOROS_ASSETS_URL,
    lighter_quotes: dict[str, cds.DexMarketQuote] | None = None,
    hl_quotes: dict[str, cds.DexMarketQuote] | None = None,
    gate_quotes: dict[str, float] | None = None,
    hl_ewma_72h_quotes: dict[str, float] | None = None,
    hl_ewma_7d_quotes: dict[str, float] | None = None,
    gate_ewma_72h_quotes: dict[str, float] | None = None,
    gate_ewma_7d_quotes: dict[str, float] | None = None,
    collateral_assets: dict[int, tuple[str, float]] | None = None,
    max_pages: int = 15,
    min_volume_24h_usd: float = MIN_ACTIONABLE_VOLUME_24H_USD,
    min_oi_usd: float = MIN_ACTIONABLE_OI_USD,
    perp_round_trip_cost_bps: float = DEFAULT_PERP_ROUND_TRIP_COST_BPS,
) -> tuple[int, list[BorosActiveMarket]]:
    """Paginate through Boros Open API via ``resumeToken`` and return all active markets."""
    collaterals = (
        collateral_assets
        if collateral_assets is not None
        else fetch_boros_collateral_assets(client, assets_url=assets_url)
    )
    token: str | None = None
    total_seen = 0
    active: list[BorosActiveMarket] = []
    for _ in range(max_pages):
        params: dict[str, Any] = {"limit": 100}
        if token:
            params["resumeToken"] = token
        r = client.get(markets_url, params=params)
        r.raise_for_status()
        body = r.json() or {}
        res = body.get("results") or []
        total_seen += len(res)
        for item in res:
            parsed = parse_boros_market(
                item,
                lighter_quotes=lighter_quotes,
                hl_quotes=hl_quotes,
                gate_quotes=gate_quotes,
                hl_ewma_72h_quotes=hl_ewma_72h_quotes,
                hl_ewma_7d_quotes=hl_ewma_7d_quotes,
                gate_ewma_72h_quotes=gate_ewma_72h_quotes,
                gate_ewma_7d_quotes=gate_ewma_7d_quotes,
                collateral_assets=collaterals,
                min_volume_24h_usd=min_volume_24h_usd,
                min_oi_usd=min_oi_usd,
                perp_round_trip_cost_bps=perp_round_trip_cost_bps,
            )
            if parsed is not None:
                active.append(parsed)
        token = body.get("resumeToken")
        if not token or not res:
            break
    return total_seen, active


def run_boros_fixed_funding_scan(
    client: httpx.Client | None = None,
    *,
    include_lighter_comparison: bool = True,
    include_gate_comparison: bool = True,
    include_funding_ewma: bool = True,
    include_solo_cex_markets: bool = True,
    include_orderbook_vwap: bool = True,
    markets_url: str = BOROS_MARKETS_URL,
    assets_url: str = BOROS_ASSETS_URL,
    orderbook_url: str = BOROS_ORDERBOOK_URL,
    min_volume_24h_usd: float = MIN_ACTIONABLE_VOLUME_24H_USD,
    min_oi_usd: float = MIN_ACTIONABLE_OI_USD,
    perp_round_trip_cost_bps: float = DEFAULT_PERP_ROUND_TRIP_COST_BPS,
) -> BorosScannerSnapshot:
    """Scan all active Pendle Boros Hyperliquid & Spread markets."""
    now_ms = int(time.time() * 1000)
    own = client is None
    c = client or make_client(timeout=20.0, retries=2)
    try:
        lt_q: dict[str, cds.DexMarketQuote] = {}
        if include_lighter_comparison:
            try:
                lt_q = cds.fetch_lighter_quotes(c)
            except Exception:
                lt_q = {}
        hl_q: dict[str, cds.DexMarketQuote] = {}
        gate_q: dict[str, float] = {}
        if include_gate_comparison:
            try:
                hl_q = cds.fetch_hyperliquid_quotes(c)
            except Exception:
                hl_q = {}
            try:
                gate_q = fetch_gate_funding_apr_pct(c)
            except Exception:
                gate_q = {}
        total_seen, all_active = fetch_boros_active_markets(
            c,
            markets_url=markets_url,
            assets_url=assets_url,
            lighter_quotes=lt_q,
            hl_quotes=hl_q,
            gate_quotes=gate_q,
            min_volume_24h_usd=min_volume_24h_usd,
            min_oi_usd=min_oi_usd,
            perp_round_trip_cost_bps=perp_round_trip_cost_bps,
        )
        # Retain all active solo CEX markets (even if OI/volume dips below entry floors) so open
        # positions keep receiving live MTM/funding quotes instead of hitting missing_quote exits;
        # entry liquidity floors are enforced via is_actionable and candidate entry gating.
        hl_and_spread = [
            m
            for m in all_active
            if m.is_hyperliquid
            or m.is_spread_market
            or m.venue == "lighter"
            or (include_solo_cex_markets and m.venue in {"gate", "binance", "okx", "bybit", "kucoin"})
        ]
        if include_funding_ewma and hl_and_spread:
            hl_ew72_map: dict[str, float] = {}
            hl_ew7d_map: dict[str, float] = {}
            hl_ew14d_map: dict[str, float] = {}
            cex_ew_maps: dict[str, dict[str, tuple[float | None, float | None, float | None]]] = {
                "gate": {},
                "binance": {},
                "okx": {},
            }
            hl_coins = sorted({m.underlying for m in hl_and_spread if m.underlying and (m.is_hyperliquid or m.is_spread_market)})
            gate_coins = sorted(
                {
                    m.underlying
                    for m in hl_and_spread
                    if m.underlying
                    and (
                        (m.venue == "gate" and m.is_actionable)
                        or (m.is_spread_market and ("GATE" in m.name.upper() or "GATE" in m.symbol.upper()))
                    )
                }
            )
            binance_coins = sorted({m.underlying for m in hl_and_spread if m.underlying and m.venue == "binance" and m.is_actionable})
            okx_coins = sorted({m.underlying for m in hl_and_spread if m.underlying and m.venue == "okx" and m.is_actionable})
            for coin in hl_coins:
                ew72, ew7d, ew14d = fetch_hl_funding_ewma_14d_apr_pct(c, coin, now_ms=now_ms)
                if ew72 is not None:
                    hl_ew72_map[coin] = ew72
                if ew7d is not None:
                    hl_ew7d_map[coin] = ew7d
                if ew14d is not None:
                    hl_ew14d_map[coin] = ew14d
            for v_name, v_coins in (("gate", gate_coins), ("binance", binance_coins), ("okx", okx_coins)):
                for coin in v_coins:
                    cex_ew_maps[v_name][coin] = fetch_cex_funding_ewma_14d_apr_pct(c, v_name, coin)
            gate_ew72_map = {u: t[0] for u, t in cex_ew_maps["gate"].items() if t[0] is not None}
            gate_ew7d_map = {u: t[1] for u, t in cex_ew_maps["gate"].items() if t[1] is not None}
            gate_ew14d_map = {u: t[2] for u, t in cex_ew_maps["gate"].items() if t[2] is not None}
            enriched: list[BorosActiveMarket] = []
            for m in hl_and_spread:
                u = m.underlying
                is_gate_sp = m.is_spread_market and ("GATE" in m.name.upper() or "GATE" in m.symbol.upper())
                e72 = m.ewma_72h_floating_apr_pct
                e7d = m.ewma_7d_floating_apr_pct
                e14d = m.ewma_14d_floating_apr_pct
                if is_gate_sp:
                    if u in hl_ew72_map and u in gate_ew72_map:
                        e72 = round(hl_ew72_map[u] - gate_ew72_map[u], 4)
                    if u in hl_ew7d_map and u in gate_ew7d_map:
                        e7d = round(hl_ew7d_map[u] - gate_ew7d_map[u], 4)
                    if u in hl_ew14d_map and u in gate_ew14d_map:
                        e14d = round(hl_ew14d_map[u] - gate_ew14d_map[u], 4)
                elif m.is_hyperliquid and not m.is_spread_market:
                    if u in hl_ew72_map:
                        e72 = hl_ew72_map[u]
                    if u in hl_ew7d_map:
                        e7d = hl_ew7d_map[u]
                    if u in hl_ew14d_map:
                        e14d = hl_ew14d_map[u]
                elif m.venue in cex_ew_maps and u in cex_ew_maps[m.venue]:
                    v72, v7d, v14d = cex_ew_maps[m.venue][u]
                    if v72 is not None:
                        e72 = v72
                    if v7d is not None:
                        e7d = v7d
                    if v14d is not None:
                        e14d = v14d
                new_hl_ew72 = (
                    hl_ew72_map.get(u, m.hl_ewma_72h_floating_apr_pct)
                    if (m.is_hyperliquid or is_gate_sp)
                    else m.hl_ewma_72h_floating_apr_pct
                )
                new_gate_ew72 = (
                    gate_ew72_map.get(u, m.gate_ewma_72h_floating_apr_pct)
                    if (m.venue == "gate" or is_gate_sp)
                    else m.gate_ewma_72h_floating_apr_pct
                )
                changed = (
                    e72 != m.ewma_72h_floating_apr_pct
                    or e7d != m.ewma_7d_floating_apr_pct
                    or e14d != m.ewma_14d_floating_apr_pct
                    or new_hl_ew72 != m.hl_ewma_72h_floating_apr_pct
                    or new_gate_ew72 != m.gate_ewma_72h_floating_apr_pct
                )
                if changed:
                    md_dict = m.to_dict()
                    md_dict["ewma_72h_floating_apr_pct"] = e72
                    md_dict["ewma_7d_floating_apr_pct"] = e7d
                    md_dict["ewma_14d_floating_apr_pct"] = e14d
                    md_dict["hl_ewma_72h_floating_apr_pct"] = new_hl_ew72
                    md_dict["gate_ewma_72h_floating_apr_pct"] = new_gate_ew72
                    enriched.append(BorosActiveMarket(**md_dict))
                else:
                    enriched.append(m)
            hl_and_spread = enriched
        if include_orderbook_vwap and hl_and_spread:
            ob_candidates = sorted(
                (m for m in hl_and_spread if m.is_actionable and m.market_id > 0 and (m.collateral_usd_px or 0.0) > 0.0),
                key=lambda x: -x.notional_oi,
            )[:16]
            ob_map: dict[int, tuple[float | None, float | None, float | None]] = {}
            for m in ob_candidates:
                ob_map[m.market_id] = fetch_boros_orderbook_vwap(
                    c,
                    m.market_id,
                    collateral_usd_px=float(m.collateral_usd_px or 0.0),
                    url=orderbook_url,
                )
            if ob_map:
                with_ob: list[BorosActiveMarket] = []
                for m in hl_and_spread:
                    vw = ob_map.get(m.market_id)
                    if vw is not None and any(x is not None for x in vw):
                        md_dict = m.to_dict()
                        md_dict["bid_vwap_25k_apr_pct"] = vw[0]
                        md_dict["ask_vwap_25k_apr_pct"] = vw[1]
                        md_dict["l2_half_spread_apr_pct"] = vw[2]
                        with_ob.append(BorosActiveMarket(**md_dict))
                    else:
                        with_ob.append(m)
                hl_and_spread = with_ob
    finally:
        if own:
            c.close()

    hl_and_spread.sort(key=lambda m: (-int(m.is_actionable), -int(m.days_to_maturity >= 7.0), -m.notional_oi))
    return BorosScannerSnapshot(
        observed_at_ms=now_ms,
        total_markets_scanned=total_seen,
        active_markets_count=len(all_active),
        hl_and_spread_count=sum(1 for m in hl_and_spread if m.is_hyperliquid or m.is_spread_market),
        markets=hl_and_spread,
    )


# --------------------------------------------------------------------------- Reporting


def format_boros_markdown(snap: BorosScannerSnapshot) -> str:
    ts = datetime.fromtimestamp(snap.observed_at_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Pendle Boros — Фиксация ставок фандинга Hyperliquid и Spread Markets ({ts})",
        "",
        f"- **Охват Boros Open API:** просканировано `{snap.total_markets_scanned}` рынков → активных (`TTM > 0`): **`{snap.active_markets_count}`**, из них Hyperliquid / Spread: **`{snap.hl_and_spread_count}`**.",
        "- **Зачем нужен Boros:** шорт `Yield Units` по `bestBid` превращает плавающий фандинг перпа Hyperliquid в **фиксированный APR до экспирации**, полностью снимая риск схлопывания ставки.",
        "",
        "## Активные рынки Hyperliquid и Spread Markets на Pendle Boros",
        "",
        "| ID | Рынок | До эксп. | Fixed Bid / Ask | Live Float | Disloc (Bid−Float) | Цена спреда | OI | Действие / Идея |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m in snap.markets:
        spr_tag = " `[SPREAD]`" if m.is_spread_market else ""
        bid_s = f"**{m.best_bid_apr_pct:+.2f}%**" if m.best_bid_apr_pct is not None else "—"
        ask_s = f"{m.best_ask_apr_pct:+.2f}%" if m.best_ask_apr_pct is not None else "—"
        fmf_s = f"{m.fixed_minus_float_bid_pct:+.2f}%" if m.fixed_minus_float_bid_pct is not None else "—"
        cost_s = f"{m.maturity_spread_cost_bps:.1f} б.п." if m.maturity_spread_cost_bps is not None else "—"
        lines.append(
            f"| `{m.market_id}` | **{m.name}**{spr_tag} | {m.days_to_maturity:.1f}д | "
            f"{bid_s} / {ask_s} | {m.floating_apr_pct:+.2f}% | "
            f"{fmf_s} | {cost_s} | "
            f"{m.notional_oi:,.0f} | {m.recommended_action} |"
        )
    return "\n".join(lines) + "\n"


def format_boros_telegram_rich_html(snap: BorosScannerSnapshot) -> str:
    ts = datetime.fromtimestamp(snap.observed_at_ms / 1000, tz=timezone.utc).strftime("%d.%m %H:%M UTC")
    rows = [
        '<tr><th align="left">Рынок Boros</th><th align="right">Срок</th><th align="right">Fixed Bid</th><th align="right">Float</th><th align="right">Разрыв</th></tr>'
    ]
    for m in snap.markets[:6]:
        bid_h = f"<b>{m.best_bid_apr_pct:+.2f}%</b>" if m.best_bid_apr_pct is not None else "—"
        fmf_h = f"{m.fixed_minus_float_bid_pct:+.2f}%" if m.fixed_minus_float_bid_pct is not None else "—"
        rows.append(
            "<tr>"
            f'<td align="left"><b>{html.escape(m.name)}</b></td>'
            f'<td align="right">{m.days_to_maturity:.1f}д</td>'
            f'<td align="right">{bid_h}</td>'
            f'<td align="right">{m.floating_apr_pct:+.2f}%</td>'
            f'<td align="right">{fmf_h}</td>'
            "</tr>"
        )
    return (
        f"<h1>🔒 Pendle Boros Fixed Funding (Hyperliquid) · {html.escape(ts)}</h1>"
        f"<p><b>Активных рынков HL / Spread:</b> {snap.hl_and_spread_count} (всего активных {snap.active_markets_count})</p>"
        f'<table bordered striped>{"".join(rows)}</table>'
        "<footer>100% read-only · фиксация ставок фандинга Hyperliquid и Spread Markets до экспирации</footer>"
    )
