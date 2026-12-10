"""Institutional Analytics & Risk Engine modeled on Neutral Trade's `/analytics` standard.

Computes unified, auditable quantitative analytics directly from persisted atomic paper/live
artifacts under ``HL_DATA_ROOT`` (100% local read-only, zero blocking network calls):
- **Strategy vs Buy-&-Hold Leaderboard:** 7D / 30D / YTD / All-Time Gross & Net (HWM) returns
  and APY (never annualizing negative returns), trailing 90D Sharpe & Sortino, Max Drawdown,
  Drawdown Recovery days, Positive Days %, Longest Win/Loss Streaks, and NAV Share Price.
- **Lower-Triangular Pearson Correlation Matrix (ρ):** pairwise daily log-return correlations.
- **OLS Market Exposure Regression:** ``β``, ``R²``, ``α (ann.)``, and daily scatter points
  against live benchmarks (``BTC``, ``ETH``, ``HYPE``).
- **Monthly Historical Returns Matrix:** Year × Month grid (Gross & Net).
- **Consolidated Live Risk & Exposure Telemetry:** Current / 30D Avg / 30D Max Leverage,
  Venue Concentration, Market-Cap / Asset Tier breakdown, and Bounded NAV Guard audit.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 365.0
MS_PER_DAY = 86_400_000
# Never annualize a return measured over fewer than this many elapsed days: compounding a few hours
# (or a 7-day bounce) to 365 days produces meaningless four-digit APYs.
MIN_APY_DAYS = 14.0
# Require at least 14 elapsed calendar days before publishing Sharpe/Sortino ratios.
MIN_SHARPE_DAYS = 14


def _f(v: object, default: float = 0.0) -> float:
    if isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


# Single source of truth for strategy display names (leaderboard rows and risk-exposure leverage rows).
STRATEGY_NAMES: dict[str, str] = {
    "autopilot": "Neutral Autopilot",
    "spot_perp": "HyperCore Spot+Perp (+HLP Sweep)",
    "cross_dex": "Cross-DEX (HL×Lighter×Ext)",
    "cex_dex_paper": "CEX×DEX Multi-Venue (HL×OKX/Bybit/Bin)",
    "stat_arb_paper": "Stat-Arb Pairs (Zero-Beta)",
    "hip3_paper": "HIP-3 Growth Split-Margin",
    "boros_paper": "Pendle Boros YU Paper",
    "micro_alpha_paper": "Micro-Alpha (:00 + H2)",
    "xsec_alpha_paper": "Cross-Sectional 24h Reversal (HyperCore)",
    "xs_funding_shock_paper": "Cross-Sectional Funding-Shock (LIQ30)",
    "xs_session_vol_paper": "Cross-Sectional US-Session + Vol-Surge (LIQ30)",
    "xs_clv_pressure_paper": "Cross-Sectional CLV-14 Bar-Pressure (LIQ30)",
    "xs_funding_vr_paper": "Cross-Sectional Funding-Vol + VarRatio (LIQ30)",
    "listing_short_paper": "New-Listing Short (BTC-beta hedged)",
    "promoted_alpha_pool_paper": "Promoted Neutral Alpha Pool (Sandbox)",
    "crisis_cta": "Crisis-Alpha CTA (TSMOM)",
    "metamodel": "6-Family Metamodel (Obs)",
    "testnet_alo_live": "Live Testnet ALO",
    "mm_paper_queue": "Paper MM Queue (AS)",
}

EXPERIMENTAL_ANALYTICS_IDS: frozenset[str] = frozenset(
    {"metamodel", "testnet_alo_live", "mm_paper_queue", "listing_short_paper", "promoted_alpha_pool_paper"}
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


# --------------------------------------------------------------------------- Core Quant Math


def _to_utc_dt(raw: str) -> datetime | None:
    s = str(raw or "").strip()
    if not s:
        return None
    if s.endswith(" UTC"):
        s = s[:-4] + "+00:00"
    elif s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _quarter_key(dt: datetime | None) -> tuple[int, int] | None:
    if dt is None:
        return None
    return (dt.year, (dt.month - 1) // 3)


def _period_key(dt: datetime | None, mode: str) -> tuple[int, int] | None:
    if dt is None:
        return None
    if mode == "month":
        return (dt.year, dt.month)
    return (dt.year, (dt.month - 1) // 3)


def simulate_hwm_net_series(
    dates: list[str],
    gross_shares: list[float],
    *,
    mgmt_fee_annual_pct: float = 1.0,
    perf_fee_pct: float = 20.0,
    crystallization: str = "step",
) -> list[float]:
    """Convert a Gross NAV share-price series into an exact Net-of-Fee High-Water Mark series."""
    if not gross_shares:
        return []
    if mgmt_fee_annual_pct <= 0.0 and perf_fee_pct <= 0.0:
        return [round(float(x), 6) for x in gross_shares]

    cryst_mode = str(crystallization or "step").strip().lower()
    use_periodic = cryst_mode in ("quarter", "month")
    net: list[float] = [float(gross_shares[0])]
    pre_perf = float(gross_shares[0])
    accrued_perf = 0.0
    hwm = float(gross_shares[0])
    prev_dt = _to_utc_dt(dates[0]) if dates else None
    prev_q = _period_key(prev_dt, cryst_mode) if use_periodic else None

    for i in range(1, len(gross_shares)):
        prev_g = float(gross_shares[i - 1])
        cur_g = float(gross_shares[i])
        gross_r = (cur_g / prev_g - 1.0) if prev_g > 0 else 0.0
        cur_dt = _to_utc_dt(dates[i]) if i < len(dates) else None
        if prev_dt is not None and cur_dt is not None:
            dt_days = max(0.0, (cur_dt - prev_dt).total_seconds() / 86_400.0)
        else:
            dt_days = 1.0

        if use_periodic:
            cur_q = _period_key(cur_dt, cryst_mode)
            if prev_q is not None and cur_q is not None and cur_q != prev_q and accrued_perf > 0.0:
                post_move_base = pre_perf * (1.0 + gross_r)
                est_mgmt = post_move_base * (mgmt_fee_annual_pct / 100.0) * (dt_days / TRADING_DAYS_PER_YEAR)
                post_move_net = max(post_move_base - est_mgmt, 1e-6)
                max_cryst = max(0.0, (post_move_net - hwm) * (perf_fee_pct / 100.0))
                cryst_fee = min(accrued_perf, max_cryst)
                if cryst_fee > 0.0:
                    if max_cryst < accrued_perf:
                        pre_perf = max(post_move_net - cryst_fee, 1e-6)
                        hwm = max(hwm, pre_perf)
                        accrued_perf = max(0.0, (pre_perf - hwm) * (perf_fee_pct / 100.0)) if perf_fee_pct > 0.0 else 0.0
                        net.append(round(max(pre_perf - accrued_perf, 1e-6), 6))
                        prev_dt = cur_dt
                        prev_q = cur_q
                        continue
                    pre_perf = max(pre_perf - cryst_fee, 1e-6)
                    hwm = max(hwm, pre_perf)
                accrued_perf = 0.0

            pre_fee = pre_perf * (1.0 + gross_r)
            mgmt = pre_fee * (mgmt_fee_annual_pct / 100.0) * (dt_days / TRADING_DAYS_PER_YEAR)
            pre_perf = max(pre_fee - mgmt, 1e-6)
            accrued_perf = max(0.0, (pre_perf - hwm) * (perf_fee_pct / 100.0)) if (perf_fee_pct > 0.0 and pre_perf > hwm) else 0.0
            net.append(round(max(pre_perf - accrued_perf, 1e-6), 6))
            prev_dt = cur_dt
            if cur_q is not None:
                prev_q = cur_q
        else:
            pre_fee = net[-1] * (1.0 + gross_r)
            mgmt = pre_fee * (mgmt_fee_annual_pct / 100.0) * (dt_days / TRADING_DAYS_PER_YEAR)
            after_mgmt = max(pre_fee - mgmt, 1e-6)
            if after_mgmt > hwm and perf_fee_pct > 0.0:
                perf = (after_mgmt - hwm) * (perf_fee_pct / 100.0)
                after_all = max(after_mgmt - perf, 1e-6)
                hwm = max(hwm, after_all)
            else:
                after_all = after_mgmt
            net.append(round(after_all, 6))
            prev_dt = cur_dt
    return net


def _inception_anchor_date_str(first_date: str) -> str:
    """Stamp inception anchor 4h before an intraday ISO tick or 1d before a daily YYYY-MM-DD bar."""
    first = str(first_date)
    try:
        if "T" in first:
            dt = datetime.fromisoformat(first.replace("Z", "+00:00")) - pd.Timedelta(hours=4)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        return (datetime.fromisoformat(first) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    except ValueError:
        return first


def simulate_net_series_from_inception(
    dates: list[str],
    gross_shares: list[float],
    *,
    inception_share: float | None,
    mgmt_fee_annual_pct: float = 1.0,
    perf_fee_pct: float = 20.0,
    crystallization: str = "step",
) -> list[float]:
    """Net-of-fee HWM series whose HWM starts at the inception share (not the first persisted tick)."""
    if inception_share is None or not gross_shares:
        return simulate_hwm_net_series(
            dates,
            gross_shares,
            mgmt_fee_annual_pct=mgmt_fee_annual_pct,
            perf_fee_pct=perf_fee_pct,
            crystallization=crystallization,
        )
    anchor_dt = _inception_anchor_date_str(dates[0]) if dates else ""
    full = simulate_hwm_net_series(
        [anchor_dt, *dates] if dates else [],
        [float(inception_share), *gross_shares],
        mgmt_fee_annual_pct=mgmt_fee_annual_pct,
        perf_fee_pct=perf_fee_pct,
        crystallization=crystallization,
    )
    return full[1:]


def _clean_zero(x: float) -> float:
    """Normalize IEEE ``-0.0`` (from rounding tiny negatives) to ``0.0`` for JSON output."""
    return 0.0 if x == 0 else x


def _annualize_return_pct(ret_pct: float, days: float, *, min_days: float = MIN_APY_DAYS) -> float | None:
    """Neutral Trade methodology: annualize positive returns; never annualize negative returns.

    ``ret_pct`` must be the *unrounded* period return. Returns ``None`` when the elapsed span is
    shorter than ``min_days`` (no APY is shown for too-short histories) and for negative returns:
    a raw period loss is not an APY, and publishing it under ``*_apy`` made a 30d loss look like
    an annual one. The period return itself stays available under ``*_returns``.
    """
    if days < min_days or days <= 0.0:
        return None
    if ret_pct < 0.0:
        return None
    base = 1.0 + ret_pct / 100.0
    if base <= 0.0:
        return None
    ann = (base ** (TRADING_DAYS_PER_YEAR / days) - 1.0) * 100.0
    return round(min(ann, 9999.0), 2)


def _window_return(
    dates_dt: list[datetime],
    shares: list[float],
    *,
    days_back: int | None = None,
    ytd: bool = False,
    inception_share: float | None = None,
) -> tuple[float | None, float]:
    """Return unrounded ``(ret_pct, elapsed_days)`` over a trailing window, YTD, or since inception.

    ``inception_share`` (1.0 for strategies: share price at ``starting_capital_usd``) anchors the
    all-time return at inception, so entry costs paid before the first persisted tick are not
    erased. YTD for a series with no inception anchor that starts after Jan 1 is ``None``
    (a 90-day benchmark history is not a YTD return).
    """
    if not shares or not dates_dt:
        return None, 0.0
    end_dt = dates_dt[-1]
    end_val = shares[-1]
    first_span = max((end_dt - dates_dt[0]).total_seconds() / 86_400.0, 0.0)

    if not ytd and days_back is None:
        start_val = inception_share if inception_share is not None else shares[0]
        if start_val <= 0 or (inception_share is None and len(shares) < 2):
            return None, first_span
        return (end_val / start_val - 1.0) * 100.0, first_span

    if ytd:
        target = datetime(end_dt.year, 1, 1, tzinfo=end_dt.tzinfo)
    else:
        assert days_back is not None
        target = datetime.fromtimestamp(end_dt.timestamp() - days_back * 86_400.0, tz=end_dt.tzinfo)

    # YTD base is the last close strictly BEFORE Jan 1 (the prior year-end close, as in the monthly table);
    # a close stamped Jan 1 already contains Jan 1 performance.
    def _before_target(d: datetime) -> bool:
        return d < target if ytd else d <= target

    if not _before_target(dates_dt[0]):
        # History is shorter than the requested window
        if ytd and inception_share is not None and inception_share > 0 and dates_dt[0].year == end_dt.year:
            return (end_val / inception_share - 1.0) * 100.0, first_span
        if not (ytd and dates_dt[0] == target):
            return None, 0.0
        # Un-anchored series starting exactly on Jan 1: base on its first close (mirrors compute_monthly_returns).
    idx = 0
    for i, d in enumerate(dates_dt):
        if _before_target(d):
            idx = i
        else:
            break
    start_val = shares[idx]
    span = max((end_dt - dates_dt[idx]).total_seconds() / 86_400.0, 0.0)
    if start_val <= 0:
        return None, span
    if days_back is not None and span > float(days_back) + 7.0:
        return None, span
    return (end_val / start_val - 1.0) * 100.0, span


def _daily_close_series(dates_dt: list[datetime], shares: list[float]) -> pd.Series:
    """Resample an (possibly intraday) share series to one UTC calendar-day close per ``YYYY-MM-DD``."""
    by_day: dict[str, float] = {}
    for d, v in zip(dates_dt, shares, strict=False):
        by_day[d.astimezone(timezone.utc).strftime("%Y-%m-%d")] = float(v)
    if not by_day:
        return pd.Series(dtype=float)
    keys = sorted(by_day)
    return pd.Series([by_day[k] for k in keys], index=keys, dtype=float)


def _daily_closes(dates_dt: list[datetime], shares: list[float]) -> list[float]:
    """Resample an (possibly intraday) share series to one UTC calendar-day close per day."""
    return _daily_close_series(dates_dt, shares).tolist()


def _consecutive_day_step_mask(idx: pd.Index) -> np.ndarray | None:
    """Return boolean mask of length ``len(idx) - 1`` marking consecutive ~1-day steps, or ``None`` on NaT."""
    if isinstance(idx, pd.DatetimeIndex):
        if idx.isna().any():
            return None
        utc_idx = idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
        us = utc_idx.to_numpy(dtype="datetime64[us]").astype(np.int64)
        day_steps = np.diff(us) / 86_400_000_000.0
        return (day_steps >= 0.95) & (day_steps <= 1.05)

    first = idx[0]
    if isinstance(first, str) and len(first) == 10 and first[4] == "-" and first[7] == "-":
        idx_list = idx.tolist()
        if all(isinstance(k, str) and len(k) == 10 and k[4] == "-" and k[7] == "-" for k in idx_list):
            try:
                days = np.asarray(idx_list, dtype="datetime64[D]").astype(np.int64)
                return np.diff(days) == 1
            except (ValueError, TypeError):
                pass

    idx_dt = pd.to_datetime(idx, utc=True, errors="coerce")
    if idx_dt.isna().any():
        return None
    us = idx_dt.tz_convert(None).to_numpy(dtype="datetime64[us]").astype(np.int64)
    day_steps = np.diff(us) / 86_400_000_000.0
    return (day_steps >= 0.95) & (day_steps <= 1.05)


def _consecutive_daily_returns(series: pd.Series, *, log: bool) -> pd.Series:
    if series is None or len(series) == 0:
        return pd.Series(dtype=float)
    if series.dtype.kind in ("f", "i", "u"):
        raw_vals = series.to_numpy(dtype=np.float64, copy=False)
    else:
        raw_vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    pos_mask = (~np.isnan(raw_vals)) & (raw_vals > 0.0)
    if int(np.count_nonzero(pos_mask)) < 2:
        return pd.Series(dtype=float)
    vals = raw_vals[pos_mask]
    idx = series.index[pos_mask]
    if not idx.is_monotonic_increasing:
        order = idx.argsort(kind="mergesort")
        idx = idx.take(order)
        vals = vals[order]
    rets = np.diff(np.log(vals)) if log else (vals[1:] - vals[:-1]) / vals[:-1]
    valid = _consecutive_day_step_mask(idx)
    keep = (valid & (~np.isnan(rets))) if valid is not None else (~np.isnan(rets))
    return pd.Series(rets[keep], index=idx[1:][keep], dtype=float)


def _consecutive_ordinal_log_returns(day_ords: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Compute consecutive 1-calendar-day log returns directly from sorted UTC ordinal/value arrays."""
    if len(vals) < 2:
        return np.empty(0, dtype=np.float64)
    pos = (~np.isnan(vals)) & (vals > 0.0)
    if int(np.count_nonzero(pos)) < 2:
        return np.empty(0, dtype=np.float64)
    v = vals[pos]
    o = day_ords[pos]
    lr = np.diff(np.log(v))
    keep = (np.diff(o) == 1) & (~np.isnan(lr))
    return lr[keep]


def _consecutive_daily_log_returns(series: pd.Series) -> pd.Series:
    """Compute daily log returns strictly across consecutive 1-calendar-day intervals.

    Multi-day gaps (e.g. a 3-day worker outage) are masked out rather than treated as a single
    1-day return, preventing distorted Sharpe/Sortino variance and misaligned OLS beta regressions.
    """
    return _consecutive_daily_returns(series, log=True)


def _consecutive_daily_simple_returns(series: pd.Series) -> pd.Series:
    """Compute daily simple returns strictly across consecutive 1-calendar-day intervals."""
    return _consecutive_daily_returns(series, log=False)


def _compute_drawdown_stats(
    dates_dt: list[datetime], shares: list[float], *, inception_share: float | None = None
) -> tuple[float, float | None, float]:
    """Return ``(max_dd_pct, max_recovery_days, current_underwater_days)``.

    ``max_recovery_days`` covers *completed* peak-to-recovery spans only (``None`` when no
    drawdown has ever recovered); a still-open drawdown is reported separately as
    ``current_underwater_days`` (0.0 when at a high-water mark). Days keep one decimal so
    intraday spans are not rounded up to a full day. The peak is seeded at the inception share.
    """
    if not shares or (len(shares) < 2 and inception_share is None):
        return 0.0, None, 0.0
    peak = max(shares[0], inception_share) if inception_share is not None else shares[0]
    peak_dt = dates_dt[0]
    max_dd = 0.0
    max_rec_days: float | None = None
    in_dd = False
    dd_start_dt = dates_dt[0]

    for dt, val in zip(dates_dt, shares, strict=False):
        if val >= peak:
            if in_dd:
                rec_days = (dt - dd_start_dt).total_seconds() / 86_400.0
                max_rec_days = rec_days if max_rec_days is None else max(max_rec_days, rec_days)
                in_dd = False
            peak = val
            peak_dt = dt
        else:
            dd = (peak - val) / peak * 100.0 if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
            if not in_dd:
                in_dd = True
                dd_start_dt = peak_dt

    underwater = (dates_dt[-1] - dd_start_dt).total_seconds() / 86_400.0 if in_dd else 0.0
    rec_out = round(max_rec_days, 1) if max_rec_days is not None else None
    return round(max_dd, 2), rec_out, round(max(0.0, underwater), 1)


def _current_drawdown_pct(shares: list[float], *, inception_share: float | None = None) -> float:
    """Current (open) drawdown of the last observation below the running peak, in percent (0.0 at a HWM)."""
    if not shares:
        return 0.0
    peak = max(shares)
    if inception_share is not None:
        peak = max(peak, inception_share)
    if peak <= 0:
        return 0.0
    return round(max(0.0, (peak - shares[-1]) / peak * 100.0), 2)


def _compute_streaks(log_rets: np.ndarray) -> tuple[float | None, int, int]:
    """Return ``(positive_days_pct, longest_win_streak, longest_loss_streak)``."""
    if len(log_rets) == 0:
        return None, 0, 0
    pos_cnt = int(np.sum(log_rets > 0.0))
    pos_pct = round(pos_cnt / len(log_rets) * 100.0, 1)
    max_w = max_l = cur_w = cur_l = 0
    for r in log_rets:
        if r > 0.0:
            cur_w += 1
            cur_l = 0
            max_w = max(max_w, cur_w)
        elif r < 0.0:
            cur_l += 1
            cur_w = 0
            max_l = max(max_l, cur_l)
        else:
            cur_w = 0
            cur_l = 0
    return pos_pct, max_w, max_l


def compute_series_performance(
    *,
    strategy_id: str,
    name: str,
    category: str,
    dates: list[str],
    gross_shares: list[float],
    net_shares: list[float] | None = None,
    equity_usd: float | None = None,
    mgmt_fee_pct: float = 1.0,
    perf_fee_pct: float = 20.0,
    is_benchmark: bool = False,
    inception_share: float | None = None,
    intraday_dates: list[str] | None = None,
    intraday_gross_shares: list[float] | None = None,
    intraday_net_shares: list[float] | None = None,
    min_sharpe_days: int = MIN_SHARPE_DAYS,
) -> dict[str, Any]:
    """Compute full Neutral-Trade-grade performance metrics for one strategy or benchmark.

    ``inception_share`` is the share price at inception (1.0 = ``starting_capital_usd``). When set,
    all-time / YTD returns, drawdowns, daily stats and the monthly table are anchored to it.
    """
    if net_shares is None:
        if is_benchmark:
            net_s = list(gross_shares)
        else:
            net_s = simulate_net_series_from_inception(
                dates,
                gross_shares,
                inception_share=inception_share,
                mgmt_fee_annual_pct=mgmt_fee_pct,
                perf_fee_pct=perf_fee_pct,
                crystallization="quarter",
            )
    else:
        net_s = list(net_shares)

    dates_dt: list[datetime] = []
    for ds in dates:
        try:
            d = datetime.fromisoformat(ds)
            if d.tzinfo is None:
                d = d.replace(tzinfo=timezone.utc)
            dates_dt.append(d)
        except Exception:
            dates_dt.append(datetime.now(tz=timezone.utc))

    def _pack_horizons(series: list[float]) -> tuple[dict[str, float | None], dict[str, float | None]]:
        raw = {
            "7d": _window_return(dates_dt, series, days_back=7),
            "30d": _window_return(dates_dt, series, days_back=30),
            "ytd": _window_return(dates_dt, series, ytd=True, inception_share=inception_share),
            "all_time": _window_return(dates_dt, series, inception_share=inception_share),
        }
        rets_map = {k: (round(r, 2) if r is not None else None) for k, (r, _) in raw.items()}
        # Annualize the UNROUNDED return; spans < MIN_APY_DAYS yield None.
        apy_map = {k: (_annualize_return_pct(r, d) if r is not None else None) for k, (r, d) in raw.items()}
        return rets_map, apy_map

    gross_ret, gross_apy = _pack_horizons(gross_shares)
    net_ret, net_apy = _pack_horizons(net_s)

    # Trailing 90-day daily log returns for Sharpe, Sortino & Probabilistic Sharpe Ratio (PSR).
    # Require >= min_sharpe_days (default 14) elapsed calendar days so short tracks never emit inflated ratios.
    sharpe_g = sortino_g = sharpe_n = sortino_n = None
    psr_g = psr_n = None
    pos_days_pct = pos_days_net_pct = None
    win_streak = loss_streak = win_streak_net = loss_streak_net = 0
    utc_ords = [d.astimezone(timezone.utc).toordinal() for d in dates_dt]
    unique_cal_days = len(set(utc_ords))
    elapsed_days = max((dates_dt[-1] - dates_dt[0]).total_seconds() / 86_400.0, 0.0) if dates_dt else 0.0
    cutoff_90d_ord = (utc_ords[-1] - 90) if utc_ords else 0

    def _daily_arrays(series: list[float]) -> tuple[np.ndarray, np.ndarray]:
        by_day: dict[int, float] = {}
        for o, v in zip(utc_ords, series, strict=False):
            by_day[o] = float(v)
        if not by_day:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        keys = sorted(by_day)
        return (
            np.asarray(keys, dtype=np.int64),
            np.fromiter((by_day[k] for k in keys), dtype=np.float64, count=len(keys)),
        )

    def _ratios(
        series_len: int,
        full_ords: np.ndarray,
        full_vals: np.ndarray,
    ) -> tuple[float | None, float | None, float | None]:
        if unique_cal_days < min_sharpe_days or elapsed_days < float(min_sharpe_days) or series_len < 5:
            return None, None, None
        # Always resample to real observed UTC calendar-day closes (never raw 4h intraday ticks),
        # slice the trailing 90d calendar window, and drop non-consecutive gaps.
        mask_90d = full_ords >= cutoff_90d_ord
        sub_ords = full_ords[mask_90d]
        sub_vals = full_vals[mask_90d]
        lr = _consecutive_ordinal_log_returns(sub_ords, sub_vals)
        if (
            inception_share is not None
            and math.isfinite(inception_share)
            and inception_share > 0.0
            and not is_benchmark
            and len(full_ords) > 0
            and len(sub_ords) > 0
            and int(sub_ords[0]) == int(full_ords[0])
            and float(sub_vals[0]) > 0.0
            and abs(float(full_vals[0]) - float(inception_share)) > 1e-9
        ):
            day1_lr = math.log(float(sub_vals[0]) / float(inception_share))
            lr = np.concatenate(([day1_lr], lr))
        if len(lr) < 2:
            return None, None, None
        mean_d = float(np.mean(lr))
        std_d = float(np.std(lr, ddof=1))
        sh = round((mean_d / std_d) * math.sqrt(TRADING_DAYS_PER_YEAR), 2) if std_d > 1e-10 else None
        psr: float | None = None
        if sh is not None and len(lr) >= 4:
            sr_d = mean_d / std_d
            centered = lr - mean_d
            m2 = float(np.mean(centered * centered))
            if m2 > 1e-20:
                skew = float(np.mean(centered**3)) / (m2**1.5)
                excess_kurt = float(np.mean(centered**4)) / (m2**2) - 3.0
                denom_var = max(1e-12, 1.0 - skew * sr_d + ((excess_kurt + 2.0) / 4.0) * (sr_d**2))
                z_psr = sr_d * math.sqrt(len(lr) - 1) / math.sqrt(denom_var)
                psr = round(0.5 * (1.0 + math.erf(z_psr / math.sqrt(2.0))) * 100.0, 2)
        down = lr[lr < 0.0]
        if len(down) >= 1:
            # Target downside semi-deviation over ALL periods: sqrt((1/N) * sum(min(r_i, 0)^2)).
            d_std = float(np.sqrt(np.sum(down * down) / len(lr)))
            so = round((mean_d / d_std) * math.sqrt(TRADING_DAYS_PER_YEAR), 2) if d_std > 1e-10 else None
        else:
            so = None
        return sh, so, psr

    # Positive-days % and win/loss streaks are computed strictly on consecutive real observed UTC
    # calendar-day closes (LIVE-03: never include a synthetic Day-0 pre-inception transition).
    daily_ords_g: np.ndarray | None = None
    daily_vals_g: np.ndarray | None = None
    daily_ords_n: np.ndarray | None = None
    daily_vals_n: np.ndarray | None = None
    if unique_cal_days >= 2:
        daily_ords_g, daily_vals_g = _daily_arrays(gross_shares)
        lr_g = _consecutive_ordinal_log_returns(daily_ords_g, daily_vals_g)
        if len(lr_g) >= 1:
            pos_days_pct, win_streak, loss_streak = _compute_streaks(lr_g)
        daily_ords_n, daily_vals_n = _daily_arrays(net_s)
        lr_n = _consecutive_ordinal_log_returns(daily_ords_n, daily_vals_n)
        if len(lr_n) >= 1:
            pos_days_net_pct, win_streak_net, loss_streak_net = _compute_streaks(lr_n)
    if len(gross_shares) >= 2:
        if daily_ords_g is None or daily_vals_g is None:
            daily_ords_g, daily_vals_g = _daily_arrays(gross_shares)
        if daily_ords_n is None or daily_vals_n is None:
            daily_ords_n, daily_vals_n = _daily_arrays(net_s)
        sharpe_g, sortino_g, psr_g = _ratios(len(gross_shares), daily_ords_g, daily_vals_g)
        sharpe_n, sortino_n, psr_n = _ratios(len(net_s), daily_ords_n, daily_vals_n)

    max_dd_g, dd_rec_days, underwater_days = _compute_drawdown_stats(
        dates_dt, gross_shares, inception_share=inception_share
    )
    max_dd_n, dd_rec_net_days, underwater_net_days = _compute_drawdown_stats(
        dates_dt, net_s, inception_share=inception_share
    )
    cur_dd_g = _current_drawdown_pct(gross_shares, inception_share=inception_share)
    cur_dd_n = _current_drawdown_pct(net_s, inception_share=inception_share)
    obs_count = len(dates)
    if intraday_dates and intraday_gross_shares and len(intraday_dates) == len(intraday_gross_shares):
        intra_dt: list[datetime] = []
        for ds in intraday_dates:
            try:
                d_i = datetime.fromisoformat(ds.replace("Z", "+00:00"))
                if d_i.tzinfo is None:
                    d_i = d_i.replace(tzinfo=timezone.utc)
                intra_dt.append(d_i)
            except Exception:
                intra_dt.append(datetime.now(tz=timezone.utc))
        tick_dd_g, tick_rec_g, tick_under_g = _compute_drawdown_stats(
            intra_dt, intraday_gross_shares, inception_share=inception_share
        )
        max_dd_g = max(max_dd_g, tick_dd_g)
        dd_rec_days = tick_rec_g
        underwater_days = tick_under_g
        cur_dd_g = max(cur_dd_g, _current_drawdown_pct(intraday_gross_shares, inception_share=inception_share))
        if intraday_net_shares and len(intraday_net_shares) == len(intraday_dates):
            tick_dd_n, tick_rec_n, tick_under_n = _compute_drawdown_stats(
                intra_dt, intraday_net_shares, inception_share=inception_share
            )
            max_dd_n = max(max_dd_n, tick_dd_n)
            dd_rec_net_days = tick_rec_n
            underwater_net_days = tick_under_n
            cur_dd_n = max(cur_dd_n, _current_drawdown_pct(intraday_net_shares, inception_share=inception_share))
        obs_count = max(obs_count, len(intraday_dates))
        if intra_dt:
            elapsed_days = max(elapsed_days, (intra_dt[-1] - intra_dt[0]).total_seconds() / 86_400.0)

    return {
        "id": strategy_id,
        "name": name,
        "category": category,
        "is_benchmark": is_benchmark,
        "fee_schedule": "No fees" if is_benchmark else f"{mgmt_fee_pct:.0f}% mgmt / {perf_fee_pct:.0f}% HWM",
        "equity_usd": round(equity_usd, 2) if equity_usd is not None else None,
        "share_price_gross": round(gross_shares[-1], 4) if gross_shares else None,
        "share_price_net": round(net_s[-1], 4) if net_s else None,
        "days_tracked": unique_cal_days,
        "observations": obs_count,
        "elapsed_days": round(elapsed_days, 3),
        "apy_min_days": MIN_APY_DAYS,
        "gross_returns": gross_ret,
        "gross_apy": gross_apy,
        "net_returns": net_ret,
        "net_apy": net_apy,
        "sharpe_gross": sharpe_g,
        "sortino_gross": sortino_g,
        "sharpe_net": sharpe_n,
        "sortino_net": sortino_n,
        "psr_gross_pct": psr_g,
        "psr_net_pct": psr_n,
        "max_dd_gross_pct": max_dd_g,
        "max_dd_net_pct": max_dd_n,
        "current_dd_gross_pct": cur_dd_g,
        "current_dd_net_pct": cur_dd_n,
        "dd_recovery_days": dd_rec_days,
        "current_underwater_days": underwater_days,
        "dd_recovery_net_days": dd_rec_net_days,
        "current_underwater_net_days": underwater_net_days,
        "positive_days_pct": pos_days_pct,
        "longest_win_streak": win_streak,
        "longest_loss_streak": loss_streak,
        "positive_days_net_pct": pos_days_net_pct,
        "longest_win_streak_net": win_streak_net,
        "longest_loss_streak_net": loss_streak_net,
        "monthly_gross": compute_monthly_returns(dates_dt, gross_shares, inception_share=inception_share),
        "monthly_net": compute_monthly_returns(dates_dt, net_s, inception_share=inception_share),
    }


def compute_monthly_returns(
    dates_dt: list[datetime], shares: list[float], *, inception_share: float | None = None
) -> list[dict[str, Any]]:
    """Compute Year × Month return table (``jan..dec`` + ``ytd``) from share-price observations.

    Every year row carries ``partial_first_month``: the month key (e.g. ``"9"``) of the series' first
    calendar month when history starts after the 1st of that month (that cell covers only part of the
    month), otherwise ``None``.
    """
    if len(dates_dt) != len(shares) or not dates_dt or (len(dates_dt) < 2 and inception_share is None):
        return []

    month_last: dict[tuple[int, int], float] = {}
    month_counts: dict[tuple[int, int], int] = {}
    for d, v in zip(dates_dt, shares, strict=False):
        ym = (d.year, d.month)
        month_counts[ym] = month_counts.get(ym, 0) + 1
        fv = float(v) if v is not None else float("nan")
        if ym not in month_last or not math.isnan(fv):
            month_last[ym] = fv
    sorted_yms = sorted(month_last.keys())

    rows_by_year: dict[int, dict[str, Any]] = {}
    has_anchor = inception_share is not None and inception_share > 0
    prev_val = float(inception_share) if has_anchor else float(shares[0])
    first_dt = dates_dt[0]
    # Year-start reference (unrounded): prior year-end close, or the inception anchor. Without an
    # anchor the first year's YTD is only defined if history starts on Jan 1 (mirrors _window_return).
    first_year = sorted_yms[0][0]
    year_start: dict[int, float | None] = {
        first_year: prev_val if (has_anchor or (first_dt.month == 1 and first_dt.day == 1)) else None
    }
    year_last: dict[int, float] = {}
    for row_idx, ym in enumerate(sorted_yms):
        yr, mo = ym
        cur_val = month_last[ym]
        if yr not in year_start:
            year_start[yr] = prev_val
        if yr not in rows_by_year:
            rows_by_year[yr] = {"year": yr, "months": {}, "ytd": None, "partial_first_month": None}
        if row_idx == 0 and not has_anchor and first_dt.day > 1:
            if month_counts[ym] < 2:
                prev_val = cur_val
                year_last[yr] = cur_val
                continue
        r_pct = _clean_zero(round((cur_val / prev_val - 1.0) * 100.0, 2)) if prev_val > 0 else 0.0
        prev_val = cur_val
        year_last[yr] = cur_val
        rows_by_year[yr]["months"][str(mo)] = r_pct

    if first_dt.day != 1 and first_dt.year in rows_by_year and str(first_dt.month) in rows_by_year[first_dt.year]["months"]:
        rows_by_year[first_dt.year]["partial_first_month"] = str(first_dt.month)

    # YTD from unrounded year-start / year-end closes (compounding rounded months drifts by 0.01%).
    for yr, entry in rows_by_year.items():
        base = year_start.get(yr)
        if base is not None and base > 0:
            entry["ytd"] = _clean_zero(round((year_last[yr] / base - 1.0) * 100.0, 2))

    return [rows_by_year[y] for y in sorted(rows_by_year.keys(), reverse=True)]


# Minimum overlapping daily log returns before a Pearson rho or OLS beta is reported (3 points is noise).
MIN_STAT_OVERLAP_DAYS = 10


def compute_correlation_matrix(
    series_map: dict[str, pd.Series],
    *,
    min_overlap: int = MIN_STAT_OVERLAP_DAYS,
) -> dict[str, Any]:
    """Compute lower-triangular Pearson correlation matrix (ρ) of daily log returns."""
    ids = list(series_map.keys())
    if not ids:
        return {"ids": [], "matrix": [], "overlap_days": 0}

    log_rets = pd.DataFrame(
        {sid: _consecutive_daily_log_returns(ser) for sid, ser in series_map.items()}
    ).sort_index()

    matrix: list[list[float | None]] = []
    max_overlap = 0
    for i, id_i in enumerate(ids):
        row: list[float | None] = []
        for j, id_j in enumerate(ids):
            if i == j:
                row.append(1.0)
            elif j > i:
                row.append(None)  # Lower-triangular layout (Neutral Trade style)
            else:
                pair = log_rets[[id_i, id_j]].dropna()
                n = len(pair)
                max_overlap = max(max_overlap, n)
                if n < min_overlap:
                    row.append(None)
                else:
                    s1 = pair[id_i].to_numpy(dtype=float)
                    s2 = pair[id_j].to_numpy(dtype=float)
                    if np.std(s1) <= 1e-12 or np.std(s2) <= 1e-12:
                        row.append(None)  # rho is undefined for a constant series (not "uncorrelated")
                    else:
                        c = float(np.corrcoef(s1, s2)[0, 1])
                        row.append(round(c, 3) if math.isfinite(c) else None)
        matrix.append(row)

    return {"ids": ids, "matrix": matrix, "overlap_days": max_overlap}


def compute_shrunk_correlation_matrix(
    daily_returns_map: dict[str, pd.Series | dict[str, float] | list[float] | tuple[float, ...] | np.ndarray],
    *,
    min_corr_days: int = 7,
    full_sample_days: int = 21,
    shrinkage_denom_days: float = 30.0,
    min_shrinkage_lambda: float = 0.5,
) -> dict[str, Any]:
    """Compute regularized shrinkage correlation matrix ``Sigma_shrunk = lambda * I + (1 - lambda) * Sigma_sample``.

    Regimes per pairwise overlapping days ``N``:
    - ``N < min_corr_days`` (default ``7``): freeze off-diagonal correlations to ``0.0`` (``lambda = 1.0``).
    - ``min_corr_days <= N < full_sample_days`` (default ``7 <= N < 21``):
      ``lambda = max(min_shrinkage_lambda, 1.0 - N / shrinkage_denom_days)`` (``max(0.5, 1 - N / 30)``).
    - ``N >= full_sample_days`` (default ``21``): full sample correlation (``lambda = 0.0``).

    Includes a PSD eigenvalue-clipping safeguard if heterogeneous pairwise overlaps ever yield
    a non-PSD matrix.
    """
    ids = list(daily_returns_map.keys())
    if not ids:
        return {
            "ids": [],
            "corr_matrix": [],
            "overlap_matrix": [],
            "lambda_matrix": [],
            "global_overlap_days": 0,
            "global_lambda": 1.0,
            "min_pair_overlap_days": 0,
            "max_pair_overlap_days": 0,
        }

    series_dict: dict[str, pd.Series] = {}
    for sid in ids:
        raw_val = daily_returns_map[sid]
        if isinstance(raw_val, pd.Series):
            ser = pd.to_numeric(raw_val, errors="coerce")
        elif isinstance(raw_val, dict):
            ser = pd.Series({k: _f(v, float("nan")) for k, v in raw_val.items()}, dtype=float)
        else:
            ser = pd.to_numeric(pd.Series(list(raw_val), dtype=float), errors="coerce")
        ser = ser[~ser.index.duplicated(keep="last")]
        ser = ser.replace([np.inf, -np.inf], np.nan).dropna()
        series_dict[sid] = ser.astype(float)

    k = len(ids)
    r_shrunk = np.eye(k, dtype=float)
    overlap_mat: list[list[int]] = [[0] * k for _ in range(k)]
    lambda_mat: list[list[float]] = [[0.0] * k for _ in range(k)]
    for i in range(k):
        overlap_mat[i][i] = int(len(series_dict[ids[i]]))

    pair_overlaps: list[int] = []
    denom = max(float(shrinkage_denom_days), 1e-9)
    for i in range(k):
        for j in range(i):
            pair = pd.concat([series_dict[ids[i]], series_dict[ids[j]]], axis=1, sort=False).dropna()
            n = int(len(pair))
            overlap_mat[i][j] = n
            overlap_mat[j][i] = n
            pair_overlaps.append(n)

            if n < min_corr_days:
                lam = 1.0
                rho_shrunk = 0.0
            else:
                s1 = pair.iloc[:, 0].to_numpy(dtype=float)
                s2 = pair.iloc[:, 1].to_numpy(dtype=float)
                if np.std(s1) <= 1e-12 or np.std(s2) <= 1e-12:
                    lam = 1.0
                    rho_shrunk = 0.0
                else:
                    rho_sample = float(np.corrcoef(s1, s2)[0, 1])
                    if not math.isfinite(rho_sample):
                        lam = 1.0
                        rho_shrunk = 0.0
                    else:
                        rho_sample = float(np.clip(rho_sample, -0.999, 0.999))
                        if n < full_sample_days:
                            lam = min(1.0, max(float(min_shrinkage_lambda), 1.0 - float(n) / denom))
                            rho_shrunk = (1.0 - lam) * rho_sample
                        else:
                            lam = 0.0
                            rho_shrunk = rho_sample

            r_shrunk[i, j] = rho_shrunk
            r_shrunk[j, i] = rho_shrunk
            lambda_mat[i][j] = round(lam, 6)
            lambda_mat[j][i] = round(lam, 6)

    if k >= 2:
        eigvals, eigvecs = np.linalg.eigh(r_shrunk)
        if float(np.min(eigvals)) < 1e-8:
            clipped = np.maximum(eigvals, 1e-6)
            m_psd = (eigvecs * clipped) @ eigvecs.T
            m_psd = 0.5 * (m_psd + m_psd.T)
            d_inv_sqrt = 1.0 / np.sqrt(np.maximum(np.diag(m_psd), 1e-12))
            r_shrunk = m_psd * np.outer(d_inv_sqrt, d_inv_sqrt)
            np.fill_diagonal(r_shrunk, 1.0)

    if k == 1:
        global_overlap_days = int(len(series_dict[ids[0]]))
    else:
        joint_df = pd.concat([series_dict[sid] for sid in ids], axis=1).dropna()
        global_overlap_days = int(len(joint_df))

    if global_overlap_days < min_corr_days:
        global_lambda = 1.0
    elif global_overlap_days < full_sample_days:
        global_lambda = min(1.0, max(float(min_shrinkage_lambda), 1.0 - float(global_overlap_days) / denom))
    else:
        global_lambda = 0.0

    return {
        "ids": ids,
        "corr_matrix": [[round(float(x), 6) for x in row] for row in r_shrunk],
        "overlap_matrix": overlap_mat,
        "lambda_matrix": lambda_mat,
        "global_overlap_days": global_overlap_days,
        "global_lambda": round(float(global_lambda), 6),
        "min_pair_overlap_days": min(pair_overlaps) if pair_overlaps else global_overlap_days,
        "max_pair_overlap_days": max(pair_overlaps) if pair_overlaps else global_overlap_days,
    }


def compute_ols_market_exposure(
    strategy_series: dict[str, tuple[str, pd.Series]],
    factor_series: pd.Series,
    *,
    factor_name: str,
    min_overlap: int = MIN_STAT_OVERLAP_DAYS,
    max_scatter: int = 120,
) -> dict[str, Any]:
    """OLS regression of strategy daily simple returns against a market benchmark factor."""
    f_clean = _consecutive_daily_simple_returns(factor_series)
    rows: list[dict[str, Any]] = []

    for sid, (sname, s_ser) in strategy_series.items():
        s_ret = _consecutive_daily_simple_returns(s_ser)
        aligned = pd.concat([f_clean.rename("x"), s_ret.rename("y")], axis=1).dropna()
        n = len(aligned)
        if n < min_overlap:
            rows.append(
                {
                    "id": sid,
                    "name": sname,
                    "beta": None,
                    "r2_pct": None,
                    "alpha_ann_pct": None,
                    "days": n,
                    "scatter": [],
                }
            )
            continue

        x = aligned["x"].to_numpy(dtype=float)
        y = aligned["y"].to_numpy(dtype=float)
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        var_x = float(np.sum((x - x_mean) ** 2))
        if var_x <= 1e-14:
            beta = 0.0
            alpha_d = y_mean
            r2 = 0.0
        else:
            cov_xy = float(np.sum((x - x_mean) * (y - y_mean)))
            beta = cov_xy / var_x
            alpha_d = y_mean - beta * x_mean
            y_hat = alpha_d + beta * x
            ss_tot = float(np.sum((y - y_mean) ** 2))
            ss_res = float(np.sum((y - y_hat) ** 2))
            r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-14 else 0.0

        tail = aligned.tail(max_scatter)
        scatter = [
            {
                "date": str(idx),
                "factor_ret_pct": round(float(r["x"]) * 100.0, 3),
                "strat_ret_pct": round(float(r["y"]) * 100.0, 3),
            }
            for idx, r in tail.iterrows()
        ]
        rows.append(
            {
                "id": sid,
                "name": sname,
                "beta": round(beta, 4),
                "r2_pct": round(r2 * 100.0, 2),
                "alpha_ann_pct": round(alpha_d * TRADING_DAYS_PER_YEAR * 100.0, 2),
                "days": n,
                "scatter": scatter,
            }
        )

    return {
        "factor": factor_name,
        "factor_days": int(len(f_clean)),
        "rows": rows,
    }


# --------------------------------------------------------------------------- Artifact Loaders


_GLOBAL_PARQUET_CACHE: dict[Path, tuple[int, int, pd.DataFrame]] = {}
_GLOBAL_PARQUET_LOCK = threading.Lock()


def _read_parquet_cached(
    path: Path,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> pd.DataFrame | None:
    key = path.resolve()
    if parquet_cache is not None and key in parquet_cache:
        return parquet_cache[key]
    if not path.is_file():
        return None
    try:
        st = path.stat()
        with _GLOBAL_PARQUET_LOCK:
            cached = _GLOBAL_PARQUET_CACHE.get(key)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                df = cached[2]
                if parquet_cache is not None:
                    parquet_cache[key] = df
                return df
        df = pd.read_parquet(path)
        with _GLOBAL_PARQUET_LOCK:
            if len(_GLOBAL_PARQUET_CACHE) > 64:
                _GLOBAL_PARQUET_CACHE.clear()
            _GLOBAL_PARQUET_CACHE[key] = (st.st_mtime_ns, st.st_size, df)
    except Exception:
        return None
    if parquet_cache is not None:
        parquet_cache[key] = df
    return df


def _load_daily_share_series_from_ticks(
    ticks_path: Path,
    state_path: Path,
    *,
    ts_col_candidates: tuple[str, ...] = ("tick_ms", "tick_hour_ms", "ts_ms"),
    eq_col: str = "equity_usd",
    net_col: str | None = None,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> tuple[list[str], list[float], list[float] | None, float | None]:
    """Load daily-closed share price series from a strategy's ``ticks.parquet`` + ``state.json``."""
    st = _read_json(state_path) or {}
    start_cap = _f(st.get("starting_capital_usd"), 0.0)
    raw_eq = st.get("equity_usd") if st.get("equity_usd") is not None else st.get("gross_equity_usd")
    parsed_eq = _f(raw_eq, float("nan"))
    cur_eq: float | None = None if math.isnan(parsed_eq) else parsed_eq

    if not ticks_path.is_file():
        if cur_eq is not None and start_cap > 0:  # share vs. inception capital
            today = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
            sp = round(cur_eq / start_cap, 6)
            return [today], [sp], None, cur_eq
        return [], [], None, cur_eq

    df = _read_parquet_cached(ticks_path, parquet_cache)
    if df is None or df.empty or eq_col not in df.columns:
        return [], [], None, cur_eq

    ts_col = next((c for c in ts_col_candidates if c in df.columns), None)
    if ts_col is None:
        return [], [], None, cur_eq

    work = df.copy()
    if "nav_guard_triggered" in work.columns:
        ng = work["nav_guard_triggered"].map(lambda v: bool(v) if pd.notna(v) else False)
        if (~ng).any():
            work = work[~ng]
    work["_ts"] = pd.to_numeric(work[ts_col], errors="coerce")
    work["_eq"] = pd.to_numeric(work[eq_col], errors="coerce")
    work = work.dropna(subset=["_ts", "_eq"])
    work = work[work["_eq"] > 0].sort_values("_ts")
    if work.empty:
        return [], [], None, cur_eq

    base_cap = start_cap if start_cap > 0 else float(work["_eq"].iloc[0])
    work["_date"] = pd.to_datetime(work["_ts"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")

    def _heal_autopilot_net_series_in_frame(frame: pd.DataFrame) -> pd.Series | None:
        if not net_col or net_col not in frame.columns:
            return None
        net_vals = pd.to_numeric(frame[net_col], errors="coerce")
        valid_net = net_vals.dropna()
        if valid_net.empty or not (valid_net > 0).all():
            return None
        if (
            state_path.parent.name == "hl_autopilot"
            and not st.get("perf_fee_migrated_v2")
            and _f(st.get("cum_perf_fee_usd")) > 0.0
        ):
            c_mode = str(st.get("perf_fee_crystallization") or "quarter").strip().lower()
            q_set = {
                _period_key(datetime.fromtimestamp(int(t) / 1000.0, tz=timezone.utc), c_mode)
                for t in frame["_ts"].dropna().tolist()
                if int(t) > 0
            }
            if len(q_set) <= 1:
                leg_fee = _f(st.get("cum_perf_fee_usd"))
                perf_rate = max(0.0, _f(st.get("perf_fee_pct"), 10.0) / 100.0)
                eq_s = frame["_eq"]
                if "perf_fee_usd" in frame.columns:
                    cum_ded = pd.to_numeric(frame["perf_fee_usd"], errors="coerce").fillna(0.0).clip(lower=0.0).cumsum()
                else:
                    fee_gap = (eq_s - net_vals).clip(lower=0.0).fillna(0.0)
                    run_max = eq_s.cummax().fillna(base_cap)
                    est_pf = ((run_max - base_cap + 0.01).clip(lower=0.0) * perf_rate).where(run_max > base_cap, 0.0)
                    raw_ded = np.minimum(leg_fee, np.minimum(fee_gap, est_pf))
                    cum_ded = np.minimum(fee_gap, pd.Series(raw_ded, index=frame.index, dtype=float).cummax())
                pre_p = net_vals + cum_ded
                acc_c = ((pre_p - base_cap).clip(lower=0.0) * perf_rate) if perf_rate > 0.0 else 0.0
                return pre_p - acc_c
        return net_vals

    healed_work_net = _heal_autopilot_net_series_in_frame(work)
    if healed_work_net is not None:
        work["_healed_net"] = healed_work_net

    def _extract_net_shares(frame: pd.DataFrame, gross_ref: list[float]) -> list[float] | None:
        if "_healed_net" not in frame.columns:
            return None
        out_net: list[float] = []
        for nv, gv in zip(frame["_healed_net"].tolist(), gross_ref, strict=False):
            if pd.notna(nv) and float(nv) > 0:
                out_net.append(round(float(nv) / base_cap, 6))
            else:
                out_net.append(gv)
        return out_net

    # Group to UTC daily close; if all ticks fall on 1 calendar day, keep them indexed by ISO timestamp so charts still render!
    if work["_date"].nunique() >= 2:
        daily = work.groupby("_date", as_index=False).last().sort_values("_date")
        dates = daily["_date"].astype(str).tolist()
        gross_s = [round(float(x) / base_cap, 6) for x in daily["_eq"].tolist()]
        net_s = _extract_net_shares(daily, gross_s)
        last_eq = float(daily["_eq"].iloc[-1])
        return dates, gross_s, net_s, last_eq

    # Intraday-only bootstrap history (< 2 calendar days yet)
    iso_ts = pd.to_datetime(work["_ts"], unit="ms", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist()
    gross_s = [round(float(x) / base_cap, 6) for x in work["_eq"].tolist()]
    net_s = _extract_net_shares(work, gross_s)
    return iso_ts, gross_s, net_s, float(work["_eq"].iloc[-1])


def _load_intraday_share_series(
    ticks_path: Path,
    state_path: Path,
    *,
    ts_col_candidates: tuple[str, ...] = ("tick_ms", "tick_hour_ms", "ts_ms"),
    eq_col: str = "equity_usd",
    net_col: str | None = None,
    mgmt_fee_pct: float = 1.0,
    perf_fee_pct: float = 20.0,
    crystallization: str = "quarter",
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> tuple[list[str], list[float], list[float] | None]:
    """Load full tick-level un-grouped share series for true intraday Max Drawdown & tick count."""
    df = _read_parquet_cached(ticks_path, parquet_cache)
    if df is None or df.empty or eq_col not in df.columns:
        return [], [], None
    ts_col = next((c for c in ts_col_candidates if c in df.columns), None)
    if ts_col is None:
        return [], [], None
    st = _read_json(state_path) or {}
    start_cap = _f(st.get("starting_capital_usd"), 0.0)
    work = df.copy()
    if "nav_guard_triggered" in work.columns:
        ng = work["nav_guard_triggered"].map(lambda v: bool(v) if pd.notna(v) else False)
        if (~ng).any():
            work = work[~ng]
    work["_ts"] = pd.to_numeric(work[ts_col], errors="coerce")
    work["_eq"] = pd.to_numeric(work[eq_col], errors="coerce")
    work = work.dropna(subset=["_ts", "_eq"])
    work = work[work["_eq"] > 0].sort_values("_ts")
    if work.empty:
        return [], [], None
    base_cap = start_cap if start_cap > 0 else float(work["_eq"].iloc[0])
    iso_ts = pd.to_datetime(work["_ts"], unit="ms", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist()
    gross_s = [round(float(x) / base_cap, 6) for x in work["_eq"].tolist()]
    net_s: list[float] | None = None
    if net_col and net_col in work.columns:
        net_vals = pd.to_numeric(work[net_col], errors="coerce")
        valid_net = net_vals.dropna()
        if not valid_net.empty and (valid_net > 0).all():
            healed_vals = net_vals
            if (
                state_path.parent.name == "hl_autopilot"
                and not st.get("perf_fee_migrated_v2")
                and _f(st.get("cum_perf_fee_usd")) > 0.0
            ):
                c_mode = str(st.get("perf_fee_crystallization") or crystallization or "quarter").strip().lower()
                q_set = {
                    _period_key(datetime.fromtimestamp(int(t) / 1000.0, tz=timezone.utc), c_mode)
                    for t in work["_ts"].dropna().tolist()
                    if int(t) > 0
                }
                if len(q_set) <= 1:
                    leg_fee = _f(st.get("cum_perf_fee_usd"))
                    perf_rate = max(0.0, _f(st.get("perf_fee_pct"), perf_fee_pct) / 100.0)
                    eq_s = work["_eq"]
                    if "perf_fee_usd" in work.columns:
                        cum_ded = pd.to_numeric(work["perf_fee_usd"], errors="coerce").fillna(0.0).clip(lower=0.0).cumsum()
                    else:
                        fee_gap = (eq_s - net_vals).clip(lower=0.0).fillna(0.0)
                        run_max = eq_s.cummax().fillna(base_cap)
                        est_pf = ((run_max - base_cap + 0.01).clip(lower=0.0) * perf_rate).where(run_max > base_cap, 0.0)
                        raw_ded = np.minimum(leg_fee, np.minimum(fee_gap, est_pf))
                        cum_ded = np.minimum(fee_gap, pd.Series(raw_ded, index=work.index, dtype=float).cummax())
                    pre_p = net_vals + cum_ded
                    acc_c = ((pre_p - base_cap).clip(lower=0.0) * perf_rate) if perf_rate > 0.0 else 0.0
                    healed_vals = pre_p - acc_c
            net_s = [
                round(float(nv) / base_cap, 6) if (pd.notna(nv) and float(nv) > 0) else gv
                for nv, gv in zip(healed_vals.tolist(), gross_s, strict=False)
            ]
    if net_s is None:
        net_s = simulate_net_series_from_inception(
            iso_ts,
            gross_s,
            inception_share=1.0,
            mgmt_fee_annual_pct=mgmt_fee_pct,
            perf_fee_pct=perf_fee_pct,
            crystallization=crystallization,
        )
    return iso_ts, gross_s, net_s


def _live_cta_benchmark_price(ap_state: dict[str, Any] | None, sym: str) -> float:
    """Extract live mark/close price for ``sym`` from ``hl_autopilot/state.json`` CTA state if available."""
    if not isinstance(ap_state, dict):
        return 0.0
    cta = ap_state.get("cta_state")
    if not isinstance(cta, dict):
        return 0.0
    assets = cta.get("assets")
    if isinstance(assets, dict):
        ainfo = assets.get(sym) or assets.get(sym.upper())
        if isinstance(ainfo, dict):
            px = _f(ainfo.get("mark_px")) or _f(ainfo.get("last_close"))
            if px > 0:
                return px
    last_closes = cta.get("last_closes")
    if isinstance(last_closes, dict):
        px = _f(last_closes.get(sym)) or _f(last_closes.get(sym.upper()))
        if px > 0:
            return px
    return 0.0


def _load_benchmarks(
    data_root: Path,
    *,
    latest_strat_day: str | None = None,
) -> dict[str, tuple[list[str], list[float]]]:
    """Load cached daily benchmark closes from ``hl_benchmarks/daily_closes.json``.

    When strategies already have observations on a newer UTC calendar day ``latest_strat_day``
    than the last completed 1d candle in ``daily_closes.json`` (today's 1d bar is dropped until
    00:00 UTC), extend the benchmark series with ``(latest_strat_day, live_px)`` from
    ``hl_autopilot/state.json`` (``cta_state.assets[sym].mark_px`` or ``last_close``) so
    benchmark curves and OLS daily log-return windows end on the exact same date as strategies.
    """
    raw = _read_json(data_root / "hl_benchmarks" / "daily_closes.json")
    if not raw:
        return {}
    series = raw.get("benchmarks") or {}
    if not isinstance(series, dict):
        return {}
    ap_state = _read_json(data_root / "hl_autopilot" / "state.json")
    ap_source_day: str | None = None
    if isinstance(ap_state, dict):
        marks_ms = int(_f(ap_state.get("cta_marks_ts_ms")))
        clamped_now = bool((ap_state.get("risk_telemetry") or {}).get("nav_guard_triggered"))
        last_ms = marks_ms if marks_ms > 0 else (0 if clamped_now else int(_f(ap_state.get("last_tick_ms"))))
        if last_ms > 0:
            ap_source_day = datetime.fromtimestamp(last_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        elif not clamped_now:
            obs_raw = str(ap_state.get("observed_at_utc") or "").strip()
            if len(obs_raw) >= 10 and obs_raw[4:5] == "-" and obs_raw[7:8] == "-":
                ap_source_day = obs_raw[:10]
    req_day = latest_strat_day[:10] if isinstance(latest_strat_day, str) and len(latest_strat_day) >= 10 else None
    # Stamp live Autopilot marks strictly with Autopilot's own verified UTC day (never re-labeling an
    # older Autopilot mark with a newer sleeve's date when Autopilot is delayed/clamped).
    eff_latest_day = (
        ap_source_day
        if (ap_source_day is not None and (req_day is None or ap_source_day <= req_day))
        else None
    )

    out: dict[str, tuple[list[str], list[float]]] = {}
    for sym, pts in series.items():
        if not isinstance(pts, list) or not pts:
            continue
        sym_up = str(sym).upper()
        dates = [str(p["date"]) for p in pts if isinstance(p, dict) and p.get("date") and _f(p.get("close")) > 0]
        closes = [_f(p["close"]) for p in pts if isinstance(p, dict) and p.get("date") and _f(p.get("close")) > 0]
        if dates and eff_latest_day and eff_latest_day > dates[-1][:10]:
            live_px = _live_cta_benchmark_price(ap_state, sym_up)
            if live_px > 0:
                dates.append(eff_latest_day)
                closes.append(live_px)
        if len(dates) >= 2 and closes[0] > 0:
            out[sym_up] = (dates, closes)
    return out


TIER_HLP = "HLP Vault"
TIER_LENDING = "Stablecoin Lending (Tier-0)"
TIER_CASH = "Cash / USDC"
TIER_GOLD = "Gold RWA"
TIER_CTA_CRYPTO = "Crypto - Directional CTA"
# Engine-specific bucket names that describe the same risk; merged so one risk = one row.
_CANONICAL_TIER = {
    "HLP Vault Reserve": TIER_HLP,
    "HLP / USDC Reserve": TIER_HLP,
    "Free USDC Buffer": TIER_CASH,
    "Cash (HIP-3 sleeve)": TIER_CASH,
    "Cash / HLP (Spot+Perp sleeve)": TIER_CASH,
    "Cash (CTA sleeve)": TIER_CASH,
    "Cash (Cross-DEX sleeve)": TIER_CASH,
    "Cash (Metamodel sleeve)": TIER_CASH,
}
_GOLD_COINS = {"PAXG", "XAUT", "XAUT0"}


def canonical_tier(label: str) -> str:
    return _CANONICAL_TIER.get(str(label), str(label))


_SLEEVE_TIER_LABEL = {
    "tier0_lending_reserve": TIER_LENDING,
    "hlp_savings_reserve": TIER_HLP,
    "hyperevm_yield_stack": "HyperEVM Yield Stack",
    "crisis_cta": "Crypto - Directional CTA",
    "cross_dex_paper": "Crypto - Cross-DEX Neutral",
    "cex_dex_paper": "Crypto - CEXxDEX Neutral",
    "stat_arb_paper": "Crypto - Stat-Arb Neutral",
    "metamodel_paper": "Crypto - Multi-Factor Neutral",
    "mm_as_sleeve": "Crypto - Market Making (AS)",
    "hip3_paper": "US Equities / HIP-3 Builders",
    "boros_paper": "Crypto - Boros Fixed Funding",
    "micro_alpha_paper": "Crypto - Event-Driven / Directional-Tilted",
    "xsec_alpha_paper": "Crypto - Cross-Sectional Neutral",
    "xs_funding_shock_paper": "Crypto - Cross-Sectional Funding Shock",
    "xs_session_vol_paper": "Crypto - Cross-Sectional Session/Vol",
    "xs_clv_pressure_paper": "Crypto - Cross-Sectional CLV Pressure",
    "xs_funding_vr_paper": "Crypto - Cross-Sectional Funding-Vol/VR",
}

VENUE_HLP = "HyperCore HLP Vault"
VENUE_LENDING = "HyperEVM Lending (Morpho/Felix)"
_CANONICAL_VENUE = {
    "HyperCore HLP / USDC": VENUE_HLP,
    "HyperCore HLP Vault": VENUE_HLP,
    "HLP Vault Reserve": VENUE_HLP,
    "HyperEVM Lending (Morpho/Felix)": VENUE_LENDING,
    "Pendle Boros Margin": "Pendle Boros",
    "Free USDC Reserve": TIER_CASH,
    "Free USDC Buffer": TIER_CASH,
    "Idle USDC Buffer": TIER_CASH,
    "Cash (HIP-3 sleeve)": TIER_CASH,
    "Cash / HLP (Spot+Perp sleeve)": TIER_CASH,
    "Cash (CTA sleeve)": TIER_CASH,
    "Cash (Cross-DEX sleeve)": TIER_CASH,
    "Cash (Metamodel sleeve)": TIER_CASH,
}
_SLEEVE_VENUE_LABEL = {
    "tier0_lending_reserve": VENUE_LENDING,
    "hlp_savings_reserve": VENUE_HLP,
    "hyperevm_yield_stack": "HyperEVM Yield Stack",
    "crisis_cta": "HyperCore Perp (CTA)",
    "cross_dex_paper": "HL x Lighter/Extended",
    "cex_dex_paper": "HL x OKX/Bybit/Binance",
    "stat_arb_paper": "HyperCore Perp (Stat-Arb)",
    "metamodel_paper": "HL x CEX",
    "mm_as_sleeve": "HyperCore MM (Avellaneda-Stoikov)",
    "hip3_paper": "HIP-3 Builders",
    "spot_perp_paper": "HyperCore",
    "boros_paper": "Pendle Boros",
    "micro_alpha_paper": "HyperCore Perp (Micro-Alpha)",
    "xsec_alpha_paper": "HyperCore Perp (XSec Alpha)",
    "xs_funding_shock_paper": "HyperCore Perp (XS Funding-Shock)",
    "xs_session_vol_paper": "HyperCore Perp (XS Session/Vol)",
    "xs_clv_pressure_paper": "HyperCore Perp (XS CLV-14)",
    "xs_funding_vr_paper": "HyperCore Perp (XS Funding-VR)",
}


def canonical_venue(label: str) -> str:
    return _CANONICAL_VENUE.get(str(label), str(label))


def _cxd_locked_margin(cxd_doc: dict[str, Any]) -> float:
    locked_pos = sum(
        _f(p.get("margin_locked_usd"))
        if p.get("margin_locked_usd") is not None
        else (
            _f(p.get("hl_notional_usd"), _f(p.get("leg_notional_usd")))
            + _f(p.get("cex_notional_usd"), _f(p.get("leg_notional_usd")))
        )
        / max(_f(p.get("per_leg_leverage"), 2.0), 1.0)
        for p in (cxd_doc.get("positions") or {}).values()
        if isinstance(p, dict)
    )
    if locked_pos > 0.0:
        return locked_pos
    cxd_v = (cxd_doc.get("risk_telemetry") or {}).get("venue_breakdown_usd") or {}
    return sum(
        max(0.0, _f(amt))
        for v, amt in cxd_v.items()
        if canonical_venue(str(v)) not in (TIER_CASH, VENUE_LENDING, VENUE_HLP)
    )


def _boros_locked_margin(boros_doc: dict[str, Any]) -> float:
    locked = max(0.0, _f(boros_doc.get("margin_locked_usd"), _f(boros_doc.get("collateral_used_usd"))))
    if locked > 0.0:
        return locked
    return sum(
        max(
            0.0,
            _f(
                p.get("margin_locked_usd"),
                _f(p.get("collateral_posted_usd"), _f(p.get("boros_margin_usd"), _f(p.get("notional_usd")))),
            ),
        )
        for p in (boros_doc.get("positions") or {}).values()
        if isinstance(p, dict)
    )


def _micro_alpha_locked_margin(ma_doc: dict[str, Any]) -> float:
    locked = max(0.0, _f(ma_doc.get("margin_locked_usd")))
    if locked > 0.0:
        return locked
    tot = 0.0
    for p in (ma_doc.get("positions") or {}).values():
        if isinstance(p, dict) and p.get("status") == "open":
            m = max(0.0, _f(p.get("margin_locked_usd")))
            tot += m if m > 0.0 else max(0.0, _f(p.get("notional_usd"))) * 0.25
    for sp_pos in (ma_doc.get("settlement_positions") or {}).values():
        if isinstance(sp_pos, dict):
            m = max(0.0, _f(sp_pos.get("margin_locked_usd")))
            if m > 0.0:
                tot += m
            else:
                ntl = max(0.0, _f(sp_pos.get("notional_usd")))
                h_ntl = max(0.0, _f(sp_pos.get("hedge_notional_usd"))) if bool(sp_pos.get("beta_hedged")) else 0.0
                tot += (ntl + h_ntl) * 0.25
    return tot


def _autopilot_look_through_venues(
    ap: dict[str, Any],
    sp: dict[str, Any] | None,
    h3: dict[str, Any] | None,
    cd: dict[str, Any] | None = None,
    mm: dict[str, Any] | None = None,
    cxd: dict[str, Any] | None = None,
    sa: dict[str, Any] | None = None,
    boros: dict[str, Any] | None = None,
    micro_alpha: dict[str, Any] | None = None,
    xsec_alpha: dict[str, Any] | None = None,
    xs_funding_shock: dict[str, Any] | None = None,
    xs_session_vol: dict[str, Any] | None = None,
    xs_clv_pressure: dict[str, Any] | None = None,
    xs_funding_vr: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Venue USD breakdown of the Autopilot NAV with deployed-vs-idle sleeve look-through."""
    out: dict[str, float] = {}

    def _add(label: str, usd: float) -> None:
        if usd > 0:
            key = canonical_venue(label)
            out[key] = round(out.get(key, 0.0) + usd, 2)

    def _add_sleeve_unallocated(st_doc: dict[str, Any], eq_val: float, locked_val: float, rem_usd: float) -> None:
        if rem_usd <= 0.0 or eq_val <= 0.0:
            return
        cash_info = extract_sleeve_cash_and_sweep(st_doc, eq=eq_val, locked=locked_val, tier0_apr=0.0)
        swept_val = max(0.0, _f(cash_info.get("tier0_swept_usd")))
        avail = max(0.0, eq_val - locked_val)
        if swept_val > 0.0 and avail > 0.0:
            swept_share = min(1.0, swept_val / avail)
            _add(VENUE_LENDING, rem_usd * swept_share)
            _add(TIER_CASH, rem_usd * (1.0 - swept_share))
        else:
            _add(TIER_CASH, rem_usd)

    for sleeve, alloc_raw in (ap.get("sleeve_allocations_usd") or {}).items():
        alloc = _f(alloc_raw)
        if alloc <= 0:
            continue
        if sleeve == "spot_perp_paper" and sp:
            sp_eq = _f(sp.get("equity_usd"))
            venues = (sp.get("risk_telemetry") or {}).get("venue_breakdown_usd") or {}
            if sp_eq > 0 and venues:
                scale = alloc / sp_eq
                used = 0.0
                for v, amt in venues.items():
                    part = max(0.0, _f(amt)) * scale
                    used += part
                    _add(str(v), part)
                _add(TIER_CASH, alloc - used)
                continue
        if sleeve == "hip3_paper" and h3:
            h3_eq = _f(h3.get("equity_usd"))
            locked = sum(_f(p.get("margin_locked_usd")) for p in (h3.get("positions") or {}).values() if isinstance(p, dict))
            if h3_eq > 0:
                frac = min(1.0, max(0.0, locked / h3_eq))
                _add(_SLEEVE_VENUE_LABEL["hip3_paper"], alloc * frac)
                _add_sleeve_unallocated(h3, h3_eq, locked, alloc * (1.0 - frac))
                continue
        if sleeve == "cross_dex_paper" and cd:
            cd_eq = _f(cd.get("equity_usd"))
            locked_cd = sum(
                _f(p.get("margin_locked_usd"))
                if p.get("margin_locked_usd") is not None
                else (2.0 * _f(p.get("leg_notional_usd"))) / max(_f(p.get("per_leg_leverage"), 2.0), 1.0)
                for p in (cd.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            if cd_eq > 0:
                frac = min(1.0, max(0.0, locked_cd / cd_eq))
                _add(_SLEEVE_VENUE_LABEL["cross_dex_paper"], alloc * frac)
                _add_sleeve_unallocated(cd, cd_eq, locked_cd, alloc * (1.0 - frac))
                continue
        if sleeve == "cex_dex_paper" and cxd:
            cxd_eq = _f(cxd.get("equity_usd"))
            cxd_venues = (cxd.get("risk_telemetry") or {}).get("venue_breakdown_usd") or {}
            if cxd_eq > 0 and cxd_venues:
                scale = alloc / cxd_eq
                used = 0.0
                for v, amt in cxd_venues.items():
                    part = max(0.0, _f(amt)) * scale
                    used += part
                    _add(str(v), part)
                locked_cxd = sum(max(0.0, _f(amt)) for amt in cxd_venues.values())
                _add_sleeve_unallocated(cxd, cxd_eq, locked_cxd, alloc - used)
                continue
            if cxd_eq > 0:
                locked_cxd = _cxd_locked_margin(cxd)
                frac = min(1.0, max(0.0, locked_cxd / cxd_eq))
                _add(_SLEEVE_VENUE_LABEL["cex_dex_paper"], alloc * frac)
                _add_sleeve_unallocated(cxd, cxd_eq, locked_cxd, alloc * (1.0 - frac))
                continue
        if sleeve == "stat_arb_paper" and sa:
            sa_eq = _f(sa.get("equity_usd"))
            locked_sa = sum(
                _f(p.get("margin_locked_usd"))
                for p in (sa.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            if sa_eq > 0:
                frac = min(1.0, max(0.0, locked_sa / sa_eq))
                _add(_SLEEVE_VENUE_LABEL["stat_arb_paper"], alloc * frac)
                _add_sleeve_unallocated(sa, sa_eq, locked_sa, alloc * (1.0 - frac))
                continue
        if sleeve == "boros_paper" and boros:
            b_eq = _f(boros.get("equity_usd"))
            if b_eq > 0:
                locked_b = _boros_locked_margin(boros)
                frac = min(1.0, max(0.0, locked_b / b_eq))
                _add(_SLEEVE_VENUE_LABEL["boros_paper"], alloc * frac)
                _add_sleeve_unallocated(boros, b_eq, locked_b, alloc * (1.0 - frac))
                continue
        if sleeve == "micro_alpha_paper" and micro_alpha:
            ma_eq = _f(micro_alpha.get("equity_usd"))
            if ma_eq > 0:
                locked_ma = _micro_alpha_locked_margin(micro_alpha)
                frac = min(1.0, max(0.0, locked_ma / ma_eq))
                _add(_SLEEVE_VENUE_LABEL["micro_alpha_paper"], alloc * frac)
                _add_sleeve_unallocated(micro_alpha, ma_eq, locked_ma, alloc * (1.0 - frac))
                continue
        if sleeve == "xsec_alpha_paper" and xsec_alpha:
            xs_eq = _f(xsec_alpha.get("equity_usd"))
            if xs_eq > 0:
                locked_xs = max(0.0, _f(xsec_alpha.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xs / xs_eq))
                _add(_SLEEVE_VENUE_LABEL["xsec_alpha_paper"], alloc * frac)
                _add_sleeve_unallocated(xsec_alpha, xs_eq, locked_xs, alloc * (1.0 - frac))
                continue
        if sleeve == "xs_funding_shock_paper" and xs_funding_shock:
            xsfs_eq = _f(xs_funding_shock.get("equity_usd"))
            if xsfs_eq > 0:
                locked_xsfs = max(0.0, _f(xs_funding_shock.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsfs / xsfs_eq))
                _add(_SLEEVE_VENUE_LABEL["xs_funding_shock_paper"], alloc * frac)
                _add_sleeve_unallocated(xs_funding_shock, xsfs_eq, locked_xsfs, alloc * (1.0 - frac))
                continue
        if sleeve == "xs_session_vol_paper" and xs_session_vol:
            xssv_eq = _f(xs_session_vol.get("equity_usd"))
            if xssv_eq > 0:
                locked_xssv = max(0.0, _f(xs_session_vol.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xssv / xssv_eq))
                _add(_SLEEVE_VENUE_LABEL["xs_session_vol_paper"], alloc * frac)
                _add_sleeve_unallocated(xs_session_vol, xssv_eq, locked_xssv, alloc * (1.0 - frac))
                continue
        if sleeve == "xs_clv_pressure_paper" and xs_clv_pressure:
            xsclv_eq = _f(xs_clv_pressure.get("equity_usd"))
            if xsclv_eq > 0:
                locked_xsclv = max(0.0, _f(xs_clv_pressure.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsclv / xsclv_eq))
                _add(_SLEEVE_VENUE_LABEL["xs_clv_pressure_paper"], alloc * frac)
                _add_sleeve_unallocated(xs_clv_pressure, xsclv_eq, locked_xsclv, alloc * (1.0 - frac))
                continue
        if sleeve == "xs_funding_vr_paper" and xs_funding_vr:
            xsfvr_eq = _f(xs_funding_vr.get("equity_usd"))
            if xsfvr_eq > 0:
                locked_xsfvr = max(0.0, _f(xs_funding_vr.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsfvr / xsfvr_eq))
                _add(_SLEEVE_VENUE_LABEL["xs_funding_vr_paper"], alloc * frac)
                _add_sleeve_unallocated(xs_funding_vr, xsfvr_eq, locked_xsfvr, alloc * (1.0 - frac))
                continue
        if sleeve == "metamodel_paper" and mm:
            mm_gross = sum(
                metamodel_position_gross(p)
                for p in (mm.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            frac = min(1.0, max(0.0, mm_gross / 2.0))
            _add(_SLEEVE_VENUE_LABEL["metamodel_paper"], alloc * frac)
            _add(TIER_CASH, alloc * (1.0 - frac))
            continue
        if sleeve == "crisis_cta":
            from hl_quant.hl_telemetry_diagnostics import _cta_idle_cash_and_swept_tier0

            weights = ((ap.get("cta_state") or {}).get("weights") or {}) if isinstance(ap.get("cta_state"), dict) else {}
            gross_w = sum(abs(_f(w)) for w in weights.values() if abs(_f(w)) > 0)
            frac = min(1.0, max(0.0, gross_w))
            _add(_SLEEVE_VENUE_LABEL["crisis_cta"], alloc * frac)
            cta_swept_t0, cta_unswept_cash = _cta_idle_cash_and_swept_tier0(ap, alloc)
            if cta_swept_t0 > 0.0:
                _add(VENUE_LENDING, cta_swept_t0)
            if cta_unswept_cash > 0.0:
                _add(TIER_CASH, cta_unswept_cash)
            continue
        _add(_SLEEVE_VENUE_LABEL.get(str(sleeve), str(sleeve)), alloc)
    return out


def _autopilot_look_through_tiers(
    ap: dict[str, Any],
    sp: dict[str, Any] | None,
    h3: dict[str, Any] | None,
    cd: dict[str, Any] | None = None,
    mm: dict[str, Any] | None = None,
    sa: dict[str, Any] | None = None,
    cxd: dict[str, Any] | None = None,
    boros: dict[str, Any] | None = None,
    micro_alpha: dict[str, Any] | None = None,
    xsec_alpha: dict[str, Any] | None = None,
    xs_funding_shock: dict[str, Any] | None = None,
    xs_session_vol: dict[str, Any] | None = None,
    xs_clv_pressure: dict[str, Any] | None = None,
    xs_funding_vr: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Asset-tier USD breakdown of the Autopilot NAV (sums to its sleeve allocations)."""
    out: dict[str, float] = {}

    def _add(label: str, usd: float) -> None:
        if usd > 0:
            key = canonical_tier(label)
            out[key] = round(out.get(key, 0.0) + usd, 2)

    def _add_sleeve_unallocated_tier(
        st_doc: dict[str, Any], eq_val: float, locked_val: float, rem_usd: float, cash_label: str
    ) -> None:
        if rem_usd <= 0.0 or eq_val <= 0.0:
            return
        cash_info = extract_sleeve_cash_and_sweep(st_doc, eq=eq_val, locked=locked_val, tier0_apr=0.0)
        swept_val = max(0.0, _f(cash_info.get("tier0_swept_usd")))
        avail = max(0.0, eq_val - locked_val)
        if swept_val > 0.0 and avail > 0.0:
            swept_share = min(1.0, swept_val / avail)
            _add(TIER_LENDING, rem_usd * swept_share)
            _add(cash_label, rem_usd * (1.0 - swept_share))
        else:
            _add(cash_label, rem_usd)

    for sleeve, alloc_raw in (ap.get("sleeve_allocations_usd") or {}).items():
        alloc = _f(alloc_raw)
        if alloc <= 0:
            continue
        if sleeve == "spot_perp_paper" and sp:
            sp_eq = _f(sp.get("equity_usd"))
            tiers = (sp.get("risk_telemetry") or {}).get("asset_tier_breakdown_usd") or {}
            if sp_eq > 0 and tiers:
                scale = alloc / sp_eq
                used = 0.0
                for t, amt in tiers.items():
                    part = max(0.0, _f(amt)) * scale
                    used += part
                    _add(str(t), part)
                _add("Cash / HLP (Spot+Perp sleeve)", alloc - used)
                continue
        if sleeve == "hip3_paper" and h3:
            h3_eq = _f(h3.get("equity_usd"))
            locked = sum(_f(p.get("margin_locked_usd")) for p in (h3.get("positions") or {}).values() if isinstance(p, dict))
            if h3_eq > 0:
                frac = min(1.0, max(0.0, locked / h3_eq))
                _add(_SLEEVE_TIER_LABEL["hip3_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(h3, h3_eq, locked, alloc * (1.0 - frac), "Cash (HIP-3 sleeve)")
                continue
        if sleeve == "cross_dex_paper" and cd:
            cd_eq = _f(cd.get("equity_usd"))
            locked_cd = sum(
                _f(p.get("margin_locked_usd"))
                if p.get("margin_locked_usd") is not None
                else (2.0 * _f(p.get("leg_notional_usd"))) / max(_f(p.get("per_leg_leverage"), 2.0), 1.0)
                for p in (cd.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            if cd_eq > 0:
                frac = min(1.0, max(0.0, locked_cd / cd_eq))
                _add(_SLEEVE_TIER_LABEL["cross_dex_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(cd, cd_eq, locked_cd, alloc * (1.0 - frac), "Cash (Cross-DEX sleeve)")
                continue
        if sleeve == "cex_dex_paper" and cxd:
            cxd_eq = _f(cxd.get("equity_usd"))
            cxd_venues = (cxd.get("risk_telemetry") or {}).get("venue_breakdown_usd") or {}
            if cxd_eq > 0 and cxd_venues:
                scale = alloc / cxd_eq
                used = 0.0
                for v, amt in cxd_venues.items():
                    part = max(0.0, _f(amt)) * scale
                    used += part
                    cv = canonical_venue(str(v))
                    if cv == VENUE_LENDING:
                        _add(TIER_LENDING, part)
                    elif cv == VENUE_HLP:
                        _add(TIER_HLP, part)
                    elif cv == TIER_CASH:
                        _add(TIER_CASH, part)
                    else:
                        _add(_SLEEVE_TIER_LABEL["cex_dex_paper"], part)
                locked_cxd = sum(max(0.0, _f(amt)) for amt in cxd_venues.values())
                _add_sleeve_unallocated_tier(cxd, cxd_eq, locked_cxd, alloc - used, TIER_CASH)
                continue
            if cxd_eq > 0:
                locked_cxd = _cxd_locked_margin(cxd)
                frac = min(1.0, max(0.0, locked_cxd / cxd_eq))
                _add(_SLEEVE_TIER_LABEL["cex_dex_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(cxd, cxd_eq, locked_cxd, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "stat_arb_paper" and sa:
            sa_eq = _f(sa.get("equity_usd"))
            locked_sa = sum(
                _f(p.get("margin_locked_usd"))
                for p in (sa.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            if sa_eq > 0:
                frac = min(1.0, max(0.0, locked_sa / sa_eq))
                _add(_SLEEVE_TIER_LABEL["stat_arb_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(sa, sa_eq, locked_sa, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "boros_paper" and boros:
            b_eq = _f(boros.get("equity_usd"))
            if b_eq > 0:
                locked_b = _boros_locked_margin(boros)
                frac = min(1.0, max(0.0, locked_b / b_eq))
                _add(_SLEEVE_TIER_LABEL["boros_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(boros, b_eq, locked_b, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "micro_alpha_paper" and micro_alpha:
            ma_eq = _f(micro_alpha.get("equity_usd"))
            if ma_eq > 0:
                locked_ma = _micro_alpha_locked_margin(micro_alpha)
                frac = min(1.0, max(0.0, locked_ma / ma_eq))
                _add(_SLEEVE_TIER_LABEL["micro_alpha_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(micro_alpha, ma_eq, locked_ma, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "xsec_alpha_paper" and xsec_alpha:
            xs_eq = _f(xsec_alpha.get("equity_usd"))
            if xs_eq > 0:
                locked_xs = max(0.0, _f(xsec_alpha.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xs / xs_eq))
                _add(_SLEEVE_TIER_LABEL["xsec_alpha_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(xsec_alpha, xs_eq, locked_xs, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "xs_funding_shock_paper" and xs_funding_shock:
            xsfs_eq = _f(xs_funding_shock.get("equity_usd"))
            if xsfs_eq > 0:
                locked_xsfs = max(0.0, _f(xs_funding_shock.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsfs / xsfs_eq))
                _add(_SLEEVE_TIER_LABEL["xs_funding_shock_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(xs_funding_shock, xsfs_eq, locked_xsfs, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "xs_session_vol_paper" and xs_session_vol:
            xssv_eq = _f(xs_session_vol.get("equity_usd"))
            if xssv_eq > 0:
                locked_xssv = max(0.0, _f(xs_session_vol.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xssv / xssv_eq))
                _add(_SLEEVE_TIER_LABEL["xs_session_vol_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(xs_session_vol, xssv_eq, locked_xssv, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "xs_clv_pressure_paper" and xs_clv_pressure:
            xsclv_eq = _f(xs_clv_pressure.get("equity_usd"))
            if xsclv_eq > 0:
                locked_xsclv = max(0.0, _f(xs_clv_pressure.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsclv / xsclv_eq))
                _add(_SLEEVE_TIER_LABEL["xs_clv_pressure_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(xs_clv_pressure, xsclv_eq, locked_xsclv, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "xs_funding_vr_paper" and xs_funding_vr:
            xsfvr_eq = _f(xs_funding_vr.get("equity_usd"))
            if xsfvr_eq > 0:
                locked_xsfvr = max(0.0, _f(xs_funding_vr.get("margin_locked_usd")))
                frac = min(1.0, max(0.0, locked_xsfvr / xsfvr_eq))
                _add(_SLEEVE_TIER_LABEL["xs_funding_vr_paper"], alloc * frac)
                _add_sleeve_unallocated_tier(xs_funding_vr, xsfvr_eq, locked_xsfvr, alloc * (1.0 - frac), TIER_CASH)
                continue
        if sleeve == "metamodel_paper" and mm:
            mm_gross = sum(
                metamodel_position_gross(p)
                for p in (mm.get("positions") or {}).values()
                if isinstance(p, dict)
            )
            # Each 2-leg neutral unit (HL + CEX) at 2x per-leg margin locks ~50% of gross notional as cash margin.
            frac = min(1.0, max(0.0, mm_gross / 2.0))
            _add(_SLEEVE_TIER_LABEL["metamodel_paper"], alloc * frac)
            _add("Cash (Metamodel sleeve)", alloc * (1.0 - frac))
            continue
        if sleeve == "crisis_cta":
            # Look through CTA weights (fractions of the CTA allocation): gold shorts are not crypto,
            # and the unlevered remainder of the sleeve is idle cash, not directional exposure.
            weights = ((ap.get("cta_state") or {}).get("weights") or {}) if isinstance(ap.get("cta_state"), dict) else {}
            abs_w = {str(c).upper(): abs(_f(w)) for c, w in weights.items() if abs(_f(w)) > 0}
            gross_w = sum(abs_w.values())
            # Levered CTA (gross > 1x) cannot exceed the sleeve's NAV in a concentration table:
            # scale the whole asset mix proportionally (order-independent), no residual cash.
            scale = alloc * (1.0 / gross_w if gross_w > 1.0 else 1.0)
            used = 0.0
            for coin, w in abs_w.items():
                exp = w * scale
                used += exp
                if coin in _GOLD_COINS:
                    cta_tier = TIER_GOLD
                elif ":" in coin or coin in {"NVDA", "MU", "TSLA", "AAPL", "COIN", "MSTR"}:
                    cta_tier = "Equities RWA (HIP-3 CTA)"
                else:
                    cta_tier = TIER_CTA_CRYPTO
                _add(cta_tier, exp)
            from hl_quant.hl_telemetry_diagnostics import _cta_idle_cash_and_swept_tier0

            cta_swept_t0, cta_unswept_cash = _cta_idle_cash_and_swept_tier0(ap, alloc)
            uninvested_rem = max(0.0, alloc - used)
            swept_part = min(uninvested_rem, cta_swept_t0)
            if swept_part > 0.0:
                _add(TIER_LENDING, swept_part)
            cash_part = max(0.0, uninvested_rem - swept_part)
            if cash_part > 0.0:
                _add("Cash (CTA sleeve)", cash_part)
            continue
        _add(_SLEEVE_TIER_LABEL.get(str(sleeve), str(sleeve)), alloc)
    return out


def metamodel_position_gross(pos: dict[str, Any]) -> float:
    """Gross weight of one metamodel position: |HL| + sum of |per-venue CEX legs|.

    ``cex_weight`` is the *signed* sum of the venue legs, so opposing Bybit/Binance legs would
    cancel; it is used only for legacy states without ``cex_legs``.
    """
    legs = pos.get("cex_legs")
    if isinstance(legs, dict) and legs:
        cex_gross = sum(abs(_f(w)) for w in legs.values())
    else:
        cex_gross = abs(_f(pos.get("cex_weight")))
    return abs(_f(pos.get("hl_weight"))) + cex_gross


def _leverage_history_stats(
    ticks_path: Path,
    current_leverage: float,
    *,
    now_ms: int | None = None,
    state_ts_ms: int = 0,
    window_days: float = 30.0,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> tuple[float, float]:
    """``(avg, max)`` gross leverage over the trailing window from a tick ledger.

    Uses ``gross_leverage`` when the ledger records it (backfilling pre-migration ``NaN`` rows from
    ``gross_notional_usd / equity_usd``), ``gross_hl + gross_cex`` (metamodel), else
    ``gross_notional_usd / equity_usd``.
    Falls back to the current leverage only when no history exists or ``state.json`` is newer than ``ticks.parquet``.
    """
    vals: list[float] = []
    max_tick_ms = 0
    df = _read_parquet_cached(ticks_path, parquet_cache)
    if df is not None and not df.empty:
        work_df = df
        if "nav_guard_triggered" in work_df.columns:
            ng = work_df["nav_guard_triggered"].map(lambda v: bool(v) if pd.notna(v) else False)
            if (~ng).any():
                work_df = work_df[~ng]
        ts_col = next((c for c in ("ts_ms", "tick_ms", "tick_hour_ms") if c in work_df.columns), None)
        ts = pd.to_numeric(work_df[ts_col], errors="coerce") if (ts_col is not None and not work_df.empty) else None
        if ts is not None and ts.notna().any():
            max_tick_ms = int(ts.max())
            ref_ms = int(now_ms) if now_ms is not None else max_tick_ms
            mask = ts >= ref_ms - int(window_days * 86_400_000)
            if "gross_leverage" in work_df.columns:
                lev = pd.to_numeric(work_df.loc[mask, "gross_leverage"], errors="coerce")
                if {"gross_notional_usd", "equity_usd"} <= set(work_df.columns) and lev.isna().any():
                    ntl = pd.to_numeric(work_df.loc[mask, "gross_notional_usd"], errors="coerce")
                    eq = pd.to_numeric(work_df.loc[mask, "equity_usd"], errors="coerce")
                    lev = lev.fillna(ntl / eq.where(eq > 0))
            elif {"gross_hl", "gross_cex"} <= set(work_df.columns):  # metamodel paper_tracker ledger
                lev = pd.to_numeric(work_df.loc[mask, "gross_hl"], errors="coerce") + pd.to_numeric(
                    work_df.loc[mask, "gross_cex"], errors="coerce"
                )
            elif {"gross_notional_usd", "equity_usd"} <= set(work_df.columns):
                ntl = pd.to_numeric(work_df.loc[mask, "gross_notional_usd"], errors="coerce")
                eq = pd.to_numeric(work_df.loc[mask, "equity_usd"], errors="coerce")
                lev = ntl / eq.where(eq > 0)
            else:
                lev = pd.Series(dtype=float)
            vals = [float(x) for x in lev.dropna().tolist() if math.isfinite(float(x))]
    if not vals or (state_ts_ms > max_tick_ms > 0):
        vals.append(float(current_leverage))
    return round(sum(vals) / len(vals), 3), round(max(vals), 3)


def _cross_dex_pair_gross(pos: dict[str, Any]) -> float:
    hl_n = _f(pos.get("hl_notional_usd"))
    oth_n = _f(pos.get("other_notional_usd"))
    if (
        pos.get("hl_notional_usd") is not None
        and pos.get("other_notional_usd") is not None
        and hl_n > 0.0
        and oth_n > 0.0
    ):
        return hl_n + oth_n
    return 2.0 * _f(pos.get("leg_notional_usd"))


def _hip3_pair_gross(pos: dict[str, Any]) -> float:
    s_n = _f(pos.get("short_notional_usd"))
    l_n = _f(pos.get("long_notional_usd"))
    if (
        pos.get("short_notional_usd") is not None
        and pos.get("long_notional_usd") is not None
        and s_n > 0.0
        and l_n > 0.0
    ):
        return s_n + l_n
    return 2.0 * _f(pos.get("leg_notional_usd"))


def _cross_dex_hl_sign(pos: dict[str, Any]) -> float:
    raw = pos.get("hl_sign")
    if raw is not None:
        s = _f(raw)
        if s != 0.0:
            return 1.0 if s > 0 else -1.0
    direction = str(pos.get("direction") or "").lower()
    if "short hl" in direction:
        return -1.0
    return 1.0


def build_consolidated_risk_exposure(
    data_root: Path,
    *,
    now_ms: int | None = None,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Build Neutral-style consolidated Live Risk & Exposure telemetry across all active desk engines."""
    ap = _read_json(data_root / "hl_autopilot" / "state.json")
    sp = _read_json(data_root / "hl_spot_perp_paper" / "state.json")
    cd = _read_json(data_root / "hl_cross_dex_paper" / "state.json")
    h3 = _read_json(data_root / "hl_hip3_paper" / "state.json")
    mm = _read_json(data_root / "hl_metamodel" / "state.json")
    has_ap_alloc = bool(ap and ap.get("sleeve_allocations_usd"))

    def _state_ts(s: dict[str, Any] | None) -> int:
        if not isinstance(s, dict):
            return 0
        return int(_f(s.get("last_tick_ms") or s.get("last_tick_hour_ms") or s.get("last_hour_ms") or s.get("ts_ms")))

    desk_state_ms = max((_state_ts(s) for s in (ap, sp, cd, h3, mm)), default=0)
    eff_now_ms: int | None = now_ms if now_ms is not None else (desk_state_ms if desk_state_ms > 0 else int(time.time() * 1000))

    venue_usd: dict[str, float] = {}
    tier_usd: dict[str, float] = {}
    leverage_rows: list[dict[str, Any]] = []
    total_nav_guard_triggers = 0

    ap_has_venues = False
    ap_has_tiers = False
    if ap:
        rt = ap.get("risk_telemetry") or {}
        total_nav_guard_triggers += int(ap.get("nav_guard_triggers", 0) or 0)
        leverage_rows.append(
            {
                "id": "autopilot",
                "strategy": STRATEGY_NAMES["autopilot"],
                "current_leverage": _f(rt.get("gross_leverage")),
                "leverage_30d_avg": _f(rt.get("leverage_30d_avg")),
                "leverage_30d_max": _f(rt.get("leverage_30d_max")),
                "net_exposure_pct": _f(rt.get("net_directional_exposure_pct")),
                "nav_guard_triggers": int(ap.get("nav_guard_triggers", 0) or 0),
            }
        )
        if not has_ap_alloc:
            for v, amt in (rt.get("venue_breakdown_usd") or {}).items():
                vkey = canonical_venue(str(v))
                venue_usd[vkey] = round(venue_usd.get(vkey, 0.0) + _f(amt), 2)
                if _f(amt) > 0:
                    ap_has_venues = True
            for t, amt in (rt.get("asset_tier_breakdown_usd") or {}).items():
                tkey = canonical_tier(str(t))
                tier_usd[tkey] = round(tier_usd.get(tkey, 0.0) + _f(amt), 2)
                if _f(amt) > 0:
                    ap_has_tiers = True

    include_sleeve_venues = (not has_ap_alloc) and (not ap_has_venues)
    include_sleeve_tiers = (not has_ap_alloc) and (not ap_has_tiers)

    if sp:
        rt = sp.get("risk_telemetry") or {}
        total_nav_guard_triggers += int(sp.get("nav_guard_triggers", 0) or 0)
        leverage_rows.append(
            {
                "id": "spot_perp",
                "strategy": STRATEGY_NAMES["spot_perp"],
                "current_leverage": _f(rt.get("gross_leverage")),
                "leverage_30d_avg": _f(rt.get("leverage_30d_avg")),
                "leverage_30d_max": _f(rt.get("leverage_30d_max")),
                "net_exposure_pct": _f(rt.get("net_delta_pct")),
                "nav_guard_triggers": int(sp.get("nav_guard_triggers", 0) or 0),
            }
        )
        if include_sleeve_tiers:
            for t, amt in (rt.get("asset_tier_breakdown_usd") or {}).items():
                key = canonical_tier(str(t))
                tier_usd[key] = round(tier_usd.get(key, 0.0) + _f(amt), 2)
        if include_sleeve_venues:
            for v, amt in (rt.get("venue_breakdown_usd") or {}).items():
                vkey = canonical_venue(str(v))
                venue_usd[vkey] = round(venue_usd.get(vkey, 0.0) + _f(amt), 2)

    if cd:
        cd_nav_guards = int(cd.get("nav_guard_triggers", 0) or 0)
        total_nav_guard_triggers += cd_nav_guards
        cd_pos = cd.get("positions") or {}
        cd_eq = max(_f(cd.get("equity_usd"), 50_000.0), 1.0)
        cd_gross = sum(_cross_dex_pair_gross(p) for p in cd_pos.values() if isinstance(p, dict))
        lev = round(cd_gross / cd_eq, 3)
        cd_avg, cd_max = _leverage_history_stats(
            data_root / "hl_cross_dex_paper" / "ticks.parquet",
            lev,
            now_ms=eff_now_ms,
            state_ts_ms=_state_ts(cd),
            parquet_cache=parquet_cache,
        )
        cd_net_usd = sum(
            _cross_dex_hl_sign(p) * _f(p.get("hl_notional_usd"))
            - _cross_dex_hl_sign(p) * _f(p.get("other_notional_usd"))
            for p in cd_pos.values()
            if isinstance(p, dict)
            and p.get("hl_notional_usd") is not None
            and p.get("other_notional_usd") is not None
        )
        cd_net_pct = _clean_zero(round(cd_net_usd / cd_eq * 100.0, 3))
        leverage_rows.append(
            {
                "id": "cross_dex",
                "strategy": STRATEGY_NAMES["cross_dex"],
                "current_leverage": lev,
                "leverage_30d_avg": cd_avg,
                "leverage_30d_max": cd_max,
                "net_exposure_pct": cd_net_pct,
                "nav_guard_triggers": cd_nav_guards,
            }
        )
        if include_sleeve_venues or include_sleeve_tiers:
            locked_cd = sum(
                _f(p.get("margin_locked_usd"))
                if p.get("margin_locked_usd") is not None
                else (2.0 * _f(p.get("leg_notional_usd"))) / max(_f(p.get("per_leg_leverage"), 2.0), 1.0)
                for p in cd_pos.values()
                if isinstance(p, dict)
            )
            cd_deployed = min(cd_eq, max(0.0, locked_cd))
            if cd_deployed > 0:
                if include_sleeve_venues:
                    venue_usd["HL x Lighter/Extended"] = round(venue_usd.get("HL x Lighter/Extended", 0.0) + cd_deployed, 2)
                if include_sleeve_tiers:
                    lbl = _SLEEVE_TIER_LABEL["cross_dex_paper"]
                    tier_usd[lbl] = round(tier_usd.get(lbl, 0.0) + cd_deployed, 2)
            cd_cash = max(0.0, cd_eq - cd_deployed)
            if cd_cash > 0:
                if include_sleeve_venues:
                    venue_usd[TIER_CASH] = round(venue_usd.get(TIER_CASH, 0.0) + cd_cash, 2)
                if include_sleeve_tiers:
                    tier_usd[TIER_CASH] = round(tier_usd.get(TIER_CASH, 0.0) + cd_cash, 2)

    if h3:
        h3_nav_guards = int(h3.get("nav_guard_triggers", 0) or 0)
        total_nav_guard_triggers += h3_nav_guards
        h3_pos = h3.get("positions") or {}
        h3_eq = max(_f(h3.get("equity_usd"), 50_000.0), 1.0)
        h3_gross = sum(_hip3_pair_gross(p) for p in h3_pos.values() if isinstance(p, dict))
        lev = round(h3_gross / h3_eq, 3)
        h3_avg, h3_max = _leverage_history_stats(
            data_root / "hl_hip3_paper" / "ticks.parquet",
            lev,
            now_ms=eff_now_ms,
            state_ts_ms=_state_ts(h3),
            parquet_cache=parquet_cache,
        )
        h3_net_usd = sum(
            _f(p.get("long_notional_usd")) - _f(p.get("short_notional_usd"))
            for p in h3_pos.values()
            if isinstance(p, dict)
            and (p.get("long_notional_usd") is not None or p.get("short_notional_usd") is not None)
        )
        h3_net_pct = _clean_zero(round(h3_net_usd / h3_eq * 100.0, 3))
        leverage_rows.append(
            {
                "id": "hip3_paper",
                "strategy": STRATEGY_NAMES["hip3_paper"],
                "current_leverage": lev,
                "leverage_30d_avg": h3_avg,
                "leverage_30d_max": h3_max,
                "net_exposure_pct": h3_net_pct,
                "nav_guard_triggers": h3_nav_guards,
            }
        )
        eq_deployed = min(h3_eq, max(0.0, sum(_f(p.get("margin_locked_usd")) for p in h3_pos.values() if isinstance(p, dict))))
        if include_sleeve_venues or include_sleeve_tiers:
            if eq_deployed > 0:
                if include_sleeve_tiers:
                    tier_usd["US Equities / HIP-3 Builders"] = round(tier_usd.get("US Equities / HIP-3 Builders", 0.0) + eq_deployed, 2)
                if include_sleeve_venues:
                    venue_usd["HIP-3 Builders"] = round(venue_usd.get("HIP-3 Builders", 0.0) + eq_deployed, 2)
            h3_cash = max(0.0, h3_eq - eq_deployed)
            if h3_cash > 0:
                if include_sleeve_tiers:
                    tier_usd[TIER_CASH] = round(tier_usd.get(TIER_CASH, 0.0) + h3_cash, 2)
                if include_sleeve_venues:
                    venue_usd[TIER_CASH] = round(venue_usd.get(TIER_CASH, 0.0) + h3_cash, 2)

    if mm:
        mm_nav_guards = int(mm.get("nav_guard_triggers", 0) or 0)
        total_nav_guard_triggers += mm_nav_guards
        mm_pos = mm.get("positions") or {}
        mm_eq = max(_f(mm.get("equity_usd"), 100_000.0), 1.0)
        mm_lev = round(sum(metamodel_position_gross(p) for p in mm_pos.values() if isinstance(p, dict)), 3)
        mm_net = sum(_f(p.get("hl_weight")) + _f(p.get("cex_weight")) for p in mm_pos.values() if isinstance(p, dict))
        mm_avg, mm_max = _leverage_history_stats(
            data_root / "hl_metamodel" / "ticks.parquet",
            mm_lev,
            now_ms=eff_now_ms,
            state_ts_ms=_state_ts(mm),
            parquet_cache=parquet_cache,
        )
        leverage_rows.append(
            {
                "id": "metamodel",
                "strategy": STRATEGY_NAMES["metamodel"],
                "current_leverage": mm_lev,
                "leverage_30d_avg": mm_avg,
                "leverage_30d_max": mm_max,
                "net_exposure_pct": round(mm_net * 100.0, 3),
                "nav_guard_triggers": mm_nav_guards,
            }
        )
        if include_sleeve_venues or include_sleeve_tiers:
            mm_deployed = mm_eq * min(1.0, max(0.0, mm_lev / 2.0))
            if mm_deployed > 0:
                if include_sleeve_venues:
                    venue_usd["HL x CEX"] = round(venue_usd.get("HL x CEX", 0.0) + mm_deployed, 2)
                if include_sleeve_tiers:
                    lbl = _SLEEVE_TIER_LABEL["metamodel_paper"]
                    tier_usd[lbl] = round(tier_usd.get(lbl, 0.0) + mm_deployed, 2)
            mm_cash = max(0.0, mm_eq - mm_deployed)
            if mm_cash > 0:
                if include_sleeve_venues:
                    venue_usd[TIER_CASH] = round(venue_usd.get(TIER_CASH, 0.0) + mm_cash, 2)
                if include_sleeve_tiers:
                    tier_usd[TIER_CASH] = round(tier_usd.get(TIER_CASH, 0.0) + mm_cash, 2)

    tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json")
    tn_attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json")
    if tn_risk or tn_attr:
        tn_lev = _f((tn_risk or {}).get("gross_leverage"))
        if tn_lev <= 0.0 and tn_attr:
            tn_eq_a = max(_f(tn_attr.get("equity_usd")), 1.0)
            tn_ntl_a = sum(abs(_f(c.get("position_usd"))) for c in (tn_attr.get("per_coin") or []) if isinstance(c, dict))
            tn_lev = round(tn_ntl_a / tn_eq_a, 3)
        else:
            tn_lev = round(tn_lev, 3)
        tn_hist_levs: list[float] = []
        tn_audit_path = data_root / "hl_testnet_audit.jsonl"
        if tn_audit_path.is_file():
            cutoff_30d = (eff_now_ms or int(time.time() * 1000)) - 30 * 86_400_000
            try:
                for line in tn_audit_path.read_text(encoding="utf-8").splitlines():
                    s_ln = line.strip()
                    if not s_ln:
                        continue
                    try:
                        rec = json.loads(s_ln)
                    except ValueError:
                        continue
                    if not isinstance(rec, dict) or is_dry_run_audit_rec(rec):
                        continue
                    ts_r = int(_f(rec.get("ts_ms")))
                    eq_r = _f(rec.get("equity_usd"))
                    ntl_r = _f(rec.get("total_notional_usd")) + _f(rec.get("orphan_notional_usd"))
                    if ts_r >= cutoff_30d and eq_r > 0.0 and ntl_r >= 0.0:
                        tn_hist_levs.append(ntl_r / eq_r)
            except OSError:
                pass
        tn_hist_levs.append(tn_lev)
        tn_lev_avg = round(sum(tn_hist_levs) / len(tn_hist_levs), 3)
        tn_lev_max = round(max(tn_hist_levs), 3)
        tn_net_pct = 0.0
        if tn_risk and _f(tn_risk.get("equity_usd")) > 0:
            tn_signed_usd = sum(
                _f(c.get("notional_usd")) for c in (tn_risk.get("per_coin") or []) if isinstance(c, dict)
            )
            tn_net_pct = _clean_zero(round(tn_signed_usd / _f(tn_risk["equity_usd"]) * 100.0, 3))
        leverage_rows.append(
            {
                "id": "testnet_alo_live",
                "strategy": STRATEGY_NAMES["testnet_alo_live"],
                "current_leverage": tn_lev,
                "leverage_30d_avg": tn_lev_avg,
                "leverage_30d_max": tn_lev_max,
                "net_exposure_pct": tn_net_pct,
                "nav_guard_triggers": 0,
            }
        )

    cxd = _read_json(data_root / "hl_cex_dex_paper" / "state.json")
    if cxd:
        cxd_nav_guards = int(cxd.get("nav_guard_triggers", 0) or 0)
        total_nav_guard_triggers += cxd_nav_guards
        cxd_pos = cxd.get("positions") or {}
        cxd_eq = max(_f(cxd.get("equity_usd"), 100_000.0), 1.0)
        cxd_gross = sum(
            _f(p.get("hl_notional_usd"), _f(p.get("leg_notional_usd")))
            + _f(p.get("cex_notional_usd"), _f(p.get("leg_notional_usd")))
            for p in cxd_pos.values()
            if isinstance(p, dict)
        )
        cxd_lev = round(cxd_gross / cxd_eq, 3)
        cxd_avg, cxd_max = _leverage_history_stats(
            data_root / "hl_cex_dex_paper" / "ticks.parquet",
            cxd_lev,
            now_ms=eff_now_ms,
            state_ts_ms=_state_ts(cxd),
            parquet_cache=parquet_cache,
        )
        cxd_net_usd = sum(
            _f(p.get("hl_sign"), -1.0)
            * (
                _f(p.get("hl_notional_usd"), _f(p.get("leg_notional_usd")))
                - _f(p.get("cex_notional_usd"), _f(p.get("leg_notional_usd")))
            )
            for p in cxd_pos.values()
            if isinstance(p, dict)
        )
        leverage_rows.append(
            {
                "id": "cex_dex_paper",
                "strategy": STRATEGY_NAMES["cex_dex_paper"],
                "current_leverage": cxd_lev,
                "leverage_30d_avg": cxd_avg,
                "leverage_30d_max": cxd_max,
                "net_exposure_pct": _clean_zero(round(cxd_net_usd / cxd_eq * 100.0, 3)),
                "nav_guard_triggers": cxd_nav_guards,
            }
        )

    sa = _read_json(data_root / "hl_stat_arb_paper" / "state.json")
    if sa:
        sa_nav_guards = int(sa.get("nav_guard_triggers", 0) or 0)
        total_nav_guard_triggers += sa_nav_guards
        sa_pos = sa.get("positions") or {}
        sa_eq = max(_f(sa.get("equity_usd"), 100_000.0), 1.0)
        sa_gross = sum(
            abs(_f(p.get("notional_a_usd"))) + abs(_f(p.get("notional_b_usd")))
            for p in sa_pos.values()
            if isinstance(p, dict)
        )
        sa_lev = round(sa_gross / sa_eq, 3)
        sa_avg, sa_max = _leverage_history_stats(
            data_root / "hl_stat_arb_paper" / "ticks.parquet",
            sa_lev,
            now_ms=eff_now_ms,
            state_ts_ms=_state_ts(sa),
            parquet_cache=parquet_cache,
        )
        sa_net_usd = sum(
            _f(p.get("sign_a"), 1.0) * (abs(_f(p.get("notional_a_usd"))) - abs(_f(p.get("notional_b_usd"))))
            for p in sa_pos.values()
            if isinstance(p, dict)
        )
        leverage_rows.append(
            {
                "id": "stat_arb_paper",
                "strategy": STRATEGY_NAMES["stat_arb_paper"],
                "current_leverage": sa_lev,
                "leverage_30d_avg": sa_avg,
                "leverage_30d_max": sa_max,
                "net_exposure_pct": _clean_zero(round(sa_net_usd / sa_eq * 100.0, 3)),
                "nav_guard_triggers": sa_nav_guards,
            }
        )

    for xs_sid, xs_folder in (
        ("xsec_alpha_paper", "hl_xsec_alpha_paper"),
        ("xs_funding_shock_paper", "hl_xs_funding_shock_paper"),
        ("xs_session_vol_paper", "hl_xs_session_vol_paper"),
        ("xs_clv_pressure_paper", "hl_xs_clv_pressure_paper"),
        ("xs_funding_vr_paper", "hl_xs_funding_vr_paper"),
        ("listing_short_paper", "hl_listing_short_paper"),
        ("promoted_alpha_pool_paper", "hl_promoted_alpha_pool_paper"),
    ):
        xs_st = _read_json(data_root / xs_folder / "state.json")
        if xs_st:
            xs_nav_guards = int(xs_st.get("nav_guard_triggers", 0) or 0)
            total_nav_guard_triggers += xs_nav_guards
            xs_eq = max(_f(xs_st.get("equity_usd"), 50_000.0), 1.0)
            xs_pos = xs_st.get("positions") if isinstance(xs_st.get("positions"), dict) else {}
            xs_gross = _f(
                xs_st.get("gross_notional_usd"),
                sum(abs(_f(p.get("notional_usd"))) for p in xs_pos.values() if isinstance(p, dict)),
            )
            xs_lev = round(xs_gross / xs_eq, 3)
            xs_avg, xs_max = _leverage_history_stats(
                data_root / xs_folder / "ticks.parquet",
                xs_lev,
                now_ms=eff_now_ms,
                state_ts_ms=_state_ts(xs_st),
                parquet_cache=parquet_cache,
            )
            if xs_sid == "listing_short_paper":
                pos_net_fallback = sum(
                    _f(p.get("btc_size")) * (_f(p.get("last_btc_px")) or _f(p.get("btc_entry_px")))
                    - _f(p.get("size")) * (_f(p.get("last_mark_px")) or _f(p.get("entry_px")))
                    for p in xs_pos.values()
                    if isinstance(p, dict)
                )
            else:
                pos_net_fallback = sum(_f(p.get("signed_notional_usd")) for p in xs_pos.values() if isinstance(p, dict))
            xs_net_usd = _f(xs_st.get("net_dollar_exposure_usd"), pos_net_fallback)
            xs_net_pct = (
                _f(xs_st.get("net_delta_pct"))
                if xs_st.get("net_delta_pct") is not None
                else (xs_net_usd / xs_eq * 100.0)
            )
            leverage_rows.append(
                {
                    "id": xs_sid,
                    "strategy": STRATEGY_NAMES[xs_sid],
                    "current_leverage": xs_lev,
                    "leverage_30d_avg": xs_avg,
                    "leverage_30d_max": xs_max,
                    "net_exposure_pct": _clean_zero(round(xs_net_pct, 3)),
                    "nav_guard_triggers": xs_nav_guards,
                }
            )

    # Asset-tier concentration must describe the SAME portfolio as venue concentration. When the
    # Autopilot master vault exists, both are derived from its sleeve allocations (look-through into
    # each sleeve's own deployed vs idle cash mix, scaled to the USD the Autopilot allocates to it).
    if ap and ap.get("sleeve_allocations_usd"):
        boros_st = _read_json(data_root / "hl_boros_paper" / "state.json")
        micro_alpha_st = _read_json(data_root / "hl_micro_alpha_paper" / "state.json")
        xsec_alpha_st = _read_json(data_root / "hl_xsec_alpha_paper" / "state.json")
        xs_funding_shock_st = _read_json(data_root / "hl_xs_funding_shock_paper" / "state.json")
        xs_session_vol_st = _read_json(data_root / "hl_xs_session_vol_paper" / "state.json")
        xs_clv_pressure_st = _read_json(data_root / "hl_xs_clv_pressure_paper" / "state.json")
        xs_funding_vr_st = _read_json(data_root / "hl_xs_funding_vr_paper" / "state.json")
        tier_usd = _autopilot_look_through_tiers(
            ap,
            sp,
            h3,
            cd,
            mm,
            sa=sa,
            cxd=cxd,
            boros=boros_st,
            micro_alpha=micro_alpha_st,
            xsec_alpha=xsec_alpha_st,
            xs_funding_shock=xs_funding_shock_st,
            xs_session_vol=xs_session_vol_st,
            xs_clv_pressure=xs_clv_pressure_st,
            xs_funding_vr=xs_funding_vr_st,
        )
        venue_usd = _autopilot_look_through_venues(
            ap,
            sp,
            h3,
            cd,
            mm,
            cxd=cxd,
            sa=sa,
            boros=boros_st,
            micro_alpha=micro_alpha_st,
            xsec_alpha=xsec_alpha_st,
            xs_funding_shock=xs_funding_shock_st,
            xs_session_vol=xs_session_vol_st,
            xs_clv_pressure=xs_clv_pressure_st,
            xs_funding_vr=xs_funding_vr_st,
        )

    def _to_pct_rows(raw_map: dict[str, float]) -> list[dict[str, Any]]:
        tot = sum(v for v in raw_map.values() if v > 0)
        if tot <= 0:
            return []
        rows = [
            {"label": k, "usd": round(v, 2), "share_pct": round(v / tot * 100.0, 2)}
            for k, v in raw_map.items()
            if v > 0
        ]
        rows.sort(key=lambda r: -r["usd"])
        return rows

    return {
        "leverage_by_strategy": leverage_rows,
        "venue_concentration": _to_pct_rows(venue_usd),
        "asset_tier_concentration": _to_pct_rows(tier_usd),
        "total_nav_guard_triggers": total_nav_guard_triggers,
    }


def _with_inception_anchor(
    dates: list[str], gross: list[float], net: list[float] | None
) -> tuple[list[str], list[float], list[float] | None]:
    """Prepend the inception share 1.0 that max-DD / returns are measured from.

    The first stored tick already includes entry costs, so without the anchor the drawn curve
    starts below 1.0 while ``max_dd_gross_pct`` is measured from 1.0. Uses the same 4h (intraday)
    or 1d (daily) pre-first-tick timestamp as :func:`simulate_net_series_from_inception`.
    """
    if not dates or not gross or (abs(float(gross[0]) - 1.0) < 1e-12 and (not net or abs(float(net[0]) - 1.0) < 1e-12)):
        return dates, gross, net
    first = str(dates[0])
    anchor_date = _inception_anchor_date_str(first)
    if anchor_date == first:
        return dates, gross, net
    net_out = [1.0, *net] if net else net
    return [anchor_date, *dates], [1.0, *gross], net_out


def is_dry_run_audit_rec(rec: dict[str, Any]) -> bool:
    """Detect both modern ``mode == 'dry_run'`` and legacy top-level-modeless dry-run audit records."""
    mode = str(rec.get("mode") or "").strip()
    if mode == "dry_run":
        return True
    if not mode:
        orders = rec.get("orders")
        if isinstance(orders, list) and orders and all(isinstance(o, dict) and o.get("mode") == "dry_run" for o in orders):
            return True
        levs = rec.get("leverage_updates")
        if isinstance(levs, list) and levs and all(isinstance(o, dict) and o.get("mode") == "dry_run" for o in levs):
            return True
    return False


def _load_testnet_live_series(
    data_root: Path,
) -> tuple[list[str], list[float], list[str], list[float], float | None, float, float]:
    """Load Live Testnet ALO share series + persisted all-time & current drawdowns from local Testnet artifacts."""
    audit_path = data_root / "hl_testnet_audit.jsonl"
    risk = _read_json(data_root / "hl_testnet_risk" / "latest.json")
    attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json")
    hwm_doc = _read_json(data_root / "hl_testnet_hwm.json")
    dd_doc = _read_json(data_root / "hl_testnet_drawdown.json")
    if not audit_path.is_file() and risk is None and attr is None:
        return [], [], [], [], None, 0.0, 0.0

    dep_cap = 0.0
    if attr is not None:
        dep_cap = max(dep_cap, _f(attr.get("deposited_capital_usd")))
    if risk is not None:
        dep_cap = max(dep_cap, _f(risk.get("capital_base_usd")))
    if hwm_doc is not None:
        dep_cap = max(
            dep_cap,
            _f(hwm_doc.get("capital_base_usd")),
            _f(hwm_doc.get("initial_capital_usd")),
            _f(hwm_doc.get("net_external_flow_usd")),
        )

    pts: list[tuple[int, float, float | None]] = []
    if audit_path.is_file():
        try:
            for line in audit_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(rec, dict) or is_dry_run_audit_rec(rec):
                    continue
                t_ms = int(_f(rec.get("ts_ms")))
                eq = _f(rec.get("equity_usd"))
                rec_base = _f(rec.get("capital_base_usd"))
                if dep_cap <= 0.0 and rec_base > 0.0:
                    dep_cap = rec_base
                if t_ms > 0 and eq > 0.0:
                    pts.append((t_ms, eq, rec_base if rec_base > 0.0 else None))
        except OSError:
            pass

    if dep_cap <= 0.0 and isinstance(attr, dict) and _f(attr.get("equity_usd")) > 0.0 and attr.get("net_attributed_pnl_usd") is not None:
        dep_cap = max(1.0, _f(attr.get("equity_usd")) - _f(attr.get("net_attributed_pnl_usd")))

    attr_obs_ms = int(_f((attr or {}).get("observed_at_ms"))) if isinstance(attr, dict) else 0
    for snap, is_attr in ((attr, True), (risk, False)):
        if not isinstance(snap, dict):
            continue
        t_ms = int(_f(snap.get("observed_at_ms")))
        if t_ms <= 0:
            dt_obs = _to_utc_dt(str(snap.get("observed_at_utc") or ""))
            t_ms = int(dt_obs.timestamp() * 1000) if dt_obs is not None else 0
        eq = _f(snap.get("equity_usd"))
        flow_opt: float | None = None
        if is_attr:
            if snap.get("net_external_flow_usd") is not None:
                flow_opt = _f(snap.get("net_external_flow_usd"))
            elif _f(snap.get("deposited_capital_usd")) > 0.0:
                flow_opt = _f(snap.get("deposited_capital_usd"))
        else:
            if isinstance(attr, dict) and attr.get("net_external_flow_usd") is not None and (attr_obs_ms <= 0 or t_ms >= attr_obs_ms):
                flow_opt = _f(attr.get("net_external_flow_usd"))
            elif _f(snap.get("capital_base_usd")) > 0.0:
                flow_opt = _f(snap.get("capital_base_usd"))
            elif isinstance(hwm_doc, dict) and hwm_doc.get("net_external_flow_usd") is not None:
                flow_opt = _f(hwm_doc.get("net_external_flow_usd"))
        if t_ms > 0 and eq > 0.0:
            pts.append((t_ms, eq, flow_opt))

    if not pts:
        return [], [], [], [], None, 0.0, 0.0

    pts.sort(key=lambda x: x[0])
    base_cap = dep_cap if dep_cap > 0.0 else pts[0][1]
    intra_dates = [
        datetime.fromtimestamp(t / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") for t, _, _ in pts
    ]
    intra_shares = [
        max(0.0, round(1.0 + (eq - (fl if fl is not None else base_cap)) / base_cap, 6))
        for _, eq, fl in pts
    ]
    cur_eq = pts[-1][1]

    by_day: dict[str, float] = {}
    for (t, _, _), sp in zip(pts, intra_shares, strict=False):
        day_s = datetime.fromtimestamp(t / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        by_day[day_s] = sp
    if len(by_day) >= 2:
        daily_dates = sorted(by_day.keys())
        daily_shares = [by_day[k] for k in daily_dates]
    else:
        daily_dates = list(intra_dates)
        daily_shares = list(intra_shares)

    persisted_max_dd = max(
        _f((risk or {}).get("max_drawdown_pct")),
        _f((dd_doc or {}).get("max_drawdown_pct")),
        0.0,
    )
    peak_eq = max(_f((risk or {}).get("peak_equity_usd")), _f((dd_doc or {}).get("peak_equity_usd")), 0.0)
    persisted_cur_dd = _f((risk or {}).get("drawdown_from_peak_pct"))
    if persisted_cur_dd <= 0.0 and peak_eq > cur_eq > 0.0 and pts[-1][2] in (None, base_cap):
        persisted_cur_dd = (peak_eq - cur_eq) / peak_eq * 100.0
    return (
        daily_dates,
        daily_shares,
        intra_dates,
        intra_shares,
        cur_eq,
        round(persisted_max_dd, 2),
        round(max(0.0, persisted_cur_dd), 2),
    )


def _clamp_0_100(val: float) -> float:
    return round(max(0.0, min(100.0, val)), 1)


def _linear_score(val: float, low: float, high: float, *, invert: bool = False) -> float:
    if high == low:
        return 50.0
    frac = (val - low) / (high - low)
    frac = max(0.0, min(1.0, frac))
    if invert:
        frac = 1.0 - frac
    return round(frac * 100.0, 1)


def _estimate_strategy_capacity(
    data_root: Path,
    strategy_id: str,
    allocated_usd: float,
    *,
    deployed_notional_usd: float | None = None,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
    child_caps: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Estimate realistic L2-executable capacity ($) without exceeding <=5-6 bps slippage."""
    cap_usd: float | None = None
    note = ""
    if strategy_id == "spot_perp":
        snap = _read_json(data_root / "hl_spot_perp_paper" / "snapshot.json") or _read_json(
            data_root / "hl_spot_perp_arb" / "snapshot.json"
        )
        opps = (snap or {}).get("opportunities") if isinstance(snap, dict) else None
        if isinstance(opps, list) and opps:
            total = 0.0
            for o in opps:
                if not isinstance(o, dict) or not o.get("eligible"):
                    continue
                min_vol = min(_f(o.get("spot_day_vol_usd")), _f(o.get("perp_day_vol_usd")))
                slip = _f(o.get("entry_l2_slip_bps"), 5.0)
                slip_scale = 1.0 if slip <= 5.0 else max(0.25, 5.0 / max(slip, 1.0))
                total += min(250_000.0, max(10_000.0, 0.02 * min_vol * slip_scale))
            if total > 0.0:
                cap_usd = round(total, 2)
                note = "2% min(spot,perp) vol & <=5 bps L2 slip"
        if cap_usd is None:
            cap_usd = 250_000.0
            note = "Default HyperCore Spot+Perp cap"
    elif strategy_id == "cross_dex":
        df = _read_parquet_cached(data_root / "hl_cross_dex_v2" / "opportunities.parquet", parquet_cache)
        if df is not None and not df.empty:
            total = 0.0
            pairs = 0
            for _, r in df.iterrows():
                slip10 = _f(r.get("l2_slip_10k_bps"), 99.0)
                if slip10 > 5.0:
                    continue
                pairs += 1
                slip50 = _f(r.get("l2_slip_50k_bps"), 99.0)
                total += 50_000.0 if (bool(r.get("depth_50k_ok")) and slip50 <= 5.0) else 10_000.0
                if pairs >= 10:
                    break
            if total > 0.0:
                cap_usd = round(total, 2)
                note = "HL x Lighter/Extended L2 <=5 bps"
        if cap_usd is None:
            cap_usd = 150_000.0
            note = "Default Cross-DEX L2 cap"
    elif strategy_id == "cex_dex_paper":
        snap = _read_json(data_root / "hl_cex_dex_paper" / "snapshot.json")
        cands = (snap or {}).get("candidates") if isinstance(snap, dict) else None
        if isinstance(cands, list) and cands:
            by_venue: dict[str, float] = {}
            seen_coins: set[str] = set()
            pairs = 0
            for c in cands:
                if not isinstance(c, dict) or _f(c.get("spread_apr_pct")) <= 0.0:
                    continue
                coin = str(c.get("coin") or "")
                venue = str(c.get("cex_venue") or "").lower()
                if not coin or not venue or coin in seen_coins:
                    continue
                min_vol = min(_f(c.get("hl_vol_usd")), _f(c.get("cex_vol_usd")))
                if min_vol <= 0.0:
                    continue
                pair_cap = min(250_000.0, max(25_000.0, 0.015 * min_vol))
                by_venue[venue] = by_venue.get(venue, 0.0) + pair_cap
                seen_coins.add(coin)
                pairs += 1
                if pairs >= 8:
                    break
            if by_venue:
                raw_sum = sum(by_venue.values())
                # Enforce <=25% single-CEX concentration across the sleeve's capacity
                max_venue = max(by_venue.values())
                eff_total = min(raw_sum, 4.0 * min(v for v in by_venue.values()) if len(by_venue) >= 2 else max_venue)
                cap_usd = round(max(25_000.0, eff_total), 2)
                note = "HL x OKX/Bybit/Binance L2 (<=25%/CEX)"
        if cap_usd is None:
            cap_usd = 250_000.0
            note = "Default CEX x DEX multi-venue cap"
    elif strategy_id == "stat_arb_paper":
        cap_usd = 150_000.0
        note = "HyperCore Pairs Stat-Arb L2 cap"
    elif strategy_id == "hip3_paper":
        snap = _read_json(data_root / "hl_hip3_arb" / "snapshot.json")
        opps = ((snap or {}).get("cross_builder_opps") or (snap or {}).get("opportunities")) if isinstance(snap, dict) else None
        if isinstance(opps, list) and opps:
            total = 0.0
            pairs = 0
            for o in opps:
                if not isinstance(o, dict) or o.get("oracle_risk_warning"):
                    continue
                slip5 = _f(o.get("l2_slip_5k_bps"), 99.0)
                if slip5 <= 6.0:
                    pairs += 1
                    total += 25_000.0
                if pairs >= 8:
                    break
            if total > 0.0:
                cap_usd = round(total, 2)
                note = "Clean HIP-3 pairs (<=6 bps L2 slip)"
        if cap_usd is None:
            cap_usd = 100_000.0
            note = "Default HIP-3 split-margin cap"
    elif strategy_id == "metamodel":
        cap_usd = 100_000.0
        note = "Observation-only shadow cap"
    elif strategy_id == "testnet_alo_live":
        cap_usd = 50_000.0
        note = "Testnet ALO thin-book cap"
    elif strategy_id == "autopilot":
        # Sum of child sleeve capacities + $2M reserve capacity (morpho/HLP)
        child_sum = sum(v for v in (child_caps or {}).values() if v > 0.0)
        cap_usd = round(child_sum + 2_000_000.0, 2) if child_sum > 0.0 else 1_000_000.0
        note = "Child sleeves L2 + Tier-0/HLP reserve"
    else:
        cap_usd = 100_000.0
        note = "Standard sleeve cap"

    util_pct = round(min(999.9, max(0.0, allocated_usd / cap_usd * 100.0)), 1) if cap_usd > 0 else 0.0
    dep_usd = round(max(0.0, float(deployed_notional_usd or 0.0)), 2)
    dep_util_pct = round(min(999.9, max(0.0, dep_usd / cap_usd * 100.0)), 1) if cap_usd > 0 else 0.0
    return {
        "capacity_cap_usd": cap_usd,
        "allocated_usd": round(max(0.0, allocated_usd), 2),
        "utilization_pct": util_pct,
        "deployed_notional_usd": dep_usd,
        "deployed_utilization_pct": dep_util_pct,
        "bottleneck_note": note,
    }


def compute_strategy_readiness_and_capacity(
    data_root: Path,
    row: dict[str, Any],
    *,
    btc_exposure: dict[str, Any] | None = None,
    nav_guard_triggers: int = 0,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
    child_caps: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Neutral-style 6-axis Readiness Score (0-100%) and L2 Capacity Cap ($)."""
    sid = str(row.get("id") or "")
    days = int(_f(row.get("days_tracked")))
    sh = row.get("sharpe_net") if row.get("sharpe_net") is not None else row.get("sharpe_gross")
    dd = row.get("max_dd_net_pct") if row.get("max_dd_net_pct") is not None else row.get("max_dd_gross_pct")
    net_share_raw = row.get("share_price_net")
    net_share = float(net_share_raw) if (net_share_raw is not None and math.isfinite(_f(net_share_raw, float("nan")))) else None
    net_ret_all = ((row.get("net_returns") or {}).get("all_time") if isinstance(row.get("net_returns"), dict) else None)
    underwater_since_inception = (
        (net_share is not None and net_share < 1.0 - 1e-6)
        or (net_ret_all is not None and _f(net_ret_all) < -1e-6)
    )

    state_map = {
        "autopilot": data_root / "hl_autopilot" / "state.json",
        "spot_perp": data_root / "hl_spot_perp_paper" / "state.json",
        "cross_dex": data_root / "hl_cross_dex_paper" / "state.json",
        "cex_dex_paper": data_root / "hl_cex_dex_paper" / "state.json",
        "stat_arb_paper": data_root / "hl_stat_arb_paper" / "state.json",
        "hip3_paper": data_root / "hl_hip3_paper" / "state.json",
        "boros_paper": data_root / "hl_boros_paper" / "state.json",
        "micro_alpha_paper": data_root / "hl_micro_alpha_paper" / "state.json",
        "xsec_alpha_paper": data_root / "hl_xsec_alpha_paper" / "state.json",
        "xs_funding_shock_paper": data_root / "hl_xs_funding_shock_paper" / "state.json",
        "xs_session_vol_paper": data_root / "hl_xs_session_vol_paper" / "state.json",
        "xs_clv_pressure_paper": data_root / "hl_xs_clv_pressure_paper" / "state.json",
        "xs_funding_vr_paper": data_root / "hl_xs_funding_vr_paper" / "state.json",
        "metamodel": data_root / "hl_metamodel" / "state.json",
    }
    st = _read_json(state_map[sid]) if sid in state_map else None
    if underwater_since_inception and sid in state_map and isinstance(st, dict):
        try:
            raw_ep_eq = _f(st.get("epoch_start_equity_usd"), 0.0)
            ep_start_eq: float | None = raw_ep_eq if raw_ep_eq > 0.0 else None
            if ep_start_eq is None:
                epoch_cfg_doc = _read_json(state_map[sid].parent / "config_epoch.json")
                ep_ts = int(
                    _f(
                        (epoch_cfg_doc or {}).get("epoch_started_ms"),
                        _f(st.get("config_epoch_started_ms"), 0.0),
                    )
                )
                if ep_ts > 0:
                    t_df = _read_parquet_cached(state_map[sid].parent / "ticks.parquet", parquet_cache)
                    if t_df is not None and not t_df.empty:
                        ts_col_ep = next((c for c in ("ts_ms", "tick_ms", "timestamp_ms") if c in t_df.columns), None)
                        eq_col_ep = next((c for c in ("net_equity_usd", "equity_usd", "gross_equity_usd") if c in t_df.columns), None)
                        if ts_col_ep is not None and eq_col_ep is not None:
                            sub_ep = t_df[pd.to_numeric(t_df[ts_col_ep], errors="coerce") >= ep_ts]
                            if len(sub_ep) >= 4:
                                s_vals = pd.to_numeric(sub_ep[eq_col_ep], errors="coerce").dropna()
                                if not s_vals.empty and float(s_vals.iloc[0]) > 0.0:
                                    ep_start_eq = float(s_vals.iloc[0])
            cur_eq_ep = _f(st.get("equity_usd"), _f(st.get("net_equity_usd"), 0.0))
            if ep_start_eq is not None and ep_start_eq > 0.0 and cur_eq_ep >= ep_start_eq * 0.9999:
                underwater_since_inception = False
        except Exception:
            pass

    # 1. Risk-Adjusted Return (25%) — never award free points when Sharpe is unavailable (<14d)
    sharpe_is_fallback = sh is None
    sharpe_score = _linear_score(float(sh), 0.0, 2.0) if sh is not None else 0.0
    if underwater_since_inception and days < 90:
        sharpe_score = min(sharpe_score, 25.0)

    # 2. Drawdown Discipline (20%)
    dd_val = float(dd) if dd is not None else 0.0
    drawdown_score = _linear_score(dd_val, 2.0, 15.0, invert=True)

    # 3. Market Neutrality (15%) — use OLS beta when >=14d available, else |net_delta_pct|, else 50.0
    neutrality_score = 50.0
    neutrality_is_fallback = False
    neutrality_fallback_reason: str | None = None
    live_ex_ante_beta: float | None = None
    live_net_delta_pct: float | None = None
    if isinstance(btc_exposure, dict) and btc_exposure.get("beta") is not None:
        live_ex_ante_beta = round(_f(btc_exposure.get("beta")), 4)
        abs_beta = abs(live_ex_ante_beta)
        r2_pct = _f(btc_exposure.get("r2_pct"))
        beta_limit = 0.25 if sid == "autopilot" else 0.10
        beta_pts = _linear_score(abs_beta, beta_limit, beta_limit * 4.0, invert=True)
        r2_pts = _linear_score(r2_pct, 10.0, 50.0, invert=True)
        neutrality_score = round(0.6 * beta_pts + 0.4 * r2_pts, 1)
    else:
        neutrality_is_fallback = True
        neutrality_fallback_reason = f"daily_bars_count({days}) < min_required(14)"
        raw_nd = row.get("net_delta_pct", row.get("net_exposure_pct"))
        rt_nd = (st.get("risk_telemetry") if isinstance(st, dict) and isinstance(st.get("risk_telemetry"), dict) else {})
        if raw_nd is None and isinstance(st, dict):
            raw_nd = st.get("net_delta_pct", rt_nd.get("net_delta_pct", rt_nd.get("net_directional_exposure_pct")))
        if raw_nd is None and sid == "stat_arb_paper" and isinstance(st, dict):
            sa_positions = st.get("positions") if isinstance(st.get("positions"), dict) else {}
            eq_usd = max(_f(st.get("equity_usd")), 1.0)
            net_ntl = sum(
                _f(p.get("sign_a"), 1.0) * (_f(p.get("notional_a_usd")) - _f(p.get("notional_b_usd")))
                for p in sa_positions.values()
                if isinstance(p, dict)
            )
            raw_nd = abs(net_ntl) / eq_usd * 100.0
        elif raw_nd is None and sid == "micro_alpha_paper" and isinstance(st, dict):
            eq_usd = max(_f(st.get("equity_usd")), 1.0)
            unhedged_beta = st.get("open_unhedged_beta_usd")
            if unhedged_beta is not None:
                raw_nd = abs(_f(unhedged_beta)) / eq_usd * 100.0
        if raw_nd is not None and math.isfinite(_f(raw_nd, float("nan"))):
            live_net_delta_pct = round(float(raw_nd), 2)
            na_row = row.get("neutrality_audit") if isinstance(row.get("neutrality_audit"), dict) else {}
            max_dir_24h = na_row.get("max_net_directional_pct_nav")
            eff_delta = (
                max(abs(float(raw_nd)), abs(float(max_dir_24h)))
                if max_dir_24h is not None and math.isfinite(_f(max_dir_24h, float("nan")))
                else abs(float(raw_nd))
            )
            delta_pts = max(0.0, min(100.0, 100.0 - eff_delta * 2.0))
            ex_ante_beta = st.get("ex_ante_beta_btc", rt_nd.get("ex_ante_beta_btc")) if isinstance(st, dict) else None
            if ex_ante_beta is not None and math.isfinite(_f(ex_ante_beta, float("nan"))):
                live_ex_ante_beta = round(float(ex_ante_beta), 4)
                beta_pts = _linear_score(abs(float(ex_ante_beta)), 0.10, 0.40, invert=True)
                neutrality_score = round(min(delta_pts, beta_pts), 1)
            else:
                neutrality_score = round(delta_pts, 1)

    # 4. Execution & Slippage Hygiene (15%)
    exec_score = max(0.0, 100.0 - 20.0 * max(0, int(nav_guard_triggers)))
    attr_exec: dict[str, Any] = {}
    if sid == "testnet_alo_live":
        attr_exec = _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
        fill_rate = _f(attr_exec.get("real_alo_fill_rate_pct", attr_exec.get("alo_fill_rate_pct")), -1.0)
        if fill_rate >= 0.0:
            exec_score = round(0.5 * exec_score + 0.5 * _clamp_0_100(fill_rate), 1)
    elif sid == "metamodel":
        exec_score = min(exec_score, 40.0)  # 5.0 bps BBO audit drag keeps metamodel capped

    raw_dmk = row.get("vw_deconfounded_markout_bps")
    if raw_dmk is None and attr_exec:
        raw_dmk = attr_exec.get("vw_deconfounded_markout_bps")
    if raw_dmk is not None and math.isfinite(_f(raw_dmk, float("nan"))) and float(raw_dmk) < 0.0:
        exec_score = max(0.0, exec_score - min(40.0, abs(float(raw_dmk)) * 5.0))

    raw_td = row.get("tracking_diff_pct")
    if raw_td is None and attr_exec:
        pc_exec = attr_exec.get("paper_comparison") if isinstance(attr_exec.get("paper_comparison"), dict) else {}
        raw_td = attr_exec.get("tracking_diff_pct", pc_exec.get("tracking_diff_pct"))
    if raw_td is not None and math.isfinite(_f(raw_td, float("nan"))) and float(raw_td) < -0.5:
        exec_score = max(0.0, exec_score - min(40.0, (abs(float(raw_td)) - 0.5) * 10.0))

    # 5. Payback & Cost Efficiency (15%) — 0.0 when payback tracker is absent
    payback_score = 0.0
    payback_formula = "none"
    payback_raw_value: float | None = None
    payback_is_fallback = False
    payback_fallback_reason: str | None = None
    gross_over_cost_ratio: float | None = None
    alt_trade_payback_pct: float | None = None
    cost_yield_ratio: float | None = None
    raw_cyr = row.get("costs_to_gross_yield_ratio")
    if raw_cyr is None and isinstance(st, dict):
        raw_cyr = st.get("costs_to_gross_yield_ratio")
    if raw_cyr is not None and math.isfinite(_f(raw_cyr, float("nan"))):
        cost_yield_ratio = float(raw_cyr)

    if isinstance(st, dict):
        closed_cnt = _f(st.get("closed_pairs_count"), _f(st.get("closed_trades_count")))
        paid_cnt = _f(st.get("payback_achieved_count"))
        if closed_cnt > 0.0:
            alt_trade_payback_pct = round((paid_cnt / closed_cnt) * 100.0, 1)
        if sid == "autopilot":
            payback_formula = "autopilot_gain_over_costs"
            reb_cost = abs(_f(st.get("cum_rebalance_cost_usd")))
            costs = abs(reb_cost + _f(st.get("cum_mgmt_fee_usd")) + _f(st.get("cum_perf_fee_usd")))
            gross_eq = _f(st.get("gross_equity_usd"), _f(st.get("equity_usd")))
            start_cap = _f(st.get("starting_capital_usd"), 250_000.0)
            realized_gross_gain = (
                (gross_eq - start_cap) + reb_cost
                if gross_eq > 0.0
                else _f(st.get("cum_tier0_lending_yield_usd"))
            )
            if cost_yield_ratio is None and costs > 0.0:
                cost_yield_ratio = costs / realized_gross_gain if realized_gross_gain > 0.0 else 2.0
            if costs > 0.0:
                gross_over_cost_ratio = round(max(0.0, realized_gross_gain) / costs, 2)
                payback_raw_value = gross_over_cost_ratio
                payback_score = _linear_score(max(0.0, realized_gross_gain) / costs, 0.25, 1.5)
            elif _f(row.get("share_price_net"), 1.0) >= 1.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        elif sid == "stat_arb_paper":
            payback_formula = "stat_arb_gross_gain_over_costs"
            gross_gain = (
                _f(st.get("cum_pair_pnl_usd"))
                + _f(st.get("cum_idle_yield_usd"), _f(st.get("cum_tier0_lending_yield_usd")))
            )
            costs = abs(_f(st.get("cum_costs_usd")) + _f(st.get("cum_rebalance_cost_usd")))
            if cost_yield_ratio is None and costs > 0.0:
                cost_yield_ratio = costs / gross_gain if gross_gain > 0.0 else 2.0
            if costs > 0.0:
                gross_over_cost_ratio = round(max(0.0, gross_gain) / costs, 2)
                payback_raw_value = gross_over_cost_ratio
                payback_score = _clamp_0_100((max(0.0, gross_gain) / max(1.0, costs)) * 50.0)
            elif _f(row.get("share_price_net"), 1.0) >= 1.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        elif sid in (
            "xsec_alpha_paper",
            "xs_funding_shock_paper",
            "xs_session_vol_paper",
            "xs_clv_pressure_paper",
            "xs_funding_vr_paper",
        ):
            _xs_pb_formula_map = {
                "xsec_alpha_paper": "xsec_alpha_gross_gain_over_costs",
                "xs_funding_shock_paper": "xs_funding_shock_gross_gain_over_costs",
                "xs_session_vol_paper": "xs_session_vol_gross_gain_over_costs",
                "xs_clv_pressure_paper": "xs_clv_pressure_gross_gain_over_costs",
                "xs_funding_vr_paper": "xs_funding_vr_gross_gain_over_costs",
            }
            payback_formula = _xs_pb_formula_map[sid]
            gross_gain = (
                _f(st.get("cum_price_pnl_usd"))
                + _f(st.get("cum_funding_usd"))
                + _f(st.get("cum_idle_yield_usd"), _f(st.get("cum_tier0_lending_yield_usd")))
            )
            costs = abs(_f(st.get("cum_costs_usd")) + _f(st.get("cum_rebalance_cost_usd")))
            if cost_yield_ratio is None and costs > 0.0:
                cost_yield_ratio = costs / gross_gain if gross_gain > 0.0 else 2.0
            if costs > 0.0:
                gross_over_cost_ratio = round(max(0.0, gross_gain) / costs, 2)
                payback_raw_value = gross_over_cost_ratio
                payback_score = _clamp_0_100((max(0.0, gross_gain) / max(1.0, costs)) * 50.0)
            elif _f(row.get("share_price_net"), 1.0) >= 1.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        elif sid in ("cex_dex_paper", "hip3_paper"):
            payback_formula = "funding_plus_basis_mtm_over_costs"
            realized_basis_mtm = _f(
                st.get("cum_basis_mtm_usd"),
                _f(st.get("realized_basis_mtm_usd"), _f(st.get("cum_mtm_usd"))),
            )
            carry = (
                _f(st.get("cum_funding_usd"))
                + realized_basis_mtm
                + _f(st.get("cum_collateral_yield_usd"))
                + _f(st.get("cum_hlp_yield_usd"))
            )
            total_gross = carry + _f(st.get("cum_pair_pnl_usd")) + _f(st.get("cum_bounce_pnl_usd"))
            costs = abs(_f(st.get("cum_costs_usd")) + _f(st.get("cum_rebalance_cost_usd")))
            if cost_yield_ratio is None and costs > 0.0:
                cost_yield_ratio = costs / carry if carry > 0.0 else 2.0
            if costs > 0.0:
                payback_raw_value = round(max(0.0, carry) / costs, 2)
                gross_over_cost_ratio = round(max(0.0, total_gross) / costs, 2)
                payback_score = _clamp_0_100((max(0.0, carry) / max(1.0, costs)) * 50.0)
            elif _f(row.get("share_price_net"), 1.0) >= 1.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        else:
            payback_formula = "cum_funding_over_costs"
            if sid == "boros_paper":
                carry = _f(st.get("cum_funding_usd")) + _f(st.get("cum_mtm_usd"))
                total_gross = carry
            elif sid == "micro_alpha_paper":
                carry = (
                    _f(st.get("cum_funding_usd"))
                    + _f(st.get("cum_bounce_pnl_usd"))
                    + _f(st.get("cum_settlement_price_pnl_usd"))
                    + _f(st.get("cum_idle_yield_usd"), _f(st.get("cum_tier0_lending_yield_usd")))
                )
                total_gross = carry
            else:
                carry = (
                    _f(st.get("cum_funding_usd"))
                    + _f(st.get("cum_hlp_yield_usd"))
                    + _f(st.get("cum_collateral_yield_usd"))
                    + _f(st.get("cum_idle_yield_usd"), _f(st.get("cum_tier0_lending_yield_usd")))
                    + _f(st.get("cum_basis_mtm_usd"))
                )
                total_gross = (
                    carry
                    + _f(st.get("cum_pair_pnl_usd"))
                    + _f(st.get("cum_bounce_pnl_usd"))
                    + _f(st.get("cum_mtm_usd"))
                )
            costs = abs(_f(st.get("cum_costs_usd")) + _f(st.get("cum_rebalance_cost_usd")))
            if cost_yield_ratio is None and costs > 0.0:
                cost_yield_ratio = costs / carry if carry > 0.0 else 2.0
            if costs > 0.0:
                payback_raw_value = round(carry / costs, 2)
                gross_over_cost_ratio = round(max(0.0, total_gross) / costs, 2)
                payback_score = _linear_score(carry / costs, 0.25, 1.5)
            elif _f(row.get("share_price_net"), 1.0) >= 1.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
    elif sid == "crisis_cta":
        payback_formula = "cta_pnl_over_cost"
        ap_st_cta = _read_json(data_root / "hl_autopilot" / "state.json") or {}
        cta_st = ap_st_cta.get("cta_state") if isinstance(ap_st_cta.get("cta_state"), dict) else {}
        if cta_st:
            cta_pnl = _f(cta_st.get("cum_pnl_usd"))
            cta_collat_y = _f(cta_st.get("cum_collateral_yield_usd"))
            cta_cost = abs(_f(cta_st.get("cum_cost_usd")))
            cta_gross = cta_pnl + cta_collat_y
            if cta_cost > 0.0:
                ratio = cta_gross / cta_cost
                gross_over_cost_ratio = round(max(0.0, cta_gross) / cta_cost, 2)
                payback_raw_value = round(ratio, 2)
                payback_score = _linear_score(ratio, 0.25, 1.5)
                if cost_yield_ratio is None:
                    cost_yield_ratio = cta_cost / cta_gross if cta_gross > 0.0 else 2.0
            elif cta_gross >= 0.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        else:
            payback_is_fallback = True
            payback_fallback_reason = "state_file_unavailable"
    elif sid == "mm_paper_queue":
        payback_formula = "mm_gross_pnl_over_fees"
        mm_doc = (
            _read_json(data_root / "hl_mm_paper_queue" / "summary.json")
            or _read_json(data_root / "hl_mm_testnet" / "summary.json")
            or {}
        )
        mm_sums = mm_doc.get("summaries") if isinstance(mm_doc.get("summaries"), dict) else {}
        if mm_sums:
            signed_fees = sum(_f(v.get("cum_maker_fees_usd")) for v in mm_sums.values() if isinstance(v, dict))
            mm_paid_fees = sum(max(0.0, -_f(v.get("cum_maker_fees_usd"))) for v in mm_sums.values() if isinstance(v, dict))
            mm_rebates = sum(max(0.0, _f(v.get("cum_maker_fees_usd"))) for v in mm_sums.values() if isinstance(v, dict))
            mm_net = sum(_f(v.get("net_pnl_usd")) for v in mm_sums.values() if isinstance(v, dict))
            # cum_maker_fees_usd is negative for paid maker fees and positive for VIP maker rebates.
            mm_gross = mm_net - signed_fees
            if mm_paid_fees > 0.0:
                ratio = mm_gross / mm_paid_fees
                gross_over_cost_ratio = round(max(0.0, mm_gross) / mm_paid_fees, 2)
                payback_raw_value = round(ratio, 2)
                payback_score = _linear_score(ratio, 0.25, 1.5)
                if cost_yield_ratio is None:
                    cost_yield_ratio = mm_paid_fees / mm_gross if mm_gross > 0.0 else 2.0
            elif mm_rebates > 0.0:
                if mm_net > 0.0:
                    gross_over_cost_ratio = round(mm_net / mm_rebates, 2)
                    payback_raw_value = round(mm_gross / mm_rebates, 2)
                    payback_score = 100.0 if mm_gross >= 0.0 else _linear_score(mm_net / mm_rebates, 0.0, 1.0)
                    if cost_yield_ratio is None:
                        cost_yield_ratio = 0.0
                else:
                    gross_over_cost_ratio = 0.0
                    payback_raw_value = 0.0
                    payback_score = 0.0
                    if cost_yield_ratio is None:
                        cost_yield_ratio = 2.0
            elif mm_net >= 0.0:
                payback_score = 75.0
                payback_is_fallback = True
                payback_fallback_reason = "no_costs_recorded_share_price_gte_1"
        else:
            payback_is_fallback = True
            payback_fallback_reason = "state_file_unavailable"
    elif sid == "testnet_alo_live":
        payback_formula = "testnet_net_pnl_over_fees"
        attr = attr_exec or _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
        if attr:
            net_pnl = _f(attr.get("net_attributed_pnl_usd"))
            fees = abs(_f(attr.get("fees_usd")))
            total_vol = _f(attr.get("total_volume_usd"))
            if net_pnl <= 0.0 and (fees > 0.0 or total_vol > 0.0):
                payback_score = 0.0
                payback_raw_value = 0.0
            elif fees > 0.0 and net_pnl > 0.0:
                gross_over_cost_ratio = round(net_pnl / fees, 2)
                payback_raw_value = gross_over_cost_ratio
                payback_score = _linear_score(net_pnl / fees, 0.25, 1.5)
    else:
        payback_is_fallback = True
        payback_fallback_reason = "state_file_unavailable"

    if cost_yield_ratio is not None and cost_yield_ratio > 0.5:
        exec_score = max(0.0, exec_score - min(50.0, (cost_yield_ratio - 0.5) * 50.0))

    # 6. Track Record & Data Hygiene (10%)
    track_record_score = _clamp_0_100(days / 14.0 * 100.0)

    axes = {
        "sharpe": sharpe_score,
        "drawdown": drawdown_score,
        "neutrality": neutrality_score,
        "execution": round(exec_score, 1),
        "payback": payback_score,
        "track_record": track_record_score,
    }
    binding_constraints: list[str] = []
    if sharpe_is_fallback:
        binding_constraints.append("sharpe_warmup_lt_14d")
    if neutrality_is_fallback:
        binding_constraints.append("neutrality_warmup_fallback")
    if payback_score == 0.0 and ((alt_trade_payback_pct or 0.0) > 0.0 or (gross_over_cost_ratio or 0.0) > 1.0):
        binding_constraints.append("payback_formula_mismatch")
    elif payback_score == 0.0:
        binding_constraints.append("payback_zero")
    if underwater_since_inception:
        binding_constraints.append("underwater_since_inception")

    axes_explain: dict[str, dict[str, Any]] = {
        "sharpe": {
            "score": round(sharpe_score, 1),
            "raw_value": round(float(sh), 3) if sh is not None else None,
            "formula": "linear_0_to_2",
            "is_fallback": sharpe_is_fallback,
            "fallback_reason": f"days_tracked({days}) < min_required(14)" if sharpe_is_fallback else None,
        },
        "drawdown": {
            "score": round(drawdown_score, 1),
            "raw_value": round(dd_val, 2),
            "formula": "linear_inv_2_to_15",
            "is_fallback": dd is None,
            "fallback_reason": "no_drawdown_history" if dd is None else None,
        },
        "neutrality": {
            "score": round(neutrality_score, 1),
            "raw_value": live_ex_ante_beta if not neutrality_is_fallback else live_net_delta_pct,
            "formula": "ols_beta_and_r2" if not neutrality_is_fallback else "net_delta_pct_fallback",
            "live_net_delta_pct": live_net_delta_pct,
            "live_ex_ante_btc_beta": live_ex_ante_beta,
            "is_fallback": neutrality_is_fallback,
            "fallback_reason": neutrality_fallback_reason,
        },
        "execution": {
            "score": round(exec_score, 1),
            "raw_value": int(nav_guard_triggers),
            "formula": "nav_guards_and_cost_drag",
            "is_fallback": False,
            "fallback_reason": None,
        },
        "payback": {
            "score": round(payback_score, 1),
            "raw_value": payback_raw_value,
            "formula": payback_formula,
            "alt_trade_payback_pct": alt_trade_payback_pct,
            "gross_over_cost_ratio": gross_over_cost_ratio,
            "is_fallback": payback_is_fallback,
            "fallback_reason": payback_fallback_reason,
        },
        "track_record": {
            "score": round(track_record_score, 1),
            "raw_value": days,
            "formula": "days_over_14",
            "is_fallback": False,
            "fallback_reason": None,
        },
    }
    score_pct = round(
        0.25 * sharpe_score
        + 0.20 * drawdown_score
        + 0.15 * neutrality_score
        + 0.15 * exec_score
        + 0.15 * payback_score
        + 0.10 * track_record_score,
        1,
    )
    if sid in ("metamodel", "mm_paper_queue"):
        # Observation/Experiments-only until live positive OOS Sharpe >= 0.50 and positive cumulative net return are proven
        tier = (
            "Observation"
            if (
                sh is None
                or float(sh) < 0.50
                or score_pct < 45.0
                or sid == "mm_paper_queue"
                or underwater_since_inception
            )
            else "Sandbox"
        )
    elif score_pct >= 70.0 and days >= 14:
        tier = "Curated Core"
    elif score_pct >= 45.0:
        tier = "Sandbox"
    else:
        tier = "Observation"

    cap_w = 35.0 if tier == "Curated Core" else 10.0 if tier == "Sandbox" else 0.0
    readiness = {
        "score_pct": score_pct,
        "tier": tier,
        "recommended_cap_weight_pct": cap_w,
        "binding_constraints": binding_constraints,
        "axes": axes,
        "axes_explain": axes_explain,
    }
    deployed_ntl = 0.0
    if isinstance(st, dict):
        rt_s = st.get("risk_telemetry") if isinstance(st.get("risk_telemetry"), dict) else {}
        eq_s = _f(st.get("equity_usd"), _f(st.get("gross_equity_usd"), _f(row.get("equity_usd"))))
        lev_s = _f(st.get("gross_leverage"), _f(rt_s.get("gross_leverage")))
        if lev_s > 0.0 and eq_s > 0.0:
            deployed_ntl = eq_s * lev_s
        elif _f(st.get("gross_notional_usd")) > 0.0:
            deployed_ntl = _f(st.get("gross_notional_usd"))
        elif sid == "metamodel" and eq_s > 0.0:
            mm_lev = 0.0
            mm_ticks = _read_parquet_cached(data_root / "hl_metamodel" / "ticks.parquet", parquet_cache)
            if mm_ticks is not None and not mm_ticks.empty:
                last_mm = mm_ticks.iloc[-1]
                mm_lev = _f(last_mm.get("gross_hl")) + _f(last_mm.get("gross_cex"))
            if mm_lev <= 0.0 and isinstance(st.get("positions"), dict):
                mm_lev = sum(
                    abs(_f(p.get("hl_weight"))) + abs(_f(p.get("cex_weight")))
                    for p in st["positions"].values()
                    if isinstance(p, dict)
                )
            if mm_lev <= 0.0:
                mm_lev = _f(st.get("gross_hl")) + _f(st.get("gross_cex"))
            if mm_lev > 0.0:
                deployed_ntl = eq_s * mm_lev
    elif sid == "crisis_cta":
        ap_st_cta = _read_json(data_root / "hl_autopilot" / "state.json") or {}
        cta_st = ap_st_cta.get("cta_state") if isinstance(ap_st_cta.get("cta_state"), dict) else {}
        cta_alloc_u = _f((ap_st_cta.get("sleeve_allocations_usd") or {}).get("crisis_cta"), _f(row.get("equity_usd")))
        cta_w = cta_st.get("weights") if isinstance(cta_st.get("weights"), dict) else {}
        cta_gross_lev = sum(abs(_f(w)) for w in cta_w.values())
        deployed_ntl = max(0.0, cta_alloc_u * cta_gross_lev)
    elif sid == "mm_paper_queue":
        mm_doc_cap = (
            _read_json(data_root / "hl_mm_paper_queue" / "summary.json")
            or _read_json(data_root / "hl_mm_testnet" / "summary.json")
            or {}
        )
        mm_sums_cap = mm_doc_cap.get("summaries") if isinstance(mm_doc_cap.get("summaries"), dict) else {}
        deployed_ntl = sum(abs(_f(v.get("inventory_usd"))) for v in mm_sums_cap.values() if isinstance(v, dict))
    elif sid == "testnet_alo_live":
        tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
        deployed_ntl = max(0.0, _f(tn_risk.get("gross_notional_usd")))
        if deployed_ntl <= 0.0:
            attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
            per_coin = attr.get("per_coin") if isinstance(attr.get("per_coin"), list) else []
            deployed_ntl = sum(abs(_f(c.get("position_usd"))) for c in per_coin if isinstance(c, dict))
    standalone_eq = _f(row.get("equity_usd"))
    cap_alloc_usd = standalone_eq
    _analytics_to_ap_sleeve = {
        "spot_perp": "spot_perp_paper",
        "cross_dex": "cross_dex_paper",
        "cex_dex_paper": "cex_dex_paper",
        "stat_arb_paper": "stat_arb_paper",
        "hip3_paper": "hip3_paper",
        "boros_paper": "boros_paper",
        "micro_alpha_paper": "micro_alpha_paper",
        "xsec_alpha_paper": "xsec_alpha_paper",
        "xs_funding_shock_paper": "xs_funding_shock_paper",
        "xs_session_vol_paper": "xs_session_vol_paper",
        "xs_clv_pressure_paper": "xs_clv_pressure_paper",
        "xs_funding_vr_paper": "xs_funding_vr_paper",
        "mm_paper_queue": "mm_as_sleeve",
        "mm_as": "mm_as_sleeve",
        "metamodel": "metamodel_paper",
        "listing_short_paper": "listing_short_paper",
        "promoted_alpha_pool_paper": "promoted_alpha_pool_paper",
    }
    ap_sleeve_key = _analytics_to_ap_sleeve.get(sid)
    ap_st = _read_json(data_root / "hl_autopilot" / "state.json")
    has_ap_state = isinstance(ap_st, dict)
    alloc_map = ap_st.get("sleeve_allocations_usd") if has_ap_state else None
    if ap_sleeve_key and isinstance(alloc_map, dict) and ap_sleeve_key in alloc_map and alloc_map[ap_sleeve_key] is not None:
        cap_alloc_usd = max(0.0, _f(alloc_map.get(ap_sleeve_key)))
        deployed_ntl = deployed_ntl * (cap_alloc_usd / standalone_eq) if standalone_eq > 0.0 else 0.0
    elif has_ap_state and (sid in EXPERIMENTAL_ANALYTICS_IDS or sid == "mm_as" or bool(row.get("is_experimental"))):
        cap_alloc_usd = 0.0
        deployed_ntl = 0.0

    capacity = _estimate_strategy_capacity(
        data_root,
        sid,
        cap_alloc_usd,
        deployed_notional_usd=deployed_ntl,
        parquet_cache=parquet_cache,
        child_caps=child_caps,
    )
    return readiness, capacity


def _effective_experimental_analytics_ids(data_root: Path) -> set[str]:
    """Return experimental analytics IDs that currently have zero live Autopilot capital allocation."""
    eff = set(EXPERIMENTAL_ANALYTICS_IDS)
    ap_st = _read_json(data_root / "hl_autopilot" / "state.json") or {}
    allocated: set[str] = set()
    alloc_map = ap_st.get("sleeve_allocations_usd")
    if isinstance(alloc_map, dict):
        for k_sl, v_usd in alloc_map.items():
            if _f(v_usd) > 1.0:
                allocated.add(str(k_sl))
    sleeves_list = ap_st.get("sleeves")
    if isinstance(sleeves_list, list):
        for sl_row in sleeves_list:
            if isinstance(sl_row, dict) and (
                _f(sl_row.get("allocation_usd")) > 1.0
                or _f(sl_row.get("actual_weight_pct")) > 0.01
                or _f(sl_row.get("target_weight_pct")) > 0.01
            ):
                allocated.add(str(sl_row.get("name") or ""))
    if "metamodel_paper" in allocated or "metamodel" in allocated:
        eff.discard("metamodel")
    if "mm_as_sleeve" in allocated or "mm_paper_queue" in allocated:
        eff.discard("mm_paper_queue")
    if "listing_short_paper" in allocated:
        eff.discard("listing_short_paper")
    if "promoted_alpha_pool_paper" in allocated:
        eff.discard("promoted_alpha_pool_paper")
    return eff


def extract_sleeve_cash_and_sweep(
    st: dict[str, Any],
    *,
    eq: float,
    locked: float,
    tier0_apr: float,
) -> dict[str, Any]:
    """Extract unified HLP/Tier-0 swept cash, reserve yield, and uninvested idle cash drag for any paper sleeve."""
    eq_v = max(0.0, _f(eq))
    locked_v = max(0.0, _f(locked))
    hlp_res = max(0.0, _f(st.get("hlp_reserve_usd")))
    avail_cash = max(0.0, eq_v - locked_v - hlp_res)

    explicit_swept = 0.0
    has_explicit_swept_key = False
    for key in (
        "swept_treasury_usd",
        "swept_to_treasury_usd",
        "pooled_treasury_usd",
        "tier0_reserve_usd",
        "reserve_swept_usd",
        "idle_cash_swept_usd",
    ):
        if key in st and st.get(key) is not None:
            val = _f(st.get(key), -1.0)
            if val >= 0.0:
                has_explicit_swept_key = True
                if val > explicit_swept:
                    explicit_swept = val

    reserve_yield_usd = max(
        0.0,
        _f(st.get("reserve_yield_usd")),
        _f(st.get("idle_cash_yield_usd")),
        _f(st.get("cum_idle_yield_usd")),
        _f(st.get("cum_tier0_lending_yield_usd")),
    )
    reserve_apr_pct = max(
        0.0,
        _f(st.get("reserve_apr_pct")),
        _f(st.get("treasury_lending_apr_pct")),
        _f(st.get("idle_cash_lending_apr_pct")),
    )
    if st.get("reserve_sweep_enabled") is not None:
        sweep_enabled = bool(st.get("reserve_sweep_enabled"))
    else:
        sweep_enabled = bool(
            explicit_swept > 0.0
            or reserve_yield_usd > 0.0
            or reserve_apr_pct > 0.0
            or bool(st.get("in_centralized_treasury"))
        )

    if explicit_swept > 0.0:
        tier0_swept = min(avail_cash, explicit_swept)
    elif sweep_enabled and not has_explicit_swept_key:
        hot_buf = max(0.0, _f(st.get("margin_buffer_usd")))
        raw_idle = st.get("idle_cash_usd")
        raw_free_col = st.get("free_collateral_usd")
        if raw_idle is not None and math.isfinite(_f(raw_idle, float("nan"))):
            swept_cand = max(0.0, _f(raw_idle))
        elif raw_free_col is not None and math.isfinite(_f(raw_free_col, float("nan"))):
            swept_cand = max(0.0, _f(raw_free_col))
        else:
            swept_cand = max(0.0, avail_cash - hot_buf)
        tier0_swept = min(avail_cash, swept_cand)
    else:
        tier0_swept = 0.0

    residual_after_sweep = max(0.0, avail_cash - tier0_swept)
    raw_free = st.get("free_cash_usd")
    free_opt = _f(raw_free, float("nan")) if raw_free is not None else float("nan")
    if math.isfinite(free_opt):
        if tier0_swept > 0.0:
            uninvested = min(max(0.0, free_opt), residual_after_sweep)
        else:
            uninvested = max(0.0, free_opt)
    else:
        uninvested = residual_after_sweep

    eff_reserve_apr = reserve_apr_pct if reserve_apr_pct > 0.0 else (tier0_apr if tier0_swept > 0.0 else 0.0)
    uninvested_pct = round((uninvested / eq_v) * 100.0, 2) if eq_v > 0.0 else 0.0
    foregone_daily = round(uninvested * (tier0_apr / 100.0) / 365.0, 4)
    return {
        "hlp_reserve_usd": round(hlp_res, 2),
        "tier0_swept_usd": round(tier0_swept, 2),
        "hlp_or_tier0_swept_usd": round(hlp_res + tier0_swept, 2),
        "uninvested_cash_usd": round(uninvested, 2),
        "uninvested_cash_pct": uninvested_pct,
        "deployed_usd": round(locked_v, 2),
        "foregone_tier0_yield_usd_per_day": foregone_daily,
        "idle_cash_drag_usd_per_day": foregone_daily,
        "reserve_sweep_enabled": bool(sweep_enabled or tier0_swept > 0.0 or hlp_res > 0.0),
        "reserve_apr_pct": round(eff_reserve_apr, 2),
        "reserve_yield_usd": round(reserve_yield_usd, 4),
    }


def _compute_row_idle_cash_and_capital_eff(
    data_root: Path,
    rid: str,
    tier0_apr: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    folder_map = {
        "spot_perp": "hl_spot_perp_paper",
        "cross_dex": "hl_cross_dex_paper",
        "cex_dex_paper": "hl_cex_dex_paper",
        "hip3_paper": "hl_hip3_paper",
        "stat_arb_paper": "hl_stat_arb_paper",
        "boros_paper": "hl_boros_paper",
        "micro_alpha_paper": "hl_micro_alpha_paper",
        "xsec_alpha_paper": "hl_xsec_alpha_paper",
        "xs_funding_shock_paper": "hl_xs_funding_shock_paper",
        "xs_session_vol_paper": "hl_xs_session_vol_paper",
        "xs_clv_pressure_paper": "hl_xs_clv_pressure_paper",
        "xs_funding_vr_paper": "hl_xs_funding_vr_paper",
        "listing_short_paper": "hl_listing_short_paper",
        "promoted_alpha_pool_paper": "hl_promoted_alpha_pool_paper",
    }
    folder = folder_map.get(rid)
    if not folder:
        return None, None
    st = _read_json(data_root / folder / "state.json")
    if not isinstance(st, dict):
        return None, None

    eq = max(0.0, _f(st.get("equity_usd")))
    positions = st.get("positions") if isinstance(st.get("positions"), dict) else {}
    settlement_positions = (
        st.get("settlement_positions")
        if rid == "micro_alpha_paper" and isinstance(st.get("settlement_positions"), dict)
        else {}
    )
    locked = max(0.0, _f(st.get("margin_locked_usd"), _f(st.get("collateral_used_usd"))))
    spot_locked = 0.0
    margin_locked = 0.0
    tot_ntl = 0.0
    weighted_apr = 0.0
    from hl_quant.hl_diagnostics_doctor import extract_position_nominal_apr

    for pos in [*positions.values(), *settlement_positions.values()]:
        if not isinstance(pos, dict):
            continue
        if rid == "micro_alpha_paper" and pos.get("status") == "resting_alo":
            continue
        s_l = max(0.0, _f(pos.get("spot_notional_usd")))
        m_l = max(
            0.0,
            _f(
                pos.get("margin_locked_usd"),
                _f(pos.get("perp_margin_usd"), _f(pos.get("collateral_posted_usd"), _f(pos.get("boros_margin_usd")))),
            ),
        )
        ntl = max(0.0, _f(pos.get("notional_usd") or pos.get("leg_notional_usd") or pos.get("perp_notional_usd") or s_l))
        apr = extract_position_nominal_apr(pos, prefer_ewma=True)
        if apr == 0.0 and pos.get("entry_funding_apr_pct") is not None:
            apr = abs(_f(pos.get("entry_funding_apr_pct")))
        spot_locked += s_l
        margin_locked += m_l
        tot_ntl += ntl
        weighted_apr += ntl * apr

    if locked <= 0.0:
        locked = spot_locked + margin_locked if (spot_locked + margin_locked) > 0.0 else tot_ntl

    cash_info = extract_sleeve_cash_and_sweep(st, eq=eq, locked=locked, tier0_apr=tier0_apr)
    idle_drag = {
        "uninvested_cash_usd": cash_info["uninvested_cash_usd"],
        "uninvested_cash_pct": cash_info["uninvested_cash_pct"],
        "deployed_usd": cash_info["deployed_usd"],
        "hlp_or_tier0_swept_usd": cash_info["hlp_or_tier0_swept_usd"],
        "foregone_tier0_yield_usd_per_day": cash_info["foregone_tier0_yield_usd_per_day"],
        "idle_cash_drag_usd_per_day": cash_info["idle_cash_drag_usd_per_day"],
        "reserve_sweep_enabled": cash_info["reserve_sweep_enabled"],
        "reserve_apr_pct": cash_info["reserve_apr_pct"],
        "reserve_yield_usd": cash_info["reserve_yield_usd"],
    }

    cap_eff: dict[str, Any] | None = None
    from hl_quant.hl_diagnostics_doctor import compute_capital_efficiency

    if tot_ntl > 0.0:
        nom_apr = weighted_apr / tot_ntl
        cap_eff = compute_capital_efficiency(
            notional_usd=tot_ntl,
            locked_spot_usd=spot_locked,
            locked_margin_usd=margin_locked,
            nominal_apr_pct=nom_apr,
            benchmark_tier0_apr_pct=tier0_apr,
        )
        cap_eff["reserve_swept_usd"] = cash_info["tier0_swept_usd"]
        cap_eff["reserve_apr_pct"] = cash_info["reserve_apr_pct"]
        cap_eff["reserve_yield_usd"] = cash_info["reserve_yield_usd"]
        cap_eff["reserve_sweep_enabled"] = cash_info["reserve_sweep_enabled"]
    elif cash_info["tier0_swept_usd"] > 0.0:
        swept_v = float(cash_info["tier0_swept_usd"])
        cap_eff = compute_capital_efficiency(
            notional_usd=swept_v,
            locked_spot_usd=0.0,
            locked_margin_usd=swept_v,
            nominal_apr_pct=float(cash_info["reserve_apr_pct"]),
            benchmark_tier0_apr_pct=tier0_apr,
        )
        cap_eff["reserve_swept_usd"] = cash_info["tier0_swept_usd"]
        cap_eff["reserve_apr_pct"] = cash_info["reserve_apr_pct"]
        cap_eff["reserve_yield_usd"] = cash_info["reserve_yield_usd"]
        cap_eff["reserve_sweep_enabled"] = cash_info["reserve_sweep_enabled"]
    return idle_drag, cap_eff


def _compute_row_pnl_bridge(
    data_root: Path,
    rid: str,
    row: dict[str, Any],
    *,
    tier0_apr: float,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Compute Gross-to-Net P&L Waterfall Bridge & ``cost_to_gross_alpha_ratio`` for a leaderboard row."""
    folder_map = {
        "spot_perp": "hl_spot_perp_paper",
        "cross_dex": "hl_cross_dex_paper",
        "cex_dex_paper": "hl_cex_dex_paper",
        "hip3_paper": "hl_hip3_paper",
        "stat_arb_paper": "hl_stat_arb_paper",
        "boros_paper": "hl_boros_paper",
        "micro_alpha_paper": "hl_micro_alpha_paper",
        "xsec_alpha_paper": "hl_xsec_alpha_paper",
        "xs_funding_shock_paper": "hl_xs_funding_shock_paper",
        "xs_session_vol_paper": "hl_xs_session_vol_paper",
        "xs_clv_pressure_paper": "hl_xs_clv_pressure_paper",
        "xs_funding_vr_paper": "hl_xs_funding_vr_paper",
        "listing_short_paper": "hl_listing_short_paper",
        "promoted_alpha_pool_paper": "hl_promoted_alpha_pool_paper",
        "metamodel": "hl_metamodel",
    }
    gross_funding = 0.0
    gross_basis_mtm = 0.0
    idle_reserve_yield = 0.0
    fees_abs = 0.0
    slip_abs = 0.0
    net_total_pnl = 0.0

    mgmt_fee_abs = 0.0
    perf_fee_abs = 0.0
    rebal_cost = 0.0

    if rid == "autopilot":
        st = _read_json(data_root / "hl_autopilot" / "state.json") or {}
        sc = _f(st.get("starting_capital_usd"), 250_000.0)
        gross_eq = _f(st.get("gross_equity_usd"), _f(st.get("equity_usd"), sc))
        net_eq = _f(st.get("net_equity_usd"), gross_eq)
        rebal_cost = abs(_f(st.get("cum_rebalance_cost_usd")))
        mgmt_fee_abs = abs(_f(st.get("cum_mgmt_fee_usd")))
        perf_fee_abs = abs(_f(st.get("cum_perf_fee_usd"))) + abs(_f(st.get("accrued_perf_fee_usd")))
        mgmt_perf = mgmt_fee_abs + perf_fee_abs
        fees_abs = rebal_cost + mgmt_perf
        sleeve_cum_pnl = st.get("sleeve_cum_pnl_usd") if isinstance(st.get("sleeve_cum_pnl_usd"), dict) else {}
        ys_yield = max(
            0.0,
            _f(st.get("cum_hyperevm_yield_stack_usd"), _f(sleeve_cum_pnl.get("hyperevm_yield_stack"))),
        )
        collat_yield = max(0.0, _f(st.get("cum_yield_collateral_usd")))
        netting_recycle_yield = max(0.0, _f(st.get("cum_margin_netting_recycle_usd")))
        idle_reserve_yield = (
            max(0.0, _f(st.get("cum_tier0_lending_yield_usd")))
            + max(0.0, _f(st.get("cum_hlp_savings_yield_usd")))
            + ys_yield
            + collat_yield
            + netting_recycle_yield
        )
        cta_sleeve_pnl = sleeve_cum_pnl.get("crisis_cta")
        cta_pnl = (
            _f(cta_sleeve_pnl)
            if (cta_sleeve_pnl is not None and abs(_f(cta_sleeve_pnl)) > 1e-9)
            else (_f((st.get("cta_state") or {}).get("cum_pnl_usd")) if isinstance(st.get("cta_state"), dict) else 0.0)
        )
        non_funding_mtm = cta_pnl
        for sl_k, sl_v in sleeve_cum_pnl.items():
            sl_name = str(sl_k or "")
            if sl_name == "stat_arb_paper" or sl_name.startswith("xsec_") or sl_name.startswith("xs_"):
                non_funding_mtm += _f(sl_v)
        gross_basis_mtm = non_funding_mtm
        raw_gross_gain = (gross_eq - sc) + rebal_cost
        gross_funding = raw_gross_gain - idle_reserve_yield - gross_basis_mtm
        net_total_pnl = net_eq - sc
    elif rid == "crisis_cta":
        ap_st = _read_json(data_root / "hl_autopilot" / "state.json") or {}
        cta_st = ap_st.get("cta_state") if isinstance(ap_st.get("cta_state"), dict) else {}
        fees_abs = abs(_f(cta_st.get("cum_cost_usd")))
        net_total_pnl = _f(cta_st.get("cum_pnl_usd"))
        gross_basis_mtm = net_total_pnl + fees_abs
    elif rid == "testnet_alo_live":
        attr = _read_json(data_root / "hl_testnet_attribution" / "attribution.json") or {}
        gross_funding = _f(attr.get("funding_pnl_usd"))
        gross_basis_mtm = _f(attr.get("realized_price_pnl_usd")) + _f(attr.get("unrealized_price_pnl_usd"))
        fees_abs = abs(_f(attr.get("fees_usd")))
        net_total_pnl = _f(attr.get("net_attributed_pnl_usd"), gross_funding + gross_basis_mtm - fees_abs)
    elif rid == "mm_paper_queue":
        mm_doc = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or _read_json(data_root / "hl_mm_testnet" / "summary.json") or {}
        summaries = mm_doc.get("summaries") if isinstance(mm_doc.get("summaries"), dict) else {}
        for csum in summaries.values():
            if not isinstance(csum, dict):
                continue
            gross_funding += _f(csum.get("cum_spread_capture_usd")) + _f(csum.get("cum_funding_usd"))
            gross_basis_mtm += _f(csum.get("cum_adverse_selection_usd")) + _f(csum.get("cum_inventory_mtm_usd"))
            fees_abs += abs(_f(csum.get("cum_maker_fees_usd")))
            net_total_pnl += _f(csum.get("net_pnl_usd"))
    elif rid in folder_map:
        folder = folder_map[rid]
        st = _read_json(data_root / folder / "state.json") or {}
        eq = _f(st.get("equity_usd"), _f(row.get("equity_usd")))
        sc = _f(st.get("starting_capital_usd"))
        locked = max(0.0, _f(st.get("margin_locked_usd"), _f(st.get("collateral_used_usd"))))
        cash_info = extract_sleeve_cash_and_sweep(st, eq=eq, locked=locked, tier0_apr=tier0_apr)

        gross_funding = _f(st.get("cum_funding_usd"))
        if rid == "listing_short_paper":
            summary = st.get("summary") if isinstance(st.get("summary"), dict) else {}
            gross_funding = _f(st.get("funding_pnl_usd"), _f(summary.get("funding_pnl_usd")))
            realized_price = _f(st.get("realized_pnl_usd"), _f(summary.get("realized_pnl_usd")))
            if summary.get("unrealized_pnl_usd") is not None:
                unrealized_price = _f(summary.get("unrealized_pnl_usd"))
            elif sc > 0.0:
                ls_costs = abs(_f(st.get("costs_usd"), _f(summary.get("costs_usd"))))
                unrealized_price = (eq - sc) + ls_costs - realized_price - gross_funding
            else:
                unrealized_price = 0.0
            gross_basis_mtm = realized_price + unrealized_price
        elif rid == "micro_alpha_paper":
            settle_cap = _f(st.get("cum_settlement_capture_usd"))
            settle_price_pnl = _f(st.get("cum_settlement_price_pnl_usd"))
            hedge_pnl = _f(st.get("cum_hedge_pnl_usd"))
            bounce_pnl = _f(st.get("cum_bounce_pnl_usd"))
            if settle_cap != 0.0 or hedge_pnl != 0.0 or settle_price_pnl != 0.0:
                gross_basis_mtm = (gross_funding - settle_cap) + bounce_pnl + settle_price_pnl
                gross_funding = settle_cap
            else:
                gross_basis_mtm = bounce_pnl
        elif rid == "boros_paper":
            gross_basis_mtm = _f(st.get("cum_mtm_usd"))
        elif rid == "stat_arb_paper":
            gross_basis_mtm = _f(st.get("cum_pair_pnl_usd")) - gross_funding
        elif rid in (
            "xsec_alpha_paper",
            "xs_funding_shock_paper",
            "xs_session_vol_paper",
            "xs_clv_pressure_paper",
            "xs_funding_vr_paper",
        ) or rid.startswith("xs_"):
            if st.get("cum_price_pnl_usd") is not None:
                gross_basis_mtm = _f(st.get("cum_price_pnl_usd"))
            elif st.get("cum_dispersion_pnl_usd") is not None:
                gross_basis_mtm = _f(st.get("cum_dispersion_pnl_usd"))
            elif isinstance(st.get("summary"), dict) and st["summary"].get("price_pnl_usd") is not None:
                gross_basis_mtm = _f(st["summary"].get("price_pnl_usd"))
            else:
                gross_basis_mtm = 0.0
        elif rid == "metamodel":
            ticks_df = _read_parquet_cached(data_root / folder / "ticks.parquet", parquet_cache)
            if gross_funding == 0.0 and ticks_df is not None and not ticks_df.empty and "fund_pnl_usd" in ticks_df.columns:
                gross_funding = float(pd.to_numeric(ticks_df["fund_pnl_usd"], errors="coerce").fillna(0.0).sum())
            if sc > 0.0:
                mm_costs = abs(_f(st.get("cum_costs_usd")))
                if mm_costs == 0.0 and ticks_df is not None and not ticks_df.empty and "cost_pnl_usd" in ticks_df.columns:
                    mm_costs = float(pd.to_numeric(ticks_df["cost_pnl_usd"], errors="coerce").fillna(0.0).abs().sum())
                gross_basis_mtm = (eq - sc) + mm_costs - gross_funding
        else:
            gross_basis_mtm = _f(st.get("cum_basis_mtm_usd")) + _f(st.get("cum_pair_pnl_usd")) + _f(st.get("cum_mtm_usd"))

        idle_reserve_yield = (
            max(0.0, _f(st.get("cum_hlp_yield_usd")))
            + max(0.0, _f(st.get("cum_collateral_yield_usd")))
            + max(0.0, float(cash_info.get("reserve_yield_usd") or 0.0))
        )

        total_costs_abs = abs(_f(st.get("cum_costs_usd"), _f(st.get("cum_cost_usd")))) + abs(_f(st.get("cum_rebalance_cost_usd")))
        if rid == "listing_short_paper" and total_costs_abs == 0.0:
            summary = st.get("summary") if isinstance(st.get("summary"), dict) else {}
            total_costs_abs = abs(_f(st.get("costs_usd"), _f(summary.get("costs_usd"))))
        if rid == "metamodel" and total_costs_abs == 0.0:
            ticks_df = _read_parquet_cached(data_root / folder / "ticks.parquet", parquet_cache)
            if ticks_df is not None and not ticks_df.empty and "cost_pnl_usd" in ticks_df.columns:
                total_costs_abs = float(pd.to_numeric(ticks_df["cost_pnl_usd"], errors="coerce").fillna(0.0).abs().sum())

        explicit_fee = _f(st.get("cum_fee_usd"), _f(st.get("cum_fees_usd"), -1.0))
        explicit_slip = _f(st.get("cum_slippage_usd"), -1.0)
        if explicit_fee >= 0.0 or explicit_slip >= 0.0:
            fees_abs = max(0.0, explicit_fee) if explicit_fee >= 0.0 else max(0.0, total_costs_abs - max(0.0, explicit_slip))
            slip_abs = max(0.0, explicit_slip) if explicit_slip >= 0.0 else max(0.0, total_costs_abs - fees_abs)
        else:
            # Check trades.parquet for explicit fee_usd / slippage_usd breakdown
            tr_df = _read_parquet_cached(data_root / folder / "trades.parquet", parquet_cache)
            tr_fee_sum = 0.0
            tr_slip_sum = 0.0
            if tr_df is not None and not tr_df.empty:
                if "fee_usd" in tr_df.columns:
                    tr_fee_sum += float(pd.to_numeric(tr_df["fee_usd"], errors="coerce").fillna(0.0).abs().sum())
                if "slippage_usd" in tr_df.columns:
                    tr_slip_sum += float(pd.to_numeric(tr_df["slippage_usd"], errors="coerce").fillna(0.0).abs().sum())
                if "exit_fee_usd" in tr_df.columns:
                    tr_fee_sum += float(pd.to_numeric(tr_df["exit_fee_usd"], errors="coerce").fillna(0.0).abs().sum())
                if "exit_slippage_usd" in tr_df.columns:
                    tr_slip_sum += float(pd.to_numeric(tr_df["exit_slippage_usd"], errors="coerce").fillna(0.0).abs().sum())
            if tr_slip_sum > 0.0:
                if tr_fee_sum + tr_slip_sum > 0.0 and total_costs_abs > 0.0:
                    scale_c = total_costs_abs / (tr_fee_sum + tr_slip_sum)
                    fees_abs = tr_fee_sum * scale_c
                    slip_abs = tr_slip_sum * scale_c
                else:
                    fees_abs = max(0.0, total_costs_abs - tr_slip_sum)
                    slip_abs = min(total_costs_abs, tr_slip_sum) if total_costs_abs > 0.0 else tr_slip_sum
            else:
                fees_abs = total_costs_abs
                slip_abs = 0.0

        total_costs_eff = fees_abs + slip_abs
        if (
            (rid == "xsec_alpha_paper" or rid.startswith("xs_"))
            and st.get("cum_price_pnl_usd") is None
            and st.get("cum_dispersion_pnl_usd") is None
            and not (isinstance(st.get("summary"), dict) and st["summary"].get("price_pnl_usd") is not None)
            and sc > 0.0
        ):
            gross_basis_mtm = (eq - sc) + total_costs_eff - gross_funding - idle_reserve_yield
        if sc > 0.0:
            net_total_pnl = eq - sc
        else:
            net_total_pnl = (gross_funding + gross_basis_mtm + idle_reserve_yield) - total_costs_eff

    total_gross_income = gross_funding + gross_basis_mtm + idle_reserve_yield
    total_costs_eff = fees_abs + slip_abs
    gross_alpha = gross_funding + gross_basis_mtm
    if total_costs_eff <= 1e-9:
        cost_ratio: float | None = 0.0
    elif gross_alpha > 1e-4:
        cost_ratio = round(total_costs_eff / gross_alpha, 2)
    else:
        cost_ratio = None

    out: dict[str, Any] = {
        "gross_funding_usd": round(gross_funding, 2),
        "gross_basis_or_pair_mtm_usd": round(gross_basis_mtm, 2),
        "idle_reserve_yield_usd": round(idle_reserve_yield, 2),
        "total_gross_income_usd": round(total_gross_income, 2),
        "entry_exit_fees_usd": _clean_zero(round(-fees_abs, 2)),
        "slippage_impact_usd": _clean_zero(round(-slip_abs, 2)),
        "total_execution_costs_usd": _clean_zero(round(-total_costs_eff, 2)),
        "net_total_pnl_usd": round(net_total_pnl, 2),
        "cost_to_gross_alpha_ratio": cost_ratio,
    }
    if rid == "autopilot":
        out["mgmt_fee_usd"] = _clean_zero(round(-mgmt_fee_abs, 2))
        out["perf_fee_usd"] = _clean_zero(round(-perf_fee_abs, 2))
        out["rebalance_cost_usd"] = _clean_zero(round(-rebal_cost, 2))
    return out


def _compute_row_neutrality_audit(
    data_root: Path,
    rid: str,
    row: dict[str, Any],
    *,
    btc_exposure: dict[str, Any] | None = None,
    net_exposure_pct: float | None = None,
    parquet_cache: dict[Path, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Compute honest market-neutrality audit (hedged structure, 24h peak directional USD/NAV%, BTC beta)."""
    folder_map = {
        "spot_perp": "hl_spot_perp_paper",
        "cross_dex": "hl_cross_dex_paper",
        "cex_dex_paper": "hl_cex_dex_paper",
        "hip3_paper": "hl_hip3_paper",
        "stat_arb_paper": "hl_stat_arb_paper",
        "boros_paper": "hl_boros_paper",
        "micro_alpha_paper": "hl_micro_alpha_paper",
        "xsec_alpha_paper": "hl_xsec_alpha_paper",
        "xs_funding_shock_paper": "hl_xs_funding_shock_paper",
        "xs_session_vol_paper": "hl_xs_session_vol_paper",
        "xs_clv_pressure_paper": "hl_xs_clv_pressure_paper",
        "xs_funding_vr_paper": "hl_xs_funding_vr_paper",
        "listing_short_paper": "hl_listing_short_paper",
        "promoted_alpha_pool_paper": "hl_promoted_alpha_pool_paper",
        "metamodel": "hl_metamodel",
        "autopilot": "hl_autopilot",
    }
    realized_beta: float | None = None
    if isinstance(btc_exposure, dict) and btc_exposure.get("beta") is not None:
        realized_beta = round(_f(btc_exposure.get("beta")), 4)

    eq = max(_f(row.get("equity_usd")), 0.0)
    is_hedged = rid not in {"crisis_cta", "mm_paper_queue"}
    max_dir_usd = 0.0
    max_dir_pct = 0.0

    if rid == "micro_alpha_paper":
        st = _read_json(data_root / "hl_micro_alpha_paper" / "state.json") or {}
        eq = max(eq, _f(st.get("equity_usd"), 25_000.0), 1.0)
        if realized_beta is None and st.get("ex_ante_beta_btc") is not None:
            realized_beta = round(_f(st.get("ex_ante_beta_btc")), 4)

        # Open naked directional notional
        open_unhedged_signed = 0.0
        open_unhedged_gross = 0.0
        any_unhedged = False
        for p in (st.get("positions") or {}).values() if isinstance(st.get("positions"), dict) else ():
            if isinstance(p, dict) and str(p.get("status") or "open").lower() != "resting_alo":
                ntl = abs(_f(p.get("notional_usd")))
                sgn = 1.0 if str(p.get("side") or "long").lower() == "long" else -1.0
                open_unhedged_signed += sgn * ntl
                open_unhedged_gross += ntl
                if ntl > 0.0:
                    any_unhedged = True
        for sp_p in (st.get("settlement_positions") or {}).values() if isinstance(st.get("settlement_positions"), dict) else ():
            if isinstance(sp_p, dict):
                ntl = abs(_f(sp_p.get("notional_usd")))
                sgn = 1.0 if str(sp_p.get("side") or "short").lower() == "long" else -1.0
                if bool(sp_p.get("beta_hedged", False)):
                    unh = abs(_f(sp_p.get("unhedged_beta_usd")))
                    open_unhedged_signed += sgn * unh
                    open_unhedged_gross += unh
                else:
                    open_unhedged_signed += sgn * ntl
                    open_unhedged_gross += ntl
                    if ntl > 0.0:
                        any_unhedged = True

        # Inspect 24h trades for unhedged naked directional legs (e.g. TRUMP / kPEPE)
        tr_df = _read_parquet_cached(data_root / "hl_micro_alpha_paper" / "trades.parquet", parquet_cache)
        peak_24h_unhedged = 0.0
        if tr_df is not None and not tr_df.empty and "action" in tr_df.columns:
            ts_col = next((c for c in ("ts_ms", "tick_ms") if c in tr_df.columns), None)
            ts_series = pd.to_numeric(tr_df[ts_col], errors="coerce") if ts_col else pd.Series(dtype=float)
            max_ts = int(ts_series.max()) if not ts_series.dropna().empty else 0
            cutoff_24h = max(0, max_ts - 86_400_000) if max_ts > 0 else 0
            by_tick_unhedged: dict[int, float] = {}
            for rec in tr_df.to_dict(orient="records"):
                act = str(rec.get("action") or "").upper()
                if act not in {"OPEN", "SETTLEMENT_OPEN", "FILL"}:
                    continue
                t_ms = int(_f(rec.get("ts_ms") or rec.get("tick_ms")))
                if cutoff_24h > 0 and t_ms > 0 and t_ms < cutoff_24h:
                    continue
                ntl = abs(_f(rec.get("notional_usd")))
                if ntl <= 0.0:
                    continue
                is_b_hedged = bool(rec.get("beta_hedged", False))
                if not is_b_hedged:
                    any_unhedged = True
                    bucket = t_ms // 60_000 if t_ms > 0 else 0
                    by_tick_unhedged[bucket] = by_tick_unhedged.get(bucket, 0.0) + ntl
                else:
                    unh_b = abs(_f(rec.get("avg_unhedged_beta_usd"), _f(rec.get("unhedged_beta_usd"), 0.0)))
                    if unh_b > 0.0:
                        bucket = t_ms // 60_000 if t_ms > 0 else 0
                        by_tick_unhedged[bucket] = by_tick_unhedged.get(bucket, 0.0) + unh_b
            if by_tick_unhedged:
                peak_24h_unhedged = max(by_tick_unhedged.values())

        state_unhedged = max(0.0, _f(st.get("avg_unhedged_beta_usd")))
        if state_unhedged > 0.0:
            any_unhedged = True
        max_dir_usd = max(abs(open_unhedged_signed), open_unhedged_gross, peak_24h_unhedged, state_unhedged)
        max_dir_pct = (max_dir_usd / eq) * 100.0 if eq > 0.0 else 0.0
        is_hedged = not any_unhedged
    elif rid == "crisis_cta":
        ap_st = _read_json(data_root / "hl_autopilot" / "state.json") or {}
        cta_st = ap_st.get("cta_state") if isinstance(ap_st.get("cta_state"), dict) else {}
        cta_w = cta_st.get("weights") if isinstance(cta_st.get("weights"), dict) else {}
        cta_alloc = max(eq, _f((ap_st.get("sleeve_allocations_usd") or {}).get("crisis_cta")), 0.0)
        net_w = abs(sum(_f(w) for w in cta_w.values()))
        max_dir_usd = cta_alloc * net_w
        max_dir_pct = net_w * 100.0
        is_hedged = False
    elif rid == "mm_paper_queue":
        mm_doc = _read_json(data_root / "hl_mm_paper_queue" / "summary.json") or _read_json(data_root / "hl_mm_testnet" / "summary.json") or {}
        summaries = mm_doc.get("summaries") if isinstance(mm_doc.get("summaries"), dict) else {}
        net_inv = abs(sum(_f(c.get("inventory_usd")) for c in summaries.values() if isinstance(c, dict)))
        eq = max(eq, _f(mm_doc.get("equity_usd"), _f(mm_doc.get("starting_capital_usd"), 10_000.0)), 1.0)
        max_dir_usd = net_inv
        max_dir_pct = (net_inv / eq) * 100.0 if eq > 0.0 else 0.0
        is_hedged = False
    elif rid == "testnet_alo_live":
        tn_risk = _read_json(data_root / "hl_testnet_risk" / "latest.json") or {}
        eq = max(eq, _f(tn_risk.get("equity_usd")), 1.0)
        from hl_quant.hl_diagnostics_doctor import extract_testnet_net_delta_pct

        nd_p = extract_testnet_net_delta_pct(tn_risk)
        if nd_p is not None:
            max_dir_pct = abs(nd_p)
        elif net_exposure_pct is not None:
            max_dir_pct = abs(float(net_exposure_pct))
        max_dir_usd = eq * (max_dir_pct / 100.0)
    else:
        folder = folder_map.get(rid)
        st = (_read_json(data_root / folder / "state.json") if folder else None) or {}
        rt = st.get("risk_telemetry") if isinstance(st.get("risk_telemetry"), dict) else {}
        if realized_beta is None:
            eb = st.get("ex_ante_beta_btc", st.get("net_btc_beta", rt.get("ex_ante_beta_btc")))
            if eb is not None and math.isfinite(_f(eb, float("nan"))):
                realized_beta = round(_f(eb), 4)
        eq = max(eq, _f(st.get("equity_usd"), _f(st.get("gross_equity_usd"), 0.0)))
        if net_exposure_pct is not None:
            cur_pct = abs(float(net_exposure_pct))
        elif st.get("net_delta_pct") is not None:
            cur_pct = abs(_f(st.get("net_delta_pct"), 0.0))
        elif rt.get("net_delta_pct") is not None or rt.get("net_directional_exposure_pct") is not None:
            cur_pct = abs(_f(rt.get("net_delta_pct"), _f(rt.get("net_directional_exposure_pct"), 0.0)))
        elif st.get("net_dollar_exposure_usd") is not None and eq > 0.0:
            cur_pct = abs(_f(st.get("net_dollar_exposure_usd"), 0.0) / eq * 100.0)
        elif rid == "listing_short_paper" and isinstance(st.get("positions"), dict) and eq > 0.0:
            ls_net_usd = sum(
                _f(p.get("btc_size")) * (_f(p.get("last_btc_px")) or _f(p.get("btc_entry_px")))
                - _f(p.get("size")) * (_f(p.get("last_mark_px")) or _f(p.get("entry_px")))
                for p in st["positions"].values()
                if isinstance(p, dict)
            )
            cur_pct = abs(ls_net_usd / eq * 100.0)
        else:
            cur_pct = 0.0
        peak_pct = cur_pct
        if folder:
            t_df = _read_parquet_cached(data_root / folder / "ticks.parquet", parquet_cache)
            if t_df is not None and not t_df.empty:
                nd_col = next((c for c in ("net_delta_pct", "net_exposure_pct", "net_directional_exposure_pct") if c in t_df.columns), None)
                ts_col = next((c for c in ("tick_ms", "ts_ms") if c in t_df.columns), None)
                sub = t_df
                if ts_col:
                    ts_v = pd.to_numeric(t_df[ts_col], errors="coerce")
                    if not ts_v.dropna().empty:
                        sub = t_df[ts_v >= float(ts_v.max()) - 86_400_000.0]
                if nd_col:
                    nd_vals = pd.to_numeric(sub[nd_col], errors="coerce").dropna().abs()
                    if not nd_vals.empty:
                        peak_pct = max(peak_pct, float(nd_vals.max()))
                elif "net_dollar_exposure_usd" in sub.columns and "equity_usd" in sub.columns:
                    nd_u = pd.to_numeric(sub["net_dollar_exposure_usd"], errors="coerce")
                    eq_s = pd.to_numeric(sub["equity_usd"], errors="coerce").replace(0.0, np.nan)
                    nd_vals = (nd_u / eq_s * 100.0).dropna().abs()
                    if not nd_vals.empty:
                        peak_pct = max(peak_pct, float(nd_vals.max()))
        max_dir_pct = peak_pct
        max_dir_usd = eq * (max_dir_pct / 100.0) if eq > 0.0 else 0.0

    return {
        "is_hedged_structure": bool(is_hedged),
        "max_net_directional_usd_24h": round(max_dir_usd, 2),
        "max_net_directional_pct_nav": round(max_dir_pct, 2),
        "realized_beta_btc": realized_beta,
    }


def _compute_metrics_by_window(
    row: dict[str, Any],
    curve: dict[str, Any] | None,
    cutoff_ms: int,
    *,
    intraday: tuple[list[str], list[float]] | None = None,
) -> dict[str, Any]:
    net_rets = row.get("net_returns") if isinstance(row.get("net_returns"), dict) else {}

    def _parse_series(raw_dates: list[Any], raw_shares: list[Any]) -> tuple[list[datetime], list[float]]:
        dts: list[datetime] = []
        vals: list[float] = []
        for dt_s, sh in zip(raw_dates, raw_shares, strict=False):
            dt = _to_utc_dt(str(dt_s))
            val = _f(sh, float("nan"))
            if dt is not None and math.isfinite(val) and val > 0.0:
                dts.append(dt)
                vals.append(val)
        return dts, vals

    intra_dts: list[datetime] = []
    intra_vals: list[float] = []
    if intraday is not None:
        intra_dts, intra_vals = _parse_series(intraday[0], intraday[1])

    curve_dts: list[datetime] = []
    curve_vals: list[float] = []
    if isinstance(curve, dict):
        c_dates = curve.get("dates") or []
        c_shares = curve.get("net_shares") or curve.get("gross_shares") or []
        if c_dates and len(c_dates) == len(c_shares):
            curve_dts, curve_vals = _parse_series(c_dates, c_shares)

    # 24h return: compute from intraday observations first, falling back to daily curve closes
    ret_24h: float | None = net_rets.get("24h", net_rets.get("1d"))
    if ret_24h is None:
        if len(intra_dts) >= 2:
            r24, _ = _window_return(intra_dts, intra_vals, days_back=1)
            if r24 is not None:
                ret_24h = round(r24, 4)
        if ret_24h is None and len(curve_dts) >= 2:
            r24_c, _ = _window_return(curve_dts, curve_vals, days_back=1)
            if r24_c is not None:
                ret_24h = round(r24_c, 4)

    # since_deploy return: prefer exact intraday timestamp cutoff when available, else daily curve
    since_deploy_ret: float | None = net_rets.get("all_time")
    if cutoff_ms > 0:
        since_deploy_ret = None
        if intra_dts:
            pts = [(int(dt.timestamp() * 1000.0), v) for dt, v in zip(intra_dts, intra_vals, strict=False)]
            before_or_at = [v for ts, v in pts if ts <= cutoff_ms]
            after_or_at = [v for ts, v in pts if ts >= cutoff_ms]
            if before_or_at and after_or_at:
                anchor = before_or_at[-1]
                since_deploy_ret = round(((after_or_at[-1] / anchor) - 1.0) * 100.0, 4) if anchor > 0.0 else None
            elif len(after_or_at) >= 2 and after_or_at[0] > 0.0:
                since_deploy_ret = round(((after_or_at[-1] / after_or_at[0]) - 1.0) * 100.0, 4)
            elif len(after_or_at) == 1:
                since_deploy_ret = 0.0
        elif isinstance(curve, dict):
            dates = curve.get("dates") or []
            shares = curve.get("net_shares") or curve.get("gross_shares") or []
            if dates and len(dates) == len(shares):
                cutoff_day = datetime.fromtimestamp(cutoff_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                sliced = [
                    float(sh)
                    for dt, sh in zip(dates, shares, strict=False)
                    if str(dt)[:10] >= cutoff_day and sh is not None and math.isfinite(_f(sh, float("nan")))
                ]
                if len(sliced) >= 2 and sliced[0] > 0.0:
                    since_deploy_ret = round(((sliced[-1] / sliced[0]) - 1.0) * 100.0, 4)
                elif len(sliced) == 1:
                    since_deploy_ret = 0.0

    return {
        "itd": {"return_pct": net_rets.get("all_time")},
        "7d": {"return_pct": net_rets.get("7d")},
        "24h": {"return_pct": ret_24h},
        "since_deploy": {"return_pct": since_deploy_ret},
    }


def _slice_and_rebase_curve(curve: dict[str, Any], cutoff_ms: int) -> dict[str, Any]:
    """Slice a daily/intraday curve to ``>= cutoff_ms`` and rebase gross/net shares to ``1.0`` at window start."""
    if cutoff_ms <= 0:
        return curve
    dates = list(curve.get("dates") or [])
    gross = list(curve.get("gross_shares") or [])
    net_raw = curve.get("net_shares")
    net = list(net_raw) if isinstance(net_raw, list) else None
    if not dates or len(dates) != len(gross):
        return curve
    cutoff_day = datetime.fromtimestamp(cutoff_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    keep_idx: list[int] = []
    for i, d in enumerate(dates):
        ds = str(d or "").strip()
        if len(ds) > 10:
            dt = _to_utc_dt(ds)
            if dt is not None and int(dt.timestamp() * 1000.0) >= cutoff_ms:
                keep_idx.append(i)
        elif ds[:10] >= cutoff_day:
            keep_idx.append(i)
    out = dict(curve)
    if not keep_idx:
        out["dates"] = []
        out["gross_shares"] = []
        if net is not None:
            out["net_shares"] = []
        out["inception_share"] = 1.0
        return out
    s_dates = [dates[i] for i in keep_idx]
    s_gross_raw = [float(gross[i]) for i in keep_idx]
    base_g = s_gross_raw[0] if (s_gross_raw and s_gross_raw[0] > 0.0) else 1.0
    out["dates"] = s_dates
    out["gross_shares"] = [round(v / base_g, 6) for v in s_gross_raw]
    if net is not None and len(net) == len(dates):
        s_net_raw = [float(net[i]) for i in keep_idx]
        base_n = s_net_raw[0] if (s_net_raw and s_net_raw[0] > 0.0) else 1.0
        out["net_shares"] = [round(v / base_n, 6) for v in s_net_raw]
    out["inception_share"] = 1.0
    return out


def build_desk_analytics_payload(
    data_root: Path,
    *,
    window: str = "itd",
    build_sha: str | None = None,
    built_at: str | None = None,
    epoch_id: str | None = None,
) -> dict[str, Any]:
    """Assemble the complete Neutral-Trade-style ``/api/v1/analytics`` JSON payload."""
    from hl_quant.hl_diagnostics_doctor import (
        canonical_strategy_id,
        resolve_deploy_epoch,
        resolve_tier0_benchmark_apr,
        resolve_window_cutoff_ms,
        strategy_mode,
    )

    deploy_epoch = resolve_deploy_epoch(data_root, build_sha=build_sha, built_at=built_at, epoch_id=epoch_id)
    norm_window, window_cutoff_ms = resolve_window_cutoff_ms(window, deploy_epoch=deploy_epoch)
    deploy_cutoff_ms = int(_f(deploy_epoch.get("cutoff_ms")))
    tier0_apr = resolve_tier0_benchmark_apr(data_root)
    eff_exp_ids = _effective_experimental_analytics_ids(data_root)
    mm_pq_dir = (
        data_root / "hl_mm_paper_queue"
        if (
            (data_root / "hl_mm_paper_queue" / "ticks.parquet").is_file()
            or (data_root / "hl_mm_paper_queue" / "summary.json").is_file()
        )
        else data_root / "hl_mm_testnet"
    )
    strategy_specs = [
        {
            "id": "autopilot",
            "name": STRATEGY_NAMES["autopilot"],
            "category": "Master Vault",
            "ticks": data_root / "hl_autopilot" / "ticks.parquet",
            "state": data_root / "hl_autopilot" / "state.json",
            "net_col": "net_equity_usd",
            "mgmt": 1.0,
            "perf": 10.0,
        },
        {
            "id": "spot_perp",
            "name": STRATEGY_NAMES["spot_perp"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_spot_perp_paper" / "ticks.parquet",
            "state": data_root / "hl_spot_perp_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "cross_dex",
            "name": STRATEGY_NAMES["cross_dex"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_cross_dex_paper" / "ticks.parquet",
            "state": data_root / "hl_cross_dex_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "cex_dex_paper",
            "name": STRATEGY_NAMES["cex_dex_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_cex_dex_paper" / "ticks.parquet",
            "state": data_root / "hl_cex_dex_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "stat_arb_paper",
            "name": STRATEGY_NAMES["stat_arb_paper"],
            "category": "Stat-Arb",
            "ticks": data_root / "hl_stat_arb_paper" / "ticks.parquet",
            "state": data_root / "hl_stat_arb_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "hip3_paper",
            "name": STRATEGY_NAMES["hip3_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_hip3_paper" / "ticks.parquet",
            "state": data_root / "hl_hip3_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "boros_paper",
            "name": STRATEGY_NAMES["boros_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_boros_paper" / "ticks.parquet",
            "state": data_root / "hl_boros_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "micro_alpha_paper",
            "name": STRATEGY_NAMES["micro_alpha_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_micro_alpha_paper" / "ticks.parquet",
            "state": data_root / "hl_micro_alpha_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "xsec_alpha_paper",
            "name": STRATEGY_NAMES["xsec_alpha_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_xsec_alpha_paper" / "ticks.parquet",
            "state": data_root / "hl_xsec_alpha_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "xs_funding_shock_paper",
            "name": STRATEGY_NAMES["xs_funding_shock_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_xs_funding_shock_paper" / "ticks.parquet",
            "state": data_root / "hl_xs_funding_shock_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "xs_session_vol_paper",
            "name": STRATEGY_NAMES["xs_session_vol_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_xs_session_vol_paper" / "ticks.parquet",
            "state": data_root / "hl_xs_session_vol_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "xs_clv_pressure_paper",
            "name": STRATEGY_NAMES["xs_clv_pressure_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_xs_clv_pressure_paper" / "ticks.parquet",
            "state": data_root / "hl_xs_clv_pressure_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "xs_funding_vr_paper",
            "name": STRATEGY_NAMES["xs_funding_vr_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_xs_funding_vr_paper" / "ticks.parquet",
            "state": data_root / "hl_xs_funding_vr_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "listing_short_paper",
            "name": STRATEGY_NAMES["listing_short_paper"],
            "category": "Event Driven",
            "ticks": data_root / "hl_listing_short_paper" / "ticks.parquet",
            "state": data_root / "hl_listing_short_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "promoted_alpha_pool_paper",
            "name": STRATEGY_NAMES["promoted_alpha_pool_paper"],
            "category": "Market Neutral",
            "ticks": data_root / "hl_promoted_alpha_pool_paper" / "ticks.parquet",
            "state": data_root / "hl_promoted_alpha_pool_paper" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "metamodel",
            "name": STRATEGY_NAMES["metamodel"],
            "category": "Market Neutral (Obs)",
            "ticks": data_root / "hl_metamodel" / "ticks.parquet",
            "state": data_root / "hl_metamodel" / "state.json",
            "net_col": None,
            "mgmt": 1.0,
            "perf": 20.0,
        },
        {
            "id": "mm_paper_queue",
            "name": STRATEGY_NAMES["mm_paper_queue"],
            "category": "Experiments",
            "ticks": mm_pq_dir / "ticks.parquet",
            "state": mm_pq_dir / "summary.json",
            "net_col": None,
            "mgmt": 0.0,
            "perf": 0.0,
        },
    ]

    leaderboard: list[dict[str, Any]] = []
    curves: dict[str, dict[str, Any]] = {}
    intraday_map: dict[str, tuple[list[str], list[float]]] = {}
    corr_inputs: dict[str, pd.Series] = {}
    ols_strat_inputs: dict[str, tuple[str, pd.Series]] = {}
    parquet_cache: dict[Path, pd.DataFrame] = {}

    for spec in strategy_specs:
        st_spec = _read_json(spec["state"]) or {}
        cryst_mode = str(st_spec.get("perf_fee_crystallization") or "quarter").strip().lower()
        if cryst_mode not in ("quarter", "month", "step"):
            cryst_mode = "quarter"
        dates, gross_s, net_s, cur_eq = _load_daily_share_series_from_ticks(
            spec["ticks"], spec["state"], net_col=spec["net_col"], parquet_cache=parquet_cache
        )
        if not dates:
            continue
        intra_dates, intra_g, intra_n = _load_intraday_share_series(
            spec["ticks"],
            spec["state"],
            net_col=spec["net_col"],
            mgmt_fee_pct=spec["mgmt"],
            perf_fee_pct=spec["perf"],
            crystallization=cryst_mode,
            parquet_cache=parquet_cache,
        )
        # Loader divides by starting_capital_usd (or the first equity if absent) -> inception share 1.0.
        # Derive daily net_s from exact intraday timestamps (periodic HWM + exact elapsed hours) when available
        # so multi-day histories never overcharge a full 24h day-1 management fee before launch.
        if net_s is None:
            if intra_dates and intra_n and len(intra_dates) == len(intra_n):
                if len(dates) == len(intra_dates) and dates == intra_dates:
                    net_s = list(intra_n)
                else:
                    intra_by_day: dict[str, float] = {}
                    for d_iso, nv in zip(intra_dates, intra_n, strict=False):
                        intra_by_day[d_iso[:10]] = nv
                    if all(d[:10] in intra_by_day for d in dates):
                        net_s = [intra_by_day[d[:10]] for d in dates]
            if net_s is None:
                net_s = simulate_net_series_from_inception(
                    dates,
                    gross_s,
                    inception_share=1.0,
                    mgmt_fee_annual_pct=spec["mgmt"],
                    perf_fee_pct=spec["perf"],
                    crystallization=cryst_mode,
                )
        row = compute_series_performance(
            strategy_id=spec["id"],
            name=spec["name"],
            category=spec["category"],
            dates=dates,
            gross_shares=gross_s,
            net_shares=net_s,
            equity_usd=cur_eq,
            mgmt_fee_pct=spec["mgmt"],
            perf_fee_pct=spec["perf"],
            is_benchmark=False,
            inception_share=1.0,
            intraday_dates=intra_dates or None,
            intraday_gross_shares=intra_g or None,
            intraday_net_shares=intra_n,
        )
        row["is_experimental"] = bool(spec["id"] in eff_exp_ids)
        leaderboard.append(row)
        if intra_dates and (intra_n or intra_g):
            intraday_map[spec["id"]] = (list(intra_dates), list(intra_n or intra_g))
        curve_dates, curve_g, curve_n = _with_inception_anchor(dates, gross_s, net_s)
        curves[spec["id"]] = {
            "id": spec["id"],
            "strategy_id": canonical_strategy_id(spec["id"]),
            "mode": strategy_mode(spec["id"]),
            "name": spec["name"],
            "category": spec["category"],
            "is_benchmark": False,
            "is_experimental": bool(spec["id"] in eff_exp_ids),
            "dates": curve_dates,
            "gross_shares": curve_g,
            "net_shares": curve_n,
            "inception_share": 1.0,
        }
        # Normalize date index to YYYY-MM-DD for cross-strategy correlation & benchmark OLS
        day_keys = [d[:10] for d in dates]
        ser = pd.Series(gross_s, index=day_keys).groupby(level=0).last()
        corr_inputs[spec["id"]] = ser
        ols_strat_inputs[spec["id"]] = (spec["name"], ser)

    ap_doc_cta = _read_json(data_root / "hl_autopilot" / "state.json")
    if isinstance(ap_doc_cta, dict):
        cta_st = ap_doc_cta.get("cta_state") if isinstance(ap_doc_cta.get("cta_state"), dict) else {}
        cta_alloc = _f((ap_doc_cta.get("sleeve_allocations_usd") or {}).get("crisis_cta"))
        cta_pnl = _f(cta_st.get("cum_pnl_usd"))
        cta_weights = cta_st.get("weights") if isinstance(cta_st.get("weights"), dict) else {}
        if cta_alloc > 0.0 or cta_pnl != 0.0 or cta_weights:
            cta_eq = round(cta_alloc, 2) if cta_alloc > 0.0 else round(max(0.0, cta_pnl), 2)
            cta_base = max(cta_alloc - cta_pnl, 1.0) if cta_alloc > 0.0 else 1.0
            cta_ret = round((cta_pnl / cta_base) * 100.0, 2) if cta_alloc > 0.0 else 0.0
            cta_share = round(1.0 + (cta_ret / 100.0), 6)
            cta_ts = int(_f(ap_doc_cta.get("last_tick_ms")))
            cta_day = (
                datetime.fromtimestamp(cta_ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                if cta_ts > 0
                else datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
            )
            cta_dates: list[str] = [cta_day]
            cta_shares: list[float] = [cta_share]
            cta_intra_dates: list[str] = []
            cta_intra_shares: list[float] = []
            has_compounded_cta = False
            ap_ticks_cta = _read_parquet_cached(data_root / "hl_autopilot" / "ticks.parquet", parquet_cache)
            if ap_ticks_cta is not None and not ap_ticks_cta.empty:
                ts_col_cta = next((c for c in ("tick_ms", "ts_ms") if c in ap_ticks_cta.columns), None)
                if ts_col_cta:
                    if "cta_net_ret_pct" in ap_ticks_cta.columns:
                        cta_df = ap_ticks_cta[[ts_col_cta, "cta_net_ret_pct"]].copy()
                        cta_df[ts_col_cta] = pd.to_numeric(cta_df[ts_col_cta], errors="coerce")
                        cta_df["cta_net_ret_pct"] = pd.to_numeric(cta_df["cta_net_ret_pct"], errors="coerce")
                        cta_df = cta_df.dropna(subset=[ts_col_cta])
                        cta_df = cta_df[cta_df[ts_col_cta] > 0.0].sort_values(ts_col_cta).drop_duplicates(subset=[ts_col_cta], keep="last")
                        finite_rets = cta_df["cta_net_ret_pct"].dropna()
                        has_nonzero_cta = bool((finite_rets.abs() > 1e-12).any()) if not finite_rets.empty else False
                        if not cta_df.empty and (has_nonzero_cta or abs(cta_pnl) <= 1e-9):
                            comp_share = 1.0
                            day_close_map: dict[str, float] = {}
                            for row_ts, row_ret in zip(
                                cta_df[ts_col_cta].tolist(),
                                cta_df["cta_net_ret_pct"].tolist(),
                                strict=False,
                            ):
                                ms_i = int(_f(row_ts))
                                if ms_i <= 0:
                                    continue
                                r_pct = _f(row_ret, 0.0)
                                comp_share *= max(0.01, 1.0 + (r_pct / 100.0))
                                sh_val = round(comp_share, 6)
                                dt_u = datetime.fromtimestamp(ms_i / 1000.0, tz=timezone.utc)
                                day_close_map[dt_u.strftime("%Y-%m-%d")] = sh_val
                                cta_intra_dates.append(dt_u.isoformat())
                                cta_intra_shares.append(sh_val)
                            if day_close_map:
                                cta_dates = sorted(day_close_map.keys())
                                cta_shares = [day_close_map[d] for d in cta_dates]
                                if cta_day and cta_dates[-1] < cta_day:
                                    cta_dates.append(cta_day)
                                    cta_shares.append(cta_shares[-1])
                                has_compounded_cta = True
                    if not has_compounded_cta:
                        raw_days = sorted(
                            {
                                datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                                for ms in ap_ticks_cta[ts_col_cta].dropna().tolist()
                                if _f(ms) > 0.0
                            }
                        )
                        if cta_day and (not raw_days or raw_days[-1] < cta_day):
                            raw_days.append(cta_day)
                        if len(raw_days) >= 2:
                            cta_dates = raw_days
                            n_d = len(raw_days)
                            cta_shares = [
                                round(1.0 + ((cta_share - 1.0) * (idx / max(n_d - 1, 1))), 6)
                                for idx in range(n_d)
                            ]
            cta_row = compute_series_performance(
                strategy_id="crisis_cta",
                name=STRATEGY_NAMES["crisis_cta"],
                category="Directional CTA",
                dates=cta_dates,
                gross_shares=cta_shares,
                net_shares=cta_shares,
                equity_usd=cta_eq,
                mgmt_fee_pct=0.0,
                perf_fee_pct=0.0,
                is_benchmark=False,
                inception_share=1.0,
                intraday_dates=cta_intra_dates or None,
                intraday_gross_shares=cta_intra_shares or None,
                intraday_net_shares=cta_intra_shares or None,
            )
            cta_row["fee_schedule"] = "Internal Autopilot Sleeve"
            cta_row["is_experimental"] = False
            if not has_compounded_cta:
                cta_row["gross_returns"]["all_time"] = cta_ret
                cta_row["net_returns"]["all_time"] = cta_ret
            leaderboard.append(cta_row)
            if cta_intra_dates and cta_intra_shares:
                intraday_map["crisis_cta"] = (list(cta_intra_dates), list(cta_intra_shares))
            cta_c_dates, cta_c_g, cta_c_n = _with_inception_anchor(cta_dates, cta_shares, cta_shares)
            curves["crisis_cta"] = {
                "id": "crisis_cta",
                "strategy_id": canonical_strategy_id("crisis_cta"),
                "mode": strategy_mode("crisis_cta"),
                "name": STRATEGY_NAMES["crisis_cta"],
                "category": "Directional CTA",
                "is_benchmark": False,
                "is_experimental": False,
                "dates": cta_c_dates,
                "gross_shares": cta_c_g,
                "net_shares": cta_c_n,
                "inception_share": 1.0,
            }
            if len(cta_dates) >= 2:
                cta_ser = pd.Series(cta_shares, index=[d[:10] for d in cta_dates]).groupby(level=0).last()
                corr_inputs["crisis_cta"] = cta_ser
                ols_strat_inputs["crisis_cta"] = (STRATEGY_NAMES["crisis_cta"], cta_ser)

    tn_dates, tn_gross, tn_intra_d, tn_intra_g, tn_eq, tn_persisted_dd, tn_persisted_cur_dd = _load_testnet_live_series(
        data_root
    )
    if tn_dates and tn_gross:
        tn_row = compute_series_performance(
            strategy_id="testnet_alo_live",
            name=STRATEGY_NAMES["testnet_alo_live"],
            category="Live Testnet",
            dates=tn_dates,
            gross_shares=tn_gross,
            net_shares=tn_gross,
            equity_usd=tn_eq,
            mgmt_fee_pct=0.0,
            perf_fee_pct=0.0,
            is_benchmark=False,
            inception_share=1.0,
            intraday_dates=tn_intra_d or None,
            intraday_gross_shares=tn_intra_g or None,
            intraday_net_shares=tn_intra_g or None,
        )
        tn_row["fee_schedule"] = "Live Testnet (Maker ALO)"
        if tn_persisted_cur_dd > _f(tn_row.get("current_dd_gross_pct")):
            tn_row["current_dd_gross_pct"] = tn_persisted_cur_dd
            tn_row["current_dd_net_pct"] = tn_persisted_cur_dd
        eff_tn_max_dd = max(tn_persisted_dd, _f(tn_row.get("current_dd_gross_pct")))
        if eff_tn_max_dd > _f(tn_row.get("max_dd_gross_pct")):
            tn_row["max_dd_gross_pct"] = eff_tn_max_dd
            tn_row["max_dd_net_pct"] = eff_tn_max_dd
        tn_row["is_experimental"] = True
        leaderboard.append(tn_row)
        if tn_intra_d and tn_intra_g:
            intraday_map["testnet_alo_live"] = (list(tn_intra_d), list(tn_intra_g))
        tn_c_dates, tn_c_g, tn_c_n = _with_inception_anchor(tn_dates, tn_gross, tn_gross)
        curves["testnet_alo_live"] = {
            "id": "testnet_alo_live",
            "strategy_id": canonical_strategy_id("testnet_alo_live"),
            "mode": strategy_mode("testnet_alo_live"),
            "name": STRATEGY_NAMES["testnet_alo_live"],
            "category": "Live Testnet",
            "is_benchmark": False,
            "is_experimental": True,
            "dates": tn_c_dates,
            "gross_shares": tn_c_g,
            "net_shares": tn_c_n,
            "inception_share": 1.0,
        }
        tn_day_keys = [d[:10] for d in tn_dates]
        tn_ser = pd.Series(tn_gross, index=tn_day_keys).groupby(level=0).last()
        corr_inputs["testnet_alo_live"] = tn_ser
        ols_strat_inputs["testnet_alo_live"] = (STRATEGY_NAMES["testnet_alo_live"], tn_ser)

    # Buy & Hold benchmarks (no fees), aligned to latest observed strategy UTC calendar day
    latest_strat_day = max(
        (str(ser.index[-1]) for ser in corr_inputs.values() if not ser.empty),
        default=None,
    )
    benchmarks = _load_benchmarks(data_root, latest_strat_day=latest_strat_day)
    market_exposure: dict[str, Any] = {}
    for sym, (b_dates, b_closes) in benchmarks.items():
        b_id = f"bench_{sym.lower()}"
        base_px = b_closes[0]
        b_shares = [round(px / base_px, 6) for px in b_closes]
        b_row = compute_series_performance(
            strategy_id=b_id,
            name=f"{sym} (Buy & Hold)",
            category="Benchmark",
            dates=b_dates,
            gross_shares=b_shares,
            net_shares=b_shares,
            equity_usd=None,  # a buy & hold benchmark has no NAV; its price is in spot_price_usd
            mgmt_fee_pct=0.0,
            perf_fee_pct=0.0,
            is_benchmark=True,
        )
        b_row["spot_price_usd"] = round(b_closes[-1], 4)
        leaderboard.append(b_row)
        curves[b_id] = {
            "id": b_id,
            "name": f"{sym} (Buy & Hold)",
            "category": "Benchmark",
            "is_benchmark": True,
            "dates": b_dates,
            "gross_shares": b_shares,
            "net_shares": b_shares,
        }
        if sym in ("BTC", "ETH", "HYPE", "PAXG"):
            f_ser = pd.Series(b_shares, index=[d[:10] for d in b_dates]).groupby(level=0).last()
            market_exposure[sym] = compute_ols_market_exposure(
                ols_strat_inputs, f_ser, factor_name=sym
            )

    correlation = compute_correlation_matrix(corr_inputs)
    correlation["labels"] = {row["id"]: row["name"] for row in leaderboard if row["id"] in corr_inputs}
    risk_exposure = build_consolidated_risk_exposure(data_root, parquet_cache=parquet_cache)

    btc_exp_by_id = {
        str(erow["id"]): erow
        for erow in ((market_exposure.get("BTC") or {}).get("rows") or [])
        if isinstance(erow, dict) and erow.get("id")
    }
    nav_guards_by_id = {
        str(lrow["id"]): int(_f(lrow.get("nav_guard_triggers")))
        for lrow in (risk_exposure.get("leverage_by_strategy") or [])
        if isinstance(lrow, dict) and lrow.get("id")
    }
    net_exp_by_id = {
        str(lrow["id"]): lrow.get("net_exposure_pct")
        for lrow in (risk_exposure.get("leverage_by_strategy") or [])
        if isinstance(lrow, dict) and lrow.get("id") and lrow.get("net_exposure_pct") is not None
    }

    child_caps: dict[str, float] = {}
    strategy_readiness: list[dict[str, Any]] = []
    # Pass 1: non-autopilot strategies so autopilot can sum child capacities
    for row in leaderboard:
        if row.get("is_benchmark") or row.get("id") == "autopilot":
            continue
        rid = str(row["id"])
        neutrality_audit = _compute_row_neutrality_audit(
            data_root,
            rid,
            row,
            btc_exposure=btc_exp_by_id.get(rid),
            net_exposure_pct=net_exp_by_id.get(rid),
            parquet_cache=parquet_cache,
        )
        row["neutrality_audit"] = neutrality_audit
        row_for_rd = (
            {**row, "net_exposure_pct": net_exp_by_id[rid]}
            if rid in net_exp_by_id and row.get("net_delta_pct") is None and row.get("net_exposure_pct") is None
            else row
        )
        rd, cap = compute_strategy_readiness_and_capacity(
            data_root,
            row_for_rd,
            btc_exposure=btc_exp_by_id.get(rid),
            nav_guard_triggers=nav_guards_by_id.get(rid, 0),
            parquet_cache=parquet_cache,
        )
        row["readiness"] = rd
        row["capacity"] = cap
        row["strategy_id"] = canonical_strategy_id(rid)
        row["mode"] = strategy_mode(rid)
        row["metrics_by_window"] = _compute_metrics_by_window(
            row, curves.get(rid), deploy_cutoff_ms, intraday=intraday_map.get(rid)
        )
        idle_drag, cap_eff = _compute_row_idle_cash_and_capital_eff(data_root, rid, tier0_apr)
        if idle_drag is not None:
            row["idle_cash_drag"] = idle_drag
        if cap_eff is not None:
            row["capital_efficiency"] = cap_eff
        row["pnl_bridge"] = _compute_row_pnl_bridge(
            data_root, rid, row, tier0_apr=tier0_apr, parquet_cache=parquet_cache
        )
        if rid == "micro_alpha_paper":
            ma_st = _read_json(data_root / "hl_micro_alpha_paper" / "state.json") or {}
            ma_sum = ma_st.get("summary") if isinstance(ma_st.get("summary"), dict) else {}
            raw_unh = max(0.0, _f(ma_st.get("avg_unhedged_beta_usd"), _f(ma_sum.get("avg_unhedged_beta_usd"), 0.0)))
            row["avg_unhedged_beta_usd"] = round(
                raw_unh if raw_unh > 0.0 else float(neutrality_audit["max_net_directional_usd_24h"]),
                4,
            )
        if rid in ("spot_perp", "cross_dex", "hip3_paper"):
            child_caps[rid] = _f(cap.get("capacity_cap_usd"))
        strategy_readiness.append(
            {
                "id": rid,
                "strategy_id": canonical_strategy_id(rid),
                "mode": strategy_mode(rid),
                "name": row["name"],
                "is_experimental": bool(rid in eff_exp_ids),
                **rd,
                **cap,
            }
        )

    # Pass 2: autopilot master vault + compounding historical Tier-0 benchmark comparison
    tier0_benchmark: dict[str, Any] | None = None
    for row in leaderboard:
        if row.get("id") == "autopilot":
            row["neutrality_audit"] = _compute_row_neutrality_audit(
                data_root,
                "autopilot",
                row,
                btc_exposure=btc_exp_by_id.get("autopilot"),
                net_exposure_pct=net_exp_by_id.get("autopilot"),
                parquet_cache=parquet_cache,
            )
            rd, cap = compute_strategy_readiness_and_capacity(
                data_root,
                row,
                btc_exposure=btc_exp_by_id.get("autopilot"),
                nav_guard_triggers=nav_guards_by_id.get("autopilot", 0),
                parquet_cache=parquet_cache,
                child_caps=child_caps,
            )
            row["readiness"] = rd
            row["capacity"] = cap
            row["strategy_id"] = "autopilot"
            row["mode"] = "paper"
            row["metrics_by_window"] = _compute_metrics_by_window(
                row, curves.get("autopilot"), deploy_cutoff_ms, intraday=intraday_map.get("autopilot")
            )
            row["pnl_bridge"] = _compute_row_pnl_bridge(
                data_root, "autopilot", row, tier0_apr=tier0_apr, parquet_cache=parquet_cache
            )
            # Compute historical compounding Tier-0 lending benchmark over Autopilot's observed tick span
            ap_ticks_df = _read_parquet_cached(data_root / "hl_autopilot" / "ticks.parquet", parquet_cache)
            ap_st_t0 = _read_json(data_root / "hl_autopilot" / "state.json") or {}
            ap_start_cap = max(_f(ap_st_t0.get("starting_capital_usd"), 250_000.0), 1.0)
            ap_net_eq = _f(ap_st_t0.get("net_equity_usd"), _f(row.get("equity_usd"), ap_start_cap))
            ap_net_ret_pct = ((ap_net_eq / ap_start_cap) - 1.0) * 100.0
            bench_share = 1.0
            total_t0_hours = 0.0
            measured_t0_hours = 0.0
            weighted_apr_sum = 0.0
            if ap_ticks_df is not None and len(ap_ticks_df) >= 2:
                ts_col_t0 = "tick_ms" if "tick_ms" in ap_ticks_df.columns else ("ts_ms" if "ts_ms" in ap_ticks_df.columns else None)
                if ts_col_t0:
                    df_t0 = ap_ticks_df.sort_values(ts_col_t0)
                    ts_vals = df_t0[ts_col_t0].astype(float).tolist()
                    has_t0_col = "tier0_lending_apr_pct" in df_t0.columns
                    apr_vals = df_t0["tier0_lending_apr_pct"].tolist() if has_t0_col else [None] * len(ts_vals)
                    for idx_t in range(1, len(ts_vals)):
                        dt_h = max(0.0, (ts_vals[idx_t] - ts_vals[idx_t - 1]) / 3_600_000.0)
                        if dt_h <= 0.0:
                            continue
                        r_apr = _f(apr_vals[idx_t], 0.0) if has_t0_col else 0.0
                        # Always integrate full elapsed horizon; only count contiguous intervals (<= 7d) with recorded rates as measured.
                        if r_apr > 0.0 and dt_h <= 168.0:
                            eff_r_apr = r_apr
                            measured_t0_hours += dt_h
                        else:
                            eff_r_apr = tier0_apr
                        bench_share *= 1.0 + (eff_r_apr / 100.0) * (dt_h / 8760.0)
                        total_t0_hours += dt_h
                        weighted_apr_sum += eff_r_apr * dt_h
            t0_days = total_t0_hours / 24.0
            if t0_days <= 0.0:
                t0_days = max(0.0, _f(row.get("days_tracked"), 0.0))
                if t0_days > 0.0:
                    bench_share = 1.0 + (tier0_apr / 100.0) * (t0_days / 365.0)
                    weighted_apr_sum = tier0_apr * (t0_days * 24.0)
                    total_t0_hours = t0_days * 24.0
            t0_ret_pct = (bench_share - 1.0) * 100.0
            excess_ret_pct = ap_net_ret_pct - t0_ret_pct
            excess_apr_pct = (excess_ret_pct * (365.0 / t0_days)) if t0_days >= 1.0 else None
            avg_t0_apr = (weighted_apr_sum / total_t0_hours) if total_t0_hours > 0.0 else tier0_apr
            hist_cov_pct = round((measured_t0_hours / total_t0_hours) * 100.0, 1) if total_t0_hours > 0.0 else 0.0
            if hist_cov_pct >= 99.0:
                t0_rate_source = "historical_ticks"
            elif hist_cov_pct > 0.0:
                t0_rate_source = "mixed_historical_and_fallback"
            else:
                t0_rate_source = "fallback_current_rate"
            tier0_benchmark = {
                "benchmark_id": "bench_tier0",
                "rate_source": t0_rate_source,
                "historical_rate_coverage_pct": hist_cov_pct,
                "starting_capital_usd": round(ap_start_cap, 2),
                "tier0_benchmark_equity_usd": round(ap_start_cap * bench_share, 2),
                "autopilot_net_equity_usd": round(ap_net_eq, 2),
                "days_observed": round(t0_days, 3),
                "avg_tier0_apr_pct": round(avg_t0_apr, 3),
                "tier0_benchmark_return_pct": round(t0_ret_pct, 4),
                "autopilot_net_return_pct": round(ap_net_ret_pct, 4),
                "excess_return_vs_tier0_pct": round(excess_ret_pct, 4),
                "excess_pnl_vs_tier0_usd": round(ap_net_eq - ap_start_cap * bench_share, 2),
                "excess_alpha_vs_tier0_apr_pct": round(excess_apr_pct, 2) if excess_apr_pct is not None else None,
                "beats_tier0_benchmark": bool(excess_ret_pct > 0.0),
            }
            row["tier0_benchmark"] = tier0_benchmark
            strategy_readiness.insert(
                0,
                {
                    "id": "autopilot",
                    "strategy_id": "autopilot",
                    "mode": "paper",
                    "name": row["name"],
                    "is_experimental": False,
                    **rd,
                    **cap,
                },
            )
        elif row.get("is_benchmark"):
            row["strategy_id"] = str(row.get("id") or "")
            row["mode"] = "benchmark"

    window_applied = norm_window == "itd"
    if window_cutoff_ms > 0:
        curves = {cid: _slice_and_rebase_curve(c_doc, window_cutoff_ms) for cid, c_doc in curves.items()}
        window_applied = True

    return {
        "generated_at_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "window": norm_window,
        "window_applied": window_applied,
        "window_cutoff_ms": window_cutoff_ms,
        "deploy_epoch": deploy_epoch,
        "tier0_benchmark": tier0_benchmark,
        "methodology": {
            "sharpe_sortino_window_days": 90,
            "sharpe_min_elapsed_days": MIN_SHARPE_DAYS,
            "annualization_basis_days": 365,
            "negative_returns_annualized": False,
            "apy_min_elapsed_days": MIN_APY_DAYS,
            "return_anchor": "Strategies: inception share 1.0 = starting_capital_usd (prepended to curves); benchmarks: first close",
            "negative_apy": "null — negative period returns are reported only under *_returns",
            "dd_recovery_days": "Longest completed peak-to-recovery span (null if none); open drawdowns in current_underwater_days",
            "days_tracked": "Distinct UTC calendar days with observations (not tick count)",
            "net_fee_model": "Continuous annual management fee + quarterly High-Water Mark (HWM) performance fee on net NAV",
            "correlation_method": "Pearson rho on overlapping UTC daily log returns (lower-triangular)",
            "ols_method": "Daily simple-return OLS y = alpha + beta * factor (annualized alpha = 365 * alpha_daily)",
        },
        "leaderboard": leaderboard,
        "curves": curves,
        "correlation": correlation,
        "market_exposure": market_exposure,
        "risk_exposure": risk_exposure,
        "strategy_readiness": strategy_readiness,
    }
