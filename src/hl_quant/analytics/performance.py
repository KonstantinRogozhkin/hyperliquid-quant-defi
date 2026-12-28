"""Core quant math: returns, drawdowns, streaks, ``compute_series_performance``, monthly returns,
Pearson / Ledoit-Wolf shrunk correlation and OLS market exposure.

Extracted verbatim from ``hl_quant.hl_analytics_risk`` (now a re-export facade)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.common.num import as_float as _f
from hl_quant.domain.return_evidence import Z_95_ONE_SIDED
from hl_quant.domain.share_history import (
    TRADING_DAYS_PER_YEAR,
    _inception_anchor_date_str,
    simulate_net_series_from_inception,
)
from hl_quant.analytics._shared import (
    MIN_APY_DAYS,
    MIN_SHARPE_DAYS,
)


# --------------------------------------------------------------------------- Core Quant Math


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

    idx_dt = pd.to_datetime(idx, utc=True, errors="coerce", format="mixed")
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

    intra_dt: list[datetime] = []
    if intraday_dates and intraday_gross_shares and len(intraday_dates) == len(intraday_gross_shares):
        for ds in intraday_dates:
            try:
                d_i = datetime.fromisoformat(ds.replace("Z", "+00:00"))
                if d_i.tzinfo is None:
                    d_i = d_i.replace(tzinfo=timezone.utc)
                intra_dt.append(d_i)
            except Exception:
                intra_dt.append(datetime.now(tz=timezone.utc))

    def _pack_horizons(
        series: list[float], ticks: list[float] | None
    ) -> tuple[dict[str, float | None], dict[str, float | None]]:
        # A daily point holds its day's close, so from daily dates "7d" would run from the END of day D-7
        # and miss up to a day. Ticks give the full window, as in the fund's own row (``FundLedger.bounds``).
        win_dt, win_vals = (intra_dt, ticks) if ticks and len(ticks) == len(intra_dt) else (dates_dt, series)
        raw = {
            "7d": _window_return(win_dt, win_vals, days_back=7),
            "30d": _window_return(win_dt, win_vals, days_back=30),
            "ytd": _window_return(dates_dt, series, ytd=True, inception_share=inception_share),
            "all_time": _window_return(dates_dt, series, inception_share=inception_share),
        }
        rets_map = {k: (round(r, 2) if r is not None else None) for k, (r, _) in raw.items()}
        # Annualize the UNROUNDED return; spans < MIN_APY_DAYS yield None.
        apy_map = {k: (_annualize_return_pct(r, d) if r is not None else None) for k, (r, d) in raw.items()}
        return rets_map, apy_map

    gross_ret, gross_apy = _pack_horizons(gross_shares, intraday_gross_shares)
    net_ret, net_apy = _pack_horizons(net_s, intraday_net_shares)

    # Trailing 90-day daily log returns for Sharpe, Sortino & Probabilistic Sharpe Ratio (PSR).
    # Require >= min_sharpe_days (default 14) elapsed calendar days so short tracks never emit inflated ratios.
    sharpe_g = sortino_g = sharpe_n = sortino_n = None
    psr_g = psr_n = None
    low95_g = low95_n = None
    pos_days_pct = pos_days_net_pct = None
    win_streak = loss_streak = win_streak_net = loss_streak_net = 0
    utc_ords = [d.astimezone(timezone.utc).toordinal() for d in dates_dt]
    unique_cal_days = len(set(utc_ords))
    elapsed_days = max((dates_dt[-1] - dates_dt[0]).total_seconds() / 86_400.0, 0.0) if dates_dt else 0.0
    cutoff_90d_ord = (utc_ords[-1] - 90) if utc_ords else 0
    # The UTC day of the last tick may still be open: a few hours must not weigh as a full daily return.
    open_day_ord = intra_dt[-1].astimezone(timezone.utc).toordinal() if intra_dt else None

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
    ) -> tuple[float | None, float | None, float | None, float | None]:
        if unique_cal_days < min_sharpe_days or elapsed_days < float(min_sharpe_days) or series_len < 5:
            return None, None, None, None
        if open_day_ord is not None:
            closed = full_ords < open_day_ord
            full_ords, full_vals = full_ords[closed], full_vals[closed]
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
            return None, None, None, None
        mean_d = float(np.mean(lr))
        std_d = float(np.std(lr, ddof=1))
        sh = round((mean_d / std_d) * math.sqrt(TRADING_DAYS_PER_YEAR), 2) if std_d > 1e-10 else None
        psr: float | None = None
        low95: float | None = None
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
                # One-sided 95% lower bound with the same standard error as the PSR: > 0 exactly when PSR > 95%.
                low_d = sr_d - Z_95_ONE_SIDED * math.sqrt(denom_var / (len(lr) - 1))
                low95 = round(low_d * math.sqrt(TRADING_DAYS_PER_YEAR), 2)
        down = lr[lr < 0.0]
        if len(down) >= 1:
            # Target downside semi-deviation over ALL periods: sqrt((1/N) * sum(min(r_i, 0)^2)).
            d_std = float(np.sqrt(np.sum(down * down) / len(lr)))
            so = round((mean_d / d_std) * math.sqrt(TRADING_DAYS_PER_YEAR), 2) if d_std > 1e-10 else None
        else:
            so = None
        return sh, so, psr, low95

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
        sharpe_g, sortino_g, psr_g, low95_g = _ratios(len(gross_shares), daily_ords_g, daily_vals_g)
        sharpe_n, sortino_n, psr_n, low95_n = _ratios(len(net_s), daily_ords_n, daily_vals_n)

    max_dd_g, dd_rec_days, underwater_days = _compute_drawdown_stats(
        dates_dt, gross_shares, inception_share=inception_share
    )
    max_dd_n, dd_rec_net_days, underwater_net_days = _compute_drawdown_stats(
        dates_dt, net_s, inception_share=inception_share
    )
    cur_dd_g = _current_drawdown_pct(gross_shares, inception_share=inception_share)
    cur_dd_n = _current_drawdown_pct(net_s, inception_share=inception_share)
    obs_count = len(dates)
    if intra_dt and intraday_dates and intraday_gross_shares:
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
        "sharpe_gross_low95": low95_g,
        "sharpe_net_low95": low95_n,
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
    prev_val = float(inception_share) if has_anchor and inception_share is not None else float(shares[0])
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

    # Align the dates once. A pair still uses only its own common observations.
    values = log_rets.to_numpy(dtype=float).T
    observed = ~np.isnan(values)
    matrix: list[list[float | None]] = []
    max_overlap = 0
    for i in range(len(ids)):
        row: list[float | None] = []
        for j in range(len(ids)):
            if i == j:
                row.append(1.0)
            elif j > i:
                row.append(None)  # Lower-triangular layout (Neutral Trade style)
            else:
                common = observed[i] & observed[j]
                n = int(np.count_nonzero(common))
                max_overlap = max(max_overlap, n)
                if n < min_overlap:
                    row.append(None)
                else:
                    s1 = values[i, common]
                    s2 = values[j, common]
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
    min_alpha_days: int = 30,
) -> dict[str, Any]:
    """OLS regression of strategy daily simple returns against a market benchmark factor.

    The regression has full days only, so the partial first day of a strategy is not in it. On a short history that one
    day decides the sign of an annualized alpha; alpha is therefore published from ``min_alpha_days`` on.
    """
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
                "alpha_ann_pct": round(alpha_d * TRADING_DAYS_PER_YEAR * 100.0, 2) if n >= min_alpha_days else None,
                "days": n,
                "scatter": scatter,
            }
        )

    return {
        "factor": factor_name,
        "factor_days": int(len(f_clean)),
        "rows": rows,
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
