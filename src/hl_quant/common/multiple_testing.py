"""Multiple-testing statistics for alpha research: one-sided p-values, BH-FDR and the Deflated Sharpe Ratio.

Everything works on **daily net-of-cost returns** of one book. Never pass pooled ``asset x day`` or hourly cells:
they are not independent, so the sample size (and every t-statistic) would be inflated.

* :func:`daily_return_stats` - Sharpe, moments and a one-sided p-value of ``mean > 0``: the weaker of the plain and
  the Newey-West test, so autocorrelated days never count as extra evidence. One-sided on purpose: a two-sided test
  reports a reliably losing strategy as a "discovery".
* :func:`benjamini_hochberg` / :func:`bh_adjusted_q_values` - FDR over a list of p-values.
* :func:`deflated_sharpe_ratio` - Bailey & Lopez de Prado (2014): the probability that the true Sharpe is above the
  best Sharpe expected from ``n_trials`` skill-less trials, corrected for skewness and kurtosis.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from statistics import NormalDist

import numpy as np

__all__ = [
    "DAYS_PER_YEAR",
    "MIN_DAYS",
    "DailyReturnStats",
    "benjamini_hochberg",
    "bh_adjusted_q_values",
    "daily_return_stats",
    "deflated_sharpe_from_stats",
    "deflated_sharpe_ratio",
    "expected_max_sharpe",
    "one_sided_p_value",
    "sharpe_sampling_std",
]

DAYS_PER_YEAR = 365.0  # crypto trades every day
MIN_DAYS = 20  # below this neither the moments nor the DSR mean anything
_EULER_GAMMA = 0.5772156649015329
_NORMAL = NormalDist()


def one_sided_p_value(t_stat: float, df: float | None = None) -> float:
    """One-sided p-value for ``H1: mean > 0``: Student-t with ``df`` degrees of freedom when given
    (small samples / few clusters), normal approximation otherwise. NaN/inf-safe."""
    if not math.isfinite(t_stat):
        return 1.0 if t_stat != math.inf else 0.0
    if df is not None and math.isfinite(df) and df >= 1:
        from scipy.stats import t as student_t  # ships with scikit-learn; slow to import, so only when needed

        return float(student_t.sf(t_stat, df))
    return 0.5 * math.erfc(t_stat / math.sqrt(2.0))


def benjamini_hochberg(p_values: list[float], q: float = 0.10) -> list[bool]:
    """Benjamini–Hochberg FDR control: which of ``p_values`` are discoveries at level ``q``."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    k_max = 0
    for rank, i in enumerate(order, start=1):
        if p_values[i] <= rank / m * q:
            k_max = rank
    passed = [False] * m
    for rank, i in enumerate(order, start=1):
        if rank <= k_max:
            passed[i] = True
    return passed


def bh_adjusted_q_values(p_values: Sequence[float]) -> list[float]:
    """BH-adjusted p-values: the smallest FDR level at which each test is a discovery."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    out = [1.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p_values[i] * m / rank)
        out[i] = running
    return out


@dataclass(frozen=True, slots=True)
class DailyReturnStats:
    """Evidence of one daily net return series. Returns are fractions, Sharpe and APR are annualised."""

    n_days: int
    sharpe_ann: float
    apr: float
    max_dd: float
    skew: float
    kurtosis: float  # full kurtosis: 3.0 for a Gaussian
    p_value: float


def _clean(daily_net_returns: Iterable[float]) -> np.ndarray:
    r = np.asarray(daily_net_returns if isinstance(daily_net_returns, np.ndarray) else list(daily_net_returns), dtype=float)
    if r.ndim != 1:
        raise ValueError("daily net returns must be one series per book, not an asset x day matrix")
    if not np.isfinite(r).all():
        raise ValueError("daily net returns contain non-finite values")
    return r


def _mean_t(r: np.ndarray) -> float:
    """t-statistic of the mean with the larger of the plain and the Newey-West variance (lag ``4 (T/100)^(2/9)``)."""
    n = len(r)
    e = r - r.mean()
    max_lag = int(4.0 * (n / 100.0) ** (2.0 / 9.0))
    plain = lrv = float(e @ e) / n
    for lag in range(1, max_lag + 1):
        lrv += 2.0 * (1.0 - lag / (max_lag + 1.0)) * float(e[lag:] @ e[:-lag]) / n
    return float(r.mean()) / math.sqrt(max(plain, lrv) / (n - 1))


def daily_return_stats(daily_net_returns: Iterable[float]) -> DailyReturnStats | None:
    """Stats of a net return series with one value per **calendar** day (``0.0`` when the market was closed).

    ``None`` when it is shorter than ``MIN_DAYS`` or has no variance.
    """
    r = _clean(daily_net_returns)
    n = len(r)
    if n < MIN_DAYS or float(r.std()) <= 1e-12:
        return None
    z = (r - r.mean()) / r.std()
    wealth = np.cumprod(np.maximum(1.0 + r, 1e-6))
    peak = np.maximum(np.maximum.accumulate(wealth), 1.0)
    return DailyReturnStats(
        n_days=n,
        sharpe_ann=float(r.mean() / r.std(ddof=1)) * math.sqrt(DAYS_PER_YEAR),
        apr=float(r.mean()) * DAYS_PER_YEAR,
        max_dd=float((wealth / peak - 1.0).min()),
        skew=float(np.mean(z**3)),
        kurtosis=float(np.mean(z**4)),
        p_value=one_sided_p_value(_mean_t(r), n - 1),
    )


def sharpe_sampling_std(n_days: int) -> float:
    """Spread (annualised) of the Sharpe estimates of skill-less books over ``n_days`` days."""
    return math.sqrt(DAYS_PER_YEAR / (n_days - 1))


def expected_max_sharpe(n_trials: int, sr_trials_std: float) -> float:
    """Best Sharpe expected by luck among ``n_trials`` skill-less trials (same units as ``sr_trials_std``)."""
    if n_trials < 1:
        raise ValueError("n_trials counts the tested candidate itself, so it is at least 1")
    if n_trials == 1:
        return 0.0
    return sr_trials_std * (
        (1.0 - _EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
        + _EULER_GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    )


def deflated_sharpe_from_stats(
    *,
    sharpe_ann: float,
    n_days: int,
    skew: float,
    kurtosis: float,
    n_trials: int,
    sr_trials_std: float | None = None,
) -> float | None:
    """:func:`deflated_sharpe_ratio` for a book whose daily moments are already known."""
    if n_days < MIN_DAYS:
        return None
    std = sharpe_sampling_std(n_days) if sr_trials_std is None else sr_trials_std
    per_day = math.sqrt(DAYS_PER_YEAR)
    sr, sr0 = sharpe_ann / per_day, expected_max_sharpe(n_trials, std) / per_day
    variance = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr * sr
    if variance <= 0.0:
        return None
    return _NORMAL.cdf((sr - sr0) * math.sqrt(n_days - 1) / math.sqrt(variance))


def deflated_sharpe_ratio(
    daily_net_returns: Iterable[float],
    *,
    n_trials: int,
    sr_trials_std: float | None = None,
) -> float | None:
    """Probability in ``[0, 1]`` that the book beats the luckiest of ``n_trials`` skill-less trials.

    ``n_trials`` counts every test that was looked at, the candidate and the rejected ones included.
    ``sr_trials_std`` is the standard deviation of the **annualised** Sharpe ratios of those trials; without it the
    spread that pure noise would show over the same number of days is used. ``None`` means "not measurable":
    fewer than ``MIN_DAYS`` days, no variance or a degenerate variance term.
    """
    stats = daily_return_stats(daily_net_returns)
    if stats is None:
        return None
    return deflated_sharpe_from_stats(
        sharpe_ann=stats.sharpe_ann,
        n_days=stats.n_days,
        skew=stats.skew,
        kurtosis=stats.kurtosis,
        n_trials=n_trials,
        sr_trials_std=sr_trials_std,
    )
