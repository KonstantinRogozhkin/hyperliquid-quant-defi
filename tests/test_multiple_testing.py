"""One-sided p-values, BH-FDR and the Deflated Sharpe Ratio on daily net returns."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pytest

from hl_quant import hl_funding_settlement_study as fss
from hl_quant.common import multiple_testing as mt


def _series(sharpe_ann: float, n: int = 400, seed: int = 0) -> np.ndarray:
    """Gaussian-looking daily returns with exactly this annualised Sharpe."""
    z = np.random.default_rng(seed).normal(size=n)
    z = (z - z.mean()) / z.std(ddof=1)
    return 0.01 * (z + sharpe_ann / math.sqrt(365.0))


def test_dsr_matches_the_published_example() -> None:
    # Bailey & Lopez de Prado (2014), numerical example: annual SR 2.5 over 5 years of 250 days, skew -3, kurtosis 10,
    # N = 100 trials whose annual Sharpe ratios have variance 1/2, giving SR0 = 0.1132 per day and DSR = 0.9004.
    sr0 = mt.expected_max_sharpe(100, math.sqrt(0.5 / 250.0))
    assert sr0 == pytest.approx(0.1132, abs=1e-4)
    per_year = math.sqrt(mt.DAYS_PER_YEAR)  # same per-day numbers, annualised with this module's calendar
    dsr = mt.deflated_sharpe_from_stats(
        sharpe_ann=2.5 / math.sqrt(250.0) * per_year,
        n_days=1250,
        skew=-3.0,
        kurtosis=10.0,
        n_trials=100,
        sr_trials_std=math.sqrt(0.5 / 250.0) * per_year,
    )
    assert dsr == pytest.approx(0.9004, abs=5e-4)


def test_single_gaussian_trial_is_the_plain_sharpe_test() -> None:
    r = _series(2.0)
    stats = mt.daily_return_stats(r)
    assert stats is not None and stats.sharpe_ann == pytest.approx(2.0)
    per_day = 2.0 / math.sqrt(365.0)
    z = per_day * math.sqrt(399) / math.sqrt(1 - stats.skew * per_day + (stats.kurtosis - 1) / 4 * per_day**2)
    assert mt.deflated_sharpe_ratio(r, n_trials=1) == pytest.approx(NormalDist().cdf(z))


def test_penalty_grows_with_trials_and_with_their_spread() -> None:
    r = _series(3.0)
    by_trials = [mt.deflated_sharpe_ratio(r, n_trials=n) for n in (1, 10, 100, 1000)]
    assert by_trials == sorted(by_trials, reverse=True) and by_trials[0] > 0.99 and by_trials[-1] < 0.5
    narrow, wide = (mt.deflated_sharpe_ratio(r, n_trials=100, sr_trials_std=s) for s in (0.5, 2.0))
    assert narrow > wide


def test_negative_skew_and_fat_tails_lower_the_dsr() -> None:
    def dsr(skew: float, kurtosis: float) -> float:
        value = mt.deflated_sharpe_from_stats(
            sharpe_ann=3.0, n_days=365, skew=skew, kurtosis=kurtosis, n_trials=20
        )
        assert value is not None
        return value

    assert dsr(-3.0, 3.0) < dsr(0.0, 3.0) < dsr(1.0, 3.0)
    assert dsr(0.0, 30.0) < dsr(0.0, 3.0)
    crash = _series(3.0)
    crash[::50] -= 0.05
    stats = mt.daily_return_stats(crash)
    assert stats is not None and stats.skew < -1.0 and stats.kurtosis > 5.0


def test_best_of_many_noise_books_is_rejected() -> None:
    books = np.random.default_rng(7).normal(0.0, 0.01, size=(200, 365))
    sharpes = [mt.daily_return_stats(b).sharpe_ann for b in books]  # type: ignore[union-attr]
    best = books[int(np.argmax(sharpes))]
    alone = mt.deflated_sharpe_ratio(best, n_trials=1)
    deflated = mt.deflated_sharpe_ratio(best, n_trials=200, sr_trials_std=float(np.std(sharpes, ddof=1)))
    assert alone is not None and alone > 0.99  # looks like a sure thing on its own
    assert deflated is not None and deflated < 0.95


def test_a_reliable_loser_is_not_a_discovery() -> None:
    stats = mt.daily_return_stats(_series(-3.0))
    assert stats is not None and stats.p_value > 0.99


def test_autocorrelated_days_are_weaker_evidence() -> None:
    noise = np.random.default_rng(3).normal(size=800)
    smooth = np.convolve(noise, np.ones(5) / 5, mode="valid")
    smooth = 0.01 * ((smooth - smooth.mean()) / smooth.std(ddof=1) + 2.0 / math.sqrt(365.0))
    stats = mt.daily_return_stats(smooth)
    assert stats is not None and stats.sharpe_ann == pytest.approx(2.0)
    naive = mt.one_sided_p_value(2.0 / math.sqrt(365.0) * math.sqrt(len(smooth)), len(smooth) - 1)
    assert stats.p_value > 5 * naive
    # Returns that revert the next day would look *more* certain with Newey-West alone. They get the plain test.
    choppy = np.diff(noise)
    choppy = 0.01 * ((choppy - choppy.mean()) / choppy.std(ddof=1) + 2.0 / math.sqrt(365.0))
    stats = mt.daily_return_stats(choppy)
    naive = mt.one_sided_p_value(2.0 / math.sqrt(365.0) * math.sqrt(len(choppy)), len(choppy) - 1)
    assert stats is not None and stats.p_value == pytest.approx(naive, rel=1e-6)


def test_unmeasurable_series() -> None:
    assert mt.deflated_sharpe_ratio(_series(3.0, n=mt.MIN_DAYS - 1), n_trials=5) is None
    assert mt.daily_return_stats(np.full(100, 0.001)) is None
    with pytest.raises(ValueError, match="asset x day"):
        mt.daily_return_stats(np.zeros((10, 50)))
    with pytest.raises(ValueError, match="non-finite"):
        mt.daily_return_stats([0.01, float("nan")] * 20)
    with pytest.raises(ValueError, match="n_trials"):
        mt.deflated_sharpe_ratio(_series(1.0), n_trials=0)


def test_q_values_agree_with_the_bh_decision() -> None:
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    q = mt.bh_adjusted_q_values(p)
    assert q[:3] == pytest.approx([0.01, 0.04, 0.084])
    rng = np.random.default_rng(1)
    for _ in range(50):
        p = (rng.random(30) ** 3).tolist()
        for level in (0.05, 0.10, 0.25):
            assert [v <= level for v in mt.bh_adjusted_q_values(p)] == mt.benjamini_hochberg(p, level)
    assert mt.bh_adjusted_q_values([]) == []


def test_settlement_study_uses_the_shared_functions() -> None:
    assert fss.benjamini_hochberg is mt.benjamini_hochberg
    assert fss.one_sided_p_value is mt.one_sided_p_value
