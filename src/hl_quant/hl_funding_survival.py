"""Wave 7 P1: Funding Survival & Expected Lifetime Net EV Model.

Pure-Python + NumPy survival-analysis engine for delta-neutral funding carry sleeves:
1. Estimates monotonically non-increasing spread survival probabilities
   ``S(h) = P(spread stays above exit_threshold for h hours)`` across standard
   horizons ``HORIZONS_H = (1.0, 4.0, 8.0, 24.0, 48.0, 72.0)``.
2. Combines empirical Kaplan-Meier episode-duration hazards from historical
   above-threshold runs with an empirical-Bayes Ornstein-Uhlenbeck AR(1)
   mean-reversion decay prior so short histories shrink cleanly toward
   ``prior_half_life_hours`` instead of overfitting.
3. Integrates expected lifetime carry ``integral_0^T S(t) * spread(t) dt`` net of
   round-trip fees, L2 slippage, expected basis decay, and Tier-0 reserve
   opportunity cost scaled by ``capital_lock_mult``, computing breakeven survival
   hours, survival probability past breakeven, and disciplined entry gating.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

HORIZONS_H: tuple[float, ...] = (1.0, 4.0, 8.0, 24.0, 48.0, 72.0)
HOURS_PER_YEAR: float = 8_760.0
_LN2: float = math.log(2.0)
_MAX_HALF_LIFE_HOURS: float = 8_760.0


def _sf(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _apr_pct_to_bps_per_hour(apr_pct: float) -> float:
    """Convert annualized percentage rate (%) into basis points accrued per hour."""
    return (float(apr_pct) * 100.0) / HOURS_PER_YEAR


def _clean_horizons(horizons_h: Sequence[float]) -> tuple[float, ...]:
    cleaned: list[float] = []
    for raw in horizons_h:
        val = _sf(raw, -1.0)
        if val > 0.0:
            cleaned.append(float(val))
    if not cleaned:
        return HORIZONS_H
    return tuple(sorted(set(cleaned)))


def _extract_positive_episodes(
    spread_arr: np.ndarray,
    exit_threshold_apr_pct: float,
) -> list[tuple[int, bool]]:
    """Extract contiguous runs strictly above ``exit_threshold_apr_pct``.

    Returns a list of ``(duration_steps, exited)`` tuples:
    - An uncensored episode of ``L`` consecutive above-threshold samples followed by a
      sample ``<= exit_threshold_apr_pct`` survives ``L - 1`` forward steps and exits at
      step ``L``, so it contributes ``(L, True)``.
    - A right-censored ongoing episode at the tail of the series of length ``L`` has
      been observed to survive ``L - 1`` forward steps without exiting, contributing
      ``(L - 1, False)`` when ``L >= 2``.
    """
    n = int(spread_arr.size)
    if n == 0:
        return []
    above = spread_arr > exit_threshold_apr_pct
    episodes: list[tuple[int, bool]] = []
    idx = 0
    while idx < n:
        if not above[idx]:
            idx += 1
            continue
        start = idx
        while idx < n and above[idx]:
            idx += 1
        length = idx - start
        if idx < n:
            episodes.append((length, True))
        elif length >= 2:
            episodes.append((length - 1, False))
    return episodes


def _estimate_ou_ar1_prior_hazard(
    spread_arr: np.ndarray,
    *,
    exit_threshold_apr_pct: float,
    prior_half_life_hours: float,
    step_hours: float,
    prior_strength_obs: float,
) -> tuple[float, float, int, float]:
    """Estimate empirical-Bayes shrunk OU AR(1) per-step hazard above ``exit_threshold``.

    Uses positive-start excess pairs ``X_t = spread_t - exit_threshold > 0`` with
    censored continuation ``max(X_{t+1}, 0)`` so:
    - persistent positive spreads oscillating around a high mean do not collapse to
      spurious white-noise decay,
    - negative-to-positive regime jumps do not corrupt decay persistence, and
    - short histories shrink smoothly toward ``prior_half_life_hours``.

    Returns ``(q_ou, ou_half_life_hours, n_pos_pairs, step_diff_std)``.
    """
    phi_prior = math.exp(-_LN2 * step_hours / prior_half_life_hours)
    phi_prior = min(0.9999, max(1e-4, phi_prior))
    q_prior_base = 1.0 - phi_prior
    phi_max = max(0.995, 1.0 - 0.1 * q_prior_base)
    phi_max = min(0.9999, phi_max)
    phi_min = 0.05

    n = int(spread_arr.size)
    if n < 2:
        return q_prior_base, prior_half_life_hours, 0, 0.0

    diffs = np.diff(spread_arr)
    step_diff_std = float(np.std(diffs, ddof=1)) if diffs.size >= 2 else float(abs(diffs[0]))

    excess = spread_arr - exit_threshold_apr_pct
    x_curr = excess[:-1]
    x_next = excess[1:]
    pos_mask = x_curr > 0.0
    n_pos_pairs = int(np.sum(pos_mask))
    if n_pos_pairs == 0:
        return q_prior_base, prior_half_life_hours, 0, step_diff_std

    xc = x_curr[pos_mask]
    xn = np.maximum(x_next[pos_mask], 0.0)
    denom = float(np.dot(xc, xc))
    if denom <= 1e-12:
        phi_emp = phi_prior
    else:
        raw_rho = float(np.dot(xc, xn) / denom)
        phi_emp = min(phi_max, max(phi_min, raw_rho))

    # Scale-invariant Empirical-Bayes shrinkage in log-hazard space so a handful of
    # extreme short-sample transitions never overwhelm the prior half-life.
    eff_prior_obs = max(1e-6, float(prior_strength_obs))
    w_ar = float(n_pos_pairs) / (float(n_pos_pairs) + eff_prior_obs)
    kappa_prior = _LN2 / prior_half_life_hours
    kappa_emp = -math.log(phi_emp) / step_hours
    kappa_ou = math.exp(w_ar * math.log(max(kappa_emp, 1e-12)) + (1.0 - w_ar) * math.log(max(kappa_prior, 1e-12)))

    phi_post = min(phi_max, max(phi_min, math.exp(-kappa_ou * step_hours)))
    q_ou = 1.0 - phi_post
    ou_half_life = min(_MAX_HALF_LIFE_HOURS, _LN2 / max(-math.log(phi_post) / step_hours, 1e-12))
    return q_ou, ou_half_life, n_pos_pairs, step_diff_std


@dataclass(frozen=True)
class FundingSurvivalResult:
    """Estimated survival curve for a funding carry spread staying above exit threshold."""

    current_spread_apr_pct: float
    exit_threshold_apr_pct: float
    survival_by_horizon_h: dict[float, float]
    expected_survival_hours: float
    effective_half_life_hours: float
    confidence_score: float
    n_observations: int = 0
    n_positive_observations: int = 0
    n_episodes: int = 0
    n_completed_episodes: int = 0
    ou_half_life_hours: float = 24.0
    prior_half_life_hours: float = 24.0
    step_hours: float = 1.0
    is_above_exit_threshold: bool = True

    def survival_at(self, hours: float) -> float:
        """Evaluate continuous monotonically non-increasing survival probability ``S(hours)``."""
        h = _sf(hours, 0.0)
        if h <= 0.0:
            return 1.0 if self.is_above_exit_threshold else 0.0
        if not self.is_above_exit_threshold:
            return 0.0
        if not self.survival_by_horizon_h:
            hl = max(1e-6, _sf(self.effective_half_life_hours, self.prior_half_life_hours))
            return float(min(1.0, max(0.0, math.exp(-_LN2 * h / hl))))

        pts = sorted((float(k), min(1.0, max(0.0, _sf(v, 0.0)))) for k, v in self.survival_by_horizon_h.items() if k > 0.0)
        if not pts:
            return 0.0

        knots_t = [0.0] + [p[0] for p in pts]
        knots_s = [1.0] + [p[1] for p in pts]
        # Enforce non-increasing guard in case of manual construction
        for idx in range(1, len(knots_s)):
            if knots_s[idx] > knots_s[idx - 1]:
                knots_s[idx] = knots_s[idx - 1]

        if h <= knots_t[-1]:
            for idx in range(len(knots_t) - 1):
                t0, t1 = knots_t[idx], knots_t[idx + 1]
                if t0 <= h <= t1:
                    if abs(h - t0) <= 1e-12:
                        return float(knots_s[idx])
                    if abs(h - t1) <= 1e-12:
                        return float(knots_s[idx + 1])
                    s0, s1 = knots_s[idx], knots_s[idx + 1]
                    frac = (h - t0) / max(t1 - t0, 1e-12)
                    if s0 <= 0.0:
                        return 0.0
                    if s1 <= 0.0:
                        return float(max(0.0, s0 * (1.0 - frac)))
                    # Constant-hazard (log-linear) interpolation within segment
                    return float(min(s0, max(s1, s0 * ((s1 / s0) ** frac))))
            return float(knots_s[-1])

        # Analytical exponential tail continuation beyond max horizon
        t_last, s_last = knots_t[-1], knots_s[-1]
        if s_last <= 0.0:
            return 0.0
        hl = _sf(self.effective_half_life_hours, 0.0)
        if hl > 1e-6:
            tail_rate = _LN2 / hl
        elif s_last < 1.0 and t_last > 0.0:
            tail_rate = -math.log(s_last) / t_last
        else:
            tail_rate = _LN2 / max(1e-6, _sf(self.prior_half_life_hours, 24.0))
        return float(min(s_last, max(0.0, s_last * math.exp(-tail_rate * (h - t_last)))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_spread_apr_pct": round(self.current_spread_apr_pct, 4),
            "exit_threshold_apr_pct": round(self.exit_threshold_apr_pct, 4),
            "survival_by_horizon_h": {str(k): round(v, 6) for k, v in self.survival_by_horizon_h.items()},
            "expected_survival_hours": round(self.expected_survival_hours, 4),
            "effective_half_life_hours": round(self.effective_half_life_hours, 4),
            "confidence_score": round(self.confidence_score, 4),
            "n_observations": int(self.n_observations),
            "n_positive_observations": int(self.n_positive_observations),
            "n_episodes": int(self.n_episodes),
            "n_completed_episodes": int(self.n_completed_episodes),
            "ou_half_life_hours": round(self.ou_half_life_hours, 4),
            "prior_half_life_hours": round(self.prior_half_life_hours, 4),
            "step_hours": round(self.step_hours, 4),
            "is_above_exit_threshold": bool(self.is_above_exit_threshold),
        }


@dataclass(frozen=True)
class CarryLifetimeEV:
    """Expected lifetime carry valuation over a funding survival curve."""

    current_spread_apr_pct: float
    expected_gross_carry_bps: float
    expected_opportunity_cost_bps: float
    total_friction_bps: float
    expected_net_ev_bps: float
    expected_annualized_net_roe_pct: float
    expected_annualized_total_roe_pct: float
    breakeven_survival_hours: float
    prob_exceeds_breakeven: float
    min_breakeven_survival_prob: float
    should_enter: bool
    capital_lock_mult: float
    reserve_opportunity_apr_pct: float
    survival: FundingSurvivalResult

    def to_dict(self) -> dict[str, Any]:
        be_h = round(self.breakeven_survival_hours, 4) if math.isfinite(self.breakeven_survival_hours) else None
        return {
            "current_spread_apr_pct": round(self.current_spread_apr_pct, 4),
            "expected_gross_carry_bps": round(self.expected_gross_carry_bps, 4),
            "expected_opportunity_cost_bps": round(self.expected_opportunity_cost_bps, 4),
            "total_friction_bps": round(self.total_friction_bps, 4),
            "expected_net_ev_bps": round(self.expected_net_ev_bps, 4),
            "expected_annualized_net_roe_pct": round(self.expected_annualized_net_roe_pct, 4),
            "expected_annualized_total_roe_pct": round(self.expected_annualized_total_roe_pct, 4),
            "breakeven_survival_hours": be_h,
            "prob_exceeds_breakeven": round(self.prob_exceeds_breakeven, 6),
            "min_breakeven_survival_prob": round(self.min_breakeven_survival_prob, 4),
            "should_enter": bool(self.should_enter),
            "capital_lock_mult": round(self.capital_lock_mult, 4),
            "reserve_opportunity_apr_pct": round(self.reserve_opportunity_apr_pct, 4),
            "survival": self.survival.to_dict(),
        }


def estimate_funding_survival_curve(
    spread_history_apr_pct: Sequence[float] | np.ndarray,
    *,
    current_spread_apr_pct: float,
    exit_threshold_apr_pct: float = 0.0,
    horizons_h: Sequence[float] = HORIZONS_H,
    prior_half_life_hours: float = 24.0,
    step_hours: float = 1.0,
    prior_strength_episodes: float = 6.0,
    prior_strength_obs: float = 48.0,
) -> FundingSurvivalResult:
    """Estimate funding spread survival curve ``S(h)`` combining KM hazards with an OU AR(1) prior.

    Parameters
    ----------
    spread_history_apr_pct:
        Chronological funding spread series (annualized %). Missing/non-finite entries are ignored.
    current_spread_apr_pct:
        Current live funding spread (annualized %).
    exit_threshold_apr_pct:
        Exit barrier (annualized %) below or at which the carry episode terminates.
    horizons_h:
        Standard horizons in hours at which ``S(h)`` is reported.
    prior_half_life_hours:
        Empirical-Bayes prior half-life (hours) to which short histories shrink cleanly.
    step_hours:
        Sampling interval of ``spread_history_apr_pct`` in hours (default ``1.0`` for Hyperliquid).
    prior_strength_episodes:
        Beta-Binomial pseudo-count weight for shrinking per-step KM hazards toward the OU prior.
    prior_strength_obs:
        Observation pseudo-count weight for shrinking empirical OU AR(1) persistence toward prior.
    """
    cur_spread = _sf(current_spread_apr_pct, 0.0)
    exit_thr = _sf(exit_threshold_apr_pct, 0.0)
    prior_hl = max(0.25, _sf(prior_half_life_hours, 24.0))
    dt = max(1e-3, _sf(step_hours, 1.0))
    m_ep = max(1e-6, _sf(prior_strength_episodes, 6.0))
    m_obs = max(1e-6, _sf(prior_strength_obs, 48.0))
    clean_h = _clean_horizons(horizons_h)

    raw_arr = np.asarray(spread_history_apr_pct, dtype=float).ravel()
    spread_arr = raw_arr[np.isfinite(raw_arr)]
    n_obs = int(spread_arr.size)
    n_pos_obs = int(np.sum(spread_arr > exit_thr)) if n_obs > 0 else 0

    episodes = _extract_positive_episodes(spread_arr, exit_thr)
    n_episodes = len(episodes)
    n_completed = sum(1 for _, exited in episodes if exited)

    q_ou, ou_half_life, n_pos_pairs, step_diff_std = _estimate_ou_ar1_prior_hazard(
        spread_arr,
        exit_threshold_apr_pct=exit_thr,
        prior_half_life_hours=prior_hl,
        step_hours=dt,
        prior_strength_obs=m_obs,
    )

    obs_conf = float(n_pos_obs) / (float(n_pos_obs) + m_obs) if n_pos_obs > 0 else 0.0
    ep_conf = float(n_episodes) / (float(n_episodes) + m_ep) if n_episodes > 0 else 0.0
    confidence_score = min(1.0, max(0.0, 0.6 * obs_conf + 0.4 * ep_conf))

    if cur_spread <= exit_thr:
        return FundingSurvivalResult(
            current_spread_apr_pct=cur_spread,
            exit_threshold_apr_pct=exit_thr,
            survival_by_horizon_h={h: 0.0 for h in clean_h},
            expected_survival_hours=0.0,
            effective_half_life_hours=0.0,
            confidence_score=confidence_score,
            n_observations=n_obs,
            n_positive_observations=n_pos_obs,
            n_episodes=n_episodes,
            n_completed_episodes=n_completed,
            ou_half_life_hours=ou_half_life,
            prior_half_life_hours=prior_hl,
            step_hours=dt,
            is_above_exit_threshold=False,
        )

    max_h = max(clean_h)
    max_ep_steps = max((dur for dur, _ in episodes), default=0)
    k_horizon = int(math.ceil(max_h / dt))
    # Cap discrete grid to keep runtime bounded even for extreme horizons; analytical tail covers beyond
    k_grid = min(max(k_horizon, max_ep_steps, 1), max(max_ep_steps + 24, 2_000))

    # Build discrete Kaplan-Meier at-risk (n_k) and exit (d_k) counts for steps k = 1..k_grid
    at_risk = np.zeros(k_grid + 1, dtype=float)
    deaths = np.zeros(k_grid + 1, dtype=float)
    for dur, exited in episodes:
        capped_dur = min(dur, k_grid)
        if capped_dur >= 1:
            at_risk[1 : capped_dur + 1] += 1.0
        if exited and 1 <= dur <= k_grid:
            deaths[dur] += 1.0

    # Empirical-Bayes Beta-Binomial shrunk per-step exit hazards q_hat[k]
    q_hat = (deaths + m_ep * q_ou) / (at_risk + m_ep)
    q_hat = np.clip(q_hat, 0.0, 1.0)

    # First-step Gaussian barrier-proximity adjustment (shrunk by AR(1) evidence weight)
    if n_pos_pairs > 0 and step_diff_std > 1e-9:
        w_ar = float(n_pos_pairs) / (float(n_pos_pairs) + m_obs)
        z_cushion = (cur_spread - exit_thr) / step_diff_std
        barrier_q1 = w_ar * _norm_cdf(-z_cushion)
        q_hat[1] = min(1.0, max(float(q_hat[1]), barrier_q1))

    # Cumulative discrete survival curve S[k] for k = 0..k_grid
    surv_grid = np.ones(k_grid + 1, dtype=float)
    for k in range(1, k_grid + 1):
        surv_grid[k] = surv_grid[k - 1] * (1.0 - float(q_hat[k]))

    def _eval_curve(h_val: float) -> float:
        if h_val <= 0.0:
            return 1.0
        step_pos = h_val / dt
        if step_pos <= k_grid:
            k0 = int(math.floor(step_pos))
            frac = step_pos - k0
            if k0 >= k_grid or frac <= 1e-12:
                return float(surv_grid[min(k0, k_grid)])
            q_step = float(q_hat[k0 + 1])
            return float(surv_grid[k0] * ((1.0 - q_step) ** frac))
        rem_steps = step_pos - k_grid
        return float(surv_grid[k_grid] * ((1.0 - q_ou) ** rem_steps))

    survival_by_horizon: dict[float, float] = {}
    prev_s = 1.0
    for h in clean_h:
        s_val = min(prev_s, max(0.0, _eval_curve(h)))
        survival_by_horizon[h] = s_val
        prev_s = s_val

    # Trapezoidal integral of S(t) over [0, max_h] on step grid merged with requested horizons
    grid_times_set = {0.0, max_h}
    n_steps_int = min(int(math.floor(max_h / dt)), k_grid)
    for k in range(1, n_steps_int + 1):
        t_k = k * dt
        if t_k < max_h:
            grid_times_set.add(t_k)
    for h in clean_h:
        grid_times_set.add(h)
    if max_h > k_grid * dt:
        for extra_t in np.linspace(k_grid * dt, max_h, num=64):
            grid_times_set.add(float(extra_t))
    t_eval = np.asarray(sorted(grid_times_set), dtype=float)
    s_eval = np.asarray([_eval_curve(float(t)) for t in t_eval], dtype=float)
    expected_survival_hours = float(np.trapezoid(s_eval, t_eval))

    # Effective half-life: exact t* solving S(t*) = 0.5
    effective_half_life = _MAX_HALF_LIFE_HOURS
    found_hl = False
    for k in range(k_grid):
        s0 = float(surv_grid[k])
        s1 = float(surv_grid[k + 1])
        if s0 >= 0.5 >= s1:
            if abs(s0 - 0.5) <= 1e-12:
                effective_half_life = k * dt
            elif s1 <= 0.0:
                effective_half_life = (k + (s0 - 0.5) / max(s0, 1e-12)) * dt
            else:
                q_step = float(q_hat[k + 1])
                denom_ln = math.log(max(1.0 - q_step, 1e-15))
                frac = math.log(0.5 / s0) / denom_ln if denom_ln < 0.0 else 1.0
                effective_half_life = (k + min(1.0, max(0.0, frac))) * dt
            found_hl = True
            break

    if not found_hl:
        s_end = float(surv_grid[k_grid])
        if s_end <= 0.5:
            effective_half_life = k_grid * dt
        elif q_ou <= 1e-12:
            effective_half_life = _MAX_HALF_LIFE_HOURS
        else:
            rem_steps = math.log(0.5 / s_end) / math.log(max(1.0 - q_ou, 1e-15))
            effective_half_life = min(_MAX_HALF_LIFE_HOURS, (k_grid + max(0.0, rem_steps)) * dt)

    return FundingSurvivalResult(
        current_spread_apr_pct=cur_spread,
        exit_threshold_apr_pct=exit_thr,
        survival_by_horizon_h=survival_by_horizon,
        expected_survival_hours=max(0.0, expected_survival_hours),
        effective_half_life_hours=max(0.0, effective_half_life),
        confidence_score=confidence_score,
        n_observations=n_obs,
        n_positive_observations=n_pos_obs,
        n_episodes=n_episodes,
        n_completed_episodes=n_completed,
        ou_half_life_hours=ou_half_life,
        prior_half_life_hours=prior_hl,
        step_hours=dt,
        is_above_exit_threshold=True,
    )


def _solve_breakeven_hours(
    *,
    current_spread_apr_pct: float,
    anchor_apr_pct: float,
    opp_cost_apr_pct: float,
    decay_rate: float,
    total_friction_bps: float,
) -> float:
    """Solve smallest ``tau >= 0`` where cumulative net carry ``G(tau) >= total_friction_bps``."""
    if total_friction_bps <= 0.0:
        return 0.0

    r0_apr = current_spread_apr_pct - opp_cost_apr_pct
    if r0_apr <= 0.0:
        return math.inf

    if decay_rate <= 1e-12 or abs(current_spread_apr_pct - anchor_apr_pct) <= 1e-12:
        r_net_bps_h = _apr_pct_to_bps_per_hour(r0_apr)
        return total_friction_bps / r_net_bps_h if r_net_bps_h > 0.0 else math.inf

    amp = current_spread_apr_pct - anchor_apr_pct
    net_asym_apr = anchor_apr_pct - opp_cost_apr_pct
    scale = 100.0 / HOURS_PER_YEAR

    def _cum_net_bps(tau: float) -> float:
        return scale * (net_asym_apr * tau + (amp / decay_rate) * (1.0 - math.exp(-decay_rate * tau)))

    if abs(net_asym_apr) <= 1e-12:
        max_carry_bps = scale * (amp / decay_rate)
        if max_carry_bps <= total_friction_bps:
            return math.inf
        ratio = 1.0 - (total_friction_bps / max_carry_bps)
        return -math.log(max(ratio, 1e-15)) / decay_rate

    if net_asym_apr < 0.0:
        # Cumulative carry peaks when instantaneous net carry crosses zero
        t_peak = math.log(amp / (-net_asym_apr)) / decay_rate
        if t_peak <= 0.0 or _cum_net_bps(t_peak) < total_friction_bps:
            return math.inf
        lo, hi = 0.0, t_peak
    else:
        lo = 0.0
        hi = max(1.0, total_friction_bps / max(scale * net_asym_apr, 1e-12))
        while _cum_net_bps(hi) < total_friction_bps and hi < 1e7:
            hi *= 2.0
        if _cum_net_bps(hi) < total_friction_bps:
            return math.inf

    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _cum_net_bps(mid) >= total_friction_bps:
            hi = mid
        else:
            lo = mid
    return hi


def compute_expected_lifetime_carry_ev(
    *,
    current_spread_apr_pct: float,
    survival: FundingSurvivalResult,
    rt_fee_bps: float,
    est_slippage_bps: float,
    expected_basis_decay_bps: float = 0.0,
    reserve_opportunity_apr_pct: float = 6.5,
    capital_lock_mult: float = 1.0,
    mean_reversion_decay_rate: float = 0.0,
    min_breakeven_survival_prob: float = 0.5,
    integration_steps: int = 240,
) -> CarryLifetimeEV:
    """Compute survival-weighted expected lifetime net EV and breakeven gate for a carry entry.

    Integrates expected gross carry ``integral_0^T S(t) * spread(t) dt`` minus round-trip fees,
    estimated L2 slippage, expected basis decay, and Tier-0 reserve opportunity cost scaled by
    ``capital_lock_mult``.
    """
    cur_spread = _sf(current_spread_apr_pct, 0.0)
    fee_bps = max(0.0, _sf(rt_fee_bps, 0.0))
    slip_bps = max(0.0, _sf(est_slippage_bps, 0.0))
    basis_bps = _sf(expected_basis_decay_bps, 0.0)
    res_apr = max(0.0, _sf(reserve_opportunity_apr_pct, 6.5))
    lock_mult = max(1e-6, _sf(capital_lock_mult, 1.0))
    decay_rate = max(0.0, _sf(mean_reversion_decay_rate, 0.0))
    min_be_prob = min(1.0, max(0.0, _sf(min_breakeven_survival_prob, 0.5)))

    total_friction_bps = fee_bps + slip_bps + basis_bps
    opp_apr_on_leg = lock_mult * res_apr
    opp_bps_per_h = _apr_pct_to_bps_per_hour(opp_apr_on_leg)

    horizons = sorted(float(h) for h in survival.survival_by_horizon_h.keys() if h > 0.0)
    t_max = horizons[-1] if horizons else max(HORIZONS_H)
    n_steps = max(32, int(integration_steps))

    grid_set = {0.0, t_max, *horizons}
    for t_val in np.linspace(0.0, t_max, num=n_steps + 1):
        grid_set.add(float(t_val))
    t_grid = np.asarray(sorted(grid_set), dtype=float)
    s_grid = np.asarray([survival.survival_at(float(t)) for t in t_grid], dtype=float)

    if cur_spread > 0.0:
        anchor_apr = min(cur_spread, max(0.0, _sf(survival.exit_threshold_apr_pct, 0.0)))
        spread_apr_grid = anchor_apr + (cur_spread - anchor_apr) * np.exp(-decay_rate * t_grid)
    else:
        anchor_apr = cur_spread
        spread_apr_grid = np.full_like(t_grid, cur_spread)

    gross_bps_h_grid = (spread_apr_grid * 100.0) / HOURS_PER_YEAR

    if not survival.is_above_exit_threshold:
        expected_surv_h = 0.0
        expected_gross_carry_bps = 0.0
        expected_opp_cost_bps = 0.0
    else:
        expected_surv_h = float(np.trapezoid(s_grid, t_grid))
        expected_gross_carry_bps = float(np.trapezoid(s_grid * gross_bps_h_grid, t_grid))
        expected_opp_cost_bps = opp_bps_per_h * expected_surv_h

    expected_net_ev_bps = expected_gross_carry_bps - total_friction_bps - expected_opp_cost_bps
    total_pre_opp_net_bps = expected_gross_carry_bps - total_friction_bps

    denom_h = max(expected_surv_h, 1.0)
    expected_annualized_net_roe_pct = (expected_net_ev_bps / 100.0 / lock_mult) * (HOURS_PER_YEAR / denom_h)
    expected_annualized_total_roe_pct = (total_pre_opp_net_bps / 100.0 / lock_mult) * (HOURS_PER_YEAR / denom_h)

    if not survival.is_above_exit_threshold:
        breakeven_h = math.inf if total_friction_bps > 0.0 else 0.0
        prob_exceeds_be = 0.0
    else:
        breakeven_h = _solve_breakeven_hours(
            current_spread_apr_pct=cur_spread,
            anchor_apr_pct=anchor_apr,
            opp_cost_apr_pct=opp_apr_on_leg,
            decay_rate=decay_rate,
            total_friction_bps=total_friction_bps,
        )
        if not math.isfinite(breakeven_h):
            prob_exceeds_be = 0.0
        else:
            prob_exceeds_be = survival.survival_at(breakeven_h)

    should_enter = bool(
        survival.is_above_exit_threshold
        and expected_net_ev_bps > 0.0
        and prob_exceeds_be >= min_be_prob
    )

    return CarryLifetimeEV(
        current_spread_apr_pct=cur_spread,
        expected_gross_carry_bps=expected_gross_carry_bps,
        expected_opportunity_cost_bps=expected_opp_cost_bps,
        total_friction_bps=total_friction_bps,
        expected_net_ev_bps=expected_net_ev_bps,
        expected_annualized_net_roe_pct=expected_annualized_net_roe_pct,
        expected_annualized_total_roe_pct=expected_annualized_total_roe_pct,
        breakeven_survival_hours=breakeven_h,
        prob_exceeds_breakeven=prob_exceeds_be,
        min_breakeven_survival_prob=min_be_prob,
        should_enter=should_enter,
        capital_lock_mult=lock_mult,
        reserve_opportunity_apr_pct=res_apr,
        survival=survival,
    )
