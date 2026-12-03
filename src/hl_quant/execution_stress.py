"""Monte Carlo execution-friction and margin-buffer stress tests for the HL metamodel.

Research only. Stress-tests frozen metamodel sleeves under realistic maker execution risks:
* Partial / missed limit fills that cross the spread at taker fees + adverse selection;
* Random slippage shocks;
* 1-hour unhedged leg delay on missed cross-venue legs;
* Single-leg worst-case adverse excursion for 1x / 2x / 3x margin buffer sizing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from hl_quant import alpha_families as af


@dataclass(frozen=True, slots=True)
class StressScenario:
    name: str
    miss_prob: float  # probability a limit order misses and crosses as taker
    taker_extra_bps: float  # extra fee + adverse selection when a limit order misses
    random_slip_max_bps: float  # uniform [0, max] extra bps on every trade
    unhedged_leg_delay_prob: float  # probability a cross-venue entry suffers 1h unhedged leg risk
    subsecond_adverse_prob: float = 0.0  # probability passive ALO leg suffers subslot LVR pick-off before CEX hedge
    subsecond_lvr_bps: float = 0.0  # sub-second adverse selection drag (bps) on picked-off passive fills


def estimate_subslot_maker_lvr_bps(
    sigma_1s_bps: float,
    *,
    slot_sec: float = 0.20,
    hedge_rtt_sec: float = 0.08,
) -> float:
    """Analytical sub-second CEX-DEX adverse-selection / LVR drag (arXiv:2601.00738).

    Scales expected half-normal adverse drift ``sqrt(2/pi) * sigma_1s * sqrt(slot_sec + hedge_rtt_sec)``
    experienced by a passive limit order when faster CEX moves pick off stale quotes across subslots.
    """
    sig = max(0.0, float(sigma_1s_bps)) if math.isfinite(sigma_1s_bps) else 0.0
    dt = max(0.0, float(slot_sec)) + max(0.0, float(hedge_rtt_sec))
    return round(math.sqrt(2.0 / math.pi) * sig * math.sqrt(dt), 4)


@dataclass(frozen=True, slots=True)
class ConcaveSlicePlan:
    """Pre-trade concave-impact TWAP child-slicing plan for thin L2 books."""

    target_notional_usd: float
    child_clip_usd: float
    num_slices: int
    interval_sec: float
    total_exec_sec: float
    top5_depth_usd: float
    concave_impact_bps: float
    feasible: bool


def compute_top5_book_depth_usd(levels: Any) -> float:
    """Return USD depth across the top 5 levels of a normalized ``[(px, sz), ...]`` book side."""
    if not isinstance(levels, (list, tuple)):
        return 0.0
    tot = 0.0
    for row in levels[:5]:
        if isinstance(row, (list, tuple)) and len(row) >= 2:
            try:
                px = float(row[0])
                sz = float(row[1])
            except (TypeError, ValueError):
                continue
            if math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz > 0.0:
                tot += px * sz
    return round(tot, 2)


def plan_concave_child_slices(
    target_notional_usd: float,
    top5_depth_usd: float,
    *,
    base_impact_bps: float = 15.0,
    eta: float = 0.55,
    replenishment_half_life_sec: float = 15.0,
    max_exec_sec: float = 180.0,
    min_slice_usd: float = 1_000.0,
    max_slices: int = 8,
    max_slice_impact_bps: float = 6.0,
) -> ConcaveSlicePlan:
    """Split a target clip ``Q`` into ``N`` child slices spaced by ``2 * tau_replenish``.

    Models temporary per-slice impact via ``base_impact_bps * (q / V_top5)^eta`` (concave square-root
    law) and picks the smallest feasible slice count ``N <= max_slices`` whose total schedule fits
    within ``max_exec_sec`` and satisfies ``concave_impact_bps <= max_slice_impact_bps``.
    """
    q_tot = max(0.0, float(target_notional_usd)) if math.isfinite(target_notional_usd) else 0.0
    v_top5 = max(0.0, float(top5_depth_usd)) if math.isfinite(top5_depth_usd) else 0.0
    if q_tot <= 0.0 or v_top5 <= 0.0:
        return ConcaveSlicePlan(
            target_notional_usd=q_tot,
            child_clip_usd=q_tot,
            num_slices=1,
            interval_sec=0.0,
            total_exec_sec=0.0,
            top5_depth_usd=v_top5,
            concave_impact_bps=float("inf"),
            feasible=False,
        )
    eta_c = max(0.35, min(0.85, float(eta)))
    interval_s = max(1.0, 2.0 * max(1.0, float(replenishment_half_life_sec)))
    max_n_time = max(1, int(math.floor(max(0.0, float(max_exec_sec)) / interval_s)) + 1)
    max_n_size = max(1, int(math.floor(q_tot / max(1.0, float(min_slice_usd)))))
    cap_n = max(1, min(int(max_slices), max_n_time, max_n_size))

    best_plan: ConcaveSlicePlan | None = None
    for n_sl in range(1, cap_n + 1):
        child_q = round(q_tot / n_sl, 2)
        imp_bps = round(max(0.0, float(base_impact_bps)) * ((child_q / v_top5) ** eta_c), 4)
        tot_s = round((n_sl - 1) * interval_s, 1)
        plan = ConcaveSlicePlan(
            target_notional_usd=round(q_tot, 2),
            child_clip_usd=child_q,
            num_slices=n_sl,
            interval_sec=round(interval_s, 1),
            total_exec_sec=tot_s,
            top5_depth_usd=round(v_top5, 2),
            concave_impact_bps=imp_bps,
            feasible=(imp_bps <= float(max_slice_impact_bps) and tot_s <= float(max_exec_sec) + 1e-6),
        )
        best_plan = plan
        if plan.feasible:
            return plan
    assert best_plan is not None
    return best_plan


def evaluate_settlement_timing_overlay(
    ts_ms: int,
    *,
    hl_funding_apr_pct: float,
    is_entry: bool,
    short_hl: bool,
    high_funding_apr_threshold: float = 40.0,
    pre_settlement_start_min: int = 45,
    post_settlement_end_min: int = 12,
) -> tuple[bool, str]:
    """Free ``:00`` UTC settlement execution-timing overlay for carry sleeves.

    Empirical 52d ``:00`` study (+21.48 bps holdout at ``|APR| >= 50%``):
    * When HL funding is strongly positive (``short_hl=True`` receiving high funding):
      - **Entry**: avoid shorting the post-settlement dip (``:00..:12 UTC``); prefer ``:45..:58 UTC``.
      - **Soft Exit**: avoid closing right before ``:00`` (``:45..:59 UTC``) — wait past ``:00`` to
        collect the imminent settlement payout and cover into the post-settlement dip.
    * Symmetrically when ``short_hl=False`` and HL funding is strongly negative (``<= -threshold``).
    Never called on protective/hard-flip/liquidation exits.
    """
    if ts_ms <= 0 or not math.isfinite(hl_funding_apr_pct):
        return False, ""
    receiving_high_funding = (
        (short_hl and hl_funding_apr_pct >= high_funding_apr_threshold)
        or ((not short_hl) and hl_funding_apr_pct <= -high_funding_apr_threshold)
    )
    if not receiving_high_funding:
        return False, ""
    minute_utc = int((int(ts_ms) // 60_000) % 60)
    if is_entry and minute_utc <= post_settlement_end_min:
        return True, f"post_settlement_dip_defer(:{minute_utc:02d}UTC,apr={hl_funding_apr_pct:+.1f}%)"
    if (not is_entry) and minute_utc >= pre_settlement_start_min:
        return True, f"pre_settlement_payout_hold(:{minute_utc:02d}UTC,apr={hl_funding_apr_pct:+.1f}%)"
    return False, ""


DEFAULT_SCENARIOS: tuple[StressScenario, ...] = (
    StressScenario("base_maker", miss_prob=0.0, taker_extra_bps=0.0, random_slip_max_bps=0.0, unhedged_leg_delay_prob=0.0),
    StressScenario("mild_l2_friction", miss_prob=0.15, taker_extra_bps=4.0, random_slip_max_bps=2.0, unhedged_leg_delay_prob=0.05),
    StressScenario("harsh_limit_misses", miss_prob=0.30, taker_extra_bps=7.0, random_slip_max_bps=4.0, unhedged_leg_delay_prob=0.15),
    StressScenario("extreme_stress", miss_prob=0.50, taker_extra_bps=12.0, random_slip_max_bps=6.0, unhedged_leg_delay_prob=0.25),
)

SUBSLOT_LVR_SCENARIO = StressScenario(
    "subsecond_lvr_arb",
    miss_prob=0.20,
    taker_extra_bps=4.5,
    random_slip_max_bps=1.5,
    unhedged_leg_delay_prob=0.0,
    subsecond_adverse_prob=0.35,
    subsecond_lvr_bps=2.5,
)


@dataclass(frozen=True, slots=True)
class StressSummary:
    scenario: str
    paths: int
    median_apr: float
    p05_apr: float
    p95_apr: float
    median_sharpe: float
    p05_sharpe: float
    prob_positive_apr: float
    median_max_dd: float
    p05_max_dd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_execution_monte_carlo(
    base_returns: pd.Series,
    turnover: pd.Series,
    leg_vol: pd.Series,
    *,
    scenarios: tuple[StressScenario, ...] = DEFAULT_SCENARIOS,
    n_paths: int = 200,
    seed: int = 42,
    delay_exposure: pd.Series | None = None,
) -> list[StressSummary]:
    """Run vectorized Monte Carlo execution-friction paths over a return & turnover stream.

    ``turnover`` is traded notional in units of capital; miss / slippage bps apply to it.
    ``delay_exposure`` is the cross-venue leg notional (units of capital) that a 1h hedge delay
    leaves unhedged; single-venue trades have none. Defaults to ``turnover`` for callers that
    only pass one stream.
    """
    rng = np.random.default_rng(seed)
    r_base = base_returns.to_numpy(dtype=float)
    dw = turnover.reindex(base_returns.index).fillna(0.0).to_numpy(dtype=float)
    exposure_src = turnover if delay_exposure is None else delay_exposure
    dx = exposure_src.reindex(base_returns.index).fillna(0.0).to_numpy(dtype=float)
    lv = leg_vol.reindex(base_returns.index).fillna(0.005).to_numpy(dtype=float)
    n = len(r_base)
    results: list[StressSummary] = []

    for sc in scenarios:
        if (
            sc.miss_prob == 0.0
            and sc.random_slip_max_bps == 0.0
            and sc.unhedged_leg_delay_prob == 0.0
            and sc.subsecond_adverse_prob == 0.0
        ):
            m = af.series_metrics(base_returns)
            results.append(
                StressSummary(
                    scenario=sc.name,
                    paths=1,
                    median_apr=m["apr"],
                    p05_apr=m["apr"],
                    p95_apr=m["apr"],
                    median_sharpe=m["sharpe"],
                    p05_sharpe=m["sharpe"],
                    prob_positive_apr=1.0 if m["apr"] > 0 else 0.0,
                    median_max_dd=m["max_drawdown"],
                    p05_max_dd=m["max_drawdown"],
                )
            )
            continue

        # Broadcast (n_paths, n)
        trade_mask = dw > 1e-8
        missed = (rng.random((n_paths, n)) < sc.miss_prob) & trade_mask
        rand_slip = rng.uniform(0.0, sc.random_slip_max_bps, size=(n_paths, n)) * trade_mask
        subslot_hit = (
            ((rng.random((n_paths, n)) < sc.subsecond_adverse_prob) & (~missed) & (dx > 1e-8))
            if sc.subsecond_adverse_prob > 0.0 and sc.subsecond_lvr_bps > 0.0
            else 0.0
        )
        extra_cost = -(dw[None, :] * ((missed * sc.taker_extra_bps + rand_slip) / 1e4)) - (
            dx[None, :] * (subslot_hit * sc.subsecond_lvr_bps / 1e4)
        )

        # Unhedged 1h leg delay shock: adverse move proportional to realized 1h leg volatility
        delayed = (rng.random((n_paths, n)) < sc.unhedged_leg_delay_prob) & (dx > 1e-8)
        leg_shock = -np.abs(rng.normal(0.0, 1.0, size=(n_paths, n))) * (dx[None, :] * lv[None, :]) * delayed

        if n == 0:
            results.append(StressSummary(sc.name, n_paths, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            continue
        paths_r = r_base[None, :] + extra_cost + leg_shock
        aprs = paths_r.mean(axis=1) * af.HOURS_PER_YEAR
        stds = paths_r.std(axis=1, ddof=1) if n >= 2 else np.zeros(n_paths, dtype=float)
        sharpes = np.where(stds > 0, paths_r.mean(axis=1) / stds * math.sqrt(af.HOURS_PER_YEAR), 0.0)
        wealth = np.cumprod(np.maximum(1.0 + paths_r, 1e-6), axis=1)
        peak = np.maximum.accumulate(np.hstack([np.ones((n_paths, 1)), wealth]), axis=1)[:, 1:]
        max_dds = (wealth / peak - 1.0).min(axis=1)

        results.append(
            StressSummary(
                scenario=sc.name,
                paths=n_paths,
                median_apr=float(np.median(aprs)),
                p05_apr=float(np.percentile(aprs, 5)),
                p95_apr=float(np.percentile(aprs, 95)),
                median_sharpe=float(np.median(sharpes)),
                p05_sharpe=float(np.percentile(sharpes, 5)),
                prob_positive_apr=float(np.mean(aprs > 0)),
                median_max_dd=float(np.median(max_dds)),
                p05_max_dd=float(np.percentile(max_dds, 5)),
            )
        )
    return results


def margin_buffer_audit(
    hl_ret_next: pd.DataFrame,
    hl_weights: pd.DataFrame,
    *,
    leverages: tuple[float, ...] = (1.0, 2.0, 3.0),
    cross_venue_short_hl: bool = False,
    hl_fund_next: pd.DataFrame | None = None,
) -> list[dict[str, float]]:
    """Audit worst-case single-leg HL drawdown (for cross-exchange collateral transfer sizing).

    Pass ``cross_venue_short_hl=True`` when ``hl_weights`` uses the cross-venue convention
    ``w > 0`` = short HL / long CEX (whose HL leg return is ``-w * hl_ret_next``).
    """
    w = hl_weights.reindex_like(hl_ret_next).fillna(0.0)
    signed_hl_w = -w if cross_venue_short_hl else w
    hl_only_ret = (signed_hl_w * hl_ret_next).sum(axis=1)
    if hl_fund_next is not None:
        f_df = hl_fund_next.reindex_like(hl_ret_next).fillna(0.0)
        hl_only_ret = hl_only_ret + (-signed_hl_w * f_df).sum(axis=1)
    # 24h and 72h worst single-leg cumulative drop (before collateral can be rebalanced)
    if hl_only_ret.empty:
        w24 = w72 = max_single_leg_dd = 0.0
    else:
        w24 = float(hl_only_ret.rolling(24, min_periods=1).sum().min())
        w72 = float(hl_only_ret.rolling(72, min_periods=1).sum().min())
        eq = hl_only_ret.cumsum()
        peak = np.maximum.accumulate(np.concatenate([[0.0], eq.to_numpy()]))[1:]
        max_single_leg_dd = float(min(0.0, (eq.to_numpy() - peak).min()))

    rows = []
    for lev in leverages:
        w24_pct = max(-99.99, w24 * lev * 100.0)
        w72_pct = max(-99.99, w72 * lev * 100.0)
        max_dd_pct = max(-99.99, max_single_leg_dd * lev * 100.0)
        rows.append(
            {
                "leverage": lev,
                "worst_24h_single_leg_pct": w24_pct,
                "worst_72h_single_leg_pct": w72_pct,
                "max_single_leg_dd_pct": max_dd_pct,
                "recommended_free_margin_pct": min(99.0, max(15.0, abs(w72_pct) * 2.5)),
            }
        )
    return rows


def metamodel_stream(
    market: af.WideMarket,
    sleeve_weights: dict[str, float],
    *,
    cross_venue_cost_bps: float = 3.5,
    hl_cost_bps: float = 1.5,
    leg_vol_window_h: int = 24,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Hourly inputs for :func:`run_execution_monte_carlo` from frozen metamodel sleeve weights.

    Returns ``(returns, capital_turnover, leg_vol, delay_exposure)`` over ``market.hours``:
    * ``returns``: sleeve-weighted base-cost hourly returns (same simulators as the alpha factory);
    * ``capital_turnover``: sleeve-weighted traded notional in units of capital, the base the
      friction bps apply to. A cross-venue change ``dw`` trades ``dw * C / 2`` on each of two legs
      (capital ``C = 2 x`` leg notional), so it counts as ``(hl_turnover + cex_turnover) / 2``;
      a single-venue change ``dw`` counts as ``dw``;
    * ``leg_vol``: cross-sectional median of the trailing ``leg_vol_window_h`` std of HL 1h returns
      (known before the hour), the scale of a 1h unhedged-leg shock;
    * ``delay_exposure``: notional of one cross-venue leg traded (``cex_turnover / 2``, units of
      capital) that a delayed hedge leaves unhedged; zero for single-venue sleeves.
    """
    registry = {
        s.name: s
        for s in (*af.default_hypothesis_registry(), *af.slow_reversal_registry())
    }
    ret = pd.Series(0.0, index=market.hours)
    turnover = pd.Series(0.0, index=market.hours)
    delay_exposure = pd.Series(0.0, index=market.hours)
    ml_folds: list[tuple[int, int, int]] | None = None
    ml_cache: dict[float, dict[str, pd.DataFrame]] = {}
    for name, weight in sleeve_weights.items():
        spec = registry[name]
        if spec.family == "funding_carry_arb":
            w_df, venue_choice = af.build_funding_carry_weights(market, spec.params)
            sim = af.simulate_cross_venue(market, w_df, venue_choice=venue_choice, one_way_cost_bps=cross_venue_cost_bps)
            cex_turn = sim.get("cex_turnover", sim["turnover"])
            capital_turn = 0.5 * (sim["turnover"] + cex_turn)
            leg_exposure = 0.50 * cex_turn
        elif spec.family == "basis_mean_reversion":
            sim = af.simulate_cross_venue(market, af.build_basis_mr_weights(market, spec.params), one_way_cost_bps=cross_venue_cost_bps)
            cex_turn = sim["cex_turnover"]
            capital_turn = 0.5 * (sim["turnover"] + cex_turn)
            leg_exposure = 0.50 * cex_turn
        elif spec.family in ("hl_xs_funding_contrarian", "hl_xs_price_reversal_mom", "hl_xs_velocity_div"):
            builder = {
                "hl_xs_funding_contrarian": af.build_xs_funding_contrarian_weights,
                "hl_xs_price_reversal_mom": af.build_xs_price_weights,
                "hl_xs_velocity_div": af.build_xs_velocity_divergence_weights,
            }[spec.family]
            sim = af.simulate_hl_single_venue(market, builder(market, spec.params), one_way_cost_bps=hl_cost_bps)
            capital_turn = sim["turnover"]
            leg_exposure = pd.Series(0.0, index=market.hours)
        elif spec.family == "ml_walkforward_ranker":
            if ml_folds is None:
                n_h = len(market.hours)
                try:
                    _, _, ml_folds = af.make_walk_forward_splits(n_h)
                except ValueError:
                    n_d = max(10, n_h // 24)
                    _, _, ml_folds = af.make_walk_forward_splits(
                        n_h,
                        train_days=max(3, n_d // 3),
                        fold_days=max(1, n_d // 8),
                        holdout_days=max(2, n_d // 4),
                    )
            min_v = float(spec.params.get("min_vol_usd", 2_000_000.0))
            if min_v not in ml_cache:
                ml_cache[min_v] = af.build_ml_feature_panel(market, min_vol_usd=min_v)
            w_ml = af.build_ml_walkforward_weights(
                market, spec.params, fold_boundaries=ml_folds, feature_cache=ml_cache[min_v]
            )
            sim = af.simulate_hl_single_venue(market, w_ml, one_way_cost_bps=hl_cost_bps)
            capital_turn = sim["turnover"]
            leg_exposure = pd.Series(0.0, index=market.hours)
        else:
            raise ValueError(f"unsupported sleeve family for stress stream: {spec.family!r}")
        ret = ret + weight * sim["ret"]
        turnover = turnover + weight * capital_turn
        delay_exposure = delay_exposure + weight * leg_exposure
    raw_hl_ret = market.hl_close.replace(0, np.nan).pct_change(fill_method=None)
    leg_vol = raw_hl_ret.shift(1).rolling(leg_vol_window_h, min_periods=6).std().median(axis=1)
    return ret, turnover, pd.Series(leg_vol.to_numpy(dtype=float), index=market.hours), delay_exposure
