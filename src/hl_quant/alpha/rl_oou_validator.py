"""Automated Neutral Alpha Out-of-Universe (OOU) & Causality Gate Validator.

Pure, deterministic validation engine (zero ``exec()``, zero network I/O) that gates
candidate cross-sectional market-neutral alpha strategies before paper intake:

1. Strict 2-prefix causality (``max_abs_diff <= max_causality_abs_diff``);
2. Strict Out-of-Universe performance on ``>= min_oou_coins`` unseen coins at ``cost_bps``;
3. Leave-One-Coin-Out (LOCO) minimum Sharpe stability;
4. Execution latency robustness at ``lag +1h`` and ``lag +2h``;
5. Orthogonality against the live 4-champion ensemble (daily return correlation ``< max_corr``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from hl_quant.hl_rl_alpha_ensemble import (
    compute_crowded_shock_rev12_weights,
    compute_divergence_activity_staggered_weights,
    compute_funding_breadth_risk_weights,
    compute_funding_factor_residual_weights,
    compute_rl_alpha_ensemble_weights,
)

__all__ = [
    "RLCandidateGatePolicy",
    "RLCandidateGateVerdict",
    "WeightGeneratorFn",
    "backtest_weight_matrix",
    "check_two_prefix_causality",
    "evaluate_alpha_candidate",
]

WeightGeneratorFn = Callable[[pd.DataFrame, pd.DataFrame, pd.DataFrame], pd.DataFrame]
GateVerdictStatus = Literal["PROMOTE_TO_SHADOW", "REJECT"]


@dataclass(frozen=True, slots=True)
class RLCandidateGatePolicy:
    """Quantitative governance thresholds for promoting a candidate alpha into a paper book."""

    cost_bps: float = 5.0
    max_causality_abs_diff: float = 1e-10
    min_oou_coins: int = 20
    min_oou_sharpe_5bp: float = 2.0
    min_loco_sharpe: float = 2.0
    min_lag1_sharpe: float = 1.5
    min_lag2_sharpe: float = 1.5
    max_corr_with_ensemble: float = 0.30
    max_pairwise_component_corr: float = 0.65
    require_orthogonality_check: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RLCandidateGateVerdict:
    """Structured promotion verdict emitted by :func:`evaluate_alpha_candidate`."""

    candidate_name: str
    status: GateVerdictStatus
    passed: bool
    failed_gates: list[str]
    metrics: dict[str, float | int | bool | None]
    policy: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_name": self.candidate_name,
            "status": self.status,
            "passed": bool(self.passed),
            "failed_gates": list(self.failed_gates),
            "metrics": dict(self.metrics),
            "policy": dict(self.policy),
        }


def _annualized_sharpe_from_hourly(hourly_ret: pd.Series) -> float:
    clean = hourly_ret.replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 24:
        return 0.0
    sd = float(clean.std(ddof=1))
    if not math.isfinite(sd) or sd <= 1e-12:
        return 0.0
    sr = (float(clean.mean()) / sd) * math.sqrt(8760.0)
    return float(sr) if math.isfinite(sr) else 0.0


def backtest_weight_matrix(
    weights: pd.DataFrame,
    close: pd.DataFrame,
    rate: pd.DataFrame,
    *,
    cost_bps: float = 5.0,
    lag_hours: int = 0,
) -> tuple[pd.Series, dict[str, float]]:
    """Run vectorized hourly net-of-cost backtest (price + funding - turnover cost)."""
    w = weights.reindex(index=close.index, columns=close.columns).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if lag_hours > 0:
        w = w.shift(int(lag_hours)).fillna(0.0)
    c = close.astype(float).where(close.astype(float) > 0.0)
    r = rate.reindex(index=c.index, columns=c.columns).astype(float).fillna(0.0)

    fwd_ret = (c.shift(-1) / c - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    fwd_fund = r.shift(-1).fillna(0.0)
    # Long pays positive funding, short receives positive funding: -w * funding_rate
    gross_pnl = (w * (fwd_ret - fwd_fund)).sum(axis=1)
    turnover = w.sub(w.shift(1).fillna(0.0)).abs().sum(axis=1)
    cost = turnover * (max(0.0, float(cost_bps)) / 10_000.0)
    net_ret = (gross_pnl - cost).iloc[:-1] if len(gross_pnl) > 1 else (gross_pnl - cost)

    sr = _annualized_sharpe_from_hourly(net_ret)
    ann_ret_pct = float(net_ret.mean() * 8760.0 * 100.0) if len(net_ret) > 0 else 0.0
    # The peak starts at the initial capital, so a loss on the first bar counts; an hour below -100% ends the account.
    cum_eq = (1.0 + net_ret.clip(lower=-1.0)).cumprod()
    max_dd_pct = float(((cum_eq / cum_eq.cummax().clip(lower=1.0)) - 1.0).min() * 100.0) if len(cum_eq) > 0 else 0.0
    avg_gross = float(w.abs().sum(axis=1).mean()) if len(w) > 0 else 0.0
    avg_daily_turn = float(turnover.mean() * 24.0) if len(turnover) > 0 else 0.0
    return net_ret, {
        "sharpe": round(sr, 4),
        "ann_return_pct": round(ann_ret_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "avg_gross": round(avg_gross, 4),
        "avg_daily_turnover": round(avg_daily_turn, 4),
    }


def check_two_prefix_causality(
    weight_fn: WeightGeneratorFn,
    close: pd.DataFrame,
    rate: pd.DataFrame,
    notional: pd.DataFrame,
    *,
    prefix_fracs: Sequence[float] = (0.50, 0.70, 0.90),
) -> float:
    """Largest change of a weight up to a cut when the history after the cut is taken away, over several cuts.

    Both matrices are compared on every bar and coin of the prefix. A bar the generator leaves out counts as no
    position: a signal that needs future prices has no value for the last bars before the cut, and dropping those
    rows must not hide it.
    """
    if len(close) < 48:
        return 0.0
    w_full = weight_fn(close, rate, notional)
    worst = 0.0
    for frac in prefix_fracs:
        cut = max(24, min(len(close) - 1, int(len(close) * float(frac))))
        grid = close.iloc[:cut]
        w_pref = weight_fn(grid, rate.iloc[:cut], notional.iloc[:cut])
        full, pref = (
            w.reindex(index=grid.index, columns=grid.columns).astype(float).fillna(0.0).to_numpy() for w in (w_full, w_pref)
        )
        diff = float(np.abs(full - pref).max()) if full.size > 0 else 0.0
        if not math.isfinite(diff):
            return float("inf")
        worst = max(worst, diff)
    return worst


def _daily_correlation(ret_a: pd.Series, ret_b: pd.Series) -> float | None:
    if len(ret_a) < 48 or len(ret_b) < 48:
        return None
    aligned = pd.concat([ret_a.rename("a"), ret_b.rename("b")], axis=1).dropna()
    if len(aligned) < 48:
        return None
    # Group into 24-bar non-overlapping daily buckets regardless of index type.
    buckets = np.arange(len(aligned)) // 24
    daily = aligned.groupby(buckets).sum()
    if len(daily) < 5:
        return None
    if float(daily["a"].std(ddof=1)) <= 1e-12 or float(daily["b"].std(ddof=1)) <= 1e-12:
        return 0.0
    corr = float(daily["a"].corr(daily["b"]))
    return corr if math.isfinite(corr) else None


def evaluate_alpha_candidate(
    candidate_name: str,
    weight_fn: WeightGeneratorFn,
    close: pd.DataFrame,
    rate: pd.DataFrame,
    notional: pd.DataFrame,
    *,
    oou_coins: Sequence[str] | None = None,
    policy: RLCandidateGatePolicy | None = None,
    ensemble_weights: pd.DataFrame | None = None,
) -> RLCandidateGateVerdict:
    """Evaluate a candidate market-neutral strategy across all 5 OOU promotion gates."""
    pol = policy or RLCandidateGatePolicy()
    cols = [str(c) for c in (oou_coins if oou_coins is not None else list(close.columns)) if c in close.columns]
    c_oou = close[cols].astype(float)
    r_oou = rate.reindex(index=c_oou.index, columns=cols).astype(float).fillna(0.0)
    n_oou = notional.reindex(index=c_oou.index, columns=cols).astype(float).fillna(0.0)

    failed: list[str] = []
    n_coins = len(cols)
    if n_coins < pol.min_oou_coins:
        failed.append(f"insufficient_oou_coins:{n_coins}<{pol.min_oou_coins}")

    causality_diff = check_two_prefix_causality(weight_fn, c_oou, r_oou, n_oou)
    if causality_diff > pol.max_causality_abs_diff:
        failed.append(f"causality_leakage:{causality_diff:.2e}>{pol.max_causality_abs_diff:.2e}")

    w_oou = weight_fn(c_oou, r_oou, n_oou)
    ret_0, stats_0 = backtest_weight_matrix(w_oou, c_oou, r_oou, cost_bps=pol.cost_bps, lag_hours=0)
    _, stats_1 = backtest_weight_matrix(w_oou, c_oou, r_oou, cost_bps=pol.cost_bps, lag_hours=1)
    _, stats_2 = backtest_weight_matrix(w_oou, c_oou, r_oou, cost_bps=pol.cost_bps, lag_hours=2)

    if stats_0["sharpe"] < pol.min_oou_sharpe_5bp:
        failed.append(f"oou_sharpe_below_min:{stats_0['sharpe']:.2f}<{pol.min_oou_sharpe_5bp:.2f}")
    if stats_1["sharpe"] < pol.min_lag1_sharpe:
        failed.append(f"lag1_sharpe_below_min:{stats_1['sharpe']:.2f}<{pol.min_lag1_sharpe:.2f}")
    if stats_2["sharpe"] < pol.min_lag2_sharpe:
        failed.append(f"lag2_sharpe_below_min:{stats_2['sharpe']:.2f}<{pol.min_lag2_sharpe:.2f}")

    # Leave-One-Coin-Out stability (exclude BTC hedge column if present, re-centering dollar neutrality)
    loco_candidates = [c for c in cols if c != "BTC"]
    loco_sharpes: list[float] = []
    if len(loco_candidates) >= 2:
        for drop_coin in loco_candidates:
            sub_cols = [c for c in cols if c != drop_coin]
            w_sub = w_oou[sub_cols].copy()
            # Re-center dollar neutrality after removing a single coin so residual market beta doesn't skew LOCO
            w_sub = w_sub.sub(w_sub.mean(axis=1), axis=0)
            _, sub_stats = backtest_weight_matrix(
                w_sub,
                c_oou[sub_cols],
                r_oou[sub_cols],
                cost_bps=pol.cost_bps,
                lag_hours=0,
            )
            loco_sharpes.append(float(sub_stats["sharpe"]))
    loco_min_sr = min(loco_sharpes) if loco_sharpes else 0.0
    if loco_min_sr < pol.min_loco_sharpe:
        failed.append(f"loco_min_sharpe_below_min:{loco_min_sr:.2f}<{pol.min_loco_sharpe:.2f}")

    corr_with_ens: float | None = None
    max_comp_corr: float | None = None
    if pol.require_orthogonality_check:
        if ensemble_weights is None:
            ens_w, _ = compute_rl_alpha_ensemble_weights(c_oou, r_oou, n_oou)
        else:
            ens_w = ensemble_weights.reindex(index=c_oou.index, columns=cols).fillna(0.0)
        ens_ret, _ = backtest_weight_matrix(ens_w, c_oou, r_oou, cost_bps=pol.cost_bps, lag_hours=0)
        corr_with_ens = _daily_correlation(ret_0, ens_ret)
        if corr_with_ens is None:
            failed.append("orthogonality_unmeasurable:ensemble_correlation_unavailable")
        elif abs(corr_with_ens) >= pol.max_corr_with_ensemble:
            failed.append(
                f"high_ensemble_correlation:{abs(corr_with_ens):.3f}>={pol.max_corr_with_ensemble:.3f}"
            )
        # Pairwise correlation guard against each live champion blocks pseudo-orthogonal twins
        if pol.max_pairwise_component_corr < 1.0:
            comp_corrs: list[float] = []
            missing_comps: list[str] = []
            for comp_name, comp_fn in (
                ("crowded_shock_rev12", compute_crowded_shock_rev12_weights),
                ("funding_breadth_risk", compute_funding_breadth_risk_weights),
                ("funding_factor_residual", compute_funding_factor_residual_weights),
                ("divergence_activity_staggered", compute_divergence_activity_staggered_weights),
            ):
                cw = comp_fn(c_oou, r_oou, n_oou)
                c_ret, _ = backtest_weight_matrix(cw, c_oou, r_oou, cost_bps=pol.cost_bps, lag_hours=0)
                c_corr = _daily_correlation(ret_0, c_ret)
                if c_corr is None:
                    missing_comps.append(comp_name)
                else:
                    comp_corrs.append(abs(c_corr))
            if missing_comps:
                failed.append(f"orthogonality_unmeasurable:components={','.join(missing_comps)}")
            if comp_corrs:
                max_comp_corr = max(comp_corrs)
                if max_comp_corr >= pol.max_pairwise_component_corr:
                    failed.append(
                        f"high_component_pairwise_correlation:{max_comp_corr:.3f}>={pol.max_pairwise_component_corr:.3f}"
                    )

    passed = len(failed) == 0
    return RLCandidateGateVerdict(
        candidate_name=str(candidate_name),
        status="PROMOTE_TO_SHADOW" if passed else "REJECT",
        passed=passed,
        failed_gates=failed,
        metrics={
            "oou_coins": int(n_coins),
            "bars": int(len(c_oou)),
            "causality_max_abs_diff": float(causality_diff),
            "oou_sharpe_5bp": float(stats_0["sharpe"]),
            "oou_ann_return_pct": float(stats_0["ann_return_pct"]),
            "oou_max_dd_pct": float(stats_0["max_dd_pct"]),
            "oou_avg_gross": float(stats_0["avg_gross"]),
            "oou_avg_daily_turnover": float(stats_0["avg_daily_turnover"]),
            "lag1_sharpe_5bp": float(stats_1["sharpe"]),
            "lag2_sharpe_5bp": float(stats_2["sharpe"]),
            "loco_min_sharpe": round(float(loco_min_sr), 4),
            "corr_with_ensemble": round(float(corr_with_ens), 4) if corr_with_ens is not None else None,
            "max_pairwise_component_corr": round(float(max_comp_corr), 4) if max_comp_corr is not None else None,
        },
        policy=pol.to_dict(),
    )
