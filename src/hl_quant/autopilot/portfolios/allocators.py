"""Allocator plug-ins: how one portfolio of the fund picks its sleeves and sizes them.

Every portfolio runs the shared Autopilot tick (valuation, EWMA, step limits, hard caps, coin, cluster and
net-delta limits, loss budget, fees). A plug-in only replaces the model targets, through the
``allocate(sleeves, base, *, tier0_apr_pct, min_tier0_weight)`` hook the tick already calls for the
forward-trial profiles. So two portfolios on the same sleeves differ only by how they choose and size them.

Allocators:

* ``model``: no plug-in, the Autopilot model's own targets under the portfolio's limits (forward-trial
  profiles A, B, C, E, F and N).
* ``fixed``: fixed weights (portfolio V1). Unlisted sleeves get 0.
* ``evidence``: the evidence engine of forward-trial profile D (capital only on live excess over Tier-0).
* ``risk_parity``: inverse-volatility weights over the allowed sleeves inside an active budget.
* ``max_sharpe``: long-only tangency portfolio on excess returns over Tier-0 (shrunk mean, Ledoit-Wolf
  covariance) inside an active budget.

Sleeve selection is per portfolio too: an ``allowed`` list, plus optional filters on the live track
(minimum Sharpe over Tier-0, maximum drawdown). A sleeve that fails selection gets 0 and its share goes
to the Tier-0 reserve.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from hl_quant.autopilot.evidence_allocation import EvidencePolicy, _complete_daily_returns, evidence_target_weights
from hl_quant.autopilot.expected_returns import _select_payback_return_series
from hl_quant.autopilot.risk_budget import RESERVE, PaperRiskPolicy
from hl_quant.portfolio.projection import ledoit_wolf_shrink_cov

ALLOCATORS = ("model", "fixed", "evidence", "risk_parity", "max_sharpe")
# Reserves and the passive yield core are never filtered out by sleeve selection.
PASSIVE = frozenset({"hyperevm_yield_stack", "hlp_savings_reserve", RESERVE, "uninvested_cash", "cash"})
DAYS_PER_YEAR = 365.0


def daily_track(info: dict[str, Any]) -> np.ndarray:
    """Completed daily returns of a sleeve's whole live track (same reading as the evidence engine)."""
    full = info.get("full_returns")
    if isinstance(full, list) and len(full) >= 2:
        rets = [float(r) for r in full if isinstance(r, (int, float)) and math.isfinite(float(r))]
        raw_dts = info.get("full_returns_dt_hours")
        dts = [float(d) for d in raw_dts] if isinstance(raw_dts, list) and len(raw_dts) == len(rets) else None
    else:
        rets, dts = _select_payback_return_series(info)
    if len(rets) < 2:
        return np.zeros(0, dtype=float)
    return np.asarray(_complete_daily_returns(rets, dts), dtype=float)


SHARPE_CAP = 99.0


def track_stats(daily: np.ndarray, *, tier0_apr_pct: float) -> dict[str, float]:
    """Annualized Sharpe of the excess over Tier-0 and the peak-to-trough drawdown of the track."""
    n = int(daily.size)
    out: dict[str, float] = {"days": float(n), "sharpe": 0.0, "max_drawdown_pct": 0.0, "excess_apr_pct": 0.0}
    if n < 2:
        return out
    excess = daily - max(0.0, tier0_apr_pct) / 100.0 / DAYS_PER_YEAR
    sd = float(np.std(excess, ddof=1))
    mean = float(np.mean(excess))
    out["excess_apr_pct"] = round(mean * DAYS_PER_YEAR * 100.0, 4)
    if sd > 1e-12:
        out["sharpe"] = round(mean / sd * math.sqrt(DAYS_PER_YEAR), 4)
    elif abs(mean) > 1e-12:
        # A flat track: its sign is all that is known, so it sits at the extreme of the scale.
        out["sharpe"] = math.copysign(SHARPE_CAP, mean)
    curve = np.cumprod(1.0 + daily)
    peak = np.maximum.accumulate(np.concatenate(([1.0], curve)))[1:]
    out["max_drawdown_pct"] = round(float(np.max(1.0 - curve / peak)) * 100.0, 4)
    return out


@dataclass(frozen=True)
class SleeveSelection:
    """Which sleeves a portfolio may hold. Empty ``allowed`` means every sleeve the base model admits."""

    allowed: tuple[str, ...] = ()
    # Sleeves with a shorter live track skip the Sharpe and drawdown tests (they are not judged yet).
    min_track_days: float = 0.0
    min_sharpe: float | None = None
    max_drawdown_pct: float | None = None

    def admits(self, name: str) -> bool:
        return name in PASSIVE or not self.allowed or name in self.allowed

    def apply(
        self, sleeves: dict[str, dict[str, Any]], weights: dict[str, float], *, tier0_apr_pct: float
    ) -> tuple[dict[str, float], dict[str, str]]:
        """Zero the sleeves this portfolio does not hold; their weight goes to the Tier-0 reserve."""
        out = dict(weights)
        dropped: dict[str, str] = {}
        for name in sorted(out):
            if name in PASSIVE or out[name] <= 0.0:
                continue
            reason = self.rejects(name, sleeves.get(name) or {}, tier0_apr_pct=tier0_apr_pct)
            if reason:
                dropped[name] = reason
                out[name] = 0.0
        if RESERVE in out or dropped:
            out[RESERVE] = max(0.0, 1.0 - sum(v for k, v in out.items() if k != RESERVE))
        return out, dropped

    def rejects(self, name: str, info: dict[str, Any], *, tier0_apr_pct: float) -> str | None:
        if not self.admits(name):
            return "not_allowed"
        if self.min_sharpe is None and self.max_drawdown_pct is None:
            return None
        stats = track_stats(daily_track(info), tier0_apr_pct=tier0_apr_pct)
        if stats["days"] < max(2.0, self.min_track_days):
            return None
        if self.min_sharpe is not None and stats["sharpe"] < self.min_sharpe:
            return "sharpe_below_min"
        if self.max_drawdown_pct is not None and stats["max_drawdown_pct"] > self.max_drawdown_pct:
            return "drawdown_above_max"
        return None


@dataclass(frozen=True)
class EvidencePortfolioPolicy(EvidencePolicy):
    """The evidence engine (profile D) restricted to the portfolio's sleeves."""

    name: str = "evidence"
    selection: SleeveSelection = SleeveSelection()

    def allocate(
        self,
        sleeves: dict[str, dict[str, Any]],
        base: dict[str, float],
        *,
        tier0_apr_pct: float,
        min_tier0_weight: float = 0.0,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        # Selection happens before sizing, so the active budget is shared by the admitted sleeves only.
        admitted, dropped = self.selection.apply(sleeves, base, tier0_apr_pct=tier0_apr_pct)
        weights, record = evidence_target_weights(
            sleeves, admitted, policy=self, tier0_apr_pct=tier0_apr_pct, min_tier0_weight=min_tier0_weight
        )
        record["portfolio_allocator"] = self.name
        record["dropped_by_selection"] = dropped
        return weights, record


@dataclass(frozen=True)
class StatisticalPolicy(PaperRiskPolicy):
    """Risk parity or max Sharpe over the allowed sleeves, inside a fixed active budget.

    ``core`` holds fixed passive weights (for example the yield stack); ``active_budget`` is shared by
    the allowed sleeves; the rest goes to the Tier-0 reserve, which never drops below the shared
    liquidity floor. A sleeve with fewer than ``min_history_days`` complete days gets the incubation
    weight instead of an estimate.
    """

    name: str = "statistical"
    method: str = "max_sharpe"
    selection: SleeveSelection = SleeveSelection()
    core: tuple[tuple[str, float], ...] = ()
    active_budget: float = 0.40
    max_sleeve_weight: float = 0.20
    min_history_days: int = 7
    lookback_days: int = 60
    incubation_weight: float = 0.01
    # Mean returns shrink toward 0 by n / (n + mean_shrink_days): noisy short tracks earn little weight.
    mean_shrink_days: float = 30.0

    def allocate(
        self,
        sleeves: dict[str, dict[str, Any]],
        base: dict[str, float],
        *,
        tier0_apr_pct: float,
        min_tier0_weight: float = 0.0,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        out = {key: 0.0 for key in base}
        for key, weight in self.core:
            out[key] = max(0.0, float(weight))
        candidates: list[str] = []
        dropped: dict[str, str] = {}
        names = self.selection.allowed or tuple(k for k in base if k not in PASSIVE)
        for name in sorted(set(names)):
            if name in PASSIVE:
                continue
            info = sleeves.get(name) or {}
            if not info.get("active"):
                dropped[name] = "inactive"
                continue
            reason = self.selection.rejects(name, info, tier0_apr_pct=tier0_apr_pct)
            if reason:
                dropped[name] = reason
                continue
            candidates.append(name)

        tracks = {name: daily_track(sleeves.get(name) or {})[-self.lookback_days :] for name in candidates}
        estimated = [n for n in candidates if tracks[n].size >= self.min_history_days]
        incubating = [n for n in candidates if n not in estimated]
        raw = self._scores(estimated, tracks, tier0_apr_pct=tier0_apr_pct)
        incubation = self.incubation_weight if incubating else 0.0
        if incubating and incubation * len(incubating) > self.active_budget:
            incubation = self.active_budget / len(incubating)
        for name in incubating:
            out[name] = incubation
        budget = max(0.0, self.active_budget - incubation * len(incubating))
        for name, weight in _water_fill(raw, budget, self.max_sleeve_weight).items():
            out[name] = weight

        # The active part fits in what the core and the Tier-0 liquidity floor leave, never the reverse.
        active = [k for k in out if k not in PASSIVE and k not in dict(self.core)]
        room = max(0.0, 1.0 - max(0.0, min_tier0_weight) - sum(w for k, w in self.core))
        total = sum(out[k] for k in active)
        scale = room / total if total > room + 1e-12 and total > 0 else 1.0
        for key in active:
            out[key] *= scale
        out[RESERVE] = max(0.0, 1.0 - sum(v for k, v in out.items() if k != RESERVE))
        record = {
            "allocator": self.method,
            "portfolio_allocator": self.name,
            "tier0_apr_pct": round(tier0_apr_pct, 4),
            "active_budget": self.active_budget,
            "active_scale": round(scale, 6),
            "incubating": sorted(incubating),
            "dropped_by_selection": dropped,
            "scores": {k: round(v, 6) for k, v in sorted(raw.items())},
            "weights": {k: round(v, 6) for k, v in sorted(out.items()) if v > 0},
        }
        return out, record

    def _scores(self, names: list[str], tracks: dict[str, np.ndarray], *, tier0_apr_pct: float) -> dict[str, float]:
        """Unnormalized non-negative scores per sleeve; the budget is shared in proportion to them."""
        if not names:
            return {}
        n = min(int(tracks[k].size) for k in names)
        # Tracks end on the same completed day, so their last n days are aligned.
        matrix = np.column_stack([tracks[k][-n:] for k in names])
        if self.method == "risk_parity":
            vol = np.std(matrix, axis=0, ddof=1)
            return {k: 1.0 / max(float(v), 1e-6) for k, v in zip(names, vol, strict=True)}
        excess = matrix - max(0.0, tier0_apr_pct) / 100.0 / DAYS_PER_YEAR
        mu = np.mean(excess, axis=0) * (n / (n + max(0.0, self.mean_shrink_days)))
        cov, _ = ledoit_wolf_shrink_cov(excess)
        return dict(zip(names, _long_only_tangency(mu, cov), strict=True))


def _long_only_tangency(mu: np.ndarray, cov: np.ndarray) -> list[float]:
    """Long-only max-Sharpe direction: solve on the active set, drop negative weights, repeat."""
    p = int(mu.size)
    active = [i for i in range(p) if mu[i] > 0]
    weights = np.zeros(p, dtype=float)
    while active:
        sub = cov[np.ix_(active, active)] + np.eye(len(active)) * 1e-10
        try:
            w = np.linalg.solve(sub, mu[active])
        except np.linalg.LinAlgError:
            w = mu[active] / np.maximum(np.diag(sub), 1e-12)
        if np.all(w > 0):
            weights[active] = w
            break
        active = [i for i, wi in zip(active, w, strict=True) if wi > 0]
    return [float(x) for x in weights]


def _water_fill(scores: dict[str, float], budget: float, cap: float) -> dict[str, float]:
    """Share ``budget`` in proportion to the scores, never above ``cap`` per sleeve."""
    out = {k: 0.0 for k in scores}
    remaining = {k: v for k, v in scores.items() if v > 0 and math.isfinite(v)}
    while remaining and budget > 1e-9:
        total = sum(remaining.values())
        capped = {k for k, v in remaining.items() if budget * v / total >= cap}
        if not capped:
            for k, v in remaining.items():
                out[k] = budget * v / total
            break
        for k in capped:
            out[k] = cap
            budget -= cap
            remaining.pop(k)
    return out


def policy_label(policy: PaperRiskPolicy | None) -> str:
    """Short allocator id of a policy, for the comparison page."""
    if policy is None or type(policy) is PaperRiskPolicy:
        return "model"
    if isinstance(policy, StatisticalPolicy):
        return policy.method
    if isinstance(policy, EvidencePortfolioPolicy):
        return "evidence"
    return str(getattr(policy, "name", "") or "fixed")


__all__ = [
    "ALLOCATORS",
    "EvidencePortfolioPolicy",
    "PASSIVE",
    "SleeveSelection",
    "StatisticalPolicy",
    "daily_track",
    "policy_label",
    "track_stats",
]
