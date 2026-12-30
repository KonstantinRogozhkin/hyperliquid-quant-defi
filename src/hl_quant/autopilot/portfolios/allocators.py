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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import math
from typing import Any

import numpy as np

from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.evidence_allocation import (
    EvidencePolicy,
    _complete_daily_returns,
    elapsed_days_utc,
    evidence_target_weights,
    tier0_apr_by_day,
    tier0_daily_returns,
)
from hl_quant.autopilot.expected_returns import _select_payback_return_series
from hl_quant.autopilot.risk_budget import DAY_MS, QUARANTINE, RESERVE, XS, PaperRiskPolicy, coin_weights
from hl_quant.domain.strategy_registry import strategy_ids_by_engine
from hl_quant.portfolio.coin_risk import CoinRisk
from hl_quant.portfolio.cboe_skew_filter import evaluate_cboe_skew_scale
from hl_quant.portfolio.finzdata_macro_filter import evaluate_finzdata_macro_scale
from hl_quant.portfolio.dvol_vrp_filter import evaluate_dvol_vrp_scale
from hl_quant.portfolio.projection import ledoit_wolf_shrink_cov
from hl_quant.portfolio.shadow_sleeve_exposures import SHADOW_ORTHOGONAL_SLEEVES

ALLOCATORS = ("model", "fixed", "evidence", "risk_parity", "max_sharpe", "vol_target_sharpe", "ai_decision")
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


def _bucket_utc_daily_returns(
    rets: list[float], dts: list[float] | None, end_ms_list: list[float]
) -> dict[str, float]:
    """Compound tick returns ending at ``end_ms_list`` into complete UTC ``YYYY-MM-DD`` buckets."""
    log_sums: dict[int, float] = {}
    hours: dict[int, float] = {}
    for i, r in enumerate(rets):
        end_ms = float(end_ms_list[i])
        if not (math.isfinite(r) and math.isfinite(end_ms) and end_ms > 0.0):
            continue
        dt_h = max(0.05, float(dts[i])) if dts is not None else 4.0
        end_h = end_ms / 3_600_000.0
        start_h = end_h - dt_h
        log_growth = math.log1p(max(float(r), -0.999999))
        cur = start_h
        while end_h - cur > 1e-9:
            day = int((cur + 1e-9) // 24.0)
            seg_end = min(end_h, (day + 1) * 24.0)
            log_sums[day] = log_sums.get(day, 0.0) + log_growth * (seg_end - cur) / dt_h
            hours[day] = hours.get(day, 0.0) + (seg_end - cur)
            cur = seg_end
    return {
        datetime.fromtimestamp(day * DAY_MS / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d"): math.expm1(log_sums[day])
        for day in sorted(log_sums)
        if hours[day] >= 24.0 - 1e-6
    }


def _dated_daily_returns(info: dict[str, Any]) -> dict[str, float]:
    """Complete UTC days (``YYYY-MM-DD``) of the sleeve's whole track; ``{}`` when it carries no timestamps.

    ``daily_returns`` is no substitute: it is cut to the sleeve's current config epoch and its last day is
    still open, so one sleeve's config change would shrink the common window of the whole portfolio.
    """
    full = info.get("full_returns")
    full_ends = info.get("full_returns_end_ms")
    if isinstance(full, list) and isinstance(full_ends, list) and len(full) >= 2 and len(full_ends) == len(full):
        raw_dts = info.get("full_returns_dt_hours")
        rets_f: list[float] = []
        ends_f: list[float] = []
        dts_f: list[float] | None = [] if isinstance(raw_dts, list) and len(raw_dts) == len(full) else None
        for idx, (r, e) in enumerate(zip(full, full_ends, strict=True)):
            if (
                isinstance(r, (int, float))
                and not isinstance(r, bool)
                and isinstance(e, (int, float))
                and not isinstance(e, bool)
                and math.isfinite(float(r))
                and math.isfinite(float(e))
            ):
                rets_f.append(float(r))
                ends_f.append(float(e))
                if dts_f is not None and raw_dts is not None:
                    dts_f.append(float(raw_dts[idx]))
        return _bucket_utc_daily_returns(rets_f, dts_f, ends_f)
    return {}


def _common_days(
    names: list[str], dated_tracks: dict[str, dict[str, float]] | None, *, lookback_days: int, min_days: int = 2
) -> list[str]:
    """UTC days every sleeve has a complete return for; empty when fewer than ``min_days`` are shared."""
    if not dated_tracks or not all(dated_tracks.get(k) for k in names):
        return []
    common = sorted(set.intersection(*(set(dated_tracks[k]) for k in names)))
    if lookback_days > 0:
        common = common[-lookback_days:]
    return common if len(common) >= max(2, min_days) else []


def _aligned_return_matrix(
    names: list[str],
    tracks: dict[str, np.ndarray],
    dated_tracks: dict[str, dict[str, float]] | None,
    *,
    lookback_days: int,
    min_days: int = 2,
) -> tuple[np.ndarray, int]:
    """``(T x K matrix, T)`` on the common UTC dates, or tail-aligned when fewer than ``min_days`` are shared.

    Every sleeve passed the history gate on its own track; the shared window must clear the same gate.
    """
    common = _common_days(names, dated_tracks, lookback_days=lookback_days, min_days=min_days)
    if common and dated_tracks:
        return np.column_stack([[dated_tracks[k][d] for d in common] for k in names]), len(common)
    n = min(int(tracks[k].size) for k in names)
    return np.column_stack([tracks[k][-n:] for k in names]), n


def _excess_over_tier0(
    matrix: np.ndarray, days: list[str], sleeves: Mapping[str, Mapping[str, Any]], *, tier0_apr_pct: float
) -> np.ndarray:
    """Rows of daily returns minus what Tier-0 paid on that day (today's rate when the rows carry no dates)."""
    if not days:
        return matrix - max(0.0, tier0_apr_pct) / 100.0 / DAYS_PER_YEAR
    return matrix - tier0_daily_returns(days, tier0_apr_by_day(sleeves), tier0_apr_pct=tier0_apr_pct)[:, None]


SHARPE_CAP = 99.0


def track_stats(
    daily: np.ndarray, *, tier0_apr_pct: float, tier0_daily: np.ndarray | None = None
) -> dict[str, float]:
    """Annualized Sharpe of the excess over Tier-0 and the peak-to-trough drawdown of the track."""
    n = int(daily.size)
    out: dict[str, float] = {"days": float(n), "sharpe": 0.0, "max_drawdown_pct": 0.0, "excess_apr_pct": 0.0}
    if n < 2:
        return out
    excess = daily - (max(0.0, tier0_apr_pct) / 100.0 / DAYS_PER_YEAR if tier0_daily is None else tier0_daily)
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
            reason = self.rejects(
                name, sleeves.get(name) or {}, tier0_apr_pct=tier0_apr_pct, tier0_by_day=tier0_apr_by_day(sleeves)
            )
            if reason:
                dropped[name] = reason
                out[name] = 0.0
        if RESERVE in out or dropped:
            out[RESERVE] = max(0.0, 1.0 - sum(v for k, v in out.items() if k != RESERVE))
        return out, dropped

    def rejects(
        self,
        name: str,
        info: dict[str, Any],
        *,
        tier0_apr_pct: float,
        tier0_by_day: Mapping[str, float] | None = None,
    ) -> str | None:
        if not self.admits(name):
            return "not_allowed"
        if self.min_sharpe is None and self.max_drawdown_pct is None:
            return None
        daily = daily_track(info)
        days = elapsed_days_utc(info, int(daily.size)) if tier0_by_day else []
        paid = tier0_daily_returns(days, tier0_by_day or {}, tier0_apr_pct=tier0_apr_pct) if days else None
        stats = track_stats(daily, tier0_apr_pct=tier0_apr_pct, tier0_daily=paid)
        if stats["days"] < max(2.0, self.min_track_days):
            return None
        if self.min_sharpe is not None and stats["sharpe"] < self.min_sharpe:
            return "sharpe_below_min"
        if self.max_drawdown_pct is not None and stats["max_drawdown_pct"] > self.max_drawdown_pct:
            return "drawdown_above_max"
        return None


def _own_sleeve_caps(names: Sequence[str], cap: float) -> tuple[tuple[str, float], ...]:
    """``fixed_sleeve_caps`` that let a portfolio's own allocator size its sleeves up to ``cap``.

    Without them the shared tick also applies the caps of the live fund's model (CLV 0%, unproven Micro-Alpha 3%,
    the promoted pool by stage), which neither the allocator nor the AI packet knows about.
    """
    return tuple((name, float(cap)) for name in sorted(set(names)) if name not in PASSIVE and name not in QUARANTINE)


@dataclass(frozen=True)
class EvidencePortfolioPolicy(EvidencePolicy):
    """The evidence engine (profile D) restricted to the portfolio's sleeves."""

    name: str = "evidence"
    selection: SleeveSelection = SleeveSelection()
    max_rebalance_payback_days: float | None = None
    min_rebalance_gain_to_cost_ratio: float | None = None
    target_weight_ewma_alpha: float | None = None
    # The allocator's own ``max_sleeve_weight`` is the only cap on its sleeves (see ``_own_sleeve_caps``).
    own_sleeve_caps: bool = False

    def epoch_fields(self) -> dict[str, Any]:
        out = super().epoch_fields()
        for key in ("max_rebalance_payback_days", "min_rebalance_gain_to_cost_ratio", "target_weight_ewma_alpha"):
            if getattr(self, key) is None:
                out.pop(key, None)
        if not self.own_sleeve_caps:
            out.pop("own_sleeve_caps", None)
        return out

    def configure(self, cfg: AutopilotConfig) -> AutopilotConfig:
        base_cfg = super().configure(cfg)
        updates: dict[str, Any] = {}
        if self.max_rebalance_payback_days is not None:
            updates["max_rebalance_payback_days"] = float(self.max_rebalance_payback_days)
        if self.min_rebalance_gain_to_cost_ratio is not None:
            updates["min_rebalance_gain_to_cost_ratio"] = float(self.min_rebalance_gain_to_cost_ratio)
        if self.target_weight_ewma_alpha is not None:
            updates["target_weight_ewma_alpha"] = float(self.target_weight_ewma_alpha)
        if self.own_sleeve_caps:
            updates["fixed_sleeve_caps"] = _own_sleeve_caps(self.selection.allowed, self.max_sleeve_weight)
        return replace(base_cfg, **updates) if updates else base_cfg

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
    # Mean returns shrink toward 0 by n / (n + mean_shrink_days). Every sleeve shares the same n, so the factor
    # cancels when the scores are normalized: it moves the payback gate's estimate, never the weights.
    # Weights that depend on the evidence need VolTargetSharpePolicy.evidence_full_t.
    mean_shrink_days: float = 30.0
    max_rebalance_payback_days: float | None = None
    min_rebalance_gain_to_cost_ratio: float | None = None
    target_weight_ewma_alpha: float | None = None
    # The allocator's own ``max_sleeve_weight`` is the only cap on its sleeves (see ``_own_sleeve_caps``).
    own_sleeve_caps: bool = False

    def epoch_fields(self) -> dict[str, Any]:
        out = super().epoch_fields()
        for key in ("max_rebalance_payback_days", "min_rebalance_gain_to_cost_ratio", "target_weight_ewma_alpha"):
            if getattr(self, key) is None:
                out.pop(key, None)
        if not self.own_sleeve_caps:
            out.pop("own_sleeve_caps", None)
        return out

    def configure(self, cfg: AutopilotConfig) -> AutopilotConfig:
        base_cfg = super().configure(cfg)
        updates: dict[str, Any] = {}
        if self.max_rebalance_payback_days is not None:
            updates["max_rebalance_payback_days"] = float(self.max_rebalance_payback_days)
        if self.min_rebalance_gain_to_cost_ratio is not None:
            updates["min_rebalance_gain_to_cost_ratio"] = float(self.min_rebalance_gain_to_cost_ratio)
        if self.target_weight_ewma_alpha is not None:
            updates["target_weight_ewma_alpha"] = float(self.target_weight_ewma_alpha)
        if self.own_sleeve_caps:
            updates["fixed_sleeve_caps"] = _own_sleeve_caps(self.selection.allowed, self.max_sleeve_weight)
        return replace(base_cfg, **updates) if updates else base_cfg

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
        by_day = tier0_apr_by_day(sleeves)
        names = self.selection.allowed or tuple(k for k in base if k not in PASSIVE)
        for name in sorted(set(names)):
            if name in PASSIVE:
                continue
            info = sleeves.get(name) or {}
            if not info.get("active"):
                dropped[name] = "inactive"
                continue
            reason = self.selection.rejects(name, info, tier0_apr_pct=tier0_apr_pct, tier0_by_day=by_day)
            if reason:
                dropped[name] = reason
                continue
            candidates.append(name)

        tracks = {name: daily_track(sleeves.get(name) or {})[-self.lookback_days :] for name in candidates}
        estimated = [n for n in candidates if tracks[n].size >= self.min_history_days]
        incubating = [n for n in candidates if n not in estimated]
        dated = {n: _dated_daily_returns(sleeves.get(n) or {}) for n in estimated}
        raw = self._scores(estimated, tracks, sleeves, tier0_apr_pct=tier0_apr_pct, dated_tracks=dated)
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

    def _scores(
        self,
        names: list[str],
        tracks: dict[str, np.ndarray],
        sleeves: dict[str, dict[str, Any]],
        *,
        tier0_apr_pct: float,
        dated_tracks: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, float]:
        """Unnormalized non-negative scores per sleeve; the budget is shared in proportion to them."""
        if not names:
            return {}
        matrix, n = _aligned_return_matrix(
            names, tracks, dated_tracks, lookback_days=self.lookback_days, min_days=self.min_history_days
        )
        if n < 2:
            return {}
        if self.method == "risk_parity":
            vol = np.std(matrix, axis=0, ddof=1)
            return {k: 1.0 / max(float(v), 1e-6) for k, v in zip(names, vol, strict=True)}
        days = _common_days(names, dated_tracks, lookback_days=self.lookback_days, min_days=self.min_history_days)
        excess = _excess_over_tier0(matrix, days, sleeves, tier0_apr_pct=tier0_apr_pct)
        mu = np.mean(excess, axis=0) * (n / (n + max(0.0, self.mean_shrink_days)))
        cov, _ = ledoit_wolf_shrink_cov(excess)
        # An idle sleeve differs from Tier-0 by rounding. Without a floor that difference over its own near-zero
        # variance takes the whole budget, up or down with the last decimal of the rate.
        cov += np.diag(np.maximum(0.0, _flat_track_daily_vol() ** 2 - np.diag(cov)))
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


# Annual volatility under which a track is treated as flat: a sleeve that only earns interest on idle cash
# differs from Tier-0 by rounding, and dividing that by its own near-zero error would read as proof.
_EVIDENCE_VOL_FLOOR_PCT = 1.0


def _flat_track_daily_vol() -> float:
    return _EVIDENCE_VOL_FLOOR_PCT / 100.0 / math.sqrt(DAYS_PER_YEAR)


def _excess_t_stats(names: list[str], excess: np.ndarray) -> dict[str, float]:
    """t-statistic of each sleeve's mean daily excess return (rows are days, columns are sleeves)."""
    n = int(excess.shape[0])
    error = np.maximum(np.std(excess, axis=0, ddof=1), _flat_track_daily_vol()) / math.sqrt(n)
    return {k: float(t) for k, t in zip(names, np.mean(excess, axis=0) / error, strict=True)}


def evidence_share(t_stat: float, full_t: float) -> float:
    """Share of its weight a sleeve has earned: none at t <= 0, all of it from ``full_t`` on."""
    return max(0.0, min(1.0, t_stat / full_t))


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


@dataclass(frozen=True)
class AiDecisionPolicy(PaperRiskPolicy):
    """Offline AI Arena allocator: reads precomputed decisions from disk, never calls the network."""

    name: str = "ai_decision"
    portfolio_id: str = ""
    strategy_kind: str = "solo"
    model_id: str = "gemini"
    cadence_hours: float = 6.0
    decision_ttl_hours: float = 18.0
    bounded_tilt_max: float | None = None
    base_weights: tuple[tuple[str, float], ...] = ()
    stage_models: tuple[str, ...] = ()
    champion_min_days: int = 14
    champion_hysteresis_usd: float = 25.0
    champion_cooldown_hours: float = 168.0
    champion_confirm_ticks: int = 3
    champion_max_drawdown_pct: float = 0.5
    selection: SleeveSelection = SleeveSelection()

    def configure(self, cfg: AutopilotConfig) -> AutopilotConfig:
        cfg = replace(
            super().configure(cfg),
            target_weight_ewma_alpha=1.0,
            max_rebalance_payback_days=0.0,
            min_rebalance_gain_to_cost_ratio=0.0,
        )
        from hl_quant.autopilot.risk_budget import MAX_ACTIVE_SLEEVE_WEIGHT

        if not self.base_weights or self.bounded_tilt_max is None:
            # The model may size every sleeve it is shown up to the ceiling its packet states.
            names = self.selection.allowed or tuple(key for key, _ in self.base_weights)
            return replace(cfg, fixed_sleeve_caps=_own_sleeve_caps(names, MAX_ACTIVE_SLEEVE_WEIGHT))
        base_map = {key: float(weight) for key, weight in self.base_weights}
        tilt = max(0.0, float(self.bounded_tilt_max))
        fixed_caps = tuple(
            (key, round(min(MAX_ACTIVE_SLEEVE_WEIGHT, max(0.0, weight + tilt)), 6))
            for key, weight in self.base_weights
            if key not in PASSIVE
        )
        # A sleeve outside the anchor starts from 0, so the tilt alone bounds it.
        fixed_caps += _own_sleeve_caps(
            [name for name in self.selection.allowed if name not in base_map], min(MAX_ACTIVE_SLEEVE_WEIGHT, tilt)
        )
        ys_base = base_map.get("hyperevm_yield_stack", 0.0)
        ys_cap = (
            min(cfg.max_yield_stack_weight, min(1.0, ys_base + tilt))
            if ys_base > 0.0
            else cfg.max_yield_stack_weight
        )
        t0_floor = min(cfg.min_tier0_reserve_weight, base_map.get(RESERVE, cfg.min_tier0_reserve_weight))
        lt_t0_floor = min(cfg.min_lookthrough_tier0_weight, base_map.get(RESERVE, cfg.min_lookthrough_tier0_weight))
        return replace(
            cfg,
            fixed_sleeve_caps=fixed_caps,
            max_yield_stack_weight=ys_cap,
            min_tier0_reserve_weight=t0_floor,
            min_lookthrough_tier0_weight=lt_t0_floor,
            min_rebalance_interval_hours=(
                min(cfg.min_rebalance_interval_hours, 2.0)
                if self.portable_alpha_overlay_cap > 0.0
                else cfg.min_rebalance_interval_hours
            ),
            max_rebalance_step_weight=(
                max(cfg.max_rebalance_step_weight, 0.20)
                if self.portable_alpha_overlay_cap > 0.0
                else cfg.max_rebalance_step_weight
            ),
        )

    def allocate(
        self,
        sleeves: dict[str, dict[str, Any]],
        base: dict[str, float],
        *,
        tier0_apr_pct: float,
        min_tier0_weight: float = 0.0,
        data_root: Any = None,
        now_ms: int = 0,
        current_weights: dict[str, float] | None = None,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        from pathlib import Path

        from hl_quant.autopilot.risk_budget import MAX_ACTIVE_SLEEVE_WEIGHT, QUARANTINE
        from hl_quant.common.io import read_json_safe
        from hl_quant.common.num import as_int

        fallback_src = (
            dict(current_weights)
            if current_weights and sum(max(0.0, float(v)) for v in current_weights.values()) > 0.0
            else (dict(self.base_weights) if self.base_weights else dict(base))
        )
        fallback_w, dropped_fb = self.selection.apply(sleeves, fallback_src, tier0_apr_pct=tier0_apr_pct)

        def _fallback(reason: str) -> tuple[dict[str, float], dict[str, Any]]:
            out = {k: max(0.0, float(v)) for k, v in fallback_w.items()}
            total = sum(out.values())
            if total > 1e-9:
                out = {k: v / total for k, v in out.items()}
            return out, {
                "allocator": "ai_decision",
                "portfolio_allocator": self.name,
                "strategy_kind": self.strategy_kind,
                "model_id": self.model_id,
                "fallback_reason": reason,
                "dropped_by_selection": dropped_fb,
                "weights": {k: round(v, 6) for k, v in sorted(out.items()) if v > 0},
            }

        if data_root is None or not self.portfolio_id:
            return _fallback("missing_decision_context")
        path = Path(data_root) / "hl_ai_council" / "decisions" / self.portfolio_id / "latest.json"
        doc = read_json_safe(path)
        if not isinstance(doc, dict):
            return _fallback("decision_missing")
        valid_until = as_int(doc.get("valid_until_ms"), 0)
        if now_ms > 0 and valid_until > 0 and now_ms > valid_until:
            return _fallback("decision_expired")
        raw_weights = doc.get("weights")
        if not isinstance(raw_weights, dict) or not raw_weights:
            return _fallback("decision_invalid_weights")

        clean: dict[str, float] = {}
        for key, raw_v in raw_weights.items():
            try:
                val = float(raw_v)
            except (TypeError, ValueError):
                return _fallback("decision_non_numeric_weight")
            if not math.isfinite(val) or val < -1e-9:
                return _fallback("decision_invalid_weight_value")
            if key in QUARANTINE and val > 1e-6:
                return _fallback(f"quarantined_sleeve:{key}")
            if key not in PASSIVE and val > MAX_ACTIVE_SLEEVE_WEIGHT + 1e-6:
                return _fallback(f"active_sleeve_above_ceiling:{key}")
            clean[str(key)] = max(0.0, val)

        total_w = sum(clean.values())
        if not (0.99 <= total_w <= 1.01):
            return _fallback("decision_sum_out_of_bounds")
        clean = {k: v / total_w for k, v in clean.items()}

        if self.bounded_tilt_max is not None and self.bounded_tilt_max >= 0.0:
            anchor = dict(self.base_weights) if self.base_weights else dict(base)
            tilt = float(self.bounded_tilt_max)
            for key in sorted(set(clean) | set(anchor)):
                a_v = max(0.0, float(anchor.get(key, 0.0)))
                c_v = max(0.0, float(clean.get(key, 0.0)))
                clean[key] = max(0.0, min(a_v + tilt, max(a_v - tilt, c_v)))
            s_t = sum(clean.values())
            if s_t > 1e-9:
                clean = {k: v / s_t for k, v in clean.items()}

        admitted, dropped = self.selection.apply(sleeves, clean, tier0_apr_pct=tier0_apr_pct)
        for key in sorted(admitted):
            if key in PASSIVE or admitted[key] <= 0.0:
                continue
            if (sleeves.get(key) or {}).get("active") is False:
                admitted[key] = 0.0
                dropped[key] = "inactive"
        if RESERVE in admitted or min_tier0_weight > 0.0:
            non_res = sum(v for k, v in admitted.items() if k != RESERVE)
            max_non_res = max(0.0, 1.0 - max(0.0, min_tier0_weight))
            if non_res > max_non_res + 1e-9 and non_res > 0.0:
                scale = max_non_res / non_res
                for k in list(admitted):
                    if k != RESERVE:
                        admitted[k] *= scale
            admitted[RESERVE] = max(0.0, 1.0 - sum(v for k, v in admitted.items() if k != RESERVE))
        return admitted, {
            "allocator": "ai_decision",
            "portfolio_allocator": self.name,
            "strategy_kind": self.strategy_kind,
            "model_id": self.model_id,
            "packet_hash": doc.get("packet_hash"),
            "action": doc.get("action"),
            "fallback_reason": doc.get("fallback_reason"),
            "dropped_by_selection": dropped,
            "weights": {k: round(v, 6) for k, v in sorted(admitted.items()) if v > 0},
        }


@dataclass(frozen=True)
class VolTargetSharpePolicy(StatisticalPolicy):
    """Dynamic vol-targeted Sharpe + inverse-vol allocator of the live fund and its shadow variants."""

    method: str = "vol_target_sharpe"
    target_ann_vol_pct: float = 6.0
    vol_floor_pct: float = 2.0
    min_vol_scale: float = 0.25
    sharpe_blend: float = 0.50
    reserve_floor: float = 0.05
    prior_weights: tuple[tuple[str, float], ...] = ()
    allow_shadow_sleeves: bool = False
    max_rebalance_payback_days: float = 0.0  # type: ignore[assignment]
    min_rebalance_gain_to_cost_ratio: float = 0.0  # type: ignore[assignment]
    enable_regime_shift_guard: bool = False
    enable_dvol_vrp_filter: bool = False
    dvol_vrp_threshold_pct: float = 0.0
    dvol_vrp_negative_scale: float = 0.50
    enable_cboe_skew_filter: bool = False
    cboe_skew_threshold: float = 145.0
    cboe_skew_high_scale: float = 0.60
    enable_finzdata_macro_filter: bool = False
    finzdata_stress_prob_threshold: float = 0.80
    finzdata_risk_off_threshold: int = 4
    finzdata_macro_stressed_scale: float = 0.65
    # Opt-in: align the payback gate's XS view (shrunk winsorized mean over full_returns[-lookback_days:])
    # with this allocator's own history and shrinkage so weights and payback never disagree.
    enable_xs_payback_alignment: bool = False
    # Opt-in: in freeze, hedged carry may take over what the same rotation pulls out of directional sleeves.
    freeze_allows_carry_swaps: bool = False
    # Opt-in: hold the volatility target on the coins the XS baskets own now, not only on their past returns.
    # Baskets with unrelated histories can end up in the same trade; their returns show it only afterwards.
    limit_holdings_vol: bool = False
    # Opt-in, 0 = off: the t-statistic of the mean excess over Tier-0 at which a sleeve earns its whole weight.
    # Below it the weight falls in proportion, at t <= 0 it is zero, and what is taken away stays in Tier-0.
    evidence_full_t: float = 0.0
    # Opt-in cap for unproven micro_alpha_paper (<100 closed trades or ex-outlier Sharpe < 0.50).
    micro_alpha_unproven_cap_weight: float | None = None

    def quarantined_sleeves(self) -> frozenset[str]:
        return QUARANTINE - SHADOW_ORTHOGONAL_SLEEVES if self.allow_shadow_sleeves else QUARANTINE

    def needs_coin_risk(self) -> bool:
        return self.limit_holdings_vol or super().needs_coin_risk()

    def freeze_swap_sleeves(self) -> frozenset[str]:
        return frozenset(strategy_ids_by_engine("carry")) if self.freeze_allows_carry_swaps else frozenset()

    def epoch_fields(self) -> dict[str, Any]:
        out = super().epoch_fields()
        for flag in ("enable_xs_payback_alignment", "freeze_allows_carry_swaps", "limit_holdings_vol"):
            if not getattr(self, flag):
                out.pop(flag, None)
        if not self.enable_cboe_skew_filter:
            out.pop("enable_cboe_skew_filter", None)
            out.pop("cboe_skew_threshold", None)
            out.pop("cboe_skew_high_scale", None)
        if not self.enable_finzdata_macro_filter:
            out.pop("enable_finzdata_macro_filter", None)
            out.pop("finzdata_stress_prob_threshold", None)
            out.pop("finzdata_risk_off_threshold", None)
            out.pop("finzdata_macro_stressed_scale", None)
        if self.target_weight_ewma_alpha is None:
            out.pop("target_weight_ewma_alpha", None)
        if self.evidence_full_t <= 0.0:
            out.pop("evidence_full_t", None)
        if self.micro_alpha_unproven_cap_weight is None:
            out.pop("micro_alpha_unproven_cap_weight", None)
        return out

    def configure(self, cfg: AutopilotConfig) -> AutopilotConfig:
        base_cfg = super().configure(cfg)
        caps = tuple(
            sorted(
                (name, float(self.max_sleeve_weight))
                for name in (self.selection.allowed or ())
                if self.allow_shadow_sleeves or name != "promoted_alpha_pool_paper"
            )
        )
        core_ys = dict(self.core).get("hyperevm_yield_stack", 0.0)
        pa_align = self.override_config_caps and self.portable_alpha_overlay_cap > 0.0
        pa_vol_target = (
            max(float(base_cfg.portable_alpha_target_port_vol_pct), float(self.target_ann_vol_pct))
            if pa_align
            else float(base_cfg.portable_alpha_target_port_vol_pct)
        )
        pa_single_cap = (
            max(
                float(base_cfg.portable_alpha_max_single_sleeve_weight),
                min(0.12, round(float(self.portable_alpha_overlay_cap) * 0.5, 4)),
            )
            if pa_align
            else float(base_cfg.portable_alpha_max_single_sleeve_weight)
        )
        pa_zero_net_cap = (
            max(float(base_cfg.portable_alpha_zero_netting_margin_cap), 0.55)
            if (pa_align and self.portable_alpha_overlay_cap >= 0.20)
            else float(base_cfg.portable_alpha_zero_netting_margin_cap)
        )
        return replace(
            base_cfg,
            fixed_sleeve_caps=caps,
            max_yield_stack_weight=max(float(core_ys), float(base_cfg.max_yield_stack_weight)),
            min_tier0_reserve_weight=min(float(base_cfg.min_tier0_reserve_weight), float(self.reserve_floor)),
            min_lookthrough_tier0_weight=min(float(base_cfg.min_lookthrough_tier0_weight), float(self.reserve_floor)),
            target_weight_ewma_alpha=(
                float(self.target_weight_ewma_alpha)
                if self.target_weight_ewma_alpha is not None
                else 0.5
            ),
            max_rebalance_payback_days=float(self.max_rebalance_payback_days),
            min_rebalance_gain_to_cost_ratio=float(self.min_rebalance_gain_to_cost_ratio),
            payback_mean_shrink_days=float(self.mean_shrink_days) if self.enable_xs_payback_alignment else 0.0,
            payback_xs_lookback_days=int(self.lookback_days) if self.enable_xs_payback_alignment else 0,
            enable_regime_shift_guard=bool(self.enable_regime_shift_guard),
            portable_alpha_target_port_vol_pct=pa_vol_target,
            portable_alpha_max_single_sleeve_weight=pa_single_cap,
            portable_alpha_zero_netting_margin_cap=pa_zero_net_cap,
            policy_micro_alpha_unproven_cap_weight=(
                float(self.micro_alpha_unproven_cap_weight)
                if self.micro_alpha_unproven_cap_weight is not None
                else base_cfg.policy_micro_alpha_unproven_cap_weight
            ),
        )

    def allocate(
        self,
        sleeves: dict[str, dict[str, Any]],
        base: dict[str, float],
        *,
        tier0_apr_pct: float,
        min_tier0_weight: float = 0.0,
        btc_dvol: float | None = None,
        cboe_skew: float | None = None,
        finzdata_macro: Mapping[str, Any] | None = None,
        daily_closes: Mapping[str, Sequence[float]] | None = None,
        xs_exposures: dict[str, dict[str, float]] | None = None,
        coin_risk: CoinRisk | None = None,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        out = {key: 0.0 for key in base}
        for key, weight in self.core:
            out[key] = max(0.0, float(weight))
        priors = dict(self.prior_weights)
        candidates: list[str] = []
        dropped: dict[str, str] = {}
        by_day = tier0_apr_by_day(sleeves)
        names = self.selection.allowed or tuple(k for k in base if k not in PASSIVE)
        pap_grad_cap: float | None = None
        for name in sorted(set(names)):
            if name in PASSIVE:
                continue
            info = sleeves.get(name) or {}
            if not info.get("active"):
                dropped[name] = "inactive"
                continue
            if not self.allow_shadow_sleeves and name == "promoted_alpha_pool_paper":
                from hl_quant.autopilot.caps import _evaluate_promoted_pool_for_autopilot

                grad = _evaluate_promoted_pool_for_autopilot(info, self.configure(AutopilotConfig()))
                pap_grad_cap = max(0.0, float(grad["cap_weight"]))
                if pap_grad_cap <= 0.0:
                    dropped[name] = "graduation_shadow"
                    continue
            reason = self.selection.rejects(name, info, tier0_apr_pct=tier0_apr_pct, tier0_by_day=by_day)
            if reason:
                dropped[name] = reason
                continue
            candidates.append(name)

        tracks = {name: daily_track(sleeves.get(name) or {})[-self.lookback_days :] for name in candidates}
        estimated = [n for n in candidates if tracks[n].size >= self.min_history_days]
        incubating = [n for n in candidates if n not in estimated]
        inc_raw = {n: max(0.0, float(priors.get(n, self.incubation_weight))) for n in incubating}
        inc_sum = sum(inc_raw.values())
        inc_scale = min(1.0, self.active_budget / inc_sum) if inc_sum > 1e-12 else 0.0
        for name, w in inc_raw.items():
            out[name] = min(self.max_sleeve_weight, w * inc_scale)
        inc_used = sum(out.get(n, 0.0) for n in incubating)

        mature_budget = max(0.0, self.active_budget - inc_used)
        vol_scale = 1.0
        est_port_vol_pct = 0.0
        raw_scores: dict[str, float] = {}
        observed_vol_pct: dict[str, float] = {}
        evidence_t: dict[str, float] = {}
        if estimated and mature_budget > 1e-12:
            dated = {n: _dated_daily_returns(sleeves.get(n) or {}) for n in estimated}
            matrix, n = _aligned_return_matrix(
                estimated, tracks, dated, lookback_days=self.lookback_days, min_days=self.min_history_days
            )
            vol = np.std(matrix, axis=0, ddof=1)
            observed_vol_pct = {k: round(float(v) * math.sqrt(DAYS_PER_YEAR) * 100, 4)
                                for k, v in zip(estimated, vol, strict=True)}
            # A nearly flat carry track must not absorb the entire inverse-vol budget.
            # Use the configured annual risk floor in daily units in both score legs.
            floor_v = max(float(self.vol_floor_pct), 0.1)
            daily_floor = floor_v / 100.0 / math.sqrt(DAYS_PER_YEAR)
            inv_vol = 1.0 / np.maximum(vol, daily_floor)
            inv_vol_n = inv_vol / max(float(np.sum(inv_vol)), 1e-12)
            days = _common_days(
                estimated, dated, lookback_days=self.lookback_days, min_days=self.min_history_days
            )
            excess = _excess_over_tier0(matrix, days, sleeves, tier0_apr_pct=tier0_apr_pct)
            mu = np.mean(excess, axis=0) * (n / (n + max(0.0, self.mean_shrink_days)))
            cov, _ = ledoit_wolf_shrink_cov(excess)
            # Add diagonal risk only, retaining correlations' cross terms and PSD.
            cov += np.diag(np.maximum(0.0, daily_floor**2 - np.diag(cov)))
            tang = np.array(_long_only_tangency(mu, cov), dtype=float)
            tang_n = tang / max(float(np.sum(tang)), 1e-12) if float(np.sum(tang)) > 0.0 else inv_vol_n
            blend = max(0.0, min(1.0, float(self.sharpe_blend)))
            combined = blend * tang_n + (1.0 - blend) * inv_vol_n
            raw_scores = {k: float(s) for k, s in zip(estimated, combined, strict=True)}
            w_mat = _water_fill(raw_scores, mature_budget, self.max_sleeve_weight)
            if self.evidence_full_t > 0.0:
                evidence_t = _excess_t_stats(estimated, excess)
                w_mat = {k: w * evidence_share(evidence_t[k], self.evidence_full_t) for k, w in w_mat.items()}
            if self.limit_holdings_vol:
                # Measure the baskets at the size the XS limit lets through, or carry pays for risk nobody takes.
                self._cap_xs(w_mat)
            w_vec = np.array([w_mat.get(k, 0.0) for k in estimated], dtype=float)
            ann_cov = cov * DAYS_PER_YEAR
            est_var = float(w_vec @ ann_cov @ w_vec)
            est_port_vol_pct = float(np.sqrt(max(est_var, 0.0)) * 100.0)
            target_v = max(float(self.target_ann_vol_pct), 0.1)
            vol_scale = max(float(self.min_vol_scale), min(1.0, target_v / max(est_port_vol_pct, 0.1)))
            for name, weight in w_mat.items():
                out[name] = weight * vol_scale

        if pap_grad_cap is not None and out.get("promoted_alpha_pool_paper", 0.0) > pap_grad_cap:
            out["promoted_alpha_pool_paper"] = pap_grad_cap
        if self.micro_alpha_unproven_cap_weight is not None and "micro_alpha_paper" in out:
            from hl_quant.autopilot.caps import _is_micro_alpha_statistically_proven

            ma_cap = max(0.0, float(self.micro_alpha_unproven_cap_weight))
            if out["micro_alpha_paper"] > ma_cap and not _is_micro_alpha_statistically_proven(
                sleeves.get("micro_alpha_paper") or {}, cfg=AutopilotConfig()
            ):
                out["micro_alpha_paper"] = ma_cap

        active = [k for k in out if k not in PASSIVE and k not in dict(self.core)]
        eff_floor = max(0.0, min(float(min_tier0_weight), float(self.reserve_floor))) if self.reserve_floor > 0 else max(0.0, min_tier0_weight)
        room = max(0.0, 1.0 - eff_floor - sum(w for k, w in self.core))
        total = sum(out[k] for k in active)
        scale = room / total if total > room + 1e-12 and total > 0 else 1.0
        for key in active:
            out[key] *= scale
        holdings_diag: dict[str, Any] | None = None
        if self.limit_holdings_vol:
            holdings_diag = self._limit_holdings_vol(out, xs_exposures or {}, coin_risk or CoinRisk())
        vrp_diag: dict[str, Any] | None = None
        if self.enable_dvol_vrp_filter:
            vrp_diag = evaluate_dvol_vrp_scale(
                btc_dvol=btc_dvol,
                daily_closes=daily_closes,
                vrp_threshold_pct=self.dvol_vrp_threshold_pct,
                negative_vrp_scale=self.dvol_vrp_negative_scale,
            )
            vrp_scale = float(vrp_diag["scale"])
            if vrp_scale < 1.0:
                for key in active:
                    out[key] *= vrp_scale
        skew_diag: dict[str, Any] | None = None
        if self.enable_cboe_skew_filter:
            skew_diag = evaluate_cboe_skew_scale(
                cboe_skew=cboe_skew,
                skew_threshold=self.cboe_skew_threshold,
                high_skew_scale=self.cboe_skew_high_scale,
            )
            skew_scale = float(skew_diag["scale"])
            if skew_scale < 1.0:
                for key in active:
                    out[key] *= skew_scale
        macro_diag: dict[str, Any] | None = None
        if self.enable_finzdata_macro_filter:
            macro_diag = evaluate_finzdata_macro_scale(
                macro_snapshot=finzdata_macro,
                stress_prob_threshold=self.finzdata_stress_prob_threshold,
                risk_off_threshold=self.finzdata_risk_off_threshold,
                stressed_scale=self.finzdata_macro_stressed_scale,
            )
            macro_scale = float(macro_diag["scale"])
            if macro_scale < 1.0:
                for key in active:
                    out[key] *= macro_scale
        out[RESERVE] = max(0.0, 1.0 - sum(v for k, v in out.items() if k != RESERVE))
        record = {
            "allocator": self.method,
            "portfolio_allocator": self.name,
            "tier0_apr_pct": round(tier0_apr_pct, 4),
            "active_budget": self.active_budget,
            "vol_scale": round(vol_scale, 4),
            "est_port_vol_pct": round(est_port_vol_pct, 3),
            "active_scale": round(scale, 6),
            "incubating": sorted(incubating),
            "dropped_by_selection": dropped,
            "scores": {k: round(v, 6) for k, v in sorted(raw_scores.items())},
            "observed_sleeve_vol_pct": observed_vol_pct,
            "vol_floor_pct": max(float(self.vol_floor_pct), 0.1),
            "weights": {k: round(v, 6) for k, v in sorted(out.items()) if v > 0},
        }
        if vrp_diag is not None:
            record["dvol_vrp_filter"] = vrp_diag
        if skew_diag is not None:
            record["cboe_skew_filter"] = skew_diag
        if macro_diag is not None:
            record["finzdata_macro_filter"] = macro_diag
        if holdings_diag is not None:
            record["holdings_vol"] = holdings_diag
        if self.evidence_full_t > 0.0:
            record["evidence"] = {
                "full_t": float(self.evidence_full_t),
                "excess_t": {k: round(t, 3) for k, t in sorted(evidence_t.items())},
                "share": {k: round(evidence_share(t, self.evidence_full_t), 4) for k, t in sorted(evidence_t.items())},
            }
        return out, record

    def _cap_xs(self, weights: dict[str, float]) -> None:
        """Aim a little under the XS limit: a target on the limit itself is trimmed after every small gain."""
        total = sum(weights.get(key, 0.0) for key in XS)
        room = self.xs_cap * float(self.coin_cap_headroom)
        if total > room:
            for key in XS:
                if key in weights:
                    weights[key] *= room / total

    def _limit_holdings_vol(
        self, out: dict[str, float], xs_exposures: dict[str, dict[str, float]], coin_risk: CoinRisk
    ) -> dict[str, Any]:
        """Shrink the XS baskets together until the coins they hold fit the volatility target.

        Hedged carry keeps its weight: its legs cancel out, so it is not the source of this risk.
        """
        self._cap_xs(out)
        held = {key: out[key] for key in XS if out.get(key, 0.0) > 0.0}
        before = coin_risk.book_vol_pct(coin_weights(held, xs_exposures))
        scale = min(1.0, float(self.target_ann_vol_pct) / before) if before > 0.0 else 1.0
        for key in held:
            out[key] *= scale
        return {
            "xs_book_vol_pct": round(before * scale, 3),
            "xs_book_vol_unscaled_pct": round(before, 3),
            "scale": round(scale, 4),
            "unpriced_coins": sorted({c for k in held for c in xs_exposures.get(k, {}) if c not in coin_risk.returns}),
        }


def policy_label(policy: PaperRiskPolicy | None) -> str:
    """Short allocator id of a policy, for the comparison page."""
    if policy is None or type(policy) is PaperRiskPolicy:
        return "model"
    if isinstance(policy, AiDecisionPolicy):
        return f"ai_{policy.strategy_kind}"
    if isinstance(policy, StatisticalPolicy):
        return policy.method
    if isinstance(policy, EvidencePortfolioPolicy):
        return "evidence"
    return str(getattr(policy, "name", "") or "fixed")


__all__ = [
    "ALLOCATORS",
    "AiDecisionPolicy",
    "EvidencePortfolioPolicy",
    "PASSIVE",
    "SleeveSelection",
    "StatisticalPolicy",
    "VolTargetSharpePolicy",
    "daily_track",
    "policy_label",
    "track_stats",
]
