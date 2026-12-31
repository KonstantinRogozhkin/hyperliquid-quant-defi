"""Conditional Market-Making Quote-EV Model (Wave 7 P1).

Implements an ultra-fast (< 10 us single-call CPU) pure-Python conditional quote-EV
optimizer that replaces unconditional Avellaneda-Stoikov quoting with regime-aware expected
value optimization:

    EV_quote(delta, s) = P_fill(delta | c, s, sess, vol)
                         * (delta - f_maker - E[AS | delta, c, s, sess, vol])
                         - RiskCost(q, sigma, gamma)

Features:
* Context stratification by ``(coin, side, session_bucket, vol_regime)`` with DST-aware
  NY/UTC session buckets (``us_open``, ``us_regular``, ``asia``, ``off_hours``, ``weekend``)
  and volatility regimes (``low_vol``, ``normal_vol``, ``high_vol``).
* Hierarchical lookup of the calibration: context cell, then coin prior, then global prior.
* Pure-Python scalar grid + local parabolic refinement optimizer returning ``QuoteEVDecision``
  with strict negative-EV refusal (``should_quote = expected_ev_bps > 0.0``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Mapping
from zoneinfo import ZoneInfo

try:
    _US_EASTERN_TZ: ZoneInfo | None = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - fallback when tzdata is unavailable
    _US_EASTERN_TZ = None

VALID_SESSION_BUCKETS: tuple[str, ...] = (
    "us_open",
    "us_regular",
    "asia",
    "off_hours",
    "weekend",
)
VALID_VOL_REGIMES: tuple[str, ...] = (
    "low_vol",
    "normal_vol",
    "high_vol",
)

_FAST_SIDE_MAP: dict[str, str] = {
    "bid": "bid",
    "buy": "bid",
    "b": "bid",
    "BID": "bid",
    "BUY": "bid",
    "B": "bid",
    "ask": "ask",
    "sell": "ask",
    "s": "ask",
    "ASK": "ask",
    "SELL": "ask",
    "S": "ask",
}

# Single-slot minute cache for DST-aware session classification (session edges lie on exact minutes).
_LAST_SESSION_MINUTE_BUCKET: int = -1
_LAST_SESSION_BUCKET_VALUE: str = "off_hours"


def normalize_side(side: str) -> str:
    """Normalize order side strings (``buy``/``bid`` -> ``bid``, ``sell``/``ask`` -> ``ask``)."""
    mapped = _FAST_SIDE_MAP.get(side)
    if mapped is not None:
        return mapped
    cleaned = str(side or "").strip().lower()
    mapped = _FAST_SIDE_MAP.get(cleaned)
    if mapped is not None:
        return mapped
    raise ValueError(f"Unsupported side {side!r}; expected bid/buy or ask/sell")


def classify_session_bucket(ts_ms: int) -> str:
    """Classify epoch ms into DST-aware NY/UTC session bucket matching HyperCore MM telemetry."""
    global _LAST_SESSION_MINUTE_BUCKET, _LAST_SESSION_BUCKET_VALUE
    if ts_ms <= 0:
        return "off_hours"
    minute_bucket = int(ts_ms) // 60_000
    if minute_bucket == _LAST_SESSION_MINUTE_BUCKET:
        return _LAST_SESSION_BUCKET_VALUE
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    dt_ny = dt_utc.astimezone(_US_EASTERN_TZ) if _US_EASTERN_TZ is not None else dt_utc
    ny_hm = dt_ny.hour * 60 + dt_ny.minute
    utc_hm = dt_utc.hour * 60 + dt_utc.minute
    if dt_ny.weekday() >= 5:
        bucket = "weekend"
    elif 9 * 60 + 30 <= ny_hm < 10 * 60 + 30:
        bucket = "us_open"
    elif 10 * 60 + 30 <= ny_hm < 16 * 60:
        bucket = "us_regular"
    elif 0 <= utc_hm < 8 * 60:
        bucket = "asia"
    else:
        bucket = "off_hours"
    _LAST_SESSION_MINUTE_BUCKET = minute_bucket
    _LAST_SESSION_BUCKET_VALUE = bucket
    return bucket


def classify_vol_regime(sigma_tau_bps: float) -> str:
    """Classify horizon volatility ``sigma_tau_bps`` into ``low_vol`` / ``normal_vol`` / ``high_vol``."""
    if not (sigma_tau_bps - sigma_tau_bps == 0.0) or sigma_tau_bps < 8.0:
        return "low_vol"
    if sigma_tau_bps < 20.0:
        return "normal_vol"
    return "high_vol"


@dataclass(frozen=True, slots=True)
class ConditionalMMContext:
    """Stratification key for conditional fill-probability and adverse-selection curves."""

    coin: str
    side: str
    session_bucket: str
    vol_regime: str

    def __post_init__(self) -> None:
        if self.session_bucket not in VALID_SESSION_BUCKETS:
            raise ValueError(
                f"Invalid session_bucket {self.session_bucket!r}; expected one of {VALID_SESSION_BUCKETS}"
            )
        if self.vol_regime not in VALID_VOL_REGIMES:
            raise ValueError(
                f"Invalid vol_regime {self.vol_regime!r}; expected one of {VALID_VOL_REGIMES}"
            )
        normalize_side(self.side)

    def canonical_key(self) -> tuple[str, str, str, str]:
        return (
            self.coin.strip().upper(),
            _FAST_SIDE_MAP.get(self.side) or normalize_side(self.side),
            self.session_bucket,
            self.vol_regime,
        )

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ConditionalMMCellParams:
    """Per-context arrival intensity ``(a_fill, k_fill)`` and adverse-selection curve."""

    a_fill: float = 0.40  # Arrival intensity at delta=0 (fills / sec)
    k_fill: float = 0.35  # Arrival decay per bp (1 / bp)
    as_base_bps: float = 2.50  # Conditional adverse selection at delta=0 (bps)
    as_decay_per_bp: float = 0.08  # Exponential decay of E[AS | delta] per bp (1 / bp)
    sample_count: int = 0
    shrinkage_weight: float = 0.0
    source: str = "global_prior"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ConditionalMMCellParams:
        return cls(
            a_fill=float(payload.get("a_fill", 0.40)),
            k_fill=float(payload.get("k_fill", 0.35)),
            as_base_bps=float(payload.get("as_base_bps", 2.50)),
            as_decay_per_bp=float(payload.get("as_decay_per_bp", 0.08)),
            sample_count=int(payload.get("sample_count", 0)),
            shrinkage_weight=float(payload.get("shrinkage_weight", 0.0)),
            source=str(payload.get("source", "global_prior")),
        )


@dataclass(slots=True)
class ConditionalMMCalibration:
    """Hierarchical Empirical-Bayes calibration for conditional quote-EV optimization."""

    cells: dict[tuple[str, str, str, str], ConditionalMMCellParams] = field(default_factory=dict)
    coin_priors: dict[str, ConditionalMMCellParams] = field(default_factory=dict)
    global_prior: ConditionalMMCellParams = field(default_factory=ConditionalMMCellParams)
    min_context_samples: int = 30
    total_samples: int = 0

    def resolve(self, ctx: ConditionalMMContext) -> ConditionalMMCellParams:
        """O(1) hot-path lookup returning pre-shrunk context parameters or hierarchical prior."""
        coin_u = ctx.coin.strip().upper()
        side_n = _FAST_SIDE_MAP.get(ctx.side)
        if side_n is None:
            side_n = normalize_side(ctx.side)
        cell = self.cells.get((coin_u, side_n, ctx.session_bucket, ctx.vol_regime))
        if cell is not None:
            return cell
        coin_p = self.coin_priors.get(coin_u)
        if coin_p is not None:
            return coin_p
        return self.global_prior

    lookup = resolve

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_context_samples": int(self.min_context_samples),
            "total_samples": int(self.total_samples),
            "global_prior": self.global_prior.to_dict(),
            "coin_priors": {k: v.to_dict() for k, v in self.coin_priors.items()},
            "cells": {"|".join(k): v.to_dict() for k, v in self.cells.items()},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ConditionalMMCalibration:
        cells: dict[tuple[str, str, str, str], ConditionalMMCellParams] = {}
        raw_cells_map = payload.get("cells") or {}
        if isinstance(raw_cells_map, Mapping):
            for k_str, v_doc in raw_cells_map.items():
                parts = str(k_str).split("|")
                if len(parts) == 4 and isinstance(v_doc, Mapping):
                    cells[(parts[0].upper(), normalize_side(parts[1]), parts[2], parts[3])] = (
                        ConditionalMMCellParams.from_dict(v_doc)
                    )
        coin_priors: dict[str, ConditionalMMCellParams] = {}
        raw_coin_map = payload.get("coin_priors") or {}
        if isinstance(raw_coin_map, Mapping):
            for coin_k, v_doc in raw_coin_map.items():
                if isinstance(v_doc, Mapping):
                    coin_priors[str(coin_k).strip().upper()] = ConditionalMMCellParams.from_dict(v_doc)
        g_raw = payload.get("global_prior")
        g_prior = (
            ConditionalMMCellParams.from_dict(g_raw)
            if isinstance(g_raw, Mapping)
            else ConditionalMMCellParams()
        )
        return cls(
            cells=cells,
            coin_priors=coin_priors,
            global_prior=g_prior,
            min_context_samples=max(1, int(payload.get("min_context_samples", 30))),
            total_samples=max(0, int(payload.get("total_samples", 0))),
        )


@dataclass(frozen=True, slots=True)
class QuoteEVDecision:
    """Result of single-side conditional quote-EV half-spread optimization."""

    optimal_half_spread_bps: float
    expected_ev_bps: float
    fill_prob: float
    expected_adverse_bps: float
    risk_cost_bps: float
    should_quote: bool
    cell_source: str = "context"
    sample_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def optimize_quote_ev_half_spread(
    cal: ConditionalMMCalibration,
    ctx: ConditionalMMContext,
    *,
    maker_fee_bps: float,
    sigma_tau_bps: float,
    inventory_frac: float,
    gamma: float,
    horizon_sec: float,
    min_half_spread_bps: float,
    max_half_spread_bps: float,
    tkan_tilt_bps: float = 0.0,
    grid_points: int = 9,
    use_conditional_adverse: bool = True,
) -> QuoteEVDecision:
    """Ultra-fast (< 10 us) scalar grid + parabolic refinement optimizer for conditional quote EV.

    Evaluates:
        EV(delta) = P_fill(delta | ctx) * (delta - f_maker - E[AS | delta, ctx]) - RiskCost(q, sigma, gamma)
    and refuses quoting (``should_quote=False``) whenever the best achievable ``expected_ev_bps <= 0.0``.
    """
    cell = cal.resolve(ctx)
    side_n = _FAST_SIDE_MAP.get(ctx.side)
    if side_n is None:
        side_n = normalize_side(ctx.side)
    side_sign = 1.0 if side_n == "bid" else -1.0

    lo = min_half_spread_bps if (min_half_spread_bps - min_half_spread_bps == 0.0 and min_half_spread_bps >= 0.0) else 0.0
    hi = max_half_spread_bps if (max_half_spread_bps - max_half_spread_bps == 0.0 and max_half_spread_bps >= lo) else lo
    fee_valid = maker_fee_bps - maker_fee_bps == 0.0
    sig = sigma_tau_bps if (sigma_tau_bps - sigma_tau_bps == 0.0 and sigma_tau_bps > 0.0) else 0.0
    g = gamma if (gamma - gamma == 0.0 and gamma > 0.0) else 0.0
    tau = horizon_sec if (horizon_sec - horizon_sec == 0.0 and horizon_sec > 0.05) else 0.05
    tilt = tkan_tilt_bps if (tkan_tilt_bps - tkan_tilt_bps == 0.0) else 0.0
    q_raw = inventory_frac if (inventory_frac - inventory_frac == 0.0) else 0.0
    if q_raw > 1.5:
        q_raw = 1.5
    elif q_raw < -1.5:
        q_raw = -1.5
    q_signed = side_sign * q_raw

    # Fail closed on non-finite maker_fee_bps: block flat or inventory-increasing quotes while
    # allowing reduce-only unwinding under a conservative Tier-0 (1.5 bps) fee assumption.
    if not fee_valid:
        if q_signed >= -1e-9:
            return QuoteEVDecision(
                optimal_half_spread_bps=hi,
                expected_ev_bps=-1.0,
                fill_prob=0.0,
                expected_adverse_bps=0.0,
                risk_cost_bps=0.0,
                should_quote=False,
                cell_source=cell.source,
                sample_count=cell.sample_count,
            )
        fee = 1.5
    else:
        fee = maker_fee_bps

    # Asymmetric inventory variance cost: penalizes accumulating inventory and flat baseline variance;
    # zero penalty on the inventory-unloading side so the MM can always flatten risk.
    if q_signed < -1e-9 or g <= 0.0 or sig <= 0.0:
        risk_cost_bps = 0.0
    else:
        risk_cost_bps = 0.5 * g * sig * sig * (q_signed * q_signed + 0.01)

    a_fill = cell.a_fill
    k_fill = cell.k_fill
    as_base = cell.as_base_bps if use_conditional_adverse else 0.0
    as_decay = cell.as_decay_per_bp
    tilt_adj = side_sign * tilt
    exp = math.exp

    n_pts = int(grid_points)
    if n_pts < 1:
        n_pts = 1

    if n_pts == 1 or hi <= lo + 1e-12:
        lam = a_fill * exp(-k_fill * lo)
        lt = lam * tau
        p_fill = (1.0 - exp(-lt)) if lt < 50.0 else 1.0
        exp_as = (as_base * exp(-as_decay * lo) if as_base > 0.0 else 0.0) - tilt_adj
        ev = p_fill * (lo - fee - exp_as) - risk_cost_bps
        return QuoteEVDecision(
            optimal_half_spread_bps=lo,
            expected_ev_bps=ev,
            fill_prob=p_fill,
            expected_adverse_bps=exp_as,
            risk_cost_bps=risk_cost_bps,
            should_quote=(ev > 0.0 and ev - ev == 0.0),
            cell_source=cell.source,
            sample_count=cell.sample_count,
        )

    step = (hi - lo) / float(n_pts - 1)
    best_i = 0
    best_d = lo
    best_ev = -1e300
    best_p = 0.0
    best_as = 0.0
    evs: list[float] = [0.0] * n_pts

    for i in range(n_pts):
        d = lo + i * step
        lam = a_fill * exp(-k_fill * d)
        lt = lam * tau
        p_fill = (1.0 - exp(-lt)) if lt < 50.0 else 1.0
        exp_as = (as_base * exp(-as_decay * d) if as_base > 0.0 else 0.0) - tilt_adj
        ev = p_fill * (d - fee - exp_as) - risk_cost_bps
        evs[i] = ev
        if ev > best_ev:
            best_i = i
            best_d = d
            best_ev = ev
            best_p = p_fill
            best_as = exp_as

    # Single parabolic refinement step when interior optimum exists (sub-0.1 bp accuracy, ~1 extra exp).
    if 0 < best_i < n_pts - 1:
        y0 = evs[best_i - 1]
        y1 = evs[best_i]
        y2 = evs[best_i + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-12:
            offset = 0.5 * (y0 - y2) / denom
            if -1.0 < offset < 1.0:
                cand_d = best_d + offset * step
                if lo <= cand_d <= hi:
                    lam = a_fill * exp(-k_fill * cand_d)
                    lt = lam * tau
                    p_fill = (1.0 - exp(-lt)) if lt < 50.0 else 1.0
                    exp_as = (as_base * exp(-as_decay * cand_d) if as_base > 0.0 else 0.0) - tilt_adj
                    ev = p_fill * (cand_d - fee - exp_as) - risk_cost_bps
                    if ev > best_ev:
                        best_d = cand_d
                        best_ev = ev
                        best_p = p_fill
                        best_as = exp_as

    return QuoteEVDecision(
        optimal_half_spread_bps=best_d,
        expected_ev_bps=best_ev,
        fill_prob=best_p,
        expected_adverse_bps=best_as,
        risk_cost_bps=risk_cost_bps,
        should_quote=(best_ev > 0.0 and best_ev - best_ev == 0.0),
        cell_source=cell.source,
        sample_count=cell.sample_count,
    )
