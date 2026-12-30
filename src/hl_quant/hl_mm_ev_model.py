"""Conditional Market-Making Quote-EV Model & 4-Way Comparative Evaluator (Wave 7 P1).

Implements an ultra-fast (< 10 us single-call CPU) pure-Python/NumPy conditional quote-EV
optimizer that replaces unconditional Avellaneda-Stoikov quoting with regime-aware expected
value optimization:

    EV_quote(delta, s) = P_fill(delta | c, s, sess, vol)
                         * (delta - f_maker - E[AS | delta, c, s, sess, vol])
                         - RiskCost(q, sigma, gamma)

Features:
* Context stratification by ``(coin, side, session_bucket, vol_regime)`` with DST-aware
  NY/UTC session buckets (``us_open``, ``us_regular``, ``asia``, ``off_hours``, ``weekend``)
  and volatility regimes (``low_vol``, ``normal_vol``, ``high_vol``).
* Empirical-Bayes hierarchical shrinkage toward coin-level and global priors whenever a
  context cell has ``sample_count < min_context_samples`` (default 30).
* Pure-Python scalar grid + local parabolic refinement optimizer returning ``QuoteEVDecision``
  with strict negative-EV refusal (``should_quote = expected_ev_bps > 0.0``).
* Leak-free 4-way comparative evaluation harness (``compare_mm_model_variants``) replaying
  ``as_baseline``, ``as_plus_tkan``, ``as_plus_fill_prob``, and
  ``as_plus_conditional_markout`` under identical fees, inventory caps, and adverse-fill rules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
import time
from typing import Any, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from hl_quant.common.num import strict_float
from hl_quant.common.frames import string_records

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
MM_COMPARISON_VARIANTS: tuple[str, ...] = (
    "as_baseline",
    "as_plus_tkan",
    "as_plus_fill_prob",
    "as_plus_conditional_markout",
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


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _finite_float(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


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
    raw_cells: dict[tuple[str, str, str, str], ConditionalMMCellParams] = field(default_factory=dict)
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


def _weighted_log_linear_slope(x: np.ndarray, y_pos: np.ndarray, w: np.ndarray) -> tuple[float, float] | None:
    """Fit weighted OLS ``log(y_pos) = intercept + slope * x``; returns ``(intercept, slope)``."""
    valid = np.isfinite(x) & np.isfinite(y_pos) & np.isfinite(w) & (y_pos > 0.0) & (w > 0.0)
    if int(np.sum(valid)) < 2:
        return None
    xv = x[valid]
    if float(np.max(xv) - np.min(xv)) < 0.20:
        return None
    yv = np.log(y_pos[valid])
    wv = w[valid]
    w_sum = float(np.sum(wv))
    if w_sum <= 0.0:
        return None
    mx = float(np.sum(wv * xv) / w_sum)
    my = float(np.sum(wv * yv) / w_sum)
    dx = xv - mx
    var_x = float(np.sum(wv * dx * dx))
    if var_x <= 1e-12:
        return None
    slope = float(np.sum(wv * dx * (yv - my)) / var_x)
    intercept = my - slope * mx
    if not (math.isfinite(slope) and math.isfinite(intercept)):
        return None
    return intercept, slope


def _bin_by_delta(deltas: np.ndarray, max_bins: int = 6) -> list[np.ndarray]:
    """Partition observation indices into spread bins (exact unique groups if <= max_bins)."""
    n = len(deltas)
    if n == 0:
        return []
    uniq = np.unique(np.round(deltas, 3))
    if len(uniq) <= max_bins:
        rounded = np.round(deltas, 3)
        return [np.flatnonzero(rounded == u) for u in uniq]
    quantiles = np.linspace(0.0, 1.0, max_bins + 1)
    edges = np.unique(np.quantile(deltas, quantiles))
    if len(edges) < 2:
        return [np.arange(n, dtype=np.int64)]
    bins: list[np.ndarray] = []
    for i in range(len(edges) - 1):
        lo = edges[i]
        hi = edges[i + 1]
        if i == len(edges) - 2:
            idx = np.flatnonzero((deltas >= lo) & (deltas <= hi))
        else:
            idx = np.flatnonzero((deltas >= lo) & (deltas < hi))
        if len(idx) > 0:
            bins.append(idx)
    return bins


def _fit_empirical_cell(
    deltas: np.ndarray,
    filled: np.ndarray,
    has_unfilled: bool,
    adverse: np.ndarray,
    horizons: np.ndarray,
    ts_ms: np.ndarray,
    prior: ConditionalMMCellParams,
    *,
    source: str,
) -> ConditionalMMCellParams:
    """Fit ``(a_fill, k_fill, as_base_bps, as_decay_per_bp)`` from empirical records."""
    n = int(len(deltas))
    if n == 0:
        return ConditionalMMCellParams(
            a_fill=prior.a_fill,
            k_fill=prior.k_fill,
            as_base_bps=prior.as_base_bps,
            as_decay_per_bp=prior.as_decay_per_bp,
            sample_count=0,
            shrinkage_weight=0.0,
            source=prior.source,
        )

    # 1. Arrival-intensity hazard (a_fill, k_fill)
    a_fill = prior.a_fill
    k_fill = prior.k_fill
    bins = _bin_by_delta(deltas)

    if has_unfilled:
        bin_x: list[float] = []
        bin_lam: list[float] = []
        bin_w: list[float] = []
        for idx in bins:
            cnt = float(len(idx))
            fills_cnt = float(np.sum(filled[idx]))
            p_hat = (fills_cnt + 0.5) / (cnt + 1.0)
            p_hat = _clamp(p_hat, 1e-4, 1.0 - 1e-4)
            tau_b = max(0.05, float(np.median(horizons[idx])))
            lam_b = -math.log(1.0 - p_hat) / tau_b
            bin_x.append(float(np.mean(deltas[idx])))
            bin_lam.append(lam_b)
            bin_w.append(cnt)
        reg = _weighted_log_linear_slope(
            np.asarray(bin_x, dtype=np.float64),
            np.asarray(bin_lam, dtype=np.float64),
            np.asarray(bin_w, dtype=np.float64),
        )
        if reg is not None:
            intercept, slope = reg
            k_fill = _clamp(-slope, 0.02, 2.50)
            # Re-anchor a_fill at weighted mean spread after clamping k_fill.
            w_arr = np.asarray(bin_w, dtype=np.float64)
            x_arr = np.asarray(bin_x, dtype=np.float64)
            l_arr = np.asarray(bin_lam, dtype=np.float64)
            denom = float(np.sum(w_arr * np.exp(-k_fill * x_arr)))
            num = float(np.sum(w_arr * l_arr))
            a_fill = _clamp(num / max(denom, 1e-9), 1e-4, 50.0)
        elif bin_lam:
            mean_d = float(np.mean(deltas))
            mean_lam = float(np.average(bin_lam, weights=bin_w))
            k_fill = prior.k_fill
            a_fill = _clamp(mean_lam * math.exp(k_fill * mean_d), 1e-4, 50.0)
    else:
        # Fills-only log: estimate arrival rate from timestamp span and spread distribution.
        mean_d = float(np.mean(deltas))
        finite_ts = ts_ms[ts_ms > 0]
        if len(finite_ts) >= 2:
            span_sec = max(1.0, float(np.max(finite_ts) - np.min(finite_ts)) / 1000.0)
            emp_rate = n / span_sec
        else:
            emp_rate = prior.a_fill * math.exp(-prior.k_fill * mean_d)
        if len(bins) >= 2:
            bx = np.asarray([float(np.mean(deltas[idx])) for idx in bins], dtype=np.float64)
            bc = np.asarray([float(len(idx)) + 0.5 for idx in bins], dtype=np.float64)
            reg = _weighted_log_linear_slope(bx, bc, bc)
            if reg is not None:
                _, slope = reg
                k_fill = _clamp(-slope, 0.05, 1.50)
        a_fill = _clamp(emp_rate * math.exp(k_fill * mean_d), 1e-4, 50.0)

    # 2. Conditional adverse-selection curve E[AS | delta] = as_base_bps * exp(-as_decay_per_bp * delta)
    as_base_bps = prior.as_base_bps
    as_decay_per_bp = prior.as_decay_per_bp
    as_mask = (filled > 0.5) & np.isfinite(adverse) if has_unfilled else np.isfinite(adverse)
    as_deltas = deltas[as_mask]
    as_vals = np.maximum(0.0, adverse[as_mask])
    if len(as_vals) > 0:
        mean_as = float(np.mean(as_vals))
        if mean_as <= 1e-6:
            as_base_bps = 0.0
            as_decay_per_bp = prior.as_decay_per_bp
        else:
            as_bins = _bin_by_delta(as_deltas)
            bx_a: list[float] = []
            by_a: list[float] = []
            bw_a: list[float] = []
            for idx in as_bins:
                m_val = float(np.mean(as_vals[idx]))
                bx_a.append(float(np.mean(as_deltas[idx])))
                by_a.append(max(m_val, 0.05))
                bw_a.append(float(len(idx)))
            reg_a = _weighted_log_linear_slope(
                np.asarray(bx_a, dtype=np.float64),
                np.asarray(by_a, dtype=np.float64),
                np.asarray(bw_a, dtype=np.float64),
            )
            if reg_a is not None:
                _, slope_a = reg_a
                as_decay_per_bp = _clamp(-slope_a, 0.0, 0.80)
            # Unbiased ratio anchor matching empirical mean AS without Jensen log-bias.
            decay_terms = np.exp(-as_decay_per_bp * as_deltas)
            denom_a = float(np.sum(decay_terms))
            as_base_bps = _clamp(float(np.sum(as_vals)) / max(denom_a, 1e-9), 0.0, 150.0)

    return ConditionalMMCellParams(
        a_fill=round(a_fill, 6),
        k_fill=round(k_fill, 6),
        as_base_bps=round(as_base_bps, 6),
        as_decay_per_bp=round(as_decay_per_bp, 6),
        sample_count=n,
        shrinkage_weight=1.0,
        source=source,
    )


def _shrink_cell_params(
    raw: ConditionalMMCellParams,
    prior: ConditionalMMCellParams,
    *,
    min_context_samples: int,
    shrunk_source: str,
) -> ConditionalMMCellParams:
    """Apply Empirical-Bayes convex shrinkage toward ``prior`` when ``sample_count < min_context_samples``."""
    n = max(0, int(raw.sample_count))
    m = max(1, int(min_context_samples))
    if n >= m:
        return ConditionalMMCellParams(
            a_fill=raw.a_fill,
            k_fill=raw.k_fill,
            as_base_bps=raw.as_base_bps,
            as_decay_per_bp=raw.as_decay_per_bp,
            sample_count=n,
            shrinkage_weight=1.0,
            source="context",
        )
    if n == 0:
        return ConditionalMMCellParams(
            a_fill=prior.a_fill,
            k_fill=prior.k_fill,
            as_base_bps=prior.as_base_bps,
            as_decay_per_bp=prior.as_decay_per_bp,
            sample_count=0,
            shrinkage_weight=0.0,
            source=prior.source,
        )
    w = n / float(m)
    one_m_w = 1.0 - w
    return ConditionalMMCellParams(
        a_fill=round(w * raw.a_fill + one_m_w * prior.a_fill, 6),
        k_fill=round(w * raw.k_fill + one_m_w * prior.k_fill, 6),
        as_base_bps=round(w * raw.as_base_bps + one_m_w * prior.as_base_bps, 6),
        as_decay_per_bp=round(w * raw.as_decay_per_bp + one_m_w * prior.as_decay_per_bp, 6),
        sample_count=n,
        shrinkage_weight=round(w, 6),
        source=shrunk_source,
    )


def fit_conditional_mm_calibration(
    fills_records: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    min_context_samples: int = 30,
    default_horizon_sec: float = 5.0,
) -> ConditionalMMCalibration:
    """Fit conditional fill-probability and conditional adverse-selection curves per context.

    Supports both quote-outcome records (containing a ``filled`` boolean/0-1 field) and
    executed-fill records (containing ``half_spread_bps`` / ``delta_bps`` and either
    ``adverse_bps`` / ``adverse_selection_bps`` or ``markout_5s_bps`` / ``markout_bps``).
    Applies Empirical-Bayes shrinkage toward coin-level and global priors whenever a cell has
    ``sample_count < min_context_samples``.
    """
    m = max(1, int(min_context_samples))
    fallback_prior = ConditionalMMCellParams(
        a_fill=0.40,
        k_fill=0.35,
        as_base_bps=2.50,
        as_decay_per_bp=0.08,
        sample_count=0,
        shrinkage_weight=0.0,
        source="global_prior",
    )

    if isinstance(fills_records, pd.DataFrame):
        rows = string_records(fills_records)
    else:
        rows = list(fills_records)

    if not rows:
        return ConditionalMMCalibration(
            cells={},
            coin_priors={},
            global_prior=fallback_prior,
            min_context_samples=m,
            raw_cells={},
            total_samples=0,
        )

    coins_list: list[str] = []
    sides_list: list[str] = []
    sessions_list: list[str] = []
    vols_list: list[str] = []
    deltas_list: list[float] = []
    filled_list: list[float] = []
    has_fill_flag_list: list[bool] = []
    adverse_list: list[float] = []
    horizons_list: list[float] = []
    ts_list: list[int] = []

    for rec in rows:
        coin_raw = str(rec.get("coin", "UNKNOWN") or "UNKNOWN").strip().upper()
        side_raw = str(rec.get("side", "bid") or "bid")
        try:
            side_norm = normalize_side(side_raw)
        except ValueError:
            continue

        ts_f = _finite_float(rec.get("ts_ms", rec.get("timestamp_ms")), 0.0) or 0.0
        ts_int = int(ts_f) if ts_f > 0.0 else 0

        sess_raw = rec.get("session_bucket")
        if isinstance(sess_raw, str) and sess_raw in VALID_SESSION_BUCKETS:
            sess = sess_raw
        else:
            sess = classify_session_bucket(ts_int) if ts_int > 0 else "off_hours"

        vol_raw = rec.get("vol_regime")
        if isinstance(vol_raw, str) and vol_raw in VALID_VOL_REGIMES:
            vol_reg = vol_raw
        else:
            sig_f = _finite_float(rec.get("sigma_tau_bps"))
            vol_reg = classify_vol_regime(sig_f) if sig_f is not None else "normal_vol"

        delta_f = _finite_float(
            rec.get("half_spread_bps", rec.get("delta_bps", rec.get("quoted_half_spread_bps"))),
            3.0,
        )
        assert delta_f is not None
        delta_val = max(0.0, delta_f)

        filled_raw = rec.get("filled")
        if filled_raw is None:
            is_filled = 1.0
            has_fill_flag = False
        else:
            is_filled = 1.0 if bool(filled_raw) else 0.0
            has_fill_flag = True

        adv_f = _finite_float(rec.get("adverse_bps", rec.get("adverse_selection_bps")))
        if adv_f is None:
            mid0 = _finite_float(rec.get("mid_at_fill", rec.get("mid_px")))
            mid1 = _finite_float(rec.get("future_mid_px", rec.get("future_mid")))
            if mid0 is not None and mid0 > 0.0 and mid1 is not None and mid1 > 0.0:
                sgn = 1.0 if side_norm == "bid" else -1.0
                adv_f = sgn * (mid0 - mid1) / mid0 * 1e4
        if adv_f is None:
            mk_f = _finite_float(rec.get("markout_5s_bps", rec.get("markout_bps")))
            if mk_f is not None:
                # Standard repo convention: markout_vs_fill_px = delta_bps - adverse_bps
                adv_f = delta_val - mk_f
        adv_val = adv_f if adv_f is not None else float("nan")

        h_f = _finite_float(rec.get("horizon_sec", rec.get("quote_horizon_sec")), default_horizon_sec)
        h_val = max(0.05, h_f if h_f is not None else default_horizon_sec)

        coins_list.append(coin_raw)
        sides_list.append(side_norm)
        sessions_list.append(sess)
        vols_list.append(vol_reg)
        deltas_list.append(delta_val)
        filled_list.append(is_filled)
        has_fill_flag_list.append(has_fill_flag)
        adverse_list.append(adv_val)
        horizons_list.append(h_val)
        ts_list.append(ts_int)

    n_total = len(deltas_list)
    if n_total == 0:
        return ConditionalMMCalibration(
            cells={},
            coin_priors={},
            global_prior=fallback_prior,
            min_context_samples=m,
            raw_cells={},
            total_samples=0,
        )

    deltas_arr = np.asarray(deltas_list, dtype=np.float64)
    filled_arr = np.asarray(filled_list, dtype=np.float64)
    has_fill_flag_arr = np.asarray(has_fill_flag_list, dtype=bool)
    adverse_arr = np.asarray(adverse_list, dtype=np.float64)
    horizons_arr = np.asarray(horizons_list, dtype=np.float64)
    ts_arr = np.asarray(ts_list, dtype=np.int64)

    # 1. Global prior
    raw_global = _fit_empirical_cell(
        deltas_arr,
        filled_arr,
        bool(np.any(has_fill_flag_arr)),
        adverse_arr,
        horizons_arr,
        ts_arr,
        fallback_prior,
        source="global_prior",
    )
    global_prior = _shrink_cell_params(
        raw_global,
        fallback_prior,
        min_context_samples=m,
        shrunk_source="global_prior",
    )
    global_prior = ConditionalMMCellParams(
        a_fill=global_prior.a_fill,
        k_fill=global_prior.k_fill,
        as_base_bps=global_prior.as_base_bps,
        as_decay_per_bp=global_prior.as_decay_per_bp,
        sample_count=n_total,
        shrinkage_weight=global_prior.shrinkage_weight,
        source="global_prior",
    )

    # 2. Coin-level priors
    coin_idx_map: dict[str, list[int]] = {}
    cell_idx_map: dict[tuple[str, str, str, str], list[int]] = {}
    for i in range(n_total):
        c_key = coins_list[i]
        coin_idx_map.setdefault(c_key, []).append(i)
        ctx_key = (c_key, sides_list[i], sessions_list[i], vols_list[i])
        cell_idx_map.setdefault(ctx_key, []).append(i)

    coin_priors: dict[str, ConditionalMMCellParams] = {}
    for c_key, idxs in coin_idx_map.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        raw_c = _fit_empirical_cell(
            deltas_arr[idx_arr],
            filled_arr[idx_arr],
            bool(np.any(has_fill_flag_arr[idx_arr])),
            adverse_arr[idx_arr],
            horizons_arr[idx_arr],
            ts_arr[idx_arr],
            global_prior,
            source="coin_prior",
        )
        shrunk_c = _shrink_cell_params(
            raw_c,
            global_prior,
            min_context_samples=m,
            shrunk_source="coin_prior",
        )
        coin_priors[c_key] = ConditionalMMCellParams(
            a_fill=shrunk_c.a_fill,
            k_fill=shrunk_c.k_fill,
            as_base_bps=shrunk_c.as_base_bps,
            as_decay_per_bp=shrunk_c.as_decay_per_bp,
            sample_count=len(idxs),
            shrinkage_weight=shrunk_c.shrinkage_weight,
            source="coin_prior",
        )

    # 3. Context-level cells with Empirical-Bayes shrinkage toward coin/global prior
    cells: dict[tuple[str, str, str, str], ConditionalMMCellParams] = {}
    raw_cells: dict[tuple[str, str, str, str], ConditionalMMCellParams] = {}
    for ctx_key, idxs in cell_idx_map.items():
        c_key = ctx_key[0]
        idx_arr = np.asarray(idxs, dtype=np.int64)
        coin_count = len(coin_idx_map[c_key])
        if coin_count > len(idxs) and c_key in coin_priors:
            parent = coin_priors[c_key]
            shrunk_src = "shrunk_to_coin"
        else:
            parent = global_prior
            shrunk_src = "shrunk_to_global"
        raw_cell = _fit_empirical_cell(
            deltas_arr[idx_arr],
            filled_arr[idx_arr],
            bool(np.any(has_fill_flag_arr[idx_arr])),
            adverse_arr[idx_arr],
            horizons_arr[idx_arr],
            ts_arr[idx_arr],
            parent,
            source="context",
        )
        raw_cells[ctx_key] = raw_cell
        cells[ctx_key] = _shrink_cell_params(
            raw_cell,
            parent,
            min_context_samples=m,
            shrunk_source=shrunk_src,
        )

    return ConditionalMMCalibration(
        cells=cells,
        coin_priors=coin_priors,
        global_prior=global_prior,
        min_context_samples=m,
        raw_cells=raw_cells,
        total_samples=n_total,
    )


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


def _build_causal_probe_records(
    df: pd.DataFrame,
    coin: str,
    *,
    ts_col: str,
    horizon_sec: float,
    markout_horizon_ms: int = 5_000,
    probe_half_spreads_bps: tuple[float, ...] = (1.5, 3.0, 5.0, 8.0, 12.0),
    max_probe_ticks: int = 300,
) -> list[dict[str, Any]]:
    """Build strictly causal quote-outcome & adverse-selection probe records from training L2 rows."""
    n = len(df)
    if n < 10:
        return []
    ts_arr = df[ts_col].to_numpy(dtype=np.int64)
    bb_arr = df["best_bid"].to_numpy(dtype=np.float64)
    ba_arr = df["best_ask"].to_numpy(dtype=np.float64)
    mid_arr = 0.5 * (bb_arr + ba_arr)

    # Precompute simple rolling 1-tick volatility estimate for causal vol_regime labeling.
    sig_arr = np.full(n, 10.0, dtype=np.float64)
    if n >= 5:
        rets_bps = np.zeros(n, dtype=np.float64)
        rets_bps[1:] = np.diff(mid_arr) / np.maximum(mid_arr[:-1], 1e-12) * 1e4
        dt_s = np.maximum(0.05, np.diff(ts_arr) / 1000.0)
        med_dt = float(np.median(dt_s)) if len(dt_s) > 0 else 1.0
        scale_h = math.sqrt(max(1.0, horizon_sec / max(med_dt, 0.05)))
        win = min(20, max(5, n // 10))
        for i in range(win, n):
            sig_arr[i] = float(np.std(rets_bps[i - win : i + 1])) * scale_h

    horizon_ms = int(max(500.0, horizon_sec * 1000.0))
    last_ts = int(ts_arr[-1])
    step = max(1, n // max_probe_ticks)
    records: list[dict[str, Any]] = []
    for i in range(0, n - 2, step):
        t0 = int(ts_arr[i])
        # Exclude right-censored quote windows whose full horizon_sec is not observed in df.
        if t0 + horizon_ms > last_ts:
            break
        mid0 = float(mid_arr[i])
        if mid0 <= 0.0 or not math.isfinite(mid0):
            continue
        end_idx = int(np.searchsorted(ts_arr, t0 + horizon_ms, side="right"))
        if end_idx <= i + 1:
            continue
        if end_idx > n:
            end_idx = n
        win_ba = ba_arr[i + 1 : end_idx]
        win_bb = bb_arr[i + 1 : end_idx]
        if len(win_ba) == 0:
            continue
        sess = classify_session_bucket(t0)
        vol_r = classify_vol_regime(float(sig_arr[i]))

        for delta in probe_half_spreads_bps:
            # Bid probe at mid0 * (1 - delta * 1e-4)
            bid_q = mid0 * (1.0 - delta * 1e-4)
            hit_b = np.flatnonzero(win_ba <= bid_q)
            if len(hit_b) > 0:
                fill_idx = i + 1 + int(hit_b[0])
                target_mk_ts = int(ts_arr[fill_idx]) + markout_horizon_ms
                if target_mk_ts <= last_ts:
                    mk_idx = int(np.searchsorted(ts_arr, target_mk_ts, side="left"))
                    adv_b: float | None = (mid0 - float(mid_arr[mk_idx])) / mid0 * 1e4 if mk_idx < n else None
                else:
                    # Markout horizon extends past end of training slice: keep unbiased fill outcome,
                    # omit censored markout rather than clamping to a shorter horizon.
                    adv_b = None
                records.append(
                    {
                        "coin": coin,
                        "side": "bid",
                        "session_bucket": sess,
                        "vol_regime": vol_r,
                        "half_spread_bps": delta,
                        "filled": True,
                        "adverse_bps": adv_b,
                        "horizon_sec": horizon_sec,
                        "ts_ms": t0,
                    }
                )
            else:
                records.append(
                    {
                        "coin": coin,
                        "side": "bid",
                        "session_bucket": sess,
                        "vol_regime": vol_r,
                        "half_spread_bps": delta,
                        "filled": False,
                        "horizon_sec": horizon_sec,
                        "ts_ms": t0,
                    }
                )

            # Ask probe at mid0 * (1 + delta * 1e-4)
            ask_q = mid0 * (1.0 + delta * 1e-4)
            hit_a = np.flatnonzero(win_bb >= ask_q)
            if len(hit_a) > 0:
                fill_idx = i + 1 + int(hit_a[0])
                target_mk_ts = int(ts_arr[fill_idx]) + markout_horizon_ms
                if target_mk_ts <= last_ts:
                    mk_idx = int(np.searchsorted(ts_arr, target_mk_ts, side="left"))
                    adv_a: float | None = (float(mid_arr[mk_idx]) - mid0) / mid0 * 1e4 if mk_idx < n else None
                else:
                    adv_a = None
                records.append(
                    {
                        "coin": coin,
                        "side": "ask",
                        "session_bucket": sess,
                        "vol_regime": vol_r,
                        "half_spread_bps": delta,
                        "filled": True,
                        "adverse_bps": adv_a,
                        "horizon_sec": horizon_sec,
                        "ts_ms": t0,
                    }
                )
            else:
                records.append(
                    {
                        "coin": coin,
                        "side": "ask",
                        "session_bucket": sess,
                        "vol_regime": vol_r,
                        "half_spread_bps": delta,
                        "filled": False,
                        "horizon_sec": horizon_sec,
                        "ts_ms": t0,
                    }
                )
    return records


def _fit_causal_tkan_on_l2(
    df: pd.DataFrame,
    *,
    ts_col: str,
    horizon_ms: int = 5_000,
) -> Any | None:
    """Fit a causal pure-NumPy ``TemporalKANSplineForecaster`` on a training L2 slice."""
    from hl_quant.hl_lob_tkan import TemporalKANSplineForecaster

    n = len(df)
    if n < 25:
        return None
    bb = df["best_bid"].to_numpy(dtype=np.float64)
    ba = df["best_ask"].to_numpy(dtype=np.float64)
    mid = 0.5 * (bb + ba)
    bsz1 = df["bid_sz1"].to_numpy(dtype=np.float64) if "bid_sz1" in df.columns else np.ones(n, dtype=np.float64)
    asz1 = df["ask_sz1"].to_numpy(dtype=np.float64) if "ask_sz1" in df.columns else np.ones(n, dtype=np.float64)
    imb5 = df["imbalance5"].to_numpy(dtype=np.float64) if "imbalance5" in df.columns else np.zeros(n, dtype=np.float64)
    tot1 = np.maximum(bsz1 + asz1, 1e-12)
    imb1 = (bsz1 - asz1) / tot1
    micro = (bb * asz1 + ba * bsz1) / tot1
    micro_disp = (micro - mid) / np.maximum(mid, 1e-12) * 1e4
    sp_bps = (ba - bb) / np.maximum(mid, 1e-12) * 1e4

    ts_arr = df[ts_col].to_numpy(dtype=np.int64)
    fwd_idx = np.searchsorted(ts_arr, ts_arr + int(horizon_ms), side="left")
    valid_fwd = fwd_idx < n
    if int(np.sum(valid_fwd)) < 15:
        return None
    y_fwd = np.full(n, np.nan, dtype=np.float64)
    y_fwd[valid_fwd] = (mid[fwd_idx[valid_fwd]] - mid[valid_fwd]) / np.maximum(mid[valid_fwd], 1e-12) * 1e4

    feat_df = pd.DataFrame(
        {
            "imbalance1": imb1,
            "imbalance5": imb5,
            "micro_disp_bps": micro_disp,
            "spread_bps": sp_bps,
        }
    )
    fc = TemporalKANSplineForecaster(n_knots=5, lags=(0, 2), ridge_alpha=35.0, max_pred_bps=5.0)
    X_mat, names = fc.build_lagged_matrix(feat_df)
    try:
        fc.fit(X_mat, y_fwd, feature_names=names)
    except ValueError:
        return None
    return fc


def _compute_sharpe_proxy(equity_curve: Sequence[float]) -> float:
    """Compute dimensionless tick-step Sharpe proxy from a realized+MtM PnL series."""
    if len(equity_curve) < 3:
        return 0.0
    arr = np.asarray(equity_curve, dtype=np.float64)
    diffs = np.diff(arr)
    std = float(np.std(diffs, ddof=1))
    if not math.isfinite(std) or std <= 1e-12:
        return 0.0
    mean_d = float(np.mean(diffs))
    return round((mean_d / std) * math.sqrt(float(len(diffs))), 4)


def compare_mm_model_variants(
    l2_df: pd.DataFrame,
    spec: Any,
    *,
    trades_df: pd.DataFrame | None = None,
    params: Any = None,
    calibration: ConditionalMMCalibration | None = None,
    tkan_forecaster: Any = None,
    queue_aware_adverse_fills: bool = True,
    train_split_frac: float = 0.4,
    min_context_samples: int = 30,
    grid_points: int = 9,
) -> dict[str, Any]:
    """Replay all 4 MM model variants identically under matching fees, caps, and adverse-fill rules.

    Variants compared:
      1. ``as_baseline`` — pure Avellaneda-Stoikov
      2. ``as_plus_tkan`` — A-S + T-KAN microprice tilt
      3. ``as_plus_fill_prob`` — A-S + conditional fill-probability EV weighting
      4. ``as_plus_conditional_markout`` — A-S + full conditional fill-prob & adverse-selection EV gating

    Returns structured per-variant metrics (``net_pnl_usd``, ``fills``, ``vw_markout_5s_bps``,
    ``positive_ev_quote_share``, ``max_abs_inv_usd``, ``sharpe_proxy``, ``p50_latency_us``)
    plus an explicit ``winner``.
    """
    from hl_quant.hl_lob_tkan import OnlineTKANEngine
    from hl_quant.alpha.mm.quoting import ASParams, compute_as_quotes
    from hl_quant.alpha.mm.toxicity import EWMAVolatilityEstimator
    from hl_quant.apps.mm_as.books import _append_monotonic_mid
    from hl_quant.apps.mm_as.models import _compute_vw_markout, _InventoryLedger, should_requote_side
    from hl_quant.domain.books import L2BookSnapshot

    if l2_df.empty:
        raise ValueError("l2_df is empty")

    eff_params = params if params is not None else ASParams()
    has_exch_clock = (
        "book_time_ms" in l2_df.columns
        and bool((pd.to_numeric(l2_df["book_time_ms"], errors="coerce") > 0).all())
        and (trades_df is None or trades_df.empty or "trade_time_ms" in trades_df.columns)
    )
    if has_exch_clock and (trades_df is not None and not trades_df.empty and "recv_ms" not in trades_df.columns):
        ts_col = "book_time_ms"
        tr_col_name = "trade_time_ms"
    elif "recv_ms" in l2_df.columns and (trades_df is None or trades_df.empty or "recv_ms" in trades_df.columns):
        ts_col = "recv_ms"
        tr_col_name = "recv_ms"
    elif has_exch_clock:
        ts_col = "book_time_ms"
        tr_col_name = "trade_time_ms"
    else:
        ts_col = "recv_ms" if "recv_ms" in l2_df.columns else "book_time_ms"
        tr_col_name = "trade_time_ms" if (trades_df is not None and "trade_time_ms" in trades_df.columns) else "recv_ms"

    df_all = l2_df.sort_values(ts_col).reset_index(drop=True)
    needs_auto_fit = calibration is None or tkan_forecaster is None
    need_causal_fit = needs_auto_fit and len(df_all) >= 40 and 0.0 < train_split_frac < 0.8
    if need_causal_fit:
        split_idx = max(20, int(len(df_all) * float(train_split_frac)))
        train_df: pd.DataFrame | None = df_all.iloc[:split_idx].reset_index(drop=True)
        eval_df = df_all.iloc[split_idx:].reset_index(drop=True)
    else:
        # Never fit models on the evaluation slice: if history is too short for a disjoint
        # training prefix, fall back to the unfitted global prior / unfitted T-KAN so the
        # comparison stays strictly leak-free.
        train_df = None
        eval_df = df_all

    eff_cal = calibration
    if eff_cal is None:
        if train_df is not None:
            probe_recs = _build_causal_probe_records(
                train_df,
                spec.coin,
                ts_col=ts_col,
                horizon_sec=eff_params.horizon_sec,
            )
            eff_cal = fit_conditional_mm_calibration(
                probe_recs,
                min_context_samples=min_context_samples,
                default_horizon_sec=eff_params.horizon_sec,
            )
        else:
            eff_cal = fit_conditional_mm_calibration(
                [],
                min_context_samples=min_context_samples,
                default_horizon_sec=eff_params.horizon_sec,
            )

    eff_tkan = tkan_forecaster
    if eff_tkan is None and train_df is not None:
        eff_tkan = _fit_causal_tkan_on_l2(train_df, ts_col=ts_col)

    # Pre-bin trades once onto eval_df so every variant sees the exact same trade stream.
    trades_by_idx: dict[int, list[tuple[str, float, float]]] = {}
    if trades_df is not None and not trades_df.empty:
        tdf_sim = trades_df
        if "book_time_ms" in eval_df.columns and "trade_time_ms" in tdf_sim.columns:
            valid_bt = pd.to_numeric(eval_df["book_time_ms"], errors="coerce")
            valid_bt = valid_bt[valid_bt > 0]
            if not valid_bt.empty:
                min_bt_ms = int(valid_bt.min()) - 1_000
                tdf_sim = tdf_sim[pd.to_numeric(tdf_sim["trade_time_ms"], errors="coerce").fillna(0) >= min_bt_ms]
        if not tdf_sim.empty:
            t_ts = pd.to_numeric(tdf_sim[tr_col_name], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
            l2_ts = eval_df[ts_col].to_numpy(dtype=np.int64)
            min_eval_ts = int(l2_ts[0])
            max_eval_ts = int(l2_ts[-1])
            bins = np.searchsorted(l2_ts, t_ts, side="left")
            for b_idx, t_t, row in zip(bins, t_ts, tdf_sim.itertuples(index=False), strict=False):
                if min_eval_ts <= int(t_t) <= max_eval_ts and 0 <= int(b_idx) < len(eval_df):
                    trades_by_idx.setdefault(int(b_idx), []).append((str(row.side), strict_float(row.px), strict_float(row.sz)))

    eff_maker_fee = eff_params.effective_maker_fee_bps()

    def _run_single_variant(variant_name: str) -> dict[str, Any]:
        vol_est = EWMAVolatilityEstimator(
            horizon_sec=eff_params.horizon_sec,
            half_life_sec=eff_params.vol_half_life_sec,
            default_sigma_bps=eff_params.default_sigma_bps,
        )
        ledger = _InventoryLedger(maker_fee_bps=eff_maker_fee)
        tkan_eng = OnlineTKANEngine(eff_tkan) if (variant_name == "as_plus_tkan" and eff_tkan is not None) else None

        use_ev_hook = variant_name in ("as_plus_fill_prob", "as_plus_conditional_markout")
        use_ev_adv = variant_name == "as_plus_conditional_markout"

        resting_bid: tuple[float, float, bool] | None = None
        resting_ask: tuple[float, float, bool] | None = None
        bid_queue_ahead_sz = 0.0
        ask_queue_ahead_sz = 0.0
        fills: list[dict[str, Any]] = []
        mids_series: list[tuple[int, float]] = []
        equity_curve: list[float] = []
        latencies_ns: list[int] = []
        quoted_sides_total = 0
        positive_ev_sides = 0
        peak_net_pnl = 0.0
        last_mid = 0.5 * (float(eval_df["best_bid"].iloc[0]) + float(eval_df["best_ask"].iloc[0]))

        for idx, row in enumerate(eval_df.itertuples(index=False)):
            ts_ms = int(getattr(row, ts_col))
            bb = strict_float(row.best_bid)
            ba = strict_float(row.best_ask)
            mid = 0.5 * (bb + ba)
            last_mid = mid
            _append_monotonic_mid(mids_series, ts_ms, mid)
            bsz1 = float(getattr(row, "bid_sz1", 1.0))
            asz1 = float(getattr(row, "ask_sz1", 1.0))
            imb5 = float(getattr(row, "imbalance5", 0.0))
            tot1 = bsz1 + asz1
            micro = (bb * asz1 + ba * bsz1) / tot1 if tot1 > 0.0 else mid

            # 1. Identical fill matching rules across all 4 variants
            tick_trades = trades_by_idx.get(idx, [])
            if resting_bid is not None:
                b_px, b_sz, _ = resting_bid
                tol = max(1e-12, 1e-9 * abs(b_px))
                if queue_aware_adverse_fills:
                    adverse_cross = (ba < b_px - tol) or any(
                        side == "sell" and t_px < b_px - tol for side, t_px, _ in tick_trades
                    )
                    touch_vol = sum(
                        t_sz for side, t_px, t_sz in tick_trades if side == "sell" and abs(t_px - b_px) <= tol
                    )
                    if adverse_cross:
                        ledger.on_fill("buy", b_px, b_sz)
                        fills.append(
                            {
                                "ts_ms": ts_ms,
                                "side": "buy",
                                "px": b_px,
                                "sz": b_sz,
                                "notional_usd": b_px * b_sz,
                                "fill_regime": "adverse",
                            }
                        )
                        resting_bid = None
                        bid_queue_ahead_sz = 0.0
                    elif touch_vol >= bid_queue_ahead_sz + b_sz:
                        ledger.on_fill("buy", b_px, b_sz)
                        fills.append(
                            {
                                "ts_ms": ts_ms,
                                "side": "buy",
                                "px": b_px,
                                "sz": b_sz,
                                "notional_usd": b_px * b_sz,
                                "fill_regime": "non_adverse",
                            }
                        )
                        resting_bid = None
                        bid_queue_ahead_sz = 0.0
                    else:
                        bid_queue_ahead_sz = max(0.0, bid_queue_ahead_sz - touch_vol)
                else:
                    trade_hit = any(side == "sell" and t_px <= b_px for side, t_px, _ in tick_trades)
                    if ba <= b_px or trade_hit:
                        ledger.on_fill("buy", b_px, b_sz)
                        fills.append({"ts_ms": ts_ms, "side": "buy", "px": b_px, "sz": b_sz, "notional_usd": b_px * b_sz})
                        resting_bid = None

            if resting_ask is not None:
                a_px, a_sz, _ = resting_ask
                tol = max(1e-12, 1e-9 * abs(a_px))
                if queue_aware_adverse_fills:
                    adverse_cross = (bb > a_px + tol) or any(
                        side == "buy" and t_px > a_px + tol for side, t_px, _ in tick_trades
                    )
                    touch_vol = sum(
                        t_sz for side, t_px, t_sz in tick_trades if side == "buy" and abs(t_px - a_px) <= tol
                    )
                    if adverse_cross:
                        ledger.on_fill("sell", a_px, a_sz)
                        fills.append(
                            {
                                "ts_ms": ts_ms,
                                "side": "sell",
                                "px": a_px,
                                "sz": a_sz,
                                "notional_usd": a_px * a_sz,
                                "fill_regime": "adverse",
                            }
                        )
                        resting_ask = None
                        ask_queue_ahead_sz = 0.0
                    elif touch_vol >= ask_queue_ahead_sz + a_sz:
                        ledger.on_fill("sell", a_px, a_sz)
                        fills.append(
                            {
                                "ts_ms": ts_ms,
                                "side": "sell",
                                "px": a_px,
                                "sz": a_sz,
                                "notional_usd": a_px * a_sz,
                                "fill_regime": "non_adverse",
                            }
                        )
                        resting_ask = None
                        ask_queue_ahead_sz = 0.0
                    else:
                        ask_queue_ahead_sz = max(0.0, ask_queue_ahead_sz - touch_vol)
                else:
                    trade_hit = any(side == "buy" and t_px >= a_px for side, t_px, _ in tick_trades)
                    if bb >= a_px or trade_hit:
                        ledger.on_fill("sell", a_px, a_sz)
                        fills.append({"ts_ms": ts_ms, "side": "sell", "px": a_px, "sz": a_sz, "notional_usd": a_px * a_sz})
                        resting_ask = None

            cur_net = ledger.net_pnl_usd(mid)
            equity_curve.append(cur_net)
            peak_net_pnl = max(peak_net_pnl, cur_net)
            if (peak_net_pnl - cur_net) >= abs(eff_params.max_session_drawdown_usd):
                resting_bid = None
                resting_ask = None
                break

            sigma_tau = vol_est.update(ts_ms, mid)
            book = L2BookSnapshot(
                coin=spec.coin,
                observed_ms=ts_ms,
                best_bid=bb,
                best_ask=ba,
                bid_sz1=bsz1,
                ask_sz1=asz1,
                imbalance5=imb5,
                mid_px=mid,
                microprice=micro,
                book_spread_bps=(ba - bb) / mid * 1e4,
            )

            t_start = time.perf_counter_ns()
            tkan_tilt = 0.0
            tkan_decayed = False
            if tkan_eng is not None:
                tkan_tilt, d_snap = tkan_eng.on_tick(book, ts_ms=ts_ms, mid_px=mid)
                tkan_decayed = d_snap.decayed
            dec = compute_as_quotes(
                book,
                spec,
                inventory_sz=ledger.net_sz,
                sigma_tau_bps=sigma_tau,
                params=eff_params,
                tkan_tilt_bps=tkan_tilt,
                tkan_decayed=tkan_decayed,
                conditional_ev_cal=eff_cal if use_ev_hook else None,
                conditional_ev_use_adverse=use_ev_adv,
                conditional_ev_grid_points=grid_points,
            )
            latencies_ns.append(time.perf_counter_ns() - t_start)

            if dec.halt_reason:
                resting_bid = None
                resting_ask = None
                bid_queue_ahead_sz = 0.0
                ask_queue_ahead_sz = 0.0
                continue

            # Measure positive-EV share of emitted quotes under the full conditional EV model.
            sess_b = classify_session_bucket(ts_ms)
            vol_r = classify_vol_regime(sigma_tau)
            inv_frac = _clamp(dec.q_norm, -1.5, 1.5)
            eff_sig = _clamp(sigma_tau, eff_params.min_sigma_bps, eff_params.max_sigma_bps)

            if dec.bid_px is not None and dec.bid_sz > 0.0:
                quoted_sides_total += 1
                bid_delta = max(0.0, (mid - dec.bid_px) / mid * 1e4)
                bid_ev_eval = optimize_quote_ev_half_spread(
                    eff_cal,
                    ConditionalMMContext(spec.coin, "bid", sess_b, vol_r),
                    maker_fee_bps=eff_maker_fee,
                    sigma_tau_bps=eff_sig,
                    inventory_frac=inv_frac,
                    gamma=eff_params.gamma,
                    horizon_sec=eff_params.horizon_sec,
                    min_half_spread_bps=bid_delta,
                    max_half_spread_bps=bid_delta,
                    tkan_tilt_bps=tkan_tilt if variant_name == "as_plus_tkan" else 0.0,
                    grid_points=1,
                    use_conditional_adverse=True,
                )
                if bid_ev_eval.should_quote:
                    positive_ev_sides += 1

            if dec.ask_px is not None and dec.ask_sz > 0.0:
                quoted_sides_total += 1
                ask_delta = max(0.0, (dec.ask_px - mid) / mid * 1e4)
                ask_ev_eval = optimize_quote_ev_half_spread(
                    eff_cal,
                    ConditionalMMContext(spec.coin, "ask", sess_b, vol_r),
                    maker_fee_bps=eff_maker_fee,
                    sigma_tau_bps=eff_sig,
                    inventory_frac=inv_frac,
                    gamma=eff_params.gamma,
                    horizon_sec=eff_params.horizon_sec,
                    min_half_spread_bps=ask_delta,
                    max_half_spread_bps=ask_delta,
                    tkan_tilt_bps=tkan_tilt if variant_name == "as_plus_tkan" else 0.0,
                    grid_points=1,
                    use_conditional_adverse=True,
                )
                if ask_ev_eval.should_quote:
                    positive_ev_sides += 1

            # Queue-preserving requote logic identical to simulate_avellaneda_stoikov_on_l2
            if should_requote_side(
                dec.bid_px,
                dec.bid_sz,
                resting_bid,
                mid_px=mid,
                threshold_bps=eff_params.requote_threshold_bps,
                desired_reduce_only=dec.bid_reduce_only,
            ):
                if dec.bid_px is not None and dec.bid_sz > 0.0:
                    resting_bid = (dec.bid_px, dec.bid_sz, dec.bid_reduce_only)
                    bid_queue_ahead_sz = bsz1 if abs(dec.bid_px - bb) <= max(1e-12, 1e-9 * abs(bb)) else 0.0
                else:
                    resting_bid = None
                    bid_queue_ahead_sz = 0.0

            if should_requote_side(
                dec.ask_px,
                dec.ask_sz,
                resting_ask,
                mid_px=mid,
                threshold_bps=eff_params.requote_threshold_bps,
                desired_reduce_only=dec.ask_reduce_only,
            ):
                if dec.ask_px is not None and dec.ask_sz > 0.0:
                    resting_ask = (dec.ask_px, dec.ask_sz, dec.ask_reduce_only)
                    ask_queue_ahead_sz = asz1 if abs(dec.ask_px - ba) <= max(1e-12, 1e-9 * abs(ba)) else 0.0
                else:
                    resting_ask = None
                    ask_queue_ahead_sz = 0.0

        p50_us = (
            round(float(np.percentile(np.asarray(latencies_ns, dtype=np.float64) / 1000.0, 50)), 2)
            if latencies_ns
            else 0.0
        )
        pos_ev_share = round(positive_ev_sides / quoted_sides_total, 4) if quoted_sides_total > 0 else 0.0
        return {
            "net_pnl_usd": round(ledger.net_pnl_usd(last_mid), 4),
            "fills": int(len(fills)),
            "vw_markout_5s_bps": _compute_vw_markout(fills, mids_series, 5_000),
            "positive_ev_quote_share": pos_ev_share,
            "max_abs_inv_usd": round(ledger.max_abs_inv_usd, 2),
            "sharpe_proxy": _compute_sharpe_proxy(equity_curve),
            "p50_latency_us": p50_us,
        }

    variants_out: dict[str, dict[str, Any]] = {
        v_name: _run_single_variant(v_name) for v_name in MM_COMPARISON_VARIANTS
    }

    def _winner_key(name: str) -> tuple[float, float, float, float, float]:
        m_row = variants_out[name]
        mk5 = m_row["vw_markout_5s_bps"]
        mk5_val = float(mk5) if mk5 is not None else -1e9
        return (
            float(m_row["net_pnl_usd"]),
            float(m_row["sharpe_proxy"]),
            mk5_val,
            float(m_row["positive_ev_quote_share"]),
            -float(m_row["max_abs_inv_usd"]),
        )

    ranking = sorted(MM_COMPARISON_VARIANTS, key=_winner_key, reverse=True)
    return {
        "coin": spec.coin,
        "ticks_evaluated": int(len(eval_df)),
        "causal_split_applied": bool(need_causal_fit),
        "variants": variants_out,
        "winner": ranking[0],
        "ranking": ranking,
    }
