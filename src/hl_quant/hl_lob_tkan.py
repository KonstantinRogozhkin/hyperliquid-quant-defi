"""Pure-NumPy Temporal Kolmogorov-Arnold Spline Forecaster & Alpha-Decay Monitor for +5s LOB Mid.

Implements an ultra-low-latency (< 20 us single-tick CPU inference), dependency-free Kolmogorov-Arnold
additive spline forecaster inspired by Makinde (2026, arXiv:2601.02310, *T-KAN for High-Frequency LOB
Forecasting*), paired with an online Rolling Information-Coefficient (IC) alpha-decay gate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_LOB_FEATURES: tuple[str, ...] = (
    "imbalance1",
    "imbalance5",
    "micro_disp_bps",
    "spread_bps",
)


def _hat_basis_matrix(x_norm: np.ndarray, knots: np.ndarray, inv_step: float) -> np.ndarray:
    """Evaluate piecewise-linear B-spline (hat) basis ``max(0, 1 - |x - k| / step)`` for ``(N, D)``."""
    # Shape: (N, D, M) -> reshape to (N, D * M)
    xc = np.clip(x_norm, float(knots[0]), float(knots[-1]))
    dist = np.abs(xc[:, :, None] - knots[None, None, :]) * inv_step
    basis = np.maximum(0.0, 1.0 - dist)
    return basis.reshape(x_norm.shape[0], -1)


class TemporalKANSplineForecaster:
    """Interpretable Kolmogorov-Arnold univariate spline forecaster over multi-lag LOB features."""

    def __init__(
        self,
        *,
        n_knots: int = 7,
        lags: tuple[int, ...] = (0, 1, 4),
        ridge_alpha: float = 5.0,
        max_pred_bps: float = 10.0,
    ) -> None:
        if n_knots < 3:
            raise ValueError("n_knots must be >= 3")
        self.n_knots = int(n_knots)
        self.lags = tuple(sorted({max(0, int(lg)) for lg in lags}))
        self.ridge_alpha = max(1e-6, float(ridge_alpha))
        self.max_pred_bps = max(0.5, float(max_pred_bps))
        self.knots = np.linspace(-1.0, 1.0, self.n_knots, dtype=np.float64)
        self.inv_step = float(self.n_knots - 1) / 2.0  # 1 / knot_spacing on [-1, 1]
        self._feat_center: np.ndarray | None = None
        self._feat_scale: np.ndarray | None = None
        self._weights_dm: np.ndarray | None = None  # shape (D_total, n_knots)
        self._bias: float = 0.0
        self._feature_names: list[str] = []

    @property
    def is_fitted(self) -> bool:
        return self._weights_dm is not None

    def build_lagged_matrix(
        self,
        df: pd.DataFrame,
        feature_cols: tuple[str, ...] = DEFAULT_LOB_FEATURES,
    ) -> tuple[np.ndarray, list[str]]:
        """Build strictly causal ``(N, len(feature_cols) * len(lags))`` matrix from ordered L2 ticks."""
        cols_present = [c for c in feature_cols if c in df.columns]
        if not cols_present:
            raise ValueError("None of feature_cols present in DataFrame")
        base = df[cols_present].to_numpy(dtype=np.float64)
        blocks: list[np.ndarray] = []
        names: list[str] = []
        for lg in self.lags:
            if lg == 0:
                blk = base
            else:
                blk = np.empty_like(base)
                blk[:lg] = base[0]
                blk[lg:] = base[:-lg]
            blocks.append(blk)
            for c in cols_present:
                names.append(f"{c}_lag{lg}")
        return np.hstack(blocks), names

    def fit(
        self,
        X: np.ndarray,
        y_fwd_bps: np.ndarray,
        *,
        feature_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fit closed-form ridge spline weights on causal training matrix ``X`` and target ``y_fwd_bps``."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y_fwd_bps, dtype=np.float64).reshape(-1)
        if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] < 10:
            raise ValueError("Require 2D X and matching y_fwd_bps with >= 10 rows")
        valid = np.isfinite(y_arr) & np.all(np.isfinite(X_arr), axis=1)
        Xv = X_arr[valid]
        yv = np.clip(y_arr[valid], -self.max_pred_bps * 3.0, self.max_pred_bps * 3.0)
        if Xv.shape[0] < 10:
            raise ValueError("Insufficient finite rows to fit TemporalKANSplineForecaster")

        center = np.median(Xv, axis=0)
        iqr = np.percentile(Xv, 90, axis=0) - np.percentile(Xv, 10, axis=0)
        scale = np.where(iqr > 1e-9, 0.5 * iqr, np.maximum(np.std(Xv, axis=0), 1.0))
        X_norm = np.tanh((Xv - center[None, :]) / scale[None, :])

        B = _hat_basis_matrix(X_norm, self.knots, self.inv_step)
        y_mean = float(np.mean(yv))
        yc = yv - y_mean

        gram = B.T @ B
        reg = self.ridge_alpha * np.eye(gram.shape[0], dtype=np.float64)
        w_flat = np.linalg.solve(gram + reg, B.T @ yc)

        d_tot = Xv.shape[1]
        self._feat_center = center
        self._feat_scale = scale
        self._weights_dm = w_flat.reshape(d_tot, self.n_knots)
        self._bias = y_mean
        self._feature_names = list(feature_names) if feature_names and len(feature_names) == d_tot else [f"f{i}" for i in range(d_tot)]

        preds = np.clip(B @ w_flat + y_mean, -self.max_pred_bps, self.max_pred_bps)
        ic = float(np.corrcoef(preds, yv)[0, 1]) if (np.std(preds) > 1e-9 and np.std(yv) > 1e-9) else 0.0
        return {
            "n_samples": int(Xv.shape[0]),
            "n_features": int(d_tot),
            "n_knots": self.n_knots,
            "train_ic": round(ic, 4),
        }

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        if self._weights_dm is None or self._feat_center is None or self._feat_scale is None:
            raise RuntimeError("TemporalKANSplineForecaster is not fitted")
        X_arr = np.asarray(X, dtype=np.float64)
        X_norm = np.tanh((X_arr - self._feat_center[None, :]) / self._feat_scale[None, :])
        B = _hat_basis_matrix(X_norm, self.knots, self.inv_step)
        raw = B @ self._weights_dm.reshape(-1) + self._bias
        return np.clip(raw, -self.max_pred_bps, self.max_pred_bps)

    def predict_one(self, x_row: np.ndarray | list[float]) -> float:
        """Ultra-fast (< 20 us) single-tick KAN spline evaluation."""
        if self._weights_dm is None or self._feat_center is None or self._feat_scale is None:
            return 0.0
        xv = np.asarray(x_row, dtype=np.float64)
        xn = np.tanh((xv - self._feat_center) / self._feat_scale)
        # Map [-1, 1] directly to fractional knot index in [0, n_knots - 1]
        pos = (np.clip(xn, -1.0, 1.0) + 1.0) * self.inv_step
        idx_lo = np.minimum(pos.astype(np.int64), self.n_knots - 2)
        frac = pos - idx_lo
        rows = np.arange(xv.shape[0], dtype=np.int64)
        val = float(
            np.sum(self._weights_dm[rows, idx_lo] * (1.0 - frac) + self._weights_dm[rows, idx_lo + 1] * frac)
            + self._bias
        )
        return max(-self.max_pred_bps, min(self.max_pred_bps, val))

    def feature_importance(self) -> dict[str, float]:
        """Return interpretable per-feature L2 spline amplitude shares summing to 1.0."""
        if self._weights_dm is None:
            return {}
        norms = np.linalg.norm(self._weights_dm, axis=1)
        tot = float(np.sum(norms))
        if tot <= 1e-12:
            return {name: 0.0 for name in self._feature_names}
        return {name: round(float(n / tot), 4) for name, n in zip(self._feature_names, norms, strict=False)}


@dataclass(slots=True)
class AlphaDecaySnapshot:
    samples: int
    rolling_ic: float
    confidence_scale: float
    decayed: bool


class RollingAlphaDecayMonitor:
    """Online monitor that attenuates LOB microprice forecasts when realized +5s IC decays."""

    def __init__(
        self,
        *,
        window_size: int = 100,
        min_samples: int = 20,
        full_ic_threshold: float = 0.08,
        zero_ic_threshold: float = 0.0,
        cold_start_scale: float = 1.0,
    ) -> None:
        self.window_size = max(10, int(window_size))
        self.min_samples = max(5, min(self.window_size, int(min_samples)))
        self.full_ic_threshold = float(full_ic_threshold)
        self.zero_ic_threshold = min(float(zero_ic_threshold), self.full_ic_threshold - 1e-4)
        self.cold_start_scale = max(0.0, min(1.0, float(cold_start_scale)))
        self._pairs: deque[tuple[float, float]] = deque(maxlen=self.window_size)

    def update(self, predicted_bps: float, realized_fwd_bps: float) -> AlphaDecaySnapshot:
        if math.isfinite(predicted_bps) and math.isfinite(realized_fwd_bps):
            self._pairs.append((float(predicted_bps), float(realized_fwd_bps)))
        return self.snapshot()

    def snapshot(self) -> AlphaDecaySnapshot:
        n = len(self._pairs)
        if n < self.min_samples:
            return AlphaDecaySnapshot(samples=n, rolling_ic=0.0, confidence_scale=self.cold_start_scale, decayed=False)
        arr = np.asarray(self._pairs, dtype=np.float64)
        p_std = float(np.std(arr[:, 0]))
        r_std = float(np.std(arr[:, 1]))
        if p_std <= 1e-9 or r_std <= 1e-9:
            ic = 0.0
        else:
            ic = float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1])
            if not math.isfinite(ic):
                ic = 0.0
        if ic <= self.zero_ic_threshold:
            scale = 0.0
        elif ic >= self.full_ic_threshold:
            scale = 1.0
        else:
            scale = (ic - self.zero_ic_threshold) / (self.full_ic_threshold - self.zero_ic_threshold)
        return AlphaDecaySnapshot(
            samples=n,
            rolling_ic=round(ic, 4),
            confidence_scale=round(scale, 4),
            decayed=bool(scale <= 0.0),
        )
