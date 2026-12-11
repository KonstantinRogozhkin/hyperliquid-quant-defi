"""Pure-NumPy Temporal Kolmogorov-Arnold Spline Forecaster & Alpha-Decay Monitor for +5s LOB Mid.

Implements an ultra-low-latency (< 20 us single-tick CPU inference), dependency-free Kolmogorov-Arnold
additive spline forecaster inspired by Makinde (2026, arXiv:2601.02310, *T-KAN for High-Frequency LOB
Forecasting*), paired with an online Rolling Information-Coefficient (IC) alpha-decay gate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Iterable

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
        n_knots: int = 5,
        lags: tuple[int, ...] = (0, 2),
        ridge_alpha: float = 35.0,
        max_pred_bps: float = 5.0,
        lag_grid_sec: float = 0.0,
    ) -> None:
        if n_knots < 3:
            raise ValueError("n_knots must be >= 3")
        self.n_knots = int(n_knots)
        self.lags = tuple(sorted({max(0, int(lg)) for lg in lags}))
        self.ridge_alpha = max(1e-6, float(ridge_alpha))
        self.max_pred_bps = max(0.5, float(max_pred_bps))
        self.lag_grid_sec = max(0.0, float(lag_grid_sec)) if math.isfinite(float(lag_grid_sec)) else 0.0
        self.knots = np.linspace(-1.0, 1.0, self.n_knots, dtype=np.float64)
        self.inv_step = float(self.n_knots - 1) / 2.0  # 1 / knot_spacing on [-1, 1]
        self._feat_center: np.ndarray | None = None
        self._feat_scale: np.ndarray | None = None
        self._weights_dm: np.ndarray | None = None  # shape (D_total, n_knots)
        self._bias: float = 0.0
        self._feature_names: list[str] = []
        # Pure-Python hot-path caches populated on fit() / from_dict()
        self._centers_list: list[float] = []
        self._inv_scales_list: list[float] = []
        self._weights_list: list[list[float]] = []
        self._pred_specs: tuple[tuple[float, float, tuple[float, ...]], ...] = ()
        self._n_knots_m1_int: int = self.n_knots - 1
        self._cached_fingerprint: str = ""

    def _sync_python_cache(self) -> None:
        if self._feat_center is None or self._feat_scale is None or self._weights_dm is None:
            self._centers_list = []
            self._inv_scales_list = []
            self._weights_list = []
            self._pred_specs = ()
            self._cached_fingerprint = ""
            return
        self._centers_list = [float(v) for v in self._feat_center.tolist()]
        self._inv_scales_list = [
            (1.0 / float(v)) if (math.isfinite(float(v)) and abs(float(v)) > 1e-12) else 1.0
            for v in self._feat_scale.tolist()
        ]
        self._weights_list = [[float(w) for w in row] for row in self._weights_dm.tolist()]
        self._pred_specs = tuple(
            (c, inv_s, tuple(w))
            for c, inv_s, w in zip(self._centers_list, self._inv_scales_list, self._weights_list, strict=True)
        )
        fp_payload = json.dumps(
            {
                "n_knots": self.n_knots,
                "lags": list(self.lags),
                "lag_grid_sec": round(float(self.lag_grid_sec), 6),
                "max_pred_bps": round(float(self.max_pred_bps), 6),
                "bias": round(float(self._bias), 8),
                "feat_center": [round(float(v), 8) for v in self._centers_list],
                "feat_scale": [round(float(v), 8) for v in self._feat_scale.tolist()],
                "weights": [[round(float(w), 8) for w in row] for row in self._weights_list],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        self._cached_fingerprint = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()[:16]

    def model_fingerprint(self) -> str:
        """Return deterministic lightweight SHA-256 fingerprint of fitted model parameters (cached, zero hot-path cost)."""
        return self._cached_fingerprint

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
        self._sync_python_cache()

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

    def predict_one(self, x_row: np.ndarray | list[float] | tuple[float, ...]) -> float:
        """Ultra-fast (< 3 us) pure-Python single-tick KAN spline evaluation."""
        specs = self._pred_specs
        if not specs:
            if self._weights_dm is None or self._feat_center is None or self._feat_scale is None:
                return 0.0
            self._sync_python_cache()
            specs = self._pred_specs
        seq = x_row.tolist() if (type(x_row) is not list and isinstance(x_row, np.ndarray)) else x_row
        d_tot = len(specs)
        if len(seq) < d_tot:
            return 0.0
        inv_step = self.inv_step
        max_idx = self.n_knots - 2
        n_knots_m1_int = self._n_knots_m1_int
        acc = self._bias
        tanh = math.tanh
        for val, (c, inv_s, wj) in zip(seq, specs, strict=False):
            if val != val:
                return 0.0
            xn = tanh((val - c) * inv_s)
            if -1.0 < xn < 1.0:
                pos = (xn + 1.0) * inv_step
                idx = int(pos)
                if idx > max_idx:
                    idx = max_idx
                w0 = wj[idx]
                acc += w0 + (wj[idx + 1] - w0) * (pos - idx)
            elif xn <= -1.0:
                acc += wj[0]
            elif xn >= 1.0:
                acc += wj[n_knots_m1_int]
            else:
                return 0.0
        if acc - acc != 0.0:
            return 0.0
        mp = self.max_pred_bps
        if acc > mp:
            return mp
        if acc < -mp:
            return -mp
        return acc

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_knots": self.n_knots,
            "lags": list(self.lags),
            "ridge_alpha": self.ridge_alpha,
            "max_pred_bps": self.max_pred_bps,
            "lag_grid_sec": self.lag_grid_sec,
            "fitted": self.is_fitted,
            "feature_names": list(self._feature_names),
            "bias": float(self._bias),
            "feat_center": self._feat_center.tolist() if self._feat_center is not None else None,
            "feat_scale": self._feat_scale.tolist() if self._feat_scale is not None else None,
            "weights_dm": self._weights_dm.tolist() if self._weights_dm is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TemporalKANSplineForecaster:
        obj = cls(
            n_knots=int(payload.get("n_knots", 7)),
            lags=tuple(int(lg) for lg in (payload.get("lags") or (0, 1, 4))),
            ridge_alpha=float(payload.get("ridge_alpha", 5.0)),
            max_pred_bps=float(payload.get("max_pred_bps", 10.0)),
            lag_grid_sec=float(payload.get("lag_grid_sec", 0.0) or 0.0),
        )
        fc = payload.get("feat_center")
        fs = payload.get("feat_scale")
        wdm = payload.get("weights_dm")
        if fc is not None and fs is not None and wdm is not None:
            obj._feat_center = np.asarray(fc, dtype=np.float64)
            obj._feat_scale = np.asarray(fs, dtype=np.float64)
            obj._weights_dm = np.asarray(wdm, dtype=np.float64)
            obj._bias = float(payload.get("bias", 0.0))
            obj._feature_names = [str(n) for n in (payload.get("feature_names") or [])]
            obj._sync_python_cache()
        return obj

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
        full_ic_threshold: float = 0.15,
        zero_ic_threshold: float = 0.05,
        cold_start_scale: float = 0.0,
    ) -> None:
        self.window_size = max(10, int(window_size))
        self.min_samples = max(5, min(self.window_size, int(min_samples)))
        self.full_ic_threshold = float(full_ic_threshold)
        self.zero_ic_threshold = min(float(zero_ic_threshold), self.full_ic_threshold - 1e-4)
        self._inv_ic_span: float = 1.0 / (self.full_ic_threshold - self.zero_ic_threshold)
        self.cold_start_scale = max(0.0, min(1.0, float(cold_start_scale)))
        self._pairs: deque[tuple[float, float]] = deque(maxlen=self.window_size)
        self._cached_snap: AlphaDecaySnapshot | None = None
        self._sum_p: float = 0.0
        self._sum_r: float = 0.0
        self._sum_pp: float = 0.0
        self._sum_rr: float = 0.0
        self._sum_pr: float = 0.0
        self._peak_sum_pp: float = 0.0
        self._peak_sum_rr: float = 0.0
        self._updates_since_resync: int = 0
        self.model_hash: str = ""

    def _resync_sums(self) -> None:
        sp = sr = spp = srr = spr = 0.0
        for p, r in self._pairs:
            sp += p
            sr += r
            spp += p * p
            srr += r * r
            spr += p * r
        self._sum_p = sp
        self._sum_r = sr
        self._sum_pp = spp
        self._sum_rr = srr
        self._sum_pr = spr
        self._peak_sum_pp = spp
        self._peak_sum_rr = srr
        self._updates_since_resync = 0

    def _compute_snapshot(self) -> AlphaDecaySnapshot:
        n = len(self._pairs)
        if n < self.min_samples:
            snap = AlphaDecaySnapshot(samples=n, rolling_ic=0.0, confidence_scale=self.cold_start_scale, decayed=False)
            self._cached_snap = snap
            return snap
        inv_n = 1.0 / n
        mean_p = self._sum_p * inv_n
        mean_r = self._sum_r * inv_n
        var_p = self._sum_pp * inv_n - mean_p * mean_p
        var_r = self._sum_rr * inv_n - mean_r * mean_r
        tol_p = 1e-11 * mean_p * mean_p
        if tol_p < 1e-18:
            tol_p = 1e-18
        tol_r = 1e-11 * mean_r * mean_r
        if tol_r < 1e-18:
            tol_r = 1e-18
        if var_p < -tol_p or var_r < -tol_r:
            self._resync_sums()
            mean_p = self._sum_p * inv_n
            mean_r = self._sum_r * inv_n
            var_p = self._sum_pp * inv_n - mean_p * mean_p
            if var_p < 0.0:
                var_p = 0.0
            var_r = self._sum_rr * inv_n - mean_r * mean_r
            if var_r < 0.0:
                var_r = 0.0
            tol_p = 1e-11 * mean_p * mean_p
            if tol_p < 1e-18:
                tol_p = 1e-18
            tol_r = 1e-11 * mean_r * mean_r
            if tol_r < 1e-18:
                tol_r = 1e-18
        if var_p <= tol_p or var_r <= tol_r:
            ic = 0.0
        else:
            cov = self._sum_pr * inv_n - mean_p * mean_r
            ic = cov / math.sqrt(var_p * var_r)
            if ic - ic != 0.0:
                ic = 0.0
            elif ic > 1.0:
                ic = 1.0
            elif ic < -1.0:
                ic = -1.0
        z_th = self.zero_ic_threshold
        if ic <= z_th:
            scale = 0.0
        elif ic >= self.full_ic_threshold:
            scale = 1.0
        else:
            scale = (ic - z_th) * self._inv_ic_span
        snap = AlphaDecaySnapshot(
            samples=n,
            rolling_ic=round(ic, 4),
            confidence_scale=round(scale, 4),
            decayed=scale <= 0.0,
        )
        self._cached_snap = snap
        return snap

    def update(self, predicted_bps: float, realized_fwd_bps: float) -> AlphaDecaySnapshot:
        if (predicted_bps - predicted_bps == 0.0) and (realized_fwd_bps - realized_fwd_bps == 0.0):
            p = float(predicted_bps) if type(predicted_bps) is not float else predicted_bps
            r = float(realized_fwd_bps) if type(realized_fwd_bps) is not float else realized_fwd_bps
            pairs = self._pairs
            need_resync = False
            if len(pairs) == self.window_size:
                op, or_ = pairs[0]
                op2 = op * op
                or2 = or_ * or_
                if (
                    (op2 > 0.0 and op2 >= 0.25 * self._sum_pp)
                    or (or2 > 0.0 and or2 >= 0.25 * self._sum_rr)
                    or self._sum_pp < 0.1 * self._peak_sum_pp
                    or self._sum_rr < 0.1 * self._peak_sum_rr
                    or self._sum_pp < 0.0
                    or self._sum_rr < 0.0
                ):
                    need_resync = True
                else:
                    self._sum_p -= op
                    self._sum_r -= or_
                    self._sum_pp -= op2
                    self._sum_rr -= or2
                    self._sum_pr -= op * or_
            pairs.append((p, r))
            if need_resync or self._updates_since_resync >= 511:
                self._resync_sums()
            else:
                self._sum_p += p
                self._sum_r += r
                pp = p * p
                rr = r * r
                self._sum_pp += pp
                self._sum_rr += rr
                self._sum_pr += p * r
                if self._sum_pp > self._peak_sum_pp:
                    self._peak_sum_pp = self._sum_pp
                if self._sum_rr > self._peak_sum_rr:
                    self._peak_sum_rr = self._sum_rr
                self._updates_since_resync += 1
            return self._compute_snapshot()
        return self.snapshot()

    def snapshot(self) -> AlphaDecaySnapshot:
        if self._cached_snap is not None:
            return self._cached_snap
        return self._compute_snapshot()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "window_size": self.window_size,
            "min_samples": self.min_samples,
            "full_ic_threshold": self.full_ic_threshold,
            "zero_ic_threshold": self.zero_ic_threshold,
            "cold_start_scale": self.cold_start_scale,
            "pairs": [[float(p), float(r)] for p, r in self._pairs],
        }
        if self.model_hash:
            out["model_hash"] = self.model_hash
        return out

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RollingAlphaDecayMonitor:
        # Force-upgrade legacy weak IC gates (0.03/0.08 or non-zero cold_start_scale) to Wave-4 hardened floors.
        raw_zero = float(payload.get("zero_ic_threshold", 0.05))
        raw_full = float(payload.get("full_ic_threshold", 0.15))
        eff_zero = max(0.05, raw_zero) if math.isfinite(raw_zero) else 0.05
        eff_full = max(0.15, raw_full, eff_zero + 0.05) if math.isfinite(raw_full) else max(0.15, eff_zero + 0.05)
        mon = cls(
            window_size=int(payload.get("window_size", 100)),
            min_samples=int(payload.get("min_samples", 20)),
            full_ic_threshold=eff_full,
            zero_ic_threshold=eff_zero,
            cold_start_scale=0.0,
        )
        mon.model_hash = str(payload.get("model_hash") or "").strip()
        for item in payload.get("pairs") or []:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                p, r = float(item[0]), float(item[1])
                if math.isfinite(p) and math.isfinite(r):
                    mon._pairs.append((p, r))
        mon._resync_sums()
        return mon


def extract_lob_features_from_snapshot(book: Any) -> list[float]:
    """Extract causal 4-feature vector ``[imbalance1, imbalance5, micro_disp_bps, spread_bps]``."""
    if isinstance(book, dict):
        bid_sz1 = float(book.get("bid_sz1", 0.0) or 0.0)
        ask_sz1 = float(book.get("ask_sz1", 0.0) or 0.0)
        imb5 = float(book.get("imbalance5", 0.0) or 0.0)
        mid_px = float(book.get("mid_px", 0.0) or 0.0)
        micro = float(book.get("microprice", mid_px) or mid_px)
        spread_bps = float(book.get("book_spread_bps", book.get("spread_bps", 0.0)) or 0.0)
    else:
        bid_sz1 = float(book.bid_sz1)
        ask_sz1 = float(book.ask_sz1)
        imb5 = float(book.imbalance5)
        mid_px = float(book.mid_px)
        micro = float(book.microprice)
        spread_bps = float(book.book_spread_bps)
    tot1 = bid_sz1 + ask_sz1
    imb1 = (bid_sz1 - ask_sz1) / tot1 if (tot1 > 0.0 and math.isfinite(tot1)) else 0.0
    micro_disp_bps = (
        ((micro - mid_px) / mid_px * 1e4)
        if (mid_px > 0.0 and math.isfinite(mid_px) and math.isfinite(micro))
        else 0.0
    )
    if not math.isfinite(imb5):
        imb5 = 0.0
    if not math.isfinite(spread_bps):
        spread_bps = 0.0
    return [imb1, imb5, micro_disp_bps, spread_bps]


class OnlineTKANEngine:
    """Zero-allocation hot-path wrapper combining T-KAN spline inference, lag buffer, and +5s IC decay gate."""

    def __init__(
        self,
        forecaster: TemporalKANSplineForecaster | None = None,
        monitor: RollingAlphaDecayMonitor | None = None,
        *,
        horizon_ms: int = 5_000,
        max_pending: int = 4_096,
        max_horizon_ms: int | None = None,
        decimate_monitor_updates: bool = True,
    ) -> None:
        self.forecaster = forecaster or TemporalKANSplineForecaster()
        self.monitor = monitor or RollingAlphaDecayMonitor()
        self.horizon_ms = max(100, int(horizon_ms))
        self.max_horizon_ms = (
            max(self.horizon_ms, int(max_horizon_ms))
            if max_horizon_ms is not None
            else max(self.horizon_ms * 4, 20_000)
        )
        self.decimate_monitor_updates = bool(decimate_monitor_updates)
        self._last_mon_update_ms: int = 0
        self._max_lag = max(self.forecaster.lags) if self.forecaster.lags else 0
        self._max_lag_p1 = self._max_lag + 1
        self._lag_buf: deque[list[float]] = deque(maxlen=self._max_lag_p1)
        self._pending: deque[tuple[int, float, float]] = deque(maxlen=max(64, int(max_pending)))
        self._last_tick_ms: int = 0
        self._lag_grid_ms: int = max(0, int(round(float(self.forecaster.lag_grid_sec) * 1000.0)))
        self._last_lag_bucket: int = -1
        self._last_decay_snap: AlphaDecaySnapshot = self.monitor.snapshot()
        self._last_raw_pred_bps: float = 0.0
        self._last_tilt_bps: float = 0.0
        self._lags = self.forecaster.lags
        self._lag_neg_idx: tuple[int, ...] = tuple(-1 - lg for lg in self._lags)
        self._x_buf: list[float] = [0.0] * (4 * len(self._lags))
        self.model_hash: str = self.forecaster.model_fingerprint()
        self.state_reset_for_new_model: bool = False
        if self.model_hash and not self.monitor.model_hash:
            self.monitor.model_hash = self.model_hash

    @property
    def last_decay_snapshot(self) -> AlphaDecaySnapshot:
        return self._last_decay_snap

    @property
    def last_raw_pred_bps(self) -> float:
        return self._last_raw_pred_bps

    @property
    def last_tilt_bps(self) -> float:
        return self._last_tilt_bps

    def on_tick(
        self,
        book: Any,
        *,
        ts_ms: int | None = None,
        mid_px: float | None = None,
    ) -> tuple[float, AlphaDecaySnapshot]:
        """Advance lag buffer, mature ``+horizon_ms`` realized outcomes, and return ``(tilt_bps, decay_snap)``."""
        is_dict = type(book) is dict or isinstance(book, dict)
        if is_dict:
            t_ms = int(book["observed_ms"]) if ts_ms is None else int(ts_ms)
            cur_mid = float(book["mid_px"]) if mid_px is None else float(mid_px)
            bid_sz1 = float(book.get("bid_sz1", 0.0) or 0.0)
            ask_sz1 = float(book.get("ask_sz1", 0.0) or 0.0)
            imb5 = float(book.get("imbalance5", 0.0) or 0.0)
            micro = float(book.get("microprice", cur_mid) or cur_mid)
            spread_bps = float(book.get("book_spread_bps", book.get("spread_bps", 0.0)) or 0.0)
            mid_for_disp = float(book.get("mid_px", 0.0) or 0.0)
        else:
            t_ms = book.observed_ms if ts_ms is None else int(ts_ms)
            b_mid = book.mid_px
            cur_mid = b_mid if mid_px is None else float(mid_px)
            bid_sz1 = book.bid_sz1
            ask_sz1 = book.ask_sz1
            imb5 = book.imbalance5
            micro = book.microprice
            spread_bps = book.book_spread_bps
            mid_for_disp = b_mid

        pending = self._pending
        horizon_ms = self.horizon_ms
        max_horizon_ms = self.max_horizon_ms
        matured = False
        cur_mid_valid = (cur_mid - cur_mid == 0.0) and cur_mid > 0.0
        mon = self.monitor
        if cur_mid_valid and pending:
            decimate = self.decimate_monitor_updates
            while pending and (t_ms - pending[0][0]) >= horizon_ms:
                p_ts, p_mid, p_pred = pending.popleft()
                if (t_ms - p_ts) > max_horizon_ms:
                    continue
                if decimate and self._last_mon_update_ms > 0 and (t_ms - self._last_mon_update_ms) < horizon_ms:
                    continue
                if p_mid > 0.0 and (p_mid - p_mid == 0.0) and (p_pred - p_pred == 0.0):
                    realized_bps = (cur_mid - p_mid) / p_mid * 1e4
                    if realized_bps - realized_bps == 0.0:
                        self._last_decay_snap = mon.update(p_pred, realized_bps)
                        self._last_mon_update_ms = t_ms
                        matured = True
        if not matured:
            cached_snap = mon._cached_snap
            self._last_decay_snap = cached_snap if cached_snap is not None else mon.snapshot()

        if self._last_tick_ms > 0 and t_ms > self._last_tick_ms and (t_ms - self._last_tick_ms) > max_horizon_ms:
            self._lag_buf.clear()
            self._last_lag_bucket = -1
        if t_ms > 0:
            self._last_tick_ms = t_ms

        tot1 = bid_sz1 + ask_sz1
        imb1 = (bid_sz1 - ask_sz1) / tot1 if (tot1 > 0.0 and tot1 - tot1 == 0.0) else 0.0
        micro_disp_bps = (
            ((micro - mid_for_disp) / mid_for_disp * 1e4)
            if (mid_for_disp > 0.0 and (mid_for_disp - mid_for_disp == 0.0) and (micro - micro == 0.0))
            else 0.0
        )
        if imb5 - imb5 != 0.0:
            imb5 = 0.0
        if spread_bps - spread_bps != 0.0:
            spread_bps = 0.0

        lag_buf = self._lag_buf
        max_len = self._max_lag_p1
        grid_ms = self._lag_grid_ms
        if grid_ms > 0 and t_ms > 0:
            cur_bucket = t_ms // grid_ms
            last_bucket = self._last_lag_bucket
            if last_bucket >= 0 and cur_bucket <= last_bucket and lag_buf:
                # Same time bucket (or delayed packet): update current lag-0 slot in place without shifting historical second-lags.
                if cur_bucket == last_bucket:
                    slot = lag_buf[-1]
                    slot[0] = imb1
                    slot[1] = imb5
                    slot[2] = micro_disp_bps
                    slot[3] = spread_bps
                buf_full = len(lag_buf) == max_len
            else:
                if last_bucket >= 0 and lag_buf:
                    missed = cur_bucket - last_bucket - 1
                    if missed > 3:
                        lag_buf.clear()
                    elif missed > 0:
                        prev_row = lag_buf[-1]
                        fill_n = missed if missed < max_len else max_len
                        for _ in range(fill_n):
                            if len(lag_buf) == max_len:
                                slot = lag_buf.popleft()
                                slot[0] = prev_row[0]
                                slot[1] = prev_row[1]
                                slot[2] = prev_row[2]
                                slot[3] = prev_row[3]
                                lag_buf.append(slot)
                            else:
                                lag_buf.append([prev_row[0], prev_row[1], prev_row[2], prev_row[3]])
                if len(lag_buf) == max_len:
                    slot = lag_buf.popleft()
                    slot[0] = imb1
                    slot[1] = imb5
                    slot[2] = micro_disp_bps
                    slot[3] = spread_bps
                    lag_buf.append(slot)
                    buf_full = True
                else:
                    lag_buf.append([imb1, imb5, micro_disp_bps, spread_bps])
                    buf_full = len(lag_buf) == max_len
                self._last_lag_bucket = cur_bucket
        else:
            if len(lag_buf) == max_len:
                slot = lag_buf.popleft()
                slot[0] = imb1
                slot[1] = imb5
                slot[2] = micro_disp_bps
                slot[3] = spread_bps
                lag_buf.append(slot)
                buf_full = True
            else:
                lag_buf.append([imb1, imb5, micro_disp_bps, spread_bps])
                buf_full = len(lag_buf) == max_len

        fc = self.forecaster
        if not fc._pred_specs and fc._weights_dm is None:
            self._last_raw_pred_bps = 0.0
            self._last_tilt_bps = 0.0
            return 0.0, self._last_decay_snap

        x_buf = self._x_buf
        k = 0
        if buf_full:
            for neg_i in self._lag_neg_idx:
                row = lag_buf[neg_i]
                x_buf[k] = row[0]
                x_buf[k + 1] = row[1]
                x_buf[k + 2] = row[2]
                x_buf[k + 3] = row[3]
                k += 4
        else:
            buf_len = len(lag_buf)
            first_row = lag_buf[0]
            for lg in self._lags:
                row = lag_buf[-1 - lg] if lg < buf_len else first_row
                x_buf[k] = row[0]
                x_buf[k + 1] = row[1]
                x_buf[k + 2] = row[2]
                x_buf[k + 3] = row[3]
                k += 4

        raw_pred = fc.predict_one(x_buf)
        self._last_raw_pred_bps = raw_pred
        if t_ms > 0 and cur_mid_valid and (raw_pred - raw_pred == 0.0):
            pending.append((t_ms, cur_mid, raw_pred))

        snap = self._last_decay_snap
        eff_tilt = 0.0 if snap.decayed else raw_pred * snap.confidence_scale
        self._last_tilt_bps = eff_tilt
        return eff_tilt, snap

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "horizon_ms": self.horizon_ms,
            "last_tick_ms": self._last_tick_ms,
            "last_lag_bucket": self._last_lag_bucket,
            "last_mon_update_ms": self._last_mon_update_ms,
            "lag_buf": [list(row) for row in self._lag_buf],
            "pending": [[int(t), float(m), float(p)] for t, m, p in self._pending],
            "monitor": self.monitor.to_dict(),
        }
        if self.model_hash:
            out["model_hash"] = self.model_hash
        return out

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._last_tick_ms = int(state.get("last_tick_ms") or 0)
        self._last_mon_update_ms = int(state.get("last_mon_update_ms") or 0)
        raw_lb = state.get("last_lag_bucket")
        if raw_lb is not None:
            self._last_lag_bucket = int(raw_lb)
        elif self._lag_grid_ms > 0 and self._last_tick_ms > 0:
            self._last_lag_bucket = self._last_tick_ms // self._lag_grid_ms
        else:
            self._last_lag_bucket = -1
        self._lag_buf.clear()
        for row in state.get("lag_buf") or []:
            if isinstance(row, (list, tuple)) and len(row) == 4:
                vals = [float(v) for v in row]
                self._lag_buf.append([v if math.isfinite(v) else 0.0 for v in vals])
        self._pending.clear()
        prev_hash = str(state.get("model_hash") or "").strip()
        mon_state = state.get("monitor")
        if not prev_hash and isinstance(mon_state, dict):
            prev_hash = str(mon_state.get("model_hash") or "").strip()
        model_changed = bool(prev_hash and self.model_hash and prev_hash != self.model_hash)
        self.state_reset_for_new_model = model_changed
        if model_changed:
            # New T-KAN weights were fitted -> drop obsolete predictions & decayed IC history so the new model starts fresh.
            self.monitor = RollingAlphaDecayMonitor(
                window_size=self.monitor.window_size,
                min_samples=self.monitor.min_samples,
                full_ic_threshold=self.monitor.full_ic_threshold,
                zero_ic_threshold=self.monitor.zero_ic_threshold,
                cold_start_scale=self.monitor.cold_start_scale,
            )
            self.monitor.model_hash = self.model_hash
            self._last_decay_snap = self.monitor.snapshot()
            return
        for item in state.get("pending") or []:
            if isinstance(item, (list, tuple)) and len(item) == 3:
                t_i, m_f, p_f = int(item[0]), float(item[1]), float(item[2])
                if math.isfinite(m_f) and m_f > 0.0 and math.isfinite(p_f):
                    self._pending.append((t_i, m_f, p_f))
        if isinstance(mon_state, dict):
            restored_mon = RollingAlphaDecayMonitor.from_dict(mon_state)
            if self.model_hash:
                restored_mon.model_hash = self.model_hash
            self.monitor = restored_mon
            self._last_decay_snap = restored_mon.snapshot()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """PID- and thread-safe atomic JSON persistence with guaranteed temp-file cleanup."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def save_tkan_models_atomic(
    path: Path,
    models: dict[str, TemporalKANSplineForecaster | dict[str, Any]],
    *,
    warmup_pairs_by_coin: dict[str, list[tuple[float, float]]] | None = None,
) -> None:
    """Persist fitted ``TemporalKANSplineForecaster`` weights atomically to JSON."""
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = dict(loaded)
        except Exception:
            existing = {}
    wp_map = warmup_pairs_by_coin or {}
    out: dict[str, Any] = dict(existing)
    for coin, model in models.items():
        if isinstance(model, TemporalKANSplineForecaster):
            if not model.is_fitted:
                continue
            doc = model.to_dict()
            prev_coin = existing.get(coin) if isinstance(existing.get(coin), dict) else {}
            if coin in wp_map and wp_map[coin]:
                doc["warmup_ic_pairs"] = [[round(float(p), 6), round(float(r), 6)] for p, r in wp_map[coin][-50:]]
            elif isinstance(prev_coin.get("warmup_ic_pairs"), list):
                doc["warmup_ic_pairs"] = prev_coin["warmup_ic_pairs"]
            out[str(coin)] = doc
        elif isinstance(model, dict) and model.get("weights_dm") is not None:
            doc = dict(model)
            if coin in wp_map and wp_map[coin] and "warmup_ic_pairs" not in doc:
                doc["warmup_ic_pairs"] = [[round(float(p), 6), round(float(r), 6)] for p, r in wp_map[coin][-50:]]
            out[str(coin)] = doc
    if out:
        _atomic_write_json(path, out)


def load_tkan_models(
    paths: Iterable[Path],
    *,
    coins: Iterable[str] | None = None,
) -> tuple[dict[str, TemporalKANSplineForecaster], dict[str, list[tuple[float, float]]]]:
    """Load fitted ``TemporalKANSplineForecaster`` models and optional causal warmup IC pairs."""
    allowed = {str(c) for c in coins} if coins is not None else None
    tkan_map: dict[str, TemporalKANSplineForecaster] = {}
    warmup_map: dict[str, list[tuple[float, float]]] = {}
    for tm_path in paths:
        if not tm_path.is_file():
            continue
        try:
            loaded = json.loads(tm_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(loaded, dict):
            continue
        for tm_coin, tm_payload in loaded.items():
            c_key = str(tm_coin)
            if allowed is not None and c_key not in allowed:
                continue
            if c_key in tkan_map or not isinstance(tm_payload, dict):
                continue
            try:
                fc_obj = TemporalKANSplineForecaster.from_dict(tm_payload)
            except Exception:
                continue
            if not fc_obj.is_fitted:
                continue
            tkan_map[c_key] = fc_obj
            raw_wp = tm_payload.get("warmup_ic_pairs")
            if isinstance(raw_wp, list):
                wp_list: list[tuple[float, float]] = []
                for item in raw_wp:
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        try:
                            p_f, r_f = float(item[0]), float(item[1])
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(p_f) and math.isfinite(r_f):
                            wp_list.append((p_f, r_f))
                if wp_list:
                    warmup_map[c_key] = wp_list
    return tkan_map, warmup_map


def save_alpha_decay_monitors_atomic(
    path: Path,
    monitors: dict[str, RollingAlphaDecayMonitor | dict[str, Any]],
) -> None:
    """Persist per-coin ``RollingAlphaDecayMonitor`` observations atomically across ticks."""
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = dict(loaded)
        except Exception:
            existing = {}
    out: dict[str, Any] = dict(existing)
    for coin, mon in monitors.items():
        if isinstance(mon, RollingAlphaDecayMonitor):
            out[str(coin)] = mon.to_dict()
        elif isinstance(mon, dict) and isinstance(mon.get("pairs"), list):
            out[str(coin)] = dict(mon)
    if out:
        _atomic_write_json(path, out)


def load_alpha_decay_monitors(path: Path) -> dict[str, RollingAlphaDecayMonitor]:
    """Load persisted per-coin ``RollingAlphaDecayMonitor`` instances from JSON."""
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(loaded, dict):
        return {}
    out: dict[str, RollingAlphaDecayMonitor] = {}
    for coin, payload in loaded.items():
        if not isinstance(payload, dict):
            continue
        try:
            out[str(coin)] = RollingAlphaDecayMonitor.from_dict(payload)
        except Exception:
            continue
    return out
