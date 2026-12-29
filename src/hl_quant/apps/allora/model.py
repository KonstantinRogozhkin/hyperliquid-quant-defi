"""Hybrid 15m Volatility model (55% HAR-SHAR-Clock Ridge + 45% LightGBM/HGB Gamma).

Pure NumPy/SciPy/scikit-learn module (with optional LightGBM): zero wall-clock reads and zero network I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
import os
from pathlib import Path
import pickle
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler

MODEL_SCHEMA_VERSION = 2


def compute_vol_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute official Allora Forge volatility metrics (matching ``model_grid_retrain.py``)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    mask = np.isfinite(yt) & np.isfinite(yp) & (yt > 0.0) & (yp > 0.0)
    if int(mask.sum()) < 3:
        return {
            "pearson_r": 0.0,
            "spearman_rho": 0.0,
            "r2": 0.0,
            "rmse": 0.0,
            "qlike": 0.0,
            "cal_ratio": 0.0,
            "composite_score": 0.0,
            "n_samples": float(mask.sum()),
        }
    yt, yp = yt[mask], yp[mask]
    r_val = float(np.asarray(pearsonr(yt, yp)[0], dtype=np.float64)) if float(np.std(yt)) > 0.0 and float(np.std(yp)) > 0.0 else 0.0
    rho_val = float(np.asarray(spearmanr(yt, yp)[0], dtype=np.float64)) if float(np.std(yt)) > 0.0 and float(np.std(yp)) > 0.0 else 0.0
    if not np.isfinite(r_val):
        r_val = 0.0
    if not np.isfinite(rho_val):
        rho_val = 0.0
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    ratio = yt / yp
    qlike = float(np.mean(ratio - np.log(ratio) - 1.0))
    std_yt = float(np.std(yt))
    cal_ratio = float(np.std(yp)) / std_yt if std_yt > 0.0 else 0.0
    composite = r2 - 0.5 * qlike - 0.3 * abs(1.0 - cal_ratio)
    return {
        "pearson_r": round(r_val, 6),
        "spearman_rho": round(rho_val, 6),
        "r2": round(r2, 6),
        "rmse": round(rmse, 8),
        "qlike": round(qlike, 6),
        "cal_ratio": round(cal_ratio, 6),
        "composite_score": round(composite, 6),
        "n_samples": float(len(yt)),
    }


@dataclass
class HybridVolModel:
    """Two-leg volatility predictor: linear Ridge on spot features + Gamma LightGBM/HGB on spot+micro."""

    spot_cols: list[str]
    micro_cols: list[str]
    ridge_weight: float = 0.55
    ridge_alpha: float = 50.0
    min_vol_floor: float = 1e-4
    schema_version: int = MODEL_SCHEMA_VERSION
    scaler: RobustScaler | None = None
    ridge: Ridge | None = None
    hgb_gamma: Any | None = None
    nonlinear_backend_: str = "hgb_gamma"
    floor_: float = 1e-4
    cap_: float = 0.25

    def fit(self, X_spot: np.ndarray, X_micro: np.ndarray, y: np.ndarray) -> HybridVolModel:
        Xs = np.asarray(X_spot, dtype=np.float64)
        Xm = np.asarray(X_micro, dtype=np.float64)
        yt = np.asarray(y, dtype=np.float64).ravel()
        valid = np.isfinite(yt) & (yt > 0.0) & np.all(np.isfinite(Xs), axis=1) & np.all(np.isfinite(Xm), axis=1)
        if int(valid.sum()) < 100:
            raise ValueError(f"Insufficient valid rows to fit HybridVolModel: {int(valid.sum())}")
        Xv_s = Xs[valid]
        Xv_m = Xm[valid]
        yv = np.clip(yt[valid], 1e-6, None)

        scaler = RobustScaler()
        Xs_scaled = scaler.fit_transform(Xv_s)
        ridge = Ridge(alpha=self.ridge_alpha)
        ridge.fit(Xs_scaled, yv)

        X_full = np.hstack([Xv_s, Xv_m])
        min_leaf = min(50, max(10, len(yv) // 10))
        if len(yv) >= 200 and importlib.util.find_spec("lightgbm") is not None:
            lgb = importlib.import_module("lightgbm")
            model_g: Any = lgb.LGBMRegressor(
                objective="gamma",
                n_estimators=500,
                learning_rate=0.03,
                num_leaves=31,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                min_child_samples=min_leaf,
                random_state=42,
                n_jobs=4,
                verbose=-1,
            )
            backend = "lightgbm_gamma"
        else:
            model_g = HistGradientBoostingRegressor(
                loss="gamma",
                max_depth=5,
                learning_rate=0.04,
                max_iter=200,
                min_samples_leaf=min_leaf,
                l2_regularization=2.0,
                random_state=42,
            )
            backend = "hgb_gamma"
        model_g.fit(X_full, yv)

        self.scaler = scaler
        self.ridge = ridge
        self.hgb_gamma = model_g
        self.nonlinear_backend_ = backend
        self.floor_ = max(self.min_vol_floor, float(np.quantile(yv, 0.005)))
        self.cap_ = max(self.floor_ * 10.0, float(np.quantile(yv, 0.999) * 2.5))
        return self

    def predict(self, X_spot: np.ndarray, X_micro: np.ndarray) -> np.ndarray:
        if self.scaler is None or self.ridge is None or self.hgb_gamma is None:
            raise RuntimeError("HybridVolModel must be fitted or loaded before calling predict()")
        Xs = np.nan_to_num(np.asarray(X_spot, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xm = np.nan_to_num(np.asarray(X_micro, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        pred_r = np.asarray(self.ridge.predict(self.scaler.transform(Xs)), dtype=np.float64)
        pred_g = np.asarray(self.hgb_gamma.predict(np.hstack([Xs, Xm])), dtype=np.float64)
        blended = self.ridge_weight * pred_r + (1.0 - self.ridge_weight) * pred_g
        return np.clip(blended, self.floor_, self.cap_)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "model": self,
        }
        with tmp.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: Path) -> HybridVolModel:
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        if not isinstance(payload, dict) or payload.get("schema_version") not in (1, MODEL_SCHEMA_VERSION):
            raise ValueError(f"Unsupported HybridVolModel artifact schema in {path}")
        model = payload.get("model")
        if not isinstance(model, cls):
            raise ValueError(f"Invalid HybridVolModel artifact object in {path}")
        return model
