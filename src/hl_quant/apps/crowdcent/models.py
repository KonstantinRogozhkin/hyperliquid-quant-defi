"""v3 Grandmaster multi-family ranker engine for CrowdCent ``hyperliquid-ranking``.

Zero external dependencies beyond NumPy, Pandas, and scikit-learn:
- Lag-dynamics feature engineering (180 base -> 360 features: vel5, vel15, acc, std).
- Exponential recency sample weights to adapt to evolving Hyperliquid market regimes.
- NDCG@40 tail-emphasis sample weights aligning tree splits with top-40 relevance.
- Cross-sectional PCA feature neutralization to boost ICIR and Unique Percentile.
- 5-head multi-family ensemble: multi-alpha Ridge, smooth HGB, deep HGB, NDCG-weighted HGB, MLP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from hl_quant.common.degradation import note_degraded

__all__ = [
    "CHAMPION_HEAD_WEIGHTS",
    "NEURAL_LINEAR_HEAD_WEIGHTS",
    "GrandmasterEnsemble",
    "augment_v3_lag_features",
    "compute_ndcg_tail_weights",
    "compute_recency_weights",
    "neutralize_predictions",
]

CHAMPION_HEAD_WEIGHTS: dict[str, float] = {
    "ridge": 0.22,
    "hgb_smooth": 0.22,
    "hgb_deep": 0.18,
    "hgb_ndcg": 0.23,
    "mlp": 0.15,
}

NEURAL_LINEAR_HEAD_WEIGHTS: dict[str, float] = {
    "ridge": 0.50,
    "mlp": 0.50,
}


def _rank_01(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return arr
    ranks = pd.Series(arr).rank(method="average").to_numpy(dtype=np.float64)
    return np.clip((ranks - 0.5) / float(n), 1e-6, 1.0 - 1e-6)


def augment_v3_lag_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Expand 180 base ``feature_{n}_lag{0,5,10,15}`` columns into 360 lag-dynamics features.

    Appends strictly row-wise (zero cross-row/future leakage) velocity, acceleration, and
    dispersion across the 4 available lags for each base feature index ``n``.
    """
    base_cols = sorted(c for c in df.columns if c.startswith("feature_"))
    if not base_cols:
        return df.copy(), []

    # Discover numeric feature indices that have all 4 lags
    by_idx: dict[int, dict[int, str]] = {}
    for col in base_cols:
        parts = col.split("_")
        if len(parts) == 3 and parts[0] == "feature" and parts[2].startswith("lag"):
            try:
                f_idx = int(parts[1])
                lag = int(parts[2][3:])
            except ValueError as exc:
                note_degraded(__name__, "parse_lag_feature_name", exc)
                continue
            by_idx.setdefault(f_idx, {})[lag] = col

    extra: dict[str, np.ndarray] = {}
    for f_idx in sorted(by_idx):
        lags = by_idx[f_idx]
        if not all(lg in lags for lg in (0, 5, 10, 15)):
            continue
        l0 = np.nan_to_num(df[lags[0]].to_numpy(dtype=np.float64), nan=0.5)
        l5 = np.nan_to_num(df[lags[5]].to_numpy(dtype=np.float64), nan=0.5)
        l10 = np.nan_to_num(df[lags[10]].to_numpy(dtype=np.float64), nan=0.5)
        l15 = np.nan_to_num(df[lags[15]].to_numpy(dtype=np.float64), nan=0.5)
        extra[f"vel5_{f_idx}"] = l0 - l5
        extra[f"vel15_{f_idx}"] = l0 - l15
        extra[f"acc_{f_idx}"] = (l0 - l5) - (l5 - l10)
        stacked = np.vstack([l0, l5, l10, l15])
        extra[f"std_{f_idx}"] = np.std(stacked, axis=0)

    if not extra:
        return df[base_cols].copy(), base_cols

    out = pd.concat([df[base_cols].reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    all_cols = [*base_cols, *extra.keys()]
    return out, all_cols


def compute_recency_weights(
    dates: pd.Series | pd.DatetimeIndex | np.ndarray,
    *,
    half_life_days: float | None = 540.0,
    min_weight: float = 0.05,
) -> np.ndarray:
    """Exponential time-decay sample weights in ``[min_weight, 1.0]``."""
    ts = pd.to_datetime(pd.Series(dates)).dt.tz_localize(None).dt.normalize()
    n = len(ts)
    if n == 0:
        return np.array([], dtype=np.float64)
    if half_life_days is None or not math.isfinite(float(half_life_days)) or float(half_life_days) <= 0.0:
        return np.ones(n, dtype=np.float64)
    max_dt = ts.max()
    age_days = (max_dt - ts).dt.total_seconds().to_numpy(dtype=np.float64) / 86_400.0
    age_days = np.maximum(0.0, age_days)
    decay = math.log(2.0) / float(half_life_days)
    weights = np.exp(-decay * age_days)
    return np.clip(weights, float(min_weight), 1.0)


def compute_ndcg_tail_weights(y: np.ndarray, *, tail_power: float = 2.0) -> np.ndarray:
    """Tail-emphasis sample weights prioritizing top-quartile items for NDCG@40."""
    arr = np.asarray(y, dtype=np.float64)
    centered = np.clip(2.0 * np.nan_to_num(arr, nan=0.5) - 1.0, -1.0, 1.0)
    w = 1.0 + max(0.0, float(tail_power)) * (centered * centered)
    top_q = np.where(np.isfinite(arr) & (arr >= 0.75), 1.5, 1.0)
    return w * top_q


def neutralize_predictions(
    preds: np.ndarray,
    features: np.ndarray,
    *,
    proportion: float = 0.20,
    n_components: int = 12,
) -> np.ndarray:
    """Remove ``proportion`` of cross-sectional prediction exposure to top PCA feature factors."""
    p = np.asarray(preds, dtype=np.float64)
    prop = max(0.0, min(1.0, float(proportion)))
    n = len(p)
    if prop <= 1e-12 or n < 10:
        return p.copy()

    x = np.nan_to_num(np.asarray(features, dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    if x.ndim != 2 or x.shape[0] != n or x.shape[1] == 0:
        return p.copy()

    p_c = p - float(np.mean(p))
    x_c = x - np.mean(x, axis=0, keepdims=True)
    sd = np.std(x_c, axis=0, keepdims=True)
    valid_cols = (sd[0] > 1e-8)
    if not np.any(valid_cols):
        return p.copy()
    x_std = x_c[:, valid_cols] / sd[:, valid_cols]

    k = min(max(1, int(n_components)), n - 2, x_std.shape[1])
    try:
        u, _s, _vt = np.linalg.svd(x_std, full_matrices=False)
    except np.linalg.LinAlgError:
        return p.copy()
    basis = u[:, :k]
    exposure = basis @ (basis.T @ p_c)
    return p_c - prop * exposure


@dataclass
class GrandmasterEnsemble:
    """5-head multi-family ranker (Ridge + 3 diverse HGB heads + MLP) with recency & NDCG weighting."""

    recency_half_life_days: float = 540.0
    ndcg_tail_power: float = 2.0
    random_seed: int = 42
    hgb_max_iter: int = 200
    mlp_max_iter: int = 20
    include_mlp: bool = True
    _scaler: StandardScaler = field(init=False, repr=False)
    _ridge_a: Ridge = field(init=False, repr=False)
    _ridge_b: Ridge = field(init=False, repr=False)
    _hgb_smooth: HistGradientBoostingRegressor = field(init=False, repr=False)
    _hgb_deep: HistGradientBoostingRegressor = field(init=False, repr=False)
    _hgb_ndcg: HistGradientBoostingRegressor = field(init=False, repr=False)
    _mlp: MLPRegressor | None = field(init=False, default=None, repr=False)
    _fitted: bool = field(init=False, default=False, repr=False)

    def __post_init__(self) -> None:
        seed = int(self.random_seed)
        self._scaler = StandardScaler()
        self._ridge_a = Ridge(alpha=1000.0)
        self._ridge_b = Ridge(alpha=5000.0)
        self._hgb_smooth = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.025,
            max_iter=int(self.hgb_max_iter),
            l2_regularization=15.0,
            max_features=0.40,
            min_samples_leaf=80,
            random_state=seed,
        )
        self._hgb_deep = HistGradientBoostingRegressor(
            max_depth=5,
            learning_rate=0.025,
            max_iter=int(self.hgb_max_iter),
            l2_regularization=25.0,
            max_features=0.35,
            min_samples_leaf=60,
            random_state=seed + 1,
        )
        self._hgb_ndcg = HistGradientBoostingRegressor(
            max_depth=4,
            learning_rate=0.025,
            max_iter=int(self.hgb_max_iter),
            l2_regularization=15.0,
            max_features=0.40,
            min_samples_leaf=60,
            random_state=seed + 2,
        )
        self._mlp = (
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                alpha=1.0,
                batch_size=512,  # type: ignore[arg-type]
                max_iter=int(self.mlp_max_iter),
                early_stopping=True,
                learning_rate_init=0.001,
                random_state=seed + 3,
            )
            if self.include_mlp
            else None
        )

    def fit(
        self,
        x_df: pd.DataFrame,
        y: np.ndarray,
        *,
        dates: pd.Series | pd.DatetimeIndex | np.ndarray | None = None,
    ) -> GrandmasterEnsemble:
        x_arr = np.nan_to_num(x_df.to_numpy(dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
        y_arr = np.asarray(y, dtype=np.float64)
        mask = np.isfinite(y_arr)
        x_fit = x_arr[mask]
        y_fit = y_arr[mask]
        if len(y_fit) < 40:
            raise ValueError(f"Insufficient training samples for GrandmasterEnsemble: {len(y_fit)}")

        eff_dates = dates if dates is not None else (x_df.index if isinstance(x_df.index, pd.DatetimeIndex) else None)
        if eff_dates is not None:
            d_arr = pd.Series(eff_dates).iloc[np.flatnonzero(mask)]
            d_ts = pd.to_datetime(d_arr, errors="coerce")
            order = np.argsort(d_ts.to_numpy(dtype="datetime64[ns]"), kind="mergesort")
            x_fit = x_fit[order]
            y_fit = y_fit[order]
            d_arr = d_arr.iloc[order]
            rec_w = compute_recency_weights(d_arr, half_life_days=self.recency_half_life_days)
        else:
            rec_w = np.ones(len(y_fit), dtype=np.float64)

        ndcg_w = rec_w * compute_ndcg_tail_weights(y_fit, tail_power=self.ndcg_tail_power)
        x_scaled = self._scaler.fit_transform(x_fit)

        self._ridge_a.fit(x_scaled, y_fit, sample_weight=rec_w)
        self._ridge_b.fit(x_scaled, y_fit, sample_weight=rec_w)
        self._hgb_smooth.fit(x_fit, y_fit, sample_weight=rec_w)
        self._hgb_deep.fit(x_fit, y_fit, sample_weight=rec_w)
        self._hgb_ndcg.fit(x_fit, y_fit, sample_weight=ndcg_w)

        if self._mlp is not None:
            # Cap MLP training rows to the most recent 80k samples (natural recency bias + speed)
            max_mlp_rows = 80_000
            if len(y_fit) > max_mlp_rows:
                self._mlp.fit(x_scaled[-max_mlp_rows:], y_fit[-max_mlp_rows:])
            else:
                self._mlp.fit(x_scaled, y_fit)

        self._fitted = True
        return self

    def predict_heads(self, x_df: pd.DataFrame) -> dict[str, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("GrandmasterEnsemble must be fitted before predict_heads()")
        x_arr = np.nan_to_num(x_df.to_numpy(dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
        x_scaled = self._scaler.transform(x_arr)
        heads: dict[str, np.ndarray] = {
            "ridge": 0.5 * self._ridge_a.predict(x_scaled) + 0.5 * self._ridge_b.predict(x_scaled),
            "hgb_smooth": self._hgb_smooth.predict(x_arr),
            "hgb_deep": self._hgb_deep.predict(x_arr),
            "hgb_ndcg": self._hgb_ndcg.predict(x_arr),
        }
        if self._mlp is not None:
            heads["mlp"] = np.asarray(self._mlp.predict(x_scaled), dtype=np.float64)
        return heads

    def predict(
        self,
        x_df: pd.DataFrame,
        *,
        head_weights: dict[str, float] | None = None,
        dates: pd.Series | None = None,
    ) -> np.ndarray:
        heads = self.predict_heads(x_df)
        w_map = dict(CHAMPION_HEAD_WEIGHTS if head_weights is None else head_weights)
        active = {k: float(v) for k, v in w_map.items() if k in heads and float(v) > 0.0}
        if not active:
            active = {k: 1.0 for k in heads}
        total_w = sum(active.values())

        n = len(x_df)
        out = np.zeros(n, dtype=np.float64)
        if dates is None:
            for k, w in active.items():
                out += (w / total_w) * _rank_01(heads[k])
            return out

        d_norm = pd.to_datetime(dates).dt.tz_localize(None).dt.normalize().reset_index(drop=True)
        for _dt, idx in d_norm.groupby(d_norm, sort=False).groups.items():
            pos = np.asarray(idx, dtype=np.int64)
            acc = np.zeros(len(pos), dtype=np.float64)
            for k, w in active.items():
                acc += (w / total_w) * _rank_01(heads[k][pos])
            out[pos] = acc
        return out


def describe_heads(heads: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compact summary diagnostics for fitted head predictions."""
    return {
        k: {"mean": round(float(np.mean(v)), 5), "std": round(float(np.std(v)), 5)}
        for k, v in heads.items()
    }
