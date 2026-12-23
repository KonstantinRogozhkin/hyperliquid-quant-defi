"""Production v4 Super-Ensemble for CrowdCent ``hyperliquid-ranking``.

Combines all 3 empirically validated Sprint v4 tracks (strict ``purge_days=31`` OOS):
- Track A: ``rank_heavy_4way_ch15`` (optional LightGBM regression + LambdaRank with
  pure-scikit-learn fallback, ``hgb_smooth_180``, and ``v2_baseline``) -> ``0.11052``
- Track C: ``macro_blend`` (``0.3 Ridge + 0.7 macro_aug HGB`` using 1d-lagged CBOE + Deribit DVOL)
  -> ``0.10935`` (422d), ``AC_50_50_ch15 -> 0.11326``
- Track B: ``resid_hgb`` (dedicated HGB head trained on ``orthogonalize_against_meta(target, meta)``)
  -> ``ABC_50A_35C_15B_ch15 -> 0.10881`` vs ``v2 0.09820`` (+10.8% on 387d overlap)
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from hl_quant.apps.crowdcent.config import CrowdCentConfig
from hl_quant.apps.crowdcent.macro import build_macro_regime_panel, merge_macro_features
from hl_quant.apps.crowdcent.metrics import orthogonalize_against_meta
from hl_quant.apps.crowdcent.pipeline import rank_normalize_01
from hl_quant.common.degradation import note_degraded

__all__ = [
    "build_meta_residual_targets",
    "compute_v4_champion_blend",
    "compute_v4_high_unique_blend",
    "fit_predict_meta_residual_hgb",
    "has_lightgbm",
]


def has_lightgbm() -> bool:
    """Return ``True`` when the optional ``lightgbm`` package is importable."""
    return importlib.util.find_spec("lightgbm") is not None


def build_meta_residual_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-date OLS meta-orthogonalized residual rank targets in ``(0, 1)``."""
    out = df.copy()
    for t_col, m_col, out_col in (
        ("target_10d", "meta_10d", "y_uniq_10d"),
        ("target_30d", "meta_30d", "y_uniq_30d"),
    ):
        vals = np.full(len(out), np.nan, dtype=np.float64)
        for _dt, idx in out.groupby("date", sort=False).groups.items():
            pos = np.asarray(idx, dtype=np.int64)
            y_t = out[t_col].to_numpy(dtype=np.float64)[pos]
            y_m = out[m_col].to_numpy(dtype=np.float64)[pos]
            resid = orthogonalize_against_meta(y_t, y_m)
            finite = np.isfinite(resid)
            if int(finite.sum()) >= 5:
                vals[pos[finite]] = rank_normalize_01(resid[finite])
        out[out_col] = vals
    return out


def _add_vel5_features(df: pd.DataFrame, base_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    extra: dict[str, np.ndarray] = {}
    for col in base_cols:
        parts = col.split("_")
        if len(parts) == 3 and parts[0] == "feature" and parts[2] == "lag0":
            lag5 = f"feature_{parts[1]}_lag5"
            if lag5 in df.columns:
                extra[f"vel5_{parts[1]}"] = (
                    np.nan_to_num(df[col].to_numpy(dtype=np.float64), nan=0.5)
                    - np.nan_to_num(df[lag5].to_numpy(dtype=np.float64), nan=0.5)
                )
    if not extra:
        return df[base_cols].copy(), base_cols
    aug = pd.concat([df[base_cols].reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    return aug, [*base_cols, *extra.keys()]


def fit_predict_meta_residual_hgb(
    train_overlap_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    base_cols: list[str],
    *,
    random_seed: int = 42,
) -> dict[str, np.ndarray]:
    """Fit regularized shallow HGB on ``meta_model`` residuals and predict on ``inf_df``."""
    with_tgt = build_meta_residual_targets(train_overlap_df.reset_index(drop=True))
    x_tr, cols = _add_vel5_features(with_tgt, base_cols)
    x_inf, _ = _add_vel5_features(inf_df.reset_index(drop=True), base_cols)
    x_tr_arr = np.nan_to_num(x_tr[cols].to_numpy(dtype=np.float64), nan=0.5)
    x_inf_arr = np.nan_to_num(x_inf[cols].to_numpy(dtype=np.float64), nan=0.5)

    out: dict[str, np.ndarray] = {}
    for tag, y_col in (("10d", "y_uniq_10d"), ("30d", "y_uniq_30d")):
        y = with_tgt[y_col].to_numpy(dtype=np.float64)
        mask = np.isfinite(y)
        hgb = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.025,
            max_iter=150,
            l2_regularization=25.0,
            max_features=0.35,
            min_samples_leaf=80,
            random_state=int(random_seed),
        )
        hgb.fit(x_tr_arr[mask], y[mask])
        out[tag] = rank_normalize_01(hgb.predict(x_inf_arr))
    return out


def compute_v4_champion_blend(
    track_a_10d: np.ndarray,
    track_a_30d: np.ndarray,
    macro_10d: np.ndarray,
    macro_30d: np.ndarray,
    resid_10d: np.ndarray,
    resid_30d: np.ndarray,
    *,
    cross_horizon: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine Track A (50%) + Track C Macro (35%) + Track B Meta-Residual (15%) with ch mix."""
    raw_10 = 0.50 * rank_normalize_01(track_a_10d) + 0.35 * rank_normalize_01(macro_10d) + 0.15 * rank_normalize_01(resid_10d)
    raw_30 = 0.50 * rank_normalize_01(track_a_30d) + 0.35 * rank_normalize_01(macro_30d) + 0.15 * rank_normalize_01(resid_30d)
    w = max(0.0, min(0.5, float(cross_horizon)))
    p10 = rank_normalize_01((1.0 - w) * rank_normalize_01(raw_10) + w * rank_normalize_01(raw_30))
    p30 = rank_normalize_01((1.0 - w) * rank_normalize_01(raw_30) + w * rank_normalize_01(raw_10))
    return p10, p30


def compute_v4_high_unique_blend(
    lgb_rank_10d: np.ndarray,
    lgb_rank_30d: np.ndarray,
    macro_10d: np.ndarray,
    macro_30d: np.ndarray,
    resid_10d: np.ndarray,
    resid_30d: np.ndarray,
    *,
    cross_horizon: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """High-uniqueness Slot 5 blend: 30% LambdaRank + 30% Macro + 40% Meta-Residual."""
    raw_10 = 0.30 * rank_normalize_01(lgb_rank_10d) + 0.30 * rank_normalize_01(macro_10d) + 0.40 * rank_normalize_01(resid_10d)
    raw_30 = 0.30 * rank_normalize_01(lgb_rank_30d) + 0.30 * rank_normalize_01(macro_30d) + 0.40 * rank_normalize_01(resid_30d)
    w = max(0.0, min(0.5, float(cross_horizon)))
    p10 = rank_normalize_01((1.0 - w) * rank_normalize_01(raw_10) + w * rank_normalize_01(raw_30))
    p30 = rank_normalize_01((1.0 - w) * rank_normalize_01(raw_30) + w * rank_normalize_01(raw_10))
    return p10, p30


def fit_predict_macro_blend(
    train_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    base_cols: list[str],
    cfg: CrowdCentConfig,
) -> tuple[dict[str, np.ndarray], int]:
    """Fit ``0.3 Ridge(1000) + 0.7 HGB(depth=3, L2=15)`` on base + 1d-lagged CBOE/DVOL features."""
    try:
        macro_panel = build_macro_regime_panel()
    except Exception as exc:
        note_degraded(__name__, "build_macro_regime_panel", exc)
        macro_panel = pd.DataFrame()

    tr_m, added_cols = merge_macro_features(train_df, macro_panel)
    inf_m, _ = merge_macro_features(inf_df, macro_panel)
    cols = [*base_cols, *added_cols]
    x_tr = np.nan_to_num(tr_m[cols].to_numpy(dtype=np.float64), nan=0.5)
    x_inf = np.nan_to_num(inf_m[cols].to_numpy(dtype=np.float64), nan=0.5)

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_inf_s = scaler.transform(x_inf)

    out: dict[str, np.ndarray] = {}
    for tag, target_col in (("10d", "target_10d"), ("30d", "target_30d")):
        y = tr_m[target_col].to_numpy(dtype=np.float64)
        mask = np.isfinite(y)
        ridge = Ridge(alpha=1000.0)
        ridge.fit(x_tr_s[mask], y[mask])
        hgb = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.025,
            max_iter=220,
            l2_regularization=15.0,
            max_features=0.40,
            min_samples_leaf=80,
            random_state=int(cfg.random_seed),
        )
        hgb.fit(x_tr[mask], y[mask])
        p_r = rank_normalize_01(ridge.predict(x_inf_s))
        p_h = rank_normalize_01(hgb.predict(x_inf))
        out[tag] = rank_normalize_01(0.30 * p_r + 0.70 * p_h)
    return out, len(added_cols)


def describe_v4_capabilities() -> dict[str, Any]:
    return {"lightgbm_available": has_lightgbm()}
