"""Sprint v5 GPU-accelerated ranking head and OOS-validated blend helpers.

Promoted from strict ``purge_days=31`` 4-fold OOS (421 dates, 73,600 rows):
- ``v5_champion`` (Slot 1): ``0.85 TrackA + 0.15 CBOE/DVOL-Macro``, ``ch=0.15``
  -> ``0.11084`` vs ``v4_champion 0.10788`` (``+0.00296``, drops dead ``v4_resid``).
- ``v5_xgb_ndcg`` (Slot 5): ``0.65 TrackA + 0.20 Macro + 0.15 CUDA XGBRanker(rank:ndcg)``, ``ch=0.15``
  -> ``0.11057`` (``+0.00269``, highest ``30d Sp=0.1574``, lower ``meta_model`` corr ``0.639``).

Zero new entries in ``pyproject.toml``: ``xgboost`` is imported lazily at runtime when available
(e.g. on Google Colab T4 GPU), with clean fallback when absent locally.
"""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.apps.crowdcent.config import CrowdCentConfig
from hl_quant.apps.crowdcent.pipeline import rank_normalize_01
from hl_quant.common.degradation import note_degraded

__all__ = [
    "compute_v5_champion_blend",
    "compute_v5_xgb_ndcg_blend",
    "fit_predict_xgb_ndcg",
    "has_xgboost",
]


def has_xgboost() -> bool:
    """Return ``True`` when the optional ``xgboost`` package is importable."""
    return importlib.util.find_spec("xgboost") is not None


def _detect_xgb_device() -> str:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return "cpu"
    try:
        proc = subprocess.run([nvsmi, "-L"], capture_output=True, text=True, timeout=5.0, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return "cuda"
    except Exception as exc:
        note_degraded(__name__, "detect_cuda_gpu", exc)
    return "cpu"


def _mix_cross_horizon(
    raw_10: np.ndarray,
    raw_30: np.ndarray,
    cross_horizon: float,
) -> tuple[np.ndarray, np.ndarray]:
    w = max(0.0, min(0.5, float(cross_horizon)))
    r10 = rank_normalize_01(raw_10)
    r30 = rank_normalize_01(raw_30)
    p10 = rank_normalize_01((1.0 - w) * r10 + w * r30)
    p30 = rank_normalize_01((1.0 - w) * r30 + w * r10)
    return p10, p30


def compute_v5_champion_blend(
    track_a_10d: np.ndarray,
    track_a_30d: np.ndarray,
    macro_10d: np.ndarray,
    macro_30d: np.ndarray,
    *,
    cross_horizon: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine Track A (85%) + CBOE/DVOL-Macro (15%) with cross-horizon mix."""
    raw_10 = 0.85 * rank_normalize_01(track_a_10d) + 0.15 * rank_normalize_01(macro_10d)
    raw_30 = 0.85 * rank_normalize_01(track_a_30d) + 0.15 * rank_normalize_01(macro_30d)
    return _mix_cross_horizon(raw_10, raw_30, cross_horizon)


def compute_v5_xgb_ndcg_blend(
    track_a_10d: np.ndarray,
    track_a_30d: np.ndarray,
    macro_10d: np.ndarray,
    macro_30d: np.ndarray,
    xgb_10d: np.ndarray,
    xgb_30d: np.ndarray,
    *,
    cross_horizon: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine Track A (65%) + Macro (20%) + XGBRanker(rank:ndcg) (15%) with cross-horizon mix."""
    raw_10 = (
        0.65 * rank_normalize_01(track_a_10d)
        + 0.20 * rank_normalize_01(macro_10d)
        + 0.15 * rank_normalize_01(xgb_10d)
    )
    raw_30 = (
        0.65 * rank_normalize_01(track_a_30d)
        + 0.20 * rank_normalize_01(macro_30d)
        + 0.15 * rank_normalize_01(xgb_30d)
    )
    return _mix_cross_horizon(raw_10, raw_30, cross_horizon)


def fit_predict_xgb_ndcg(
    train_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    base_cols: list[str],
    cfg: CrowdCentConfig,
    *,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Fit 2-seed ``XGBRanker(objective='rank:ndcg')`` on CUDA when present, else CPU."""
    if not has_xgboost():
        return {"used_xgboost": False, "device": "none"}

    try:
        xgb = importlib.import_module("xgboost")
    except Exception as exc:
        note_degraded(__name__, "import_xgboost", exc)
        return {"used_xgboost": False, "device": "none"}

    device = _detect_xgb_device()
    tr_sorted = train_df.sort_values(["date", "id"]).reset_index(drop=True)
    x_tr = np.nan_to_num(tr_sorted[base_cols].to_numpy(dtype=np.float32), nan=0.5)
    x_inf = np.nan_to_num(inf_df[base_cols].to_numpy(dtype=np.float32), nan=0.5)
    dates_arr = pd.to_datetime(tr_sorted["date"]).dt.tz_localize(None).dt.normalize().to_numpy()
    _, qid = np.unique(dates_arr, return_inverse=True)

    out: dict[str, Any] = {"used_xgboost": True, "device": device}
    for tag, target_col in (("10d", "target_10d"), ("30d", "target_30d")):
        y = tr_sorted[target_col].to_numpy(dtype=np.float32)
        mask = np.isfinite(y)
        y_int = np.clip(np.floor(y[mask] * 30.0), 0, 30).astype(np.int32)
        preds = np.zeros(len(x_inf), dtype=np.float64)
        for s_off in range(2):
            rnk = xgb.XGBRanker(
                objective="rank:ndcg",
                ndcg_exp_gain=False,
                n_estimators=380,
                max_depth=4,
                learning_rate=0.03,
                colsample_bytree=0.30,
                subsample=0.70,
                reg_lambda=25.0,
                min_child_weight=60,
                tree_method="hist",
                device=device,
                n_jobs=int(n_jobs),
                random_state=int(cfg.random_seed) + 142 + s_off,
                verbosity=0,
            )
            rnk.fit(x_tr[mask], y_int, qid=qid[mask])
            preds += rank_normalize_01(rnk.predict(x_inf))
        out[tag] = rank_normalize_01(preds / 2.0)
    return out
