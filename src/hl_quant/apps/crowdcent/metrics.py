"""Cross-sectional ranking metrics matching CrowdCent's evaluation suite."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = [
    "composite_raw_unique_score",
    "evaluate_predictions",
    "ndcg_at_k",
    "orthogonalize_against_meta",
    "spearman_rank_corr",
    "top_bottom_spread",
]


def _finite_pair_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.isfinite(a) & np.isfinite(b)


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    return pd.Series(arr).rank(method="average").to_numpy(dtype=np.float64)


def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 40) -> float:
    """Compute NDCG@k over top-k predicted items using non-negative target gains."""
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    mask = _finite_pair_mask(t, p)
    if int(mask.sum()) < 2:
        return float("nan")
    t = np.clip(t[mask], 0.0, None)
    p = p[mask]
    eff_k = min(max(1, int(k)), len(t))
    discounts = 1.0 / np.log2(np.arange(2, eff_k + 2, dtype=np.float64))

    pred_order = np.argsort(-p, kind="mergesort")[:eff_k]
    ideal_order = np.argsort(-t, kind="mergesort")[:eff_k]
    dcg = float(np.sum(t[pred_order] * discounts))
    idcg = float(np.sum(t[ideal_order] * discounts))
    if idcg <= 1e-12:
        return float("nan")
    return dcg / idcg


def spearman_rank_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank correlation with average-rank tie handling."""
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    mask = _finite_pair_mask(t, p)
    if int(mask.sum()) < 3:
        return float("nan")
    rt = _average_ranks(t[mask])
    rp = _average_ranks(p[mask])
    rt = rt - np.mean(rt)
    rp = rp - np.mean(rp)
    denom = float(np.sqrt(np.sum(rt * rt) * np.sum(rp * rp)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(rt * rp) / denom)


def top_bottom_spread(y_true: np.ndarray, y_pred: np.ndarray, k: int = 20) -> float:
    """Mean target of top-k predicted items minus mean target of bottom-k predicted items."""
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    mask = _finite_pair_mask(t, p)
    n = int(mask.sum())
    if n < 2:
        return float("nan")
    t = t[mask]
    p = p[mask]
    eff_k = min(max(1, int(k)), n // 2)
    if eff_k < 1:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    return float(np.mean(t[order[-eff_k:]]) - np.mean(t[order[:eff_k]]))


def orthogonalize_against_meta(y_pred: np.ndarray, y_meta: np.ndarray) -> np.ndarray:
    """Project ``y_pred`` orthogonally to ``y_meta`` via OLS (with intercept) on finite pairs."""
    p = np.asarray(y_pred, dtype=np.float64)
    m = np.asarray(y_meta, dtype=np.float64)
    out = np.full(p.shape, np.nan, dtype=np.float64)
    mask = _finite_pair_mask(p, m)
    if int(mask.sum()) < 3:
        return out
    pm = p[mask]
    mm = m[mask]
    mm_c = mm - np.mean(mm)
    pm_c = pm - np.mean(pm)
    var_m = float(np.dot(mm_c, mm_c))
    if var_m <= 1e-12:
        out[mask] = pm_c
        return out
    beta = float(np.dot(pm_c, mm_c) / var_m)
    out[mask] = pm_c - beta * mm_c
    return out


def _safe_mean(vals: list[float]) -> float:
    clean = [v for v in vals if math.isfinite(v)]
    return float(np.mean(clean)) if clean else float("nan")


def _safe_icir(vals: list[float]) -> float:
    clean = [v for v in vals if math.isfinite(v)]
    if len(clean) < 2:
        return float("nan")
    sd = float(np.std(clean, ddof=1))
    return float(np.mean(clean) / sd) if sd > 1e-12 else float("nan")


def evaluate_predictions(
    df: pd.DataFrame,
    *,
    pred_col: str,
    target_col: str,
    meta_col: str | None = None,
    date_col: str = "date",
    k: int = 40,
) -> dict[str, float]:
    """Compute daily cross-sectional mean metrics, ICIR, and optional meta-model uniqueness."""
    sp_vals: list[float] = []
    ndcg_vals: list[float] = []
    tb20_vals: list[float] = []
    corr_meta_vals: list[float] = []
    uniq_sp_vals: list[float] = []
    uniq_ndcg_vals: list[float] = []

    use_meta = bool(meta_col and meta_col in df.columns)
    for _dt, grp in df.groupby(date_col, sort=True):
        y_t = grp[target_col].to_numpy(dtype=np.float64)
        y_p = grp[pred_col].to_numpy(dtype=np.float64)
        sp_vals.append(spearman_rank_corr(y_t, y_p))
        ndcg_vals.append(ndcg_at_k(y_t, y_p, k=k))
        tb20_vals.append(top_bottom_spread(y_t, y_p, k=20))
        if use_meta and meta_col is not None:
            y_m = grp[meta_col].to_numpy(dtype=np.float64)
            corr_meta_vals.append(spearman_rank_corr(y_m, y_p))
            resid = orthogonalize_against_meta(y_p, y_m)
            uniq_sp_vals.append(spearman_rank_corr(y_t, resid))
            uniq_ndcg_vals.append(ndcg_at_k(y_t, resid, k=k))

    n_dates = sum(1 for v in sp_vals if math.isfinite(v))
    out: dict[str, float] = {
        "n_dates": float(n_dates),
        "spearman": _safe_mean(sp_vals),
        "spearman_icir": _safe_icir(sp_vals),
        "ndcg@40": _safe_mean(ndcg_vals),
        "ndcg@40_icir": _safe_icir(ndcg_vals),
        "tb20_ls": _safe_mean(tb20_vals),
    }
    if use_meta:
        out["corr_to_meta"] = _safe_mean(corr_meta_vals)
        out["unique_spearman"] = _safe_mean(uniq_sp_vals)
        out["unique_ndcg@40"] = _safe_mean(uniq_ndcg_vals)
    return out


def composite_raw_unique_score(metrics_10d: dict[str, float], metrics_30d: dict[str, float]) -> float:
    """Balanced 50/50 raw+unique composite score for deterministic model selection."""

    def _get(m: dict[str, float], key: str) -> float | None:
        v = m.get(key)
        if v is None or not math.isfinite(float(v)):
            return None
        return float(v)

    raw_terms = [
        v
        for v in (
            _get(metrics_10d, "spearman"),
            _get(metrics_30d, "spearman"),
        )
        if v is not None
    ]
    raw_score = float(np.mean(raw_terms)) if raw_terms else float("nan")
    uniq_terms = [
        v
        for v in (
            _get(metrics_10d, "unique_spearman"),
            _get(metrics_30d, "unique_spearman"),
        )
        if v is not None
    ]
    if not uniq_terms:
        return raw_score
    uniq_score = float(np.mean(uniq_terms))
    if not math.isfinite(raw_score):
        return uniq_score
    return 0.5 * raw_score + 0.5 * uniq_score
