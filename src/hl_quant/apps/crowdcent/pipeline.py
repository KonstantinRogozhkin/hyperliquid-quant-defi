"""Purged walk-forward benchmark, ranker ensemble, and submission pipeline for CrowdCent."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from hl_quant.apps.crowdcent.client import CrowdCentClient, CrowdCentNotFoundError
from hl_quant.apps.crowdcent.config import CrowdCentConfig
from hl_quant.apps.crowdcent.features import (
    HYPERCORE_FEATURE_COLS,
    MS_PER_DAY,
    build_hypercore_feature_panel,
    fetch_hypercore_universe_panel,
)
from hl_quant.apps.crowdcent.metrics import composite_raw_unique_score, evaluate_predictions
from hl_quant.common.io import write_json_atomic

__all__ = [
    "RankerEnsemble",
    "compute_forward_rank_targets_from_candles",
    "make_purged_walkforward_folds",
    "rank_normalize_01",
    "run_benchmark",
    "run_predict_or_submit",
    "validate_submission_df",
]

TARGETS: tuple[str, str] = ("target_10d", "target_30d")
PRED_MAP: dict[str, str] = {"target_10d": "pred_10d", "target_30d": "pred_30d"}
HL_BLEND_CANDIDATES: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40)


def rank_normalize_01(values: np.ndarray) -> np.ndarray:
    """Deterministic average-rank normalization strictly inside ``(0, 1)``."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return arr
    ranks = pd.Series(arr).rank(method="average").to_numpy(dtype=np.float64)
    out = (ranks - 0.5) / float(n)
    return np.clip(out, 1e-6, 1.0 - 1e-6)


def validate_submission_df(df: pd.DataFrame, expected_ids: Sequence[str]) -> None:
    """Fail-closed validation of CrowdCent ``hyperliquid-ranking`` submission schema."""
    required_cols = {"id", "pred_10d", "pred_30d"}
    if set(df.columns) != required_cols:
        raise ValueError(f"Submission columns must be exactly {sorted(required_cols)}, got {sorted(df.columns)}")
    if df["id"].isna().any():
        raise ValueError("Submission contains null IDs")
    if df["id"].duplicated().any():
        raise ValueError("Submission contains duplicate IDs")
    expected_set = {str(x) for x in expected_ids}
    actual_set = {str(x) for x in df["id"]}
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)[:5]
        extra = sorted(actual_set - expected_set)[:5]
        raise ValueError(f"Submission ID mismatch: missing={missing}, extra={extra}")

    for col in ("pred_10d", "pred_30d"):
        vals = df[col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Column {col} contains NaN or infinite values")
        if np.any(vals <= 0.0) or np.any(vals >= 1.0):
            raise ValueError(f"Column {col} values must lie strictly in (0, 1)")
        if float(np.std(vals)) <= 1e-6:
            raise ValueError(f"Column {col} is nearly constant (std <= 1e-6)")


def make_purged_walkforward_folds(
    dates: Sequence[pd.Timestamp],
    *,
    n_folds: int = 4,
    purge_days: int = 31,
    val_days: int = 120,
) -> list[dict[str, pd.Timestamp]]:
    """Create expanding-window purged walk-forward folds with ``train_end + purge <= val_start``."""
    uniq = sorted({pd.Timestamp(d).tz_localize(None).normalize() for d in dates})
    if not uniq:
        return []
    max_date = uniq[-1]
    min_date = uniq[0]
    folds: list[dict[str, pd.Timestamp]] = []
    for i in range(n_folds, 0, -1):
        val_end = max_date - pd.Timedelta(days=(i - 1) * val_days)
        val_start = val_end - pd.Timedelta(days=val_days - 1)
        train_end = val_start - pd.Timedelta(days=purge_days)
        if train_end <= min_date + pd.Timedelta(days=60):
            continue
        folds.append(
            {
                "fold": pd.Timestamp(val_start),  # type: ignore[dict-item]
                "train_end": train_end,
                "val_start": val_start,
                "val_end": val_end,
            }
        )
    # Re-index cleanly without storing non-Timestamp under dict[str, Timestamp]
    return [
        {"train_end": f["train_end"], "val_start": f["val_start"], "val_end": f["val_end"]}
        for f in folds
    ]


@dataclass
class RankerEnsemble:
    """Simple, regularized Ridge + HistGradientBoosting ranker blend."""

    ridge_alpha: float = 500.0
    hgb_max_iter: int = 150
    hgb_max_depth: int = 4
    hgb_learning_rate: float = 0.03
    hgb_min_samples_leaf: int = 50
    ridge_weight: float = 0.50
    random_seed: int = 42

    def __post_init__(self) -> None:
        self._scaler = StandardScaler()
        self._ridge = Ridge(alpha=float(self.ridge_alpha))
        self._hgb = HistGradientBoostingRegressor(
            max_iter=int(self.hgb_max_iter),
            max_depth=int(self.hgb_max_depth),
            learning_rate=float(self.hgb_learning_rate),
            min_samples_leaf=int(self.hgb_min_samples_leaf),
            random_state=int(self.random_seed),
        )
        self._fitted = False

    def fit(self, x_df: pd.DataFrame, y: np.ndarray) -> RankerEnsemble:
        x_arr = np.nan_to_num(x_df.to_numpy(dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
        y_arr = np.asarray(y, dtype=np.float64)
        mask = np.isfinite(y_arr)
        x_fit = x_arr[mask]
        y_fit = y_arr[mask]
        if len(y_fit) < 20:
            raise ValueError(f"Insufficient training samples: {len(y_fit)}")
        x_scaled = self._scaler.fit_transform(x_fit)
        self._ridge.fit(x_scaled, y_fit)
        self._hgb.fit(x_fit, y_fit)
        self._fitted = True
        return self

    def predict(self, x_df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("RankerEnsemble must be fitted before predict()")
        x_arr = np.nan_to_num(x_df.to_numpy(dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
        x_scaled = self._scaler.transform(x_arr)
        p_ridge = self._ridge.predict(x_scaled)
        p_hgb = self._hgb.predict(x_arr)
        w = max(0.0, min(1.0, float(self.ridge_weight)))
        return w * p_ridge + (1.0 - w) * p_hgb


def _make_ensemble(cfg: CrowdCentConfig) -> RankerEnsemble:
    return RankerEnsemble(
        ridge_alpha=cfg.ridge_alpha,
        hgb_max_iter=cfg.hgb_max_iter,
        hgb_max_depth=cfg.hgb_max_depth,
        hgb_learning_rate=cfg.hgb_learning_rate,
        hgb_min_samples_leaf=cfg.hgb_min_samples_leaf,
        ridge_weight=cfg.ridge_weight,
        random_seed=cfg.random_seed,
    )


def _get_feature_cols(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.columns if c.startswith("feature_"))


def _ensure_date_col(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    out = df.copy()
    out[col] = pd.to_datetime(out[col]).dt.tz_localize(None).dt.normalize()
    return out


def compute_forward_rank_targets_from_candles(
    candles_by_coin: dict[str, pd.DataFrame],
    dates_utc: Sequence[pd.Timestamp],
) -> pd.DataFrame:
    """Compute cross-sectional 10d and 30d forward return ranks (with 1d lag) from 1h closes.

    Matches CrowdCent's target definition: for release date ``d`` (features observed at ``d 00:00 UTC``),
    entry is ``d + 1d`` and exit is ``d + 1d + horizon``.
    """
    rows: list[pd.DataFrame] = []
    target_dates = [pd.Timestamp(d).tz_localize(None).normalize() for d in dates_utc]
    for coin, c_df in candles_by_coin.items():
        if c_df.empty:
            continue
        tmp = c_df[["open_ms", "close"]].copy()
        tmp["date"] = pd.to_datetime(tmp["open_ms"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
        # Use last closed price of each UTC day (or 00:00 UTC open proxy = close of previous 23:00 bar)
        daily_close = tmp.sort_values("open_ms").groupby("date")["close"].last()
        if daily_close.empty:
            continue
        rec = pd.DataFrame({"date": target_dates})
        rec["id"] = coin
        d_entry = [d + pd.Timedelta(days=1) for d in target_dates]
        d_10 = [d + pd.Timedelta(days=11) for d in target_dates]
        d_30 = [d + pd.Timedelta(days=31) for d in target_dates]
        p_entry = daily_close.reindex(d_entry).to_numpy(dtype=np.float64)
        p_10 = daily_close.reindex(d_10).to_numpy(dtype=np.float64)
        p_30 = daily_close.reindex(d_30).to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            rec["raw_ret_10d"] = np.where((p_entry > 0) & (p_10 > 0), p_10 / p_entry - 1.0, np.nan)
            rec["raw_ret_30d"] = np.where((p_entry > 0) & (p_30 > 0), p_30 / p_entry - 1.0, np.nan)
        rows.append(rec)

    if not rows:
        return pd.DataFrame(columns=["id", "date", "target_10d", "target_30d"])
    panel = pd.concat(rows, ignore_index=True)
    panel["target_10d"] = panel.groupby("date")["raw_ret_10d"].rank(pct=True, method="average")
    panel["target_30d"] = panel.groupby("date")["raw_ret_30d"].rank(pct=True, method="average")
    return panel[["id", "date", "target_10d", "target_30d"]].dropna(subset=["target_10d", "target_30d"], how="all")


def _clean_metrics_dict(m: dict[str, float]) -> dict[str, float | None]:
    return {k: (round(float(v), 5) if math.isfinite(float(v)) else None) for k, v in m.items()}


TRAINING_DATA_TTL_SECONDS = 24.0 * 3600.0


def _is_cache_fresh(path: Path, max_age_s: float = TRAINING_DATA_TTL_SECONDS) -> bool:
    """Return True when ``path`` exists and its mtime is strictly newer than ``max_age_s``."""
    if not path.is_file():
        return False
    try:
        return (time.time() - path.stat().st_mtime) < max_age_s
    except OSError:
        return False


def _ensure_cc_files(cfg: CrowdCentConfig, cc_client: CrowdCentClient) -> tuple[Path, Path, Path]:
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    train_path = cfg.cache_dir / f"training_data_{cfg.training_version}.parquet"
    meta_path = cfg.cache_dir / "meta_model.parquet"
    inf_path = cfg.cache_dir / "inference_current.parquet"
    if not _is_cache_fresh(train_path):
        cc_client.download_training_dataset(cfg.training_version, train_path)
    if not meta_path.is_file():
        cc_client.download_meta_model(meta_path)
    if not inf_path.is_file():
        cc_client.download_inference_data("latest", inf_path)
    return train_path, meta_path, inf_path


def _load_meta_model(meta_path: Path) -> pd.DataFrame:
    """Meta-model predictions keyed by the ``date`` of the features they were made from.

    A period released on day D predicts from the data of D-1: that is the ``date`` in its inference file.
    """
    mm = pd.read_parquet(meta_path)
    mm = mm.rename(columns={"release_date": "date", "pred_10d": "meta_10d", "pred_30d": "meta_30d"})
    mm = _ensure_date_col(mm, "date")
    return mm.assign(date=mm["date"] - pd.Timedelta(days=1))


def _evaluate_oof_blend(
    df: pd.DataFrame,
    *,
    v3_col: str,
    hl_col: str,
    target_col: str,
    meta_col: str | None,
    weight_hl: float,
) -> dict[str, float]:
    tmp = df[["date", target_col, v3_col, hl_col]].copy()
    if meta_col and meta_col in df.columns:
        tmp[meta_col] = df[meta_col]
    r_v3 = tmp.groupby("date")[v3_col].rank(pct=True, method="average").fillna(0.5)
    r_hl = tmp.groupby("date")[hl_col].rank(pct=True, method="average").fillna(0.5)
    tmp["blend"] = (1.0 - weight_hl) * r_v3 + weight_hl * r_hl
    return evaluate_predictions(tmp, pred_col="blend", target_col=target_col, meta_col=meta_col)


def _walkforward_hl_predictions(
    panel: pd.DataFrame,
    cfg: CrowdCentConfig,
    *,
    min_train_dates: int = 20,
    purge_days: int = 10,
) -> pd.DataFrame:
    """Strictly causal expanding-window Ridge OOF predictions on the 9 HyperCore hourly features."""
    hl_cols = [c for c in HYPERCORE_FEATURE_COLS if c in panel.columns]
    dates = sorted(panel["date"].unique())
    preds: list[pd.DataFrame] = []
    # Use a compact expanding window with purge so the ~200d HyperCore panel produces genuine OOF scores
    step_days = 14
    for start_idx in range(min_train_dates + purge_days, len(dates), step_days):
        val_dates = dates[start_idx : start_idx + step_days]
        if not val_dates:
            break
        val_start = pd.Timestamp(val_dates[0])
        train_end = val_start - pd.Timedelta(days=purge_days)
        tr = panel[panel["date"] <= train_end]
        va = panel[panel["date"].isin(val_dates)].copy()
        if len(tr) < 200 or va.empty:
            continue
        x_tr = tr[hl_cols].fillna(0.5).to_numpy(dtype=np.float64)
        x_va = va[hl_cols].fillna(0.5).to_numpy(dtype=np.float64)
        for target_col in TARGETS:
            p_col = f"hl_{PRED_MAP[target_col]}"
            y_tr = tr[target_col].to_numpy(dtype=np.float64)
            mask = np.isfinite(y_tr)
            if int(mask.sum()) < 200:
                va[p_col] = np.nan
                continue
            model = Ridge(alpha=float(cfg.ridge_alpha))
            model.fit(x_tr[mask], y_tr[mask])
            va[p_col] = model.predict(x_va)
        preds.append(va)
    if not preds:
        return pd.DataFrame()
    return pd.concat(preds, ignore_index=True)


def run_benchmark(
    cfg: CrowdCentConfig,
    *,
    cc_client: CrowdCentClient | None = None,
    hl_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run full purged walk-forward benchmark for ``v3_only``, ``hl_only``, and ``v3_plus_hl``."""
    owns_cc = cc_client is None
    client = cc_client if cc_client is not None else CrowdCentClient(cfg.challenge_slug, base_url=cfg.base_url)
    try:
        train_path, meta_path, inf_path = _ensure_cc_files(cfg, client)
    finally:
        if owns_cc:
            client.close()

    train_df = _ensure_date_col(pd.read_parquet(train_path), "date")
    meta_df = _load_meta_model(meta_path)
    inf_df = pd.read_parquet(inf_path)
    feat_cols = _get_feature_cols(train_df)
    coins = sorted(inf_df["id"].astype(str).unique())

    # Part A: Full v3.0 purged walk-forward
    folds = make_purged_walkforward_folds(
        train_df["date"].unique(),
        n_folds=cfg.n_folds,
        purge_days=cfg.purge_days,
        val_days=cfg.val_days,
    )
    oof_parts: list[pd.DataFrame] = []
    fold_meta: list[dict[str, Any]] = []
    for f_idx, fold in enumerate(folds, start=1):
        tr = train_df[train_df["date"] <= fold["train_end"]]
        va = train_df[(train_df["date"] >= fold["val_start"]) & (train_df["date"] <= fold["val_end"])].copy()
        if tr.empty or va.empty:
            continue
        for target_col in TARGETS:
            model = _make_ensemble(cfg)
            model.fit(tr[feat_cols], tr[target_col].to_numpy(dtype=np.float64))
            va[f"v3_{PRED_MAP[target_col]}"] = model.predict(va[feat_cols])
        oof_parts.append(va[["id", "date", "target_10d", "target_30d", "v3_pred_10d", "v3_pred_30d"]])
        fold_meta.append(
            {
                "fold": f_idx,
                "train_end": str(fold["train_end"].date()),
                "val_start": str(fold["val_start"].date()),
                "val_end": str(fold["val_end"].date()),
                "n_train": int(len(tr)),
                "n_val": int(len(va)),
            }
        )

    oof_v3 = pd.concat(oof_parts, ignore_index=True) if oof_parts else pd.DataFrame()
    oof_v3_meta = oof_v3.merge(meta_df[["id", "date", "meta_10d", "meta_30d"]], on=["id", "date"], how="left") if not oof_v3.empty else oof_v3

    part_a: dict[str, Any] = {
        "n_train_rows": int(len(train_df)),
        "train_date_min": str(train_df["date"].min().date()),
        "train_date_max": str(train_df["date"].max().date()),
        "n_features_v3": len(feat_cols),
        "n_meta_rows": int(len(meta_df)),
        "meta_date_min": str(meta_df["date"].min().date()),
        "meta_date_max": str(meta_df["date"].max().date()),
        "folds": fold_meta,
    }
    if not oof_v3.empty:
        part_a["v3_only_10d"] = _clean_metrics_dict(
            evaluate_predictions(oof_v3, pred_col="v3_pred_10d", target_col="target_10d")
        )
        part_a["v3_only_30d"] = _clean_metrics_dict(
            evaluate_predictions(oof_v3, pred_col="v3_pred_30d", target_col="target_30d")
        )
        ov = oof_v3_meta.dropna(subset=["meta_10d", "meta_30d"], how="all")
        if not ov.empty:
            part_a["v3_only_meta_overlap_10d"] = _clean_metrics_dict(
                evaluate_predictions(ov, pred_col="v3_pred_10d", target_col="target_10d", meta_col="meta_10d")
            )
            part_a["v3_only_meta_overlap_30d"] = _clean_metrics_dict(
                evaluate_predictions(ov, pred_col="v3_pred_30d", target_col="target_30d", meta_col="meta_30d")
            )

    # Part B: HyperCore hourly uplift benchmark (last ~208d available from HyperCore candleSnapshot)
    now_ms = int(time.time() * 1000)
    hl_start_ms = now_ms - 210 * MS_PER_DAY
    candles_by_coin, funding_by_coin = fetch_hypercore_universe_panel(
        coins,
        start_ms=hl_start_ms,
        end_ms=now_ms,
        cfg=cfg,
        http_client=hl_client,
        max_workers=4,
        include_funding=True,
    )

    btc_c = candles_by_coin.get("BTC", pd.DataFrame())
    hl_min_dt = pd.to_datetime(int(btc_c["open_ms"].min()), unit="ms", utc=True).tz_localize(None).normalize() if not btc_c.empty else None
    hl_max_dt = pd.to_datetime(int(btc_c["open_ms"].max()), unit="ms", utc=True).tz_localize(None).normalize() if not btc_c.empty else None

    part_b: dict[str, Any] = {
        "n_coins_fetched": len(candles_by_coin),
        "n_funding_fetched": len(funding_by_coin),
        "hl_date_min": str(hl_min_dt.date()) if hl_min_dt is not None else None,
        "hl_date_max": str(hl_max_dt.date()) if hl_max_dt is not None else None,
    }

    best_hl_weight = 0.0
    if hl_min_dt is not None and hl_max_dt is not None:
        # Evaluate on dates where both HyperCore 1h features (with 30d warmup) and forward targets exist
        eval_start = hl_min_dt + pd.Timedelta(days=31)
        eval_end = hl_max_dt - pd.Timedelta(days=12)
        hl_dates = pd.date_range(eval_start, eval_end, freq="D") if eval_start <= eval_end else pd.DatetimeIndex([])
        hl_feat = build_hypercore_feature_panel(
            coins,
            list(hl_dates),
            cfg=cfg,
            candles_by_coin=candles_by_coin,
            funding_by_coin=funding_by_coin,
            normalize=True,
        )
        hl_targets = compute_forward_rank_targets_from_candles(candles_by_coin, list(hl_dates))
        hl_panel = hl_feat.merge(hl_targets, on=["id", "date"], how="inner").merge(
            meta_df[["id", "date", "meta_10d", "meta_30d"]], on=["id", "date"], how="left"
        )
        part_b["n_panel_rows"] = int(len(hl_panel))
        part_b["n_panel_dates"] = int(hl_panel["date"].nunique()) if not hl_panel.empty else 0

        hl_oof = _walkforward_hl_predictions(hl_panel, cfg, min_train_dates=20, purge_days=10) if not hl_panel.empty else pd.DataFrame()
        if not hl_oof.empty:
            has_meta = hl_oof["meta_10d"].notna().any()
            m10_hl = evaluate_predictions(
                hl_oof, pred_col="hl_pred_10d", target_col="target_10d", meta_col="meta_10d" if has_meta else None
            )
            m30_hl = evaluate_predictions(
                hl_oof, pred_col="hl_pred_30d", target_col="target_30d", meta_col="meta_30d" if has_meta else None
            )
            part_b["hl_only_10d"] = _clean_metrics_dict(m10_hl)
            part_b["hl_only_30d"] = _clean_metrics_dict(m30_hl)

            # Align with CrowdCent v3_only OOF on any overlapping dates
            if not oof_v3.empty:
                joined = hl_oof.merge(
                    oof_v3[["id", "date", "v3_pred_10d", "v3_pred_30d"]], on=["id", "date"], how="inner"
                )
                part_b["n_v3_hl_overlap_rows"] = int(len(joined))
                part_b["n_v3_hl_overlap_dates"] = int(joined["date"].nunique()) if not joined.empty else 0
                if not joined.empty and joined["date"].nunique() >= 5:
                    j_meta = joined["meta_10d"].notna().any()
                    base_10 = evaluate_predictions(
                        joined, pred_col="v3_pred_10d", target_col="target_10d", meta_col="meta_10d" if j_meta else None
                    )
                    base_30 = evaluate_predictions(
                        joined, pred_col="v3_pred_30d", target_col="target_30d", meta_col="meta_30d" if j_meta else None
                    )
                    base_comp = composite_raw_unique_score(base_10, base_30)
                    part_b["overlap_v3_only_10d"] = _clean_metrics_dict(base_10)
                    part_b["overlap_v3_only_30d"] = _clean_metrics_dict(base_30)
                    part_b["overlap_v3_only_composite"] = round(base_comp, 5) if math.isfinite(base_comp) else None

                    blend_results: dict[str, Any] = {}
                    for w in HL_BLEND_CANDIDATES:
                        b10 = _evaluate_oof_blend(
                            joined,
                            v3_col="v3_pred_10d",
                            hl_col="hl_pred_10d",
                            target_col="target_10d",
                            meta_col="meta_10d" if j_meta else None,
                            weight_hl=w,
                        )
                        b30 = _evaluate_oof_blend(
                            joined,
                            v3_col="v3_pred_30d",
                            hl_col="hl_pred_30d",
                            target_col="target_30d",
                            meta_col="meta_30d" if j_meta else None,
                            weight_hl=w,
                        )
                        comp = composite_raw_unique_score(b10, b30)
                        blend_results[f"w_{w:.2f}"] = {
                            "10d": _clean_metrics_dict(b10),
                            "30d": _clean_metrics_dict(b30),
                            "composite": round(comp, 5) if math.isfinite(comp) else None,
                        }
                    part_b["blends"] = blend_results
                else:
                    # Diagnostic-only; production best_hl_weight is selected strictly from purge_days=31 below.
                    hl_comp = composite_raw_unique_score(m10_hl, m30_hl)
                    part_b["hl_only_composite"] = round(hl_comp, 5) if math.isfinite(hl_comp) else None

            # Strict purge_days=31 sub-audit (zero label overlap for target_30d) — governs production best_hl_weight.
            hl_oof_p31 = _walkforward_hl_predictions(hl_panel, cfg, min_train_dates=20, purge_days=31)
            if not hl_oof_p31.empty:
                p31_meta = hl_oof_p31["meta_10d"].notna().any()
                m10_p31 = evaluate_predictions(
                    hl_oof_p31,
                    pred_col="hl_pred_10d",
                    target_col="target_10d",
                    meta_col="meta_10d" if p31_meta else None,
                )
                m30_p31 = evaluate_predictions(
                    hl_oof_p31,
                    pred_col="hl_pred_30d",
                    target_col="target_30d",
                    meta_col="meta_30d" if p31_meta else None,
                )
                part_b["hl_only_purge31_10d"] = _clean_metrics_dict(m10_p31)
                part_b["hl_only_purge31_30d"] = _clean_metrics_dict(m30_p31)
                p31_has_overlap = False
                if not oof_v3.empty:
                    j31 = hl_oof_p31.merge(
                        oof_v3[["id", "date", "v3_pred_10d", "v3_pred_30d"]], on=["id", "date"], how="inner"
                    )
                    if not j31.empty and j31["date"].nunique() >= 5:
                        p31_has_overlap = True
                        j31_meta = j31["meta_10d"].notna().any()
                        b31_10 = evaluate_predictions(
                            j31, pred_col="v3_pred_10d", target_col="target_10d", meta_col="meta_10d" if j31_meta else None
                        )
                        b31_30 = evaluate_predictions(
                            j31, pred_col="v3_pred_30d", target_col="target_30d", meta_col="meta_30d" if j31_meta else None
                        )
                        b31_comp = composite_raw_unique_score(b31_10, b31_30)
                        part_b["purge31_v3_only_composite"] = round(b31_comp, 5) if math.isfinite(b31_comp) else None
                        best_p31_comp = b31_comp
                        blends_p31: dict[str, Any] = {}
                        for w in HL_BLEND_CANDIDATES:
                            bp10 = _evaluate_oof_blend(
                                j31,
                                v3_col="v3_pred_10d",
                                hl_col="hl_pred_10d",
                                target_col="target_10d",
                                meta_col="meta_10d" if j31_meta else None,
                                weight_hl=w,
                            )
                            bp30 = _evaluate_oof_blend(
                                j31,
                                v3_col="v3_pred_30d",
                                hl_col="hl_pred_30d",
                                target_col="target_30d",
                                meta_col="meta_30d" if j31_meta else None,
                                weight_hl=w,
                            )
                            pc = composite_raw_unique_score(bp10, bp30)
                            blends_p31[f"w_{w:.2f}"] = {
                                "10d": _clean_metrics_dict(bp10),
                                "30d": _clean_metrics_dict(bp30),
                                "composite": round(pc, 5) if math.isfinite(pc) else None,
                            }
                            if math.isfinite(pc) and (
                                pc > best_p31_comp + 1e-5 if math.isfinite(best_p31_comp) else pc > 0.0
                            ):
                                best_p31_comp = pc
                                best_hl_weight = w
                        part_b["blends_purge31"] = blends_p31
                if not p31_has_overlap:
                    hl_p31_comp = composite_raw_unique_score(m10_p31, m30_p31)
                    part_b["hl_only_purge31_composite"] = round(hl_p31_comp, 5) if math.isfinite(hl_p31_comp) else None
                    if math.isfinite(hl_p31_comp) and hl_p31_comp > 0.01:
                        best_hl_weight = 0.20

    report: dict[str, Any] = {
        "challenge_slug": cfg.challenge_slug,
        "training_version": cfg.training_version,
        "best_hl_weight": best_hl_weight,
        "part_a_v3_walkforward": part_a,
        "part_b_hypercore_uplift": part_b,
    }
    write_json_atomic(cfg.cache_dir / "benchmark_report.json", report)
    return report


def _load_best_hl_weight(cfg: CrowdCentConfig) -> float:
    report_path = cfg.cache_dir / "benchmark_report.json"
    if not report_path.is_file():
        return 0.0
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        val = float(data.get("best_hl_weight", 0.0))
        return max(0.0, min(0.5, val)) if math.isfinite(val) else 0.0
    except Exception:
        return 0.0


def run_predict_or_submit(
    cfg: CrowdCentConfig,
    *,
    submit: bool = False,
    slot: int | None = None,
    queue_next: bool | None = None,
    is_experimental: bool | None = None,
    notes: str = "",
    hl_weight_override: float | None = None,
    cc_client: CrowdCentClient | None = None,
    hl_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Train full-history ranker, generate validated submission parquet, and optionally submit."""
    owns_cc = cc_client is None
    client = cc_client if cc_client is not None else CrowdCentClient(cfg.challenge_slug, base_url=cfg.base_url)
    try:
        cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        train_path = cfg.cache_dir / f"training_data_{cfg.training_version}.parquet"
        if not _is_cache_fresh(train_path):
            client.download_training_dataset(cfg.training_version, train_path)

        inf_path = cfg.cache_dir / "inference_current.parquet"
        inf_source = "current"
        try:
            client.download_inference_data("current", inf_path)
        except CrowdCentNotFoundError:
            inf_source = "latest"
            client.download_inference_data("latest", inf_path)

        train_df = _ensure_date_col(pd.read_parquet(train_path), "date")
        inf_df = _ensure_date_col(pd.read_parquet(inf_path), "date")
        feat_cols = _get_feature_cols(train_df)
        expected_ids = inf_df["id"].astype(str).tolist()
        inf_date = pd.Timestamp(inf_df["date"].max()).tz_localize(None).normalize()

        preds_v3: dict[str, np.ndarray] = {}
        for target_col in TARGETS:
            model = _make_ensemble(cfg)
            model.fit(train_df[feat_cols], train_df[target_col].to_numpy(dtype=np.float64))
            preds_v3[PRED_MAP[target_col]] = rank_normalize_01(model.predict(inf_df[feat_cols]))

        hl_weight = _load_best_hl_weight(cfg) if hl_weight_override is None else max(0.0, min(0.5, float(hl_weight_override)))
        preds_final = dict(preds_v3)
        hl_used = False

        if hl_weight > 0.0:
            now_ms = int(time.time() * 1000)
            start_ms = now_ms - 90 * MS_PER_DAY
            candles_by_coin, funding_by_coin = fetch_hypercore_universe_panel(
                expected_ids,
                start_ms=start_ms,
                end_ms=now_ms,
                cfg=cfg,
                http_client=hl_client,
                max_workers=4,
                include_funding=True,
            )
            btc_c = candles_by_coin.get("BTC", pd.DataFrame())
            if not btc_c.empty:
                min_dt = pd.to_datetime(int(btc_c["open_ms"].min()), unit="ms", utc=True).tz_localize(None).normalize()
                hist_dates = list(pd.date_range(min_dt + pd.Timedelta(days=31), inf_date - pd.Timedelta(days=11), freq="D"))
                live_panel = build_hypercore_feature_panel(
                    expected_ids,
                    [inf_date],
                    cfg=cfg,
                    candles_by_coin=candles_by_coin,
                    funding_by_coin=funding_by_coin,
                    normalize=True,
                )
                live_indexed = live_panel.set_index("id").reindex(expected_ids)
                if len(hist_dates) >= 15:
                    tr_feat = build_hypercore_feature_panel(
                        expected_ids,
                        hist_dates,
                        cfg=cfg,
                        candles_by_coin=candles_by_coin,
                        funding_by_coin=funding_by_coin,
                        normalize=True,
                    )
                    tr_tgt = compute_forward_rank_targets_from_candles(candles_by_coin, hist_dates)
                    tr_hl = tr_feat.merge(tr_tgt, on=["id", "date"], how="inner")
                    if len(tr_hl) >= 200:
                        hl_cols = list(HYPERCORE_FEATURE_COLS)
                        x_tr = tr_hl[hl_cols].fillna(0.5).to_numpy(dtype=np.float64)
                        x_live = live_indexed[hl_cols].fillna(0.5).to_numpy(dtype=np.float64)
                        for target_col in TARGETS:
                            p_col = PRED_MAP[target_col]
                            y_tr = tr_hl[target_col].to_numpy(dtype=np.float64)
                            mask = np.isfinite(y_tr)
                            if int(mask.sum()) >= 200:
                                ridge = Ridge(alpha=float(cfg.ridge_alpha))
                                ridge.fit(x_tr[mask], y_tr[mask])
                                p_hl = rank_normalize_01(ridge.predict(x_live))
                                preds_final[p_col] = rank_normalize_01((1.0 - hl_weight) * preds_v3[p_col] + hl_weight * p_hl)
                        hl_used = True

        sub_df = pd.DataFrame(
            {
                "id": expected_ids,
                "pred_10d": preds_final["pred_10d"],
                "pred_30d": preds_final["pred_30d"],
            }
        )
        validate_submission_df(sub_df, expected_ids)

        eff_slot = cfg.slot if slot is None else int(slot)
        out_path = cfg.cache_dir / "submission_latest.parquet"
        slot_path = cfg.cache_dir / f"submission_slot{eff_slot}.parquet"
        sub_df.to_parquet(out_path, index=False)
        sub_df.to_parquet(slot_path, index=False)

        result: dict[str, Any] = {
            "inference_source": inf_source,
            "inference_date": str(inf_date.date()),
            "n_rows": int(len(sub_df)),
            "slot": eff_slot,
            "hl_weight": hl_weight if hl_used else 0.0,
            "hl_features_applied": hl_used,
            "n_hl_features": len(HYPERCORE_FEATURE_COLS) if hl_used else 0,
            "submission_path": str(slot_path),
            "submitted": False,
        }

        if submit:
            eff_queue = cfg.queue_next if queue_next is None else bool(queue_next)
            eff_exp = cfg.is_experimental if is_experimental is None else bool(is_experimental)
            receipt = client.submit_predictions(
                slot_path,
                slot=eff_slot,
                queue_next=eff_queue,
                is_experimental=eff_exp,
                notes=notes,
            )
            result["submitted"] = True
            result["receipt"] = receipt
            write_json_atomic(cfg.cache_dir / f"last_submission_slot{eff_slot}.json", result)
            write_json_atomic(cfg.cache_dir / "last_submission.json", result)

        return result
    finally:
        if owns_cc:
            client.close()
