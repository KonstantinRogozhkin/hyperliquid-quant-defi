"""v3 Grandmaster strict purge-31 ablation and idempotent 4-slot daily submission pipeline."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from hl_quant.apps.crowdcent.client import CrowdCentClient, CrowdCentNotFoundError
from hl_quant.apps.crowdcent.config import CrowdCentConfig
from hl_quant.apps.crowdcent.features import (
    HYPERCORE_FEATURE_COLS,
    MS_PER_DAY,
    build_hypercore_feature_panel,
    fetch_hypercore_universe_panel,
)
from hl_quant.apps.crowdcent.macro import refresh_macro_caches
from hl_quant.apps.crowdcent.metrics import composite_raw_unique_score, evaluate_predictions
from hl_quant.apps.crowdcent.v4_ensemble import (
    compute_v4_champion_blend,
    compute_v4_high_unique_blend,
    fit_predict_macro_blend,
    fit_predict_meta_residual_hgb,
    fit_predict_track_a_v4,
)
from hl_quant.apps.crowdcent.v5_gpu_models import (
    compute_v5_champion_blend,
    compute_v5_xgb_ndcg_blend,
    fit_predict_xgb_ndcg,
)
from hl_quant.apps.crowdcent.v6_grandmaster import (
    compute_v6_grandmaster_blend,
    compute_v6_max_unique_blend,
    fit_predict_crypto_regime,
    fit_predict_neural_set_and_tabm,
    fit_predict_uncrowded_drop,
)
from hl_quant.apps.crowdcent.models import (
    CHAMPION_HEAD_WEIGHTS,
    NEURAL_LINEAR_HEAD_WEIGHTS,
    GrandmasterEnsemble,
    augment_v3_lag_features,
    neutralize_predictions,
)
from hl_quant.apps.crowdcent.pipeline import (
    TARGETS,
    RankerEnsemble,
    _clean_metrics_dict,
    _ensure_cc_files,
    _ensure_date_col,
    _evaluate_oof_blend,
    _get_feature_cols,
    _is_cache_fresh,
    _load_meta_model,
    _walkforward_hl_predictions,
    compute_forward_rank_targets_from_candles,
    make_purged_walkforward_folds,
    rank_normalize_01,
    validate_submission_df,
)
from hl_quant.common.degradation import note_degraded
from hl_quant.common.env import env_str
from hl_quant.common.io import read_json_safe, write_json_atomic

__all__ = [
    "build_daily_slot_specs",
    "run_daily_multi_slot",
    "run_v3_ablation",
    "train_and_predict_slot_specs",
]

_NEUT_SWEEP: tuple[float, ...] = (0.0, 0.15, 0.30)
_HL_SWEEP: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30)


def _apply_cross_sectional_rank_and_neut(
    df: pd.DataFrame,
    raw_col: str,
    feat_matrix: np.ndarray,
    *,
    proportion: float,
    n_components: int,
) -> np.ndarray:
    out = np.zeros(len(df), dtype=np.float64)
    vals = df[raw_col].to_numpy(dtype=np.float64)
    dates = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize().reset_index(drop=True)
    for _dt, idx in dates.groupby(dates, sort=False).groups.items():
        pos = np.asarray(idx, dtype=np.int64)
        p_grp = neutralize_predictions(vals[pos], feat_matrix[pos], proportion=proportion, n_components=n_components)
        out[pos] = rank_normalize_01(p_grp)
    return out


def _cross_horizon_mix(p_self: np.ndarray, p_other: np.ndarray, dates: pd.Series, blend: float) -> np.ndarray:
    w = max(0.0, min(0.5, float(blend)))
    if w <= 1e-12:
        return p_self.copy()
    out = np.zeros(len(p_self), dtype=np.float64)
    d_norm = pd.to_datetime(dates).dt.tz_localize(None).dt.normalize().reset_index(drop=True)
    for _dt, idx in d_norm.groupby(d_norm, sort=False).groups.items():
        pos = np.asarray(idx, dtype=np.int64)
        out[pos] = rank_normalize_01((1.0 - w) * rank_normalize_01(p_self[pos]) + w * rank_normalize_01(p_other[pos]))
    return out


def _blend_heads(
    heads: dict[str, np.ndarray],
    weights: dict[str, float],
    dates: pd.Series,
) -> np.ndarray:
    active = {k: float(v) for k, v in weights.items() if k in heads and float(v) > 0.0}
    total = sum(active.values()) or 1.0
    out = np.zeros(len(dates), dtype=np.float64)
    d_norm = pd.to_datetime(dates).dt.tz_localize(None).dt.normalize().reset_index(drop=True)
    for _dt, idx in d_norm.groupby(d_norm, sort=False).groups.items():
        pos = np.asarray(idx, dtype=np.int64)
        acc = np.zeros(len(pos), dtype=np.float64)
        for k, w in active.items():
            acc += (w / total) * rank_normalize_01(heads[k][pos])
        out[pos] = acc
    return out


def _eval_pair(df: pd.DataFrame, p10: str, p30: str, *, with_meta: bool) -> dict[str, Any]:
    m10 = evaluate_predictions(df, pred_col=p10, target_col="target_10d", meta_col="meta_10d" if with_meta else None)
    m30 = evaluate_predictions(df, pred_col=p30, target_col="target_30d", meta_col="meta_30d" if with_meta else None)
    comp = composite_raw_unique_score(m10, m30)
    return {
        "10d": _clean_metrics_dict(m10),
        "30d": _clean_metrics_dict(m30),
        "composite": round(comp, 5) if math.isfinite(comp) else None,
    }


def _safe_load_ablation_winner(cfg: CrowdCentConfig) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "winner_preset": "v3_grandmaster",
        "winner_neutralization": 0.0,
        "winner_hl_weight": 0.10,
        "winner_cross_horizon": cfg.cross_horizon_blend,
    }
    path = cfg.cache_dir / "v3_ablation_report.json"
    if not path.is_file():
        return defaults
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        winner = data.get("winner") or {}
        return {
            "winner_preset": str(winner.get("preset") or "v3_grandmaster"),
            "winner_neutralization": float(winner.get("neutralization_prop", 0.0)),
            "winner_hl_weight": float(winner.get("hl_weight", 0.10)),
            "winner_cross_horizon": float(winner.get("cross_horizon_blend", cfg.cross_horizon_blend)),
        }
    except Exception as exc:
        note_degraded(__name__, "load_ablation_winner", exc)
        return defaults


def run_v3_ablation(
    cfg: CrowdCentConfig,
    *,
    cc_client: CrowdCentClient | None = None,
    hl_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run strict ``purge_days=31`` 4-fold walk-forward ablation comparing v2 vs v3 Grandmaster + 18 HL."""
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
    base_cols = _get_feature_cols(train_df)
    coins = sorted(inf_df["id"].astype(str).unique())

    aug_df, aug_cols = augment_v3_lag_features(train_df)
    folds = make_purged_walkforward_folds(
        train_df["date"].unique(),
        n_folds=cfg.n_folds,
        purge_days=cfg.purge_days,
        val_days=cfg.val_days,
    )

    oof_rows: list[pd.DataFrame] = []
    fold_stats: list[dict[str, Any]] = []
    for f_idx, fold in enumerate(folds, start=1):
        tr_mask = train_df["date"] <= fold["train_end"]
        va_mask = (train_df["date"] >= fold["val_start"]) & (train_df["date"] <= fold["val_end"])
        if int(tr_mask.sum()) < 200 or int(va_mask.sum()) < 50:
            continue

        tr_idx = np.flatnonzero(tr_mask.to_numpy())
        va_idx = np.flatnonzero(va_mask.to_numpy())
        va_out = train_df.iloc[va_idx][["id", "date", "target_10d", "target_30d"]].reset_index(drop=True)
        x_tr_base = train_df.iloc[tr_idx][base_cols]
        x_va_base = train_df.iloc[va_idx][base_cols]
        x_tr_aug = aug_df.iloc[tr_idx][aug_cols]
        x_va_aug = aug_df.iloc[va_idx][aug_cols]
        d_tr = train_df.iloc[tr_idx]["date"]
        d_va = va_out["date"]

        for target_col in TARGETS:
            tag = "10d" if target_col == "target_10d" else "30d"
            y_tr = train_df.iloc[tr_idx][target_col].to_numpy(dtype=np.float64)

            v2_m = RankerEnsemble(
                ridge_alpha=cfg.ridge_alpha,
                hgb_max_iter=cfg.hgb_max_iter,
                hgb_max_depth=cfg.hgb_max_depth,
                hgb_learning_rate=cfg.hgb_learning_rate,
                hgb_min_samples_leaf=cfg.hgb_min_samples_leaf,
                ridge_weight=cfg.ridge_weight,
                random_seed=cfg.random_seed,
            )
            v2_m.fit(x_tr_base, y_tr)
            va_out[f"v2_{tag}"] = v2_m.predict(x_va_base)

            gm = GrandmasterEnsemble(
                recency_half_life_days=cfg.recency_half_life_days,
                ndcg_tail_power=cfg.ndcg_tail_power,
                random_seed=cfg.random_seed,
                hgb_max_iter=180,
                mlp_max_iter=18,
                include_mlp=True,
            )
            gm.fit(x_tr_aug, y_tr, dates=d_tr)
            heads = gm.predict_heads(x_va_aug)
            for h_name, h_pred in heads.items():
                va_out[f"h_{h_name}_{tag}"] = h_pred
            va_out[f"v3_raw_{tag}"] = _blend_heads(heads, CHAMPION_HEAD_WEIGHTS, d_va)
            va_out[f"nl_raw_{tag}"] = _blend_heads(heads, NEURAL_LINEAR_HEAD_WEIGHTS, d_va)

        oof_rows.append(va_out)
        fold_stats.append(
            {
                "fold": f_idx,
                "train_end": str(fold["train_end"].date()),
                "val_start": str(fold["val_start"].date()),
                "val_end": str(fold["val_end"].date()),
                "n_train": int(len(tr_idx)),
                "n_val": int(len(va_idx)),
            }
        )

    oof = pd.concat(oof_rows, ignore_index=True)
    # Apply cross-horizon blend on v3_raw
    ch_w = float(cfg.cross_horizon_blend)
    oof["v3_ch_10d"] = _cross_horizon_mix(
        oof["v3_raw_10d"].to_numpy(dtype=np.float64),
        oof["v3_raw_30d"].to_numpy(dtype=np.float64),
        oof["date"],
        ch_w,
    )
    oof["v3_ch_30d"] = _cross_horizon_mix(
        oof["v3_raw_30d"].to_numpy(dtype=np.float64),
        oof["v3_raw_10d"].to_numpy(dtype=np.float64),
        oof["date"],
        ch_w,
    )

    oof_m = oof.merge(meta_df[["id", "date", "meta_10d", "meta_30d"]], on=["id", "date"], how="left")
    ov = oof_m.dropna(subset=["meta_10d", "meta_30d"], how="all").reset_index(drop=True)

    # Full 422d meta-overlap comparison
    results: dict[str, Any] = {
        "v2_baseline": _eval_pair(ov, "v2_10d", "v2_30d", with_meta=True),
        "v3_grandmaster": _eval_pair(ov, "v3_raw_10d", "v3_raw_30d", with_meta=True),
        "v3_cross_horizon": _eval_pair(ov, "v3_ch_10d", "v3_ch_30d", with_meta=True),
        "neural_linear": _eval_pair(ov, "nl_raw_10d", "nl_raw_30d", with_meta=True),
    }
    head_metrics: dict[str, Any] = {}
    for h_name in ("ridge", "hgb_smooth", "hgb_deep", "hgb_ndcg", "mlp"):
        if f"h_{h_name}_10d" in ov.columns:
            head_metrics[h_name] = _eval_pair(ov, f"h_{h_name}_10d", f"h_{h_name}_30d", with_meta=True)

    # Neutralization sweep on v3_cross_horizon (using base 180 features for PCA factor basis)
    ov_feat = ov[["id", "date"]].merge(train_df[["id", "date", *base_cols]], on=["id", "date"], how="left")
    feat_mat = np.nan_to_num(ov_feat[base_cols].to_numpy(dtype=np.float64), nan=0.5)
    neut_results: dict[str, Any] = {}
    best_preset = "v2_baseline"
    best_comp = float(results["v2_baseline"]["composite"] or -1e9)
    best_neut = 0.0
    best_ch = 0.0

    for cand_name, cand_ch in (("v3_grandmaster", 0.0), ("v3_cross_horizon", ch_w)):
        c_val = results[cand_name]["composite"]
        if c_val is not None and float(c_val) > best_comp + 1e-5:
            best_comp = float(c_val)
            best_preset = cand_name
            best_neut = 0.0
            best_ch = cand_ch

    for prop in _NEUT_SWEEP:
        if prop <= 0.0:
            neut_results["prop_0.00"] = results["v3_cross_horizon"]
            continue
        p10_n = _apply_cross_sectional_rank_and_neut(
            ov, "v3_ch_10d", feat_mat, proportion=prop, n_components=cfg.neutralization_components
        )
        p30_n = _apply_cross_sectional_rank_and_neut(
            ov, "v3_ch_30d", feat_mat, proportion=prop, n_components=cfg.neutralization_components
        )
        tmp_n = ov[["date", "target_10d", "target_30d", "meta_10d", "meta_30d"]].copy()
        tmp_n["p10"] = p10_n
        tmp_n["p30"] = p30_n
        res_n = _eval_pair(tmp_n, "p10", "p30", with_meta=True)
        neut_results[f"prop_{prop:.2f}"] = res_n
        n_val = res_n["composite"]
        if n_val is not None and float(n_val) > best_comp + 1e-5:
            best_comp = float(n_val)
            best_preset = "v3_cross_horizon"
            best_neut = prop
            best_ch = ch_w

    # HyperCore 18-feature strict purge_days=31 blend sweep
    now_ms = int(time.time() * 1000)
    candles_by_coin, funding_by_coin = fetch_hypercore_universe_panel(
        coins,
        start_ms=now_ms - 210 * MS_PER_DAY,
        end_ms=now_ms,
        cfg=cfg,
        http_client=hl_client,
        max_workers=4,
        include_funding=True,
    )
    btc_c = candles_by_coin.get("BTC", pd.DataFrame())
    hl_blend_results: dict[str, Any] = {}
    best_hl_weight = 0.0
    if not btc_c.empty:
        hl_min = pd.to_datetime(int(btc_c["open_ms"].min()), unit="ms", utc=True).tz_localize(None).normalize()
        hl_max = pd.to_datetime(int(btc_c["open_ms"].max()), unit="ms", utc=True).tz_localize(None).normalize()
        eval_dates = list(pd.date_range(hl_min + pd.Timedelta(days=31), hl_max - pd.Timedelta(days=12), freq="D"))
        hl_feat = build_hypercore_feature_panel(
            coins,
            eval_dates,
            cfg=cfg,
            candles_by_coin=candles_by_coin,
            funding_by_coin=funding_by_coin,
            normalize=True,
        )
        hl_tgt = compute_forward_rank_targets_from_candles(candles_by_coin, eval_dates)
        hl_panel = hl_feat.merge(hl_tgt, on=["id", "date"], how="inner").merge(
            meta_df[["id", "date", "meta_10d", "meta_30d"]], on=["id", "date"], how="left"
        )
        hl_oof = _walkforward_hl_predictions(hl_panel, cfg, min_train_dates=20, purge_days=31)
        if not hl_oof.empty:
            base_10_col = "v2_10d" if best_preset == "v2_baseline" else ("v3_raw_10d" if best_ch == 0.0 else "v3_ch_10d")
            base_30_col = "v2_30d" if best_preset == "v2_baseline" else ("v3_raw_30d" if best_ch == 0.0 else "v3_ch_30d")
            joined = hl_oof.merge(oof[["id", "date", base_10_col, base_30_col]], on=["id", "date"], how="inner")
            if not joined.empty and joined["date"].nunique() >= 10:
                j_meta = joined["meta_10d"].notna().any()
                best_hl_comp = -1e9
                for w in _HL_SWEEP:
                    b10 = _evaluate_oof_blend(
                        joined,
                        v3_col=base_10_col,
                        hl_col="hl_pred_10d",
                        target_col="target_10d",
                        meta_col="meta_10d" if j_meta else None,
                        weight_hl=w,
                    )
                    b30 = _evaluate_oof_blend(
                        joined,
                        v3_col=base_30_col,
                        hl_col="hl_pred_30d",
                        target_col="target_30d",
                        meta_col="meta_30d" if j_meta else None,
                        weight_hl=w,
                    )
                    comp = composite_raw_unique_score(b10, b30)
                    hl_blend_results[f"w_{w:.2f}"] = {
                        "10d": _clean_metrics_dict(b10),
                        "30d": _clean_metrics_dict(b30),
                        "composite": round(comp, 5) if math.isfinite(comp) else None,
                    }
                    if math.isfinite(comp) and comp > best_hl_comp + 1e-5:
                        best_hl_comp = comp
                        best_hl_weight = w

    report: dict[str, Any] = {
        "n_base_features": len(base_cols),
        "n_aug_features": len(aug_cols),
        "n_hl_features": len(HYPERCORE_FEATURE_COLS),
        "purge_days": cfg.purge_days,
        "folds": fold_stats,
        "n_meta_overlap_rows": int(len(ov)),
        "n_meta_overlap_dates": int(ov["date"].nunique()),
        "models_422d": results,
        "per_head_422d": head_metrics,
        "neutralization_sweep": neut_results,
        "hypercore_18_purge31_sweep": hl_blend_results,
        "winner": {
            "preset": "v2" if best_preset == "v2_baseline" else "v3_grandmaster",
            "source_key": best_preset,
            "neutralization_prop": best_neut,
            "cross_horizon_blend": best_ch,
            "hl_weight": best_hl_weight,
            "composite_422d": round(best_comp, 5) if math.isfinite(best_comp) else None,
        },
    }
    write_json_atomic(cfg.cache_dir / "v3_ablation_report.json", report)
    return report


def _fit_hl_live_preds(
    cfg: CrowdCentConfig,
    expected_ids: list[str],
    inf_date: pd.Timestamp,
    *,
    hl_client: httpx.Client | None = None,
    stats: dict[str, int] | None = None,
) -> tuple[dict[str, np.ndarray] | None, int]:
    now_ms = int(time.time() * 1000)
    candles_by_coin, funding_by_coin = fetch_hypercore_universe_panel(
        expected_ids,
        start_ms=now_ms - 95 * MS_PER_DAY,
        end_ms=now_ms,
        cfg=cfg,
        http_client=hl_client,
        max_workers=4,
        include_funding=True,
    )
    if stats is not None:
        stats["funding_cut_off_coins"] = sum(
            1 for c in expected_ids if c not in funding_by_coin or funding_by_coin[c].attrs.get("incomplete", False)
        )
    btc_c = candles_by_coin.get("BTC", pd.DataFrame())
    if btc_c.empty:
        return None, 0
    min_dt = pd.to_datetime(int(btc_c["open_ms"].min()), unit="ms", utc=True).tz_localize(None).normalize()
    hist_dates = list(pd.date_range(min_dt + pd.Timedelta(days=31), inf_date - pd.Timedelta(days=11), freq="D"))
    if len(hist_dates) < 15:
        return None, 0
    live_panel = build_hypercore_feature_panel(
        expected_ids,
        [inf_date],
        cfg=cfg,
        candles_by_coin=candles_by_coin,
        funding_by_coin=funding_by_coin,
        normalize=True,
    ).set_index("id").reindex(expected_ids)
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
    if len(tr_hl) < 200:
        return None, 0

    hl_cols = list(HYPERCORE_FEATURE_COLS)
    x_tr = tr_hl[hl_cols].fillna(0.5).to_numpy(dtype=np.float64)
    x_live = live_panel[hl_cols].fillna(0.5).to_numpy(dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    for target_col in TARGETS:
        tag = "10d" if target_col == "target_10d" else "30d"
        y_tr = tr_hl[target_col].to_numpy(dtype=np.float64)
        mask = np.isfinite(y_tr)
        if int(mask.sum()) < 200:
            return None, 0
        ridge = Ridge(alpha=float(cfg.ridge_alpha))
        ridge.fit(x_tr[mask], y_tr[mask])
        out[tag] = rank_normalize_01(ridge.predict(x_live))
    return out, len(hl_cols)


def _is_auto_queued_submission(sub: Mapping[str, Any]) -> bool:
    """Return True if a submission record is an unrefreshed auto-queued rollover."""
    status = str(sub.get("status") or "").strip().lower()
    if status == "queued":
        return True
    pred_file = str(sub.get("prediction_file") or "").strip()
    if not pred_file:
        return False
    basename = Path(urlparse(pred_file).path).name.lower()
    return basename.startswith("queued_")


def raise_if_late(slot_results: list[dict[str, Any]]) -> None:
    """Fail the run when CrowdCent queued its predictions for the next period: the current one had closed."""
    late = [int(s["slot"]) for s in slot_results if _is_auto_queued_submission(s.get("receipt") or {})]
    if late:
        raise RuntimeError(f"The period closed before the submission: slots {late} are only queued for the next one")


def _submitted_slots_for_current_period(client: CrowdCentClient, cache_dir: Path) -> set[int]:
    """Slots that already hold a submission made from the current period's data.

    Every submission is also queued for the next period, so on the next day all slots look taken by copies of
    yesterday's predictions. Such a copy does not count when either the CrowdCent record itself is queued
    (``status == "queued"`` or ``prediction_file`` basename ``queued_*``) or the receipt of our own last
    submission in that slot names an older period. A non-queued slot without a receipt was filled elsewhere
    and is left alone.
    """
    try:
        subs = client.list_submissions(period="current")
    except Exception as exc:
        note_degraded(__name__, "list_current_submissions", exc)
        return set()
    taken: dict[int, dict[str, Any]] = {}
    for sub in subs:
        if not isinstance(sub, dict) or sub.get("slot") is None:
            continue
        if _is_auto_queued_submission(sub):
            continue
        taken[int(sub["slot"])] = sub
    if not taken:
        return set()
    try:
        release = str(client.get_inference_data("current").get("release_date") or "")[:10]
    except Exception as exc:
        note_degraded(__name__, "current_period_release_date", exc)
        release = ""
    fresh: set[int] = set()
    for slot, sub in taken.items():
        period = release or str(sub.get("inference_data_release_date") or "")[:10]
        entry = read_json_safe(cache_dir / f"last_submission_slot{slot}.json")
        receipt = entry.get("receipt") if isinstance(entry, dict) else None
        own = str((receipt or {}).get("inference_data_release_date") or "")[:10]
        if own and period and own < period:
            continue
        fresh.add(slot)
    return fresh


def build_daily_slot_specs(cfg: CrowdCentConfig, *, include_experimental: bool = True) -> list[dict[str, Any]]:
    """Build ordered slot specifications for daily multi-slot CrowdCent training."""
    primary_slot = max(1, int(cfg.slot))
    slot_specs: list[dict[str, Any]] = [
        {
            "slot": primary_slot,
            "is_experimental": False,
            "preset": "v6_grandmaster",
            "neutralization": 0.30,
            "cross_horizon": 0.15,
            "hl_weight": 0.30,
            "notes": (
                "hl_quant v6+HL PRIMARY: 70% v6(neut=0.30) + 30% HyperCore(18 HL), ch=0.15"
            ),
        }
    ]
    if include_experimental:
        exp_specs = [
            {
                "slot": 2,
                "is_experimental": True,
                "preset": "v3_grandmaster",
                "neutralization": 0.35,
                "cross_horizon": cfg.cross_horizon_blend,
                "hl_weight": 0.30,
                "notes": "hl_quant v3-exp high-unique (neut=0.35, w_hl=0.30, 18 HL)",
            },
            {
                "slot": 3,
                "is_experimental": True,
                "preset": "neural_linear",
                "neutralization": 0.15,
                "cross_horizon": 0.15,
                "hl_weight": 0.20,
                "notes": "hl_quant v3-exp neural_linear (Ridge+MLP, no GBDT, w_hl=0.20, 18 HL)",
            },
            {
                "slot": 4,
                "is_experimental": True,
                "preset": "v5_champion",
                "neutralization": 0.0,
                "cross_horizon": 0.15,
                "hl_weight": 0.0,
                "notes": "hl_quant v5 control: 85% TrackA + 15% CBOE/DVOL-Macro, ch=0.15 (OOS 0.11114)",
            },
            {
                "slot": 5,
                "is_experimental": True,
                "preset": "v5_champion",
                "neutralization": 0.25,
                "cross_horizon": 0.15,
                "hl_weight": 0.25,
                "notes": "hl_quant v5-exp HL-UNIQUE: 75% v5(neut=0.25) + 25% HyperCore(18 HL), ch=0.15",
            },
        ]
        slot_specs.extend(sp for sp in exp_specs if int(sp["slot"]) != primary_slot)
    return slot_specs


def train_and_predict_slot_specs(
    cfg: CrowdCentConfig,
    pending_specs: list[dict[str, Any]],
    *,
    train_path: Path,
    meta_path: Path | None,
    inf_path: Path,
    hl_client: httpx.Client | None = None,
    n_jobs: int = 4,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Fit shared models once and write validated ``submission_slot{N}.parquet`` files."""

    def _emit(msg: str) -> None:
        if progress is not None:
            progress(msg)

    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    primary_slot = max(1, int(cfg.slot))
    train_df = _ensure_date_col(pd.read_parquet(train_path), "date")
    inf_df = _ensure_date_col(pd.read_parquet(inf_path), "date")
    base_cols = _get_feature_cols(train_df)
    expected_ids = inf_df["id"].astype(str).tolist()
    inf_date = pd.Timestamp(inf_df["date"].max()).tz_localize(None).normalize()
    inf_feat_mat = np.nan_to_num(inf_df[base_cols].to_numpy(dtype=np.float64), nan=0.5)

    need_v6 = any(sp["preset"] in ("v6_grandmaster", "v6_max_unique") for sp in pending_specs)
    need_uncrowded = any(sp["preset"] == "v6_max_unique" for sp in pending_specs)
    need_v4 = any(
        sp["preset"] in ("v6_grandmaster", "v6_max_unique", "v5_champion", "v5_xgb_ndcg", "v4_champion", "v4_high_unique")
        for sp in pending_specs
    )
    need_resid = any(sp["preset"] in ("v4_champion", "v4_high_unique") for sp in pending_specs)
    need_xgb = any(sp["preset"] == "v5_xgb_ndcg" for sp in pending_specs)
    need_v2 = any(sp["preset"] == "v2" for sp in pending_specs)
    need_v3 = any(sp["preset"] in ("v3_grandmaster", "neural_linear") for sp in pending_specs)

    aug_tr: pd.DataFrame | None = None
    aug_inf: pd.DataFrame | None = None
    aug_cols: list[str] = []
    if need_v3:
        _emit("Building v3 lag-dynamics features")
        aug_tr, aug_cols = augment_v3_lag_features(train_df)
        aug_inf, _ = augment_v3_lag_features(inf_df)

    v2_preds: dict[str, np.ndarray] = {}
    gm_heads: dict[str, dict[str, np.ndarray]] = {}
    track_a_v4: dict[str, Any] = {}
    macro_v4: dict[str, np.ndarray] = {}
    resid_v4: dict[str, np.ndarray] = {}
    xgb_out: dict[str, Any] = {"used_xgboost": False, "device": "none"}
    regime_out: dict[str, Any] = {}
    uncrowded_out: dict[str, Any] = {"used_uncrowded": False}
    neural_out: dict[str, Any] = {"used_torch": False, "device": "none"}
    macro_refresh_status: dict[str, bool] = {}

    if need_v4:
        _emit("Refreshing macro caches")
        macro_refresh_status = refresh_macro_caches()
        _emit(f"Fitting Track A v4 (n_jobs={n_jobs})")
        track_a_v4 = fit_predict_track_a_v4(train_df, inf_df, base_cols, cfg, n_jobs=n_jobs)
        _emit("Fitting Macro blend")
        macro_v4, _n_macro = fit_predict_macro_blend(train_df, inf_df, base_cols, cfg)
        if need_resid and meta_path is not None and meta_path.is_file():
            meta_df = _load_meta_model(meta_path)
            ov_df = train_df.merge(
                meta_df[["id", "date", "meta_10d", "meta_30d"]], on=["id", "date"], how="inner"
            )
            if len(ov_df) >= 200:
                _emit("Fitting Meta-Residual HGB")
                resid_v4 = fit_predict_meta_residual_hgb(ov_df, inf_df, base_cols, random_seed=cfg.random_seed)
        if need_resid and not resid_v4:
            resid_v4 = {"10d": track_a_v4["pred_10d"], "30d": track_a_v4["pred_30d"]}
        if need_v2:
            v2_preds = {"10d": track_a_v4["v2_10d"], "30d": track_a_v4["v2_30d"]}

    if need_v6:
        _emit("Fitting Crypto Regime (DeFiLlama + Fear&Greed + CBOE/DVOL)")
        regime_out = fit_predict_crypto_regime(train_df, inf_df, base_cols, cfg, n_jobs=n_jobs)
        _emit("Fitting PyTorch Set-Transformer + TabM-K16")
        neural_out = fit_predict_neural_set_and_tabm(train_df, inf_df, base_cols, cfg)
        if need_uncrowded:
            meta_df_u = _load_meta_model(meta_path) if (meta_path is not None and meta_path.is_file()) else None
            _emit("Fitting Uncrowded-156 LightGBM")
            uncrowded_out = fit_predict_uncrowded_drop(train_df, meta_df_u, inf_df, base_cols, cfg, n_jobs=n_jobs)

    if need_xgb:
        _emit("Fitting XGBRanker (rank:ndcg)")
        xgb_out = fit_predict_xgb_ndcg(train_df, inf_df, base_cols, cfg, n_jobs=n_jobs)

    for target_col in TARGETS:
        tag = "10d" if target_col == "target_10d" else "30d"
        y_tr = train_df[target_col].to_numpy(dtype=np.float64)
        if need_v2 and tag not in v2_preds:
            _emit(f"Fitting v2 baseline ({tag})")
            v2_m = RankerEnsemble(
                ridge_alpha=cfg.ridge_alpha,
                hgb_max_iter=cfg.hgb_max_iter,
                hgb_max_depth=cfg.hgb_max_depth,
                hgb_learning_rate=cfg.hgb_learning_rate,
                hgb_min_samples_leaf=cfg.hgb_min_samples_leaf,
                ridge_weight=cfg.ridge_weight,
                random_seed=cfg.random_seed,
            )
            v2_m.fit(train_df[base_cols], y_tr)
            v2_preds[tag] = rank_normalize_01(v2_m.predict(inf_df[base_cols]))
        if need_v3 and aug_tr is not None and aug_inf is not None:
            _emit(f"Fitting v3 Grandmaster ({tag})")
            gm = GrandmasterEnsemble(
                recency_half_life_days=cfg.recency_half_life_days,
                ndcg_tail_power=cfg.ndcg_tail_power,
                random_seed=cfg.random_seed,
                hgb_max_iter=200,
                mlp_max_iter=20,
                include_mlp=True,
            )
            gm.fit(aug_tr[aug_cols], y_tr, dates=train_df["date"])
            gm_heads[tag] = gm.predict_heads(aug_inf[aug_cols])

    need_hl = any(float(sp["hl_weight"]) > 0.0 for sp in pending_specs)
    if need_hl:
        _emit("Fetching/fitting HyperCore 18 features")
    hl_stats: dict[str, int] = {}
    hl_preds, n_hl_feats = (
        _fit_hl_live_preds(cfg, expected_ids, inf_date, hl_client=hl_client, stats=hl_stats) if need_hl else (None, 0)
    )

    missing_macro = sorted(Path(name).stem for name, ok in macro_refresh_status.items() if not ok)
    slot_outputs: list[dict[str, Any]] = []
    skipped_slots: list[dict[str, Any]] = []
    made: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for sp in pending_specs:
        slot_num = int(sp["slot"])
        preset = str(sp["preset"])
        notes = str(sp["notes"])
        neut = float(sp["neutralization"])
        ch_w = float(sp["cross_horizon"])
        w_hl = float(sp["hl_weight"])

        if preset == "v6_grandmaster":
            v5_10, v5_30 = compute_v5_champion_blend(
                track_a_v4["pred_10d"], track_a_v4["pred_30d"], macro_v4["10d"], macro_v4["30d"], cross_horizon=0.15
            )
            if bool(neural_out.get("used_torch", False)) and regime_out:
                p10, p30 = compute_v6_grandmaster_blend(
                    v5_10, v5_30,
                    regime_out["10d"], regime_out["30d"],
                    neural_out["set_10d"], neural_out["set_30d"],
                    neural_out["tabm_10d"], neural_out["tabm_30d"],
                    cross_horizon=ch_w,
                )
            else:
                p10, p30 = v5_10, v5_30
                notes = (
                    f"hl_quant v5 instead of {preset} (torch or LightGBM is missing, "
                    f"neut={neut:.2f}, w_hl={w_hl:.2f}): 85% TrackA + 15% Macro, ch={ch_w:.2f}"
                )
                preset = "v5_champion"
        elif preset == "v6_max_unique":
            v5_10, v5_30 = compute_v5_champion_blend(
                track_a_v4["pred_10d"], track_a_v4["pred_30d"], macro_v4["10d"], macro_v4["30d"], cross_horizon=0.15
            )
            if bool(neural_out.get("used_torch", False)) and regime_out and bool(uncrowded_out.get("used_uncrowded", False)):
                p10, p30 = compute_v6_max_unique_blend(
                    v5_10, v5_30,
                    uncrowded_out["10d"], uncrowded_out["30d"],
                    regime_out["10d"], regime_out["30d"],
                    neural_out["set_10d"], neural_out["set_30d"],
                    neural_out["tabm_10d"], neural_out["tabm_30d"],
                    cross_horizon=ch_w,
                )
            else:
                p10, p30 = v5_10, v5_30
                notes = (
                    f"hl_quant v5 instead of {preset} (torch or LightGBM is missing, "
                    f"neut={neut:.2f}, w_hl={w_hl:.2f}): 85% TrackA + 15% Macro, ch={ch_w:.2f}"
                )
                preset = "v5_champion"
        elif preset == "v5_champion":
            p10, p30 = compute_v5_champion_blend(
                track_a_v4["pred_10d"],
                track_a_v4["pred_30d"],
                macro_v4["10d"],
                macro_v4["30d"],
                cross_horizon=ch_w,
            )
        elif preset == "v5_xgb_ndcg":
            if bool(xgb_out.get("used_xgboost", False)):
                p10, p30 = compute_v5_xgb_ndcg_blend(
                    track_a_v4["pred_10d"],
                    track_a_v4["pred_30d"],
                    macro_v4["10d"],
                    macro_v4["30d"],
                    xgb_out["10d"],
                    xgb_out["30d"],
                    cross_horizon=ch_w,
                )
            else:
                p10, p30 = compute_v5_champion_blend(
                    track_a_v4["pred_10d"],
                    track_a_v4["pred_30d"],
                    macro_v4["10d"],
                    macro_v4["30d"],
                    cross_horizon=ch_w,
                )
        elif preset == "v4_champion":
            p10, p30 = compute_v4_champion_blend(
                track_a_v4["pred_10d"],
                track_a_v4["pred_30d"],
                macro_v4["10d"],
                macro_v4["30d"],
                resid_v4["10d"],
                resid_v4["30d"],
                cross_horizon=ch_w,
            )
        elif preset == "v4_high_unique":
            p10, p30 = compute_v4_high_unique_blend(
                track_a_v4["lgb_rank_10d"],
                track_a_v4["lgb_rank_30d"],
                macro_v4["10d"],
                macro_v4["30d"],
                resid_v4["10d"],
                resid_v4["30d"],
                cross_horizon=ch_w,
            )
        elif preset == "v2":
            p10 = v2_preds["10d"].copy()
            p30 = v2_preds["30d"].copy()
        else:
            w_map = NEURAL_LINEAR_HEAD_WEIGHTS if preset == "neural_linear" else CHAMPION_HEAD_WEIGHTS
            d_inf = pd.Series([inf_date] * len(expected_ids))
            p10 = _blend_heads(gm_heads["10d"], w_map, d_inf)
            p30 = _blend_heads(gm_heads["30d"], w_map, d_inf)

        if preset not in ("v6_grandmaster", "v6_max_unique", "v5_champion", "v5_xgb_ndcg", "v4_champion", "v4_high_unique") and ch_w > 0.0:
            p10_mix = rank_normalize_01((1.0 - ch_w) * rank_normalize_01(p10) + ch_w * rank_normalize_01(p30))
            p30_mix = rank_normalize_01((1.0 - ch_w) * rank_normalize_01(p30) + ch_w * rank_normalize_01(p10))
            p10, p30 = p10_mix, p30_mix

        if neut > 0.0:
            p10 = rank_normalize_01(
                neutralize_predictions(p10, inf_feat_mat, proportion=neut, n_components=cfg.neutralization_components)
            )
            p30 = rank_normalize_01(
                neutralize_predictions(p30, inf_feat_mat, proportion=neut, n_components=cfg.neutralization_components)
            )

        if hl_preds is not None and w_hl > 0.0:
            p10 = rank_normalize_01((1.0 - w_hl) * rank_normalize_01(p10) + w_hl * hl_preds["10d"])
            p30 = rank_normalize_01((1.0 - w_hl) * rank_normalize_01(p30) + w_hl * hl_preds["30d"])

        twin = next((n for n, (a, b) in made.items() if np.array_equal(a, p10) and np.array_equal(b, p30)), None)
        if twin is not None and bool(sp["is_experimental"]):
            skipped_slots.append({"slot": slot_num, "reason": f"same predictions as slot {twin}"})
            continue
        made[slot_num] = (p10, p30)
        if missing_macro and preset in ("v6_grandmaster", "v6_max_unique", "v5_champion", "v5_xgb_ndcg", "v4_champion", "v4_high_unique"):
            notes += f" [macro files not refreshed: {', '.join(missing_macro)}]"

        sub_df = pd.DataFrame({"id": expected_ids, "pred_10d": p10, "pred_30d": p30})
        validate_submission_df(sub_df, expected_ids)
        slot_path = cfg.cache_dir / f"submission_slot{slot_num}.parquet"
        sub_df.to_parquet(slot_path, index=False)
        if slot_num == primary_slot:
            sub_df.to_parquet(cfg.cache_dir / "submission_latest.parquet", index=False)

        slot_outputs.append(
            {
                "slot": slot_num,
                "preset": preset,
                "is_experimental": bool(sp["is_experimental"]),
                "neutralization": neut,
                "cross_horizon": ch_w,
                "hl_weight": w_hl if hl_preds is not None else 0.0,
                "n_hl_features": n_hl_feats if hl_preds is not None else 0,
                "notes": notes,
                "submission_path": str(slot_path),
            }
        )

    return {
        "inference_date": str(inf_date.date()),
        "n_rows": len(expected_ids),
        "expected_ids": expected_ids,
        "used_lightgbm": bool(track_a_v4.get("used_lightgbm", False)),
        "used_xgboost": bool(xgb_out.get("used_xgboost", False)),
        "xgb_device": str(xgb_out.get("device", "none")),
        "used_torch": bool(neural_out.get("used_torch", False)),
        "torch_device": str(neural_out.get("device", "none")),
        "used_uncrowded": bool(uncrowded_out.get("used_uncrowded", False)),
        "n_crypto_regime_cols": int(regime_out.get("n_crypto_cols", 0)),
        "macro_refresh_status": macro_refresh_status,
        "funding_cut_off_coins": hl_stats.get("funding_cut_off_coins", 0),
        "slots": slot_outputs,
        "skipped_slots": skipped_slots,
    }


def mirror_crowdcent_forward_paper_feed(
    cache_dir: Path,
    data_root: Path | None = None,
    *,
    slot_entries: list[dict[str, Any]] | None = None,
    inference_date: str | None = None,
) -> dict[str, str]:
    """Atomically mirror non-secret CrowdCent prediction artifacts into ``<data_root>/hl_crowdcent/``.

    Strips presigned S3 URLs and other receipt fields from ``last_submission_slot5.json``,
    writing only safe metadata to ``slot5_meta.json``. For ``predict_only=True`` runs, pass
    ``slot_entries`` so ``slot5_meta.json`` reflects the newly generated parquet rather than
    an older submission receipt. Never falls back to primary Slot 1 (``submission_latest.parquet``
    or ``last_submission.json``) and never raises on filesystem errors.
    """
    from datetime import datetime, timezone
    import os
    import shutil

    copied: dict[str, str] = {}
    if data_root is not None:
        root = Path(data_root)
    else:
        data_root_env = env_str("HL_DATA_ROOT", "").strip()
        if data_root_env:
            root = Path(data_root_env)
        else:
            root = Path(env_str("HL_DATA_DIR", "data").strip() or "data") / "paper"
    target_dir = root / "hl_crowdcent"
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "submission_slot5.parquet",
            "meta_model_live.parquet",
            "meta_model.parquet",
        ):
            src = cache_dir / fname
            if not src.is_file():
                continue
            dst = target_dir / fname
            tmp = target_dir / f".{fname}.tmp.{os.getpid()}"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            copied[fname] = str(dst)

        fresh_slot5 = next(
            (e for e in (slot_entries or []) if isinstance(e, dict) and int(e.get("slot") or 0) == 5),
            None,
        )
        slot5_src = cache_dir / "submission_slot5.parquet"
        dst_meta = target_dir / "slot5_meta.json"
        if fresh_slot5 is not None:
            raw_receipt = fresh_slot5.get("receipt")
            receipt: dict[str, Any] = raw_receipt if isinstance(raw_receipt, dict) else {}
            inf_raw = str(receipt.get("inference_data_release_date") or inference_date or "").strip()
            inf_date = inf_raw[:10] if len(inf_raw) >= 10 else None
            submitted_at = receipt.get("submitted_at") or None
            safe_meta: dict[str, Any] = {
                "slot": 5,
                "preset": fresh_slot5.get("preset"),
                "neutralization": fresh_slot5.get("neutralization"),
                "cross_horizon": fresh_slot5.get("cross_horizon"),
                "hl_weight": fresh_slot5.get("hl_weight"),
                "n_hl_features": fresh_slot5.get("n_hl_features"),
                "inference_date": inf_date,
                "submitted_at_utc": submitted_at,
                "generated_at_utc": None if submitted_at else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            write_json_atomic(dst_meta, safe_meta)
            copied["slot5_meta.json"] = str(dst_meta)
        else:
            meta_src = cache_dir / "last_submission_slot5.json"
            receipt_is_current = (
                meta_src.is_file()
                and (not slot5_src.is_file() or meta_src.stat().st_mtime >= slot5_src.stat().st_mtime - 60.0)
            )
            raw_meta = read_json_safe(meta_src) if receipt_is_current else None
            if isinstance(raw_meta, dict) and int(raw_meta.get("slot") or 5) == 5:
                raw_receipt = raw_meta.get("receipt")
                receipt = raw_receipt if isinstance(raw_receipt, dict) else {}
                inf_raw = str(receipt.get("inference_data_release_date") or "").strip()
                inf_date = inf_raw[:10] if len(inf_raw) >= 10 else None
                safe_meta = {
                    "slot": 5,
                    "preset": raw_meta.get("preset"),
                    "neutralization": raw_meta.get("neutralization"),
                    "cross_horizon": raw_meta.get("cross_horizon"),
                    "hl_weight": raw_meta.get("hl_weight"),
                    "n_hl_features": raw_meta.get("n_hl_features"),
                    "inference_date": inf_date,
                    "submitted_at_utc": receipt.get("submitted_at") or None,
                    "generated_at_utc": None,
                }
                write_json_atomic(dst_meta, safe_meta)
                copied["slot5_meta.json"] = str(dst_meta)
            elif dst_meta.is_file() and slot5_src.is_file():
                # Avoid shadowing a newer predict-only parquet with an older mirrored receipt.
                if dst_meta.stat().st_mtime < slot5_src.stat().st_mtime - 60.0:
                    dst_meta.unlink(missing_ok=True)
    except OSError as exc:
        note_degraded(__name__, "mirror_crowdcent_fp_feed", exc)
    return copied


def run_daily_multi_slot(
    cfg: CrowdCentConfig,
    *,
    force: bool = False,
    include_experimental: bool = True,
    predict_only: bool = False,
    only_slots: Collection[int] | None = None,
    cc_client: CrowdCentClient | None = None,
    hl_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Train shared full-history models once and submit up to 4 diverse CrowdCent slots idempotently."""
    owns_cc = cc_client is None
    client = cc_client if cc_client is not None else CrowdCentClient(cfg.challenge_slug, base_url=cfg.base_url)
    try:
        already = _submitted_slots_for_current_period(client, cfg.cache_dir) if (not force and not predict_only) else set()
        primary_slot = max(1, int(cfg.slot))
        slot_specs = build_daily_slot_specs(cfg, include_experimental=include_experimental)
        allowed_slots = {int(s) for s in only_slots} if only_slots is not None else None

        pending_specs = [
            sp
            for sp in slot_specs
            if int(sp["slot"]) not in already and (allowed_slots is None or int(sp["slot"]) in allowed_slots)
        ]
        if not pending_specs:
            return {
                "skipped": True,
                "reason": "all_slots_already_submitted_for_current_period",
                "already_submitted_slots": sorted(already),
                "predict_only": bool(predict_only),
            }

        cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        train_path = cfg.cache_dir / f"training_data_{cfg.training_version}.parquet"
        if not _is_cache_fresh(train_path):
            client.download_training_dataset(cfg.training_version, train_path)

        meta_path = cfg.cache_dir / "meta_model.parquet"
        if not meta_path.is_file() or (time.time() - meta_path.stat().st_mtime) > 86_400.0:
            try:
                client.download_meta_model(meta_path)
            except Exception as exc:
                note_degraded(__name__, "refresh_meta_model", exc)

        inf_path = cfg.cache_dir / "inference_current.parquet"
        inf_source = "current"
        try:
            client.download_inference_data("current", inf_path)
        except CrowdCentNotFoundError:
            inf_source = "latest"
            client.download_inference_data("latest", inf_path)

        trained = train_and_predict_slot_specs(
            cfg,
            pending_specs,
            train_path=train_path,
            meta_path=meta_path if meta_path.is_file() else None,
            inf_path=inf_path,
            hl_client=hl_client,
        )

        slot_results: list[dict[str, Any]] = []
        for out in trained["slots"]:
            slot_num = int(out["slot"])
            slot_path = Path(str(out["submission_path"]))
            entry = {k: v for k, v in out.items() if k != "notes"}
            if not predict_only:
                receipt = client.submit_predictions(
                    slot_path,
                    slot=slot_num,
                    queue_next=cfg.queue_next,
                    is_experimental=bool(out["is_experimental"]),
                    notes=str(out["notes"]),
                )
                entry["receipt"] = receipt
                write_json_atomic(cfg.cache_dir / f"last_submission_slot{slot_num}.json", entry)
                if slot_num == primary_slot:
                    write_json_atomic(cfg.cache_dir / "last_submission.json", entry)
            slot_results.append(entry)
        if not predict_only:
            raise_if_late(slot_results)
        mirror_crowdcent_forward_paper_feed(
            cfg.cache_dir,
            slot_entries=slot_results,
            inference_date=str(trained["inference_date"]),
        )

        return {
            "skipped": False,
            "predict_only": bool(predict_only),
            "inference_source": inf_source,
            "inference_date": trained["inference_date"],
            "n_rows": trained["n_rows"],
            "used_lightgbm": trained["used_lightgbm"],
            "macro_refresh_status": trained["macro_refresh_status"],
            "funding_cut_off_coins": trained["funding_cut_off_coins"],
            "already_submitted_slots": sorted(already),
            "submitted_slots": slot_results,
            "skipped_slots": trained["skipped_slots"],
        }
    finally:
        if owns_cc:
            client.close()
