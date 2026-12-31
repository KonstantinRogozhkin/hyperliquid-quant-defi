"""Daily 0-NMR Numerai Crypto (tournament=12) training, HyperCore overlay, and submission pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from hl_quant.apps.crowdcent.config import CrowdCentConfig
from hl_quant.apps.crowdcent.features import (
    HYPERCORE_FEATURE_COLS,
    MS_PER_DAY,
    build_hypercore_feature_panel,
    fetch_hypercore_universe_panel,
)
from hl_quant.apps.crowdcent.macro import (
    MACRO_REGIME_COLS,
    build_macro_regime_panel,
    merge_macro_features,
    refresh_macro_caches,
)
from hl_quant.apps.numerai_crypto.client import NUMERAI_CRYPTO_TOURNAMENT, NumeraiCryptoClient, NumeraiCryptoError
from hl_quant.common.degradation import note_degraded
from hl_quant.common.io import write_json_atomic

__all__ = [
    "NumeraiCryptoConfig",
    "add_crypto_engineered_features",
    "apply_hl_overlay",
    "run_daily_numerai_crypto",
    "train_and_predict_numerai_crypto",
    "validate_numerai_crypto_df",
]

_TRAIN_DATASET = "crypto/v2.0/train.parquet"
_LIVE_DATASET = "crypto/v2.0/live.parquet"
_META_HIST_DATASET = "crypto/v2.0/historical_meta_models.parquet"
_TARGETS: tuple[tuple[str, float], ...] = (
    ("target_binned_return_20", 0.70),
    ("target_binned_return_60", 0.30),
)
_MACRO_INTERACTION_COLS = (
    "feature_volatility_20d",
    "feature_momentum_20d",
    "feature_market_cap_avg_20d",
    "feature_volume_avg_20d",
)
_MIN_HL_TRAIN_ROWS = 500
_MIN_META_TRAIN_ROWS = 500
_MIN_OVERLAY_COINS = 5
_CACHE_TTL_S = 72_000.0


@dataclass(frozen=True)
class NumeraiCryptoConfig:
    """Configuration for the 0-NMR Numerai Crypto daily prediction pipeline."""

    cache_dir: Path = Path(".neira/research-cache/numerai_crypto")
    crowdcent_cache_dir: Path = Path(".neira/research-cache/crowdcent")
    tournament: int = NUMERAI_CRYPTO_TOURNAMENT
    ridge_alpha: float = 100.0
    hgb_max_iter: int = 100
    hgb_max_depth: int = 4
    hgb_learning_rate: float = 0.05
    hgb_min_samples_leaf: int = 80
    ridge_weight: float = 0.45
    hl_overlay_weight: float = 0.30
    meta_resid_weight: float = 0.35
    random_seed: int = 42
    models: tuple[tuple[str, str], ...] = (
        ("exploit3_hl_macro", "hl_macro"),
        ("exploit3_hl_macro_hc", "hl_macro_hc"),
        ("exploit3_hl_mresid", "hl_metaresid"),
    )


def _rank_01(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) <= 1:
        return np.full(len(arr), 0.5, dtype=np.float64)
    return (rankdata(arr, method="average") - 0.5) / float(len(arr))


def _normalize_symbol_date(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "symbol" not in out.columns:
        out = out.reset_index()
        if "symbol" not in out.columns and "index" in out.columns:
            out = out.rename(columns={"index": "symbol"})
    if "symbol" not in out.columns:
        raise ValueError("Input DataFrame must contain a 'symbol' column or index")
    out["symbol"] = out["symbol"].astype(str).str.upper()
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    return out


def add_crypto_engineered_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compute causal cross-sectional 20d/60d spreads and interaction features per date."""
    out = df.copy()
    spread_pairs = (
        ("momentum", "feature_momentum_20d", "feature_momentum_60d"),
        ("close", "feature_close_avg_20d", "feature_close_avg_60d"),
        ("volume", "feature_volume_avg_20d", "feature_volume_avg_60d"),
        ("volatility", "feature_volatility_20d", "feature_volatility_60d"),
        ("rsi", "feature_relative_strength_index_20d", "feature_relative_strength_index_60d"),
        ("sharpe", "feature_sharpe_ratio_20d", "feature_sharpe_ratio_60d"),
        ("mcap", "feature_market_cap_avg_20d", "feature_market_cap_avg_60d"),
    )
    eng_cols: list[str] = []
    for name, c20, c60 in spread_pairs:
        if c20 in out.columns and c60 in out.columns:
            cname = f"eng_{name}_spread_20_60"
            out[cname] = out[c20].astype(np.float32) - out[c60].astype(np.float32)
            eng_cols.append(cname)

    if "feature_momentum_20d" in out.columns and "feature_volatility_20d" in out.columns:
        out["eng_risk_adj_mom20"] = out["feature_momentum_20d"].astype(np.float32) * (
            1.0 - out["feature_volatility_20d"].astype(np.float32)
        )
        eng_cols.append("eng_risk_adj_mom20")
    if "feature_volume_avg_20d" in out.columns and "feature_market_cap_avg_20d" in out.columns:
        out["eng_turnover20"] = out["feature_volume_avg_20d"].astype(np.float32) - out[
            "feature_market_cap_avg_20d"
        ].astype(np.float32)
        eng_cols.append("eng_turnover20")
    if "feature_bollinger_20d" in out.columns and "feature_relative_strength_index_20d" in out.columns:
        out["eng_boll_rsi20"] = out["feature_bollinger_20d"].astype(np.float32) * out[
            "feature_relative_strength_index_20d"
        ].astype(np.float32)
        eng_cols.append("eng_boll_rsi20")

    for col in eng_cols:
        out[col] = out.groupby("date")[col].rank(pct=True).astype(np.float32).fillna(0.5)
    return out, eng_cols


def apply_hl_overlay(
    base_preds: np.ndarray,
    hl_preds: np.ndarray,
    hl_mask: np.ndarray,
    *,
    weight: float = 0.30,
) -> np.ndarray:
    """Apply HyperCore signal ONLY within HL-listed coins, preserving exact quantile distribution.

    Non-HL coins are left untouched; within HL coins, the blended rank order is mapped back
    onto the sorted ``base_preds[hl_mask]`` values so listing bias never distorts global ranks.
    """
    out = np.asarray(base_preds, dtype=np.float64).copy()
    mask = np.asarray(hl_mask, dtype=bool)
    w = float(np.clip(weight, 0.0, 1.0))
    if w <= 0.0 or int(mask.sum()) < _MIN_OVERLAY_COINS:
        return out

    base_sub = out[mask]
    hl_sub = np.asarray(hl_preds, dtype=np.float64)[mask]
    valid = np.isfinite(base_sub) & np.isfinite(hl_sub)
    if int(valid.sum()) < _MIN_OVERLAY_COINS:
        return out

    b_rank = _rank_01(base_sub[valid])
    h_rank = _rank_01(hl_sub[valid])
    blended = (1.0 - w) * b_rank + w * h_rank
    order = np.argsort(blended, kind="mergesort")
    sorted_vals = np.sort(base_sub[valid])
    remapped = np.empty_like(base_sub[valid])
    remapped[order] = sorted_vals

    idx = np.flatnonzero(mask)[valid]
    out[idx] = remapped
    return out


def validate_numerai_crypto_df(df: pd.DataFrame, expected_symbols: Sequence[str]) -> None:
    """Validate a Numerai Crypto CSV prediction DataFrame before saving or uploading."""
    if list(df.columns) != ["symbol", "prediction"]:
        raise ValueError(f"Expected columns ['symbol', 'prediction'], got {list(df.columns)}")
    expected = [str(s).upper() for s in expected_symbols]
    actual = [str(s).upper() for s in df["symbol"].tolist()]
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError(
            f"Prediction symbols mismatch: expected {len(expected)} unique symbols, got {len(actual)}"
        )
    preds = df["prediction"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(preds)):
        raise ValueError("Predictions contain NaN or infinite values")
    if float(np.min(preds)) <= 0.0 or float(np.max(preds)) >= 1.0:
        raise ValueError(
            f"Predictions must lie strictly inside (0, 1); got [{np.min(preds):.6f}, {np.max(preds):.6f}]"
        )
    if len(preds) > 1 and float(np.std(preds)) <= 1e-4:
        raise ValueError("Predictions are near-constant (std <= 1e-4)")


def _fit_predict_blend(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    cfg: NumeraiCryptoConfig,
) -> np.ndarray:
    ridge = Ridge(alpha=cfg.ridge_alpha)
    ridge.fit(X_tr, y_tr)
    p_r = ridge.predict(X_te)

    min_leaf = min(int(cfg.hgb_min_samples_leaf), max(5, len(y_tr) // 10))
    hgb = HistGradientBoostingRegressor(
        max_iter=cfg.hgb_max_iter,
        max_depth=cfg.hgb_max_depth,
        learning_rate=cfg.hgb_learning_rate,
        min_samples_leaf=min_leaf,
        l2_regularization=5.0,
        random_state=cfg.random_seed,
    )
    hgb.fit(X_tr, y_tr)
    p_h = hgb.predict(X_te)
    return float(cfg.ridge_weight) * _rank_01(p_r) + (1.0 - float(cfg.ridge_weight)) * _rank_01(p_h)


def train_and_predict_numerai_crypto(
    cfg: NumeraiCryptoConfig,
    *,
    train_df: pd.DataFrame,
    live_df: pd.DataFrame,
    macro_panel: pd.DataFrame | None = None,
    hl_panel: pd.DataFrame | None = None,
    meta_hist_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Train base+macro, HyperCore overlay, and meta-residual models and write validated CSVs."""
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    tr = _normalize_symbol_date(train_df)
    lv = _normalize_symbol_date(live_df)
    base_cols = [c for c in tr.columns if c.startswith("feature_") and c in lv.columns]
    if not base_cols:
        raise ValueError("No overlapping feature_* columns found between train_df and live_df")

    tr, eng_cols = add_crypto_engineered_features(tr)
    lv, lv_eng_cols = add_crypto_engineered_features(lv)
    eng_cols = [c for c in eng_cols if c in lv_eng_cols]

    macro_inter_cols: list[str] = []
    if macro_panel is not None and not macro_panel.empty:
        inter_cols = [c for c in _MACRO_INTERACTION_COLS if c in base_cols]
        tr, added_tr = merge_macro_features(tr, macro_panel, interaction_cols=inter_cols)
        lv, added_lv = merge_macro_features(lv, macro_panel, interaction_cols=inter_cols)
        macro_inter_cols = [c for c in added_tr if c in added_lv and c not in MACRO_REGIME_COLS]

    feat_cols = base_cols + eng_cols + macro_inter_cols
    X_tr = tr[feat_cols].fillna(0.5).to_numpy(dtype=np.float32)
    X_lv = lv[feat_cols].fillna(0.5).to_numpy(dtype=np.float32)

    base_live = np.zeros(len(lv), dtype=np.float64)
    total_w = 0.0
    for target_col, weight in _TARGETS:
        if target_col not in tr.columns:
            continue
        y_raw = tr[target_col].to_numpy(dtype=np.float64)
        valid = np.isfinite(y_raw)
        if int(valid.sum()) < 50:
            continue
        base_live += float(weight) * _fit_predict_blend(X_tr[valid], y_raw[valid], X_lv, cfg)
        total_w += float(weight)
    if total_w <= 0.0:
        raise ValueError("No valid target columns with >= 50 rows found in train_df")
    base_live = np.clip(_rank_01(base_live / total_w), 0.001, 0.999)

    used_hypercore = False
    hl_live_overlap = 0
    hl_scores = np.full(len(lv), 0.5, dtype=np.float64)
    hl_mask = np.zeros(len(lv), dtype=bool)
    hl_pred_live = base_live.copy()
    if hl_panel is not None and not hl_panel.empty:
        hp = _normalize_symbol_date(hl_panel)
        hl_cols = [c for c in HYPERCORE_FEATURE_COLS if c in hp.columns]
        if hl_cols:
            for col in hl_cols:
                hp[col] = hp.groupby("date")[col].rank(pct=True).astype(np.float32)
            tr_hl = tr[["symbol", "date", "target_binned_return_20"]].merge(
                hp[["symbol", "date", *hl_cols]], on=["symbol", "date"], how="inner"
            )
            tr_hl = tr_hl.dropna(subset=["target_binned_return_20"])
            lv_hl = lv[["symbol", "date"]].merge(
                hp[["symbol", "date", *hl_cols]], on=["symbol", "date"], how="left"
            )
            hl_mask = lv_hl[hl_cols].notna().any(axis=1).to_numpy()
            hl_live_overlap = int(hl_mask.sum())
            if len(tr_hl) >= _MIN_HL_TRAIN_ROWS and hl_live_overlap >= _MIN_OVERLAY_COINS:
                X_tr_hl = tr_hl[hl_cols].fillna(0.5).to_numpy(dtype=np.float32)
                y_tr_hl = tr_hl["target_binned_return_20"].to_numpy(dtype=np.float64)
                X_lv_hl = lv_hl.loc[hl_mask, hl_cols].fillna(0.5).to_numpy(dtype=np.float32)
                hl_sub_pred = _fit_predict_blend(X_tr_hl, y_tr_hl, X_lv_hl, cfg)
                hl_scores[hl_mask] = hl_sub_pred
                hl_pred_live = np.clip(
                    apply_hl_overlay(base_live, hl_scores, hl_mask, weight=cfg.hl_overlay_weight),
                    0.001,
                    0.999,
                )
                used_hypercore = True

    used_meta_residual = False
    meta_resid_live = hl_pred_live.copy()
    if meta_hist_df is not None and not meta_hist_df.empty and "target_binned_return_20" in tr.columns:
        mh = _normalize_symbol_date(meta_hist_df)
        pred_col = "meta_pred" if "meta_pred" in mh.columns else ("prediction" if "prediction" in mh.columns else "")
        if pred_col:
            mh = mh.rename(columns={pred_col: "meta_pred"})[["symbol", "date", "meta_pred"]]
            tr_m = tr[["symbol", "date", "target_binned_return_20", *feat_cols]].merge(
                mh, on=["symbol", "date"], how="inner"
            )
            tr_m = tr_m.dropna(subset=["target_binned_return_20", "meta_pred"])
            if len(tr_m) >= _MIN_META_TRAIN_ROWS:
                y_raw_m = tr_m["target_binned_return_20"].to_numpy(dtype=np.float64)
                m_vals = tr_m["meta_pred"].to_numpy(dtype=np.float64)
                yc = y_raw_m - float(np.mean(y_raw_m))
                mc = m_vals - float(np.mean(m_vals))
                beta = float(np.dot(yc, mc) / max(float(np.dot(mc, mc)), 1e-12))
                y_resid = yc - beta * mc
                X_tr_m = tr_m[feat_cols].fillna(0.5).to_numpy(dtype=np.float32)
                p_resid_live = _fit_predict_blend(X_tr_m, y_resid, X_lv, cfg)
                w_r = float(np.clip(cfg.meta_resid_weight, 0.0, 1.0))
                blended_mr = np.clip(
                    _rank_01((1.0 - w_r) * base_live + w_r * _rank_01(p_resid_live)),
                    0.001,
                    0.999,
                )
                if used_hypercore:
                    blended_mr = np.clip(
                        apply_hl_overlay(blended_mr, hl_scores, hl_mask, weight=cfg.hl_overlay_weight),
                        0.001,
                        0.999,
                    )
                meta_resid_live = blended_mr
                used_meta_residual = True

    expected_symbols = lv["symbol"].tolist()
    live_date = str(pd.Timestamp(lv["date"].max()).date())
    outputs: list[dict[str, Any]] = []
    for model_name, variant in cfg.models:
        if variant == "hl_metaresid":
            preds = meta_resid_live
        elif variant == "hl_macro_hc":
            preds = hl_pred_live
        else:
            preds = base_live
        sub_df = pd.DataFrame({"symbol": expected_symbols, "prediction": preds})
        validate_numerai_crypto_df(sub_df, expected_symbols)
        csv_path = cfg.cache_dir / f"submission_{model_name}.csv"
        tmp_path = csv_path.with_suffix(".csv.tmp")
        sub_df.to_csv(tmp_path, index=False)
        tmp_path.replace(csv_path)
        outputs.append(
            {
                "model_name": model_name,
                "variant": variant,
                "submission_path": str(csv_path),
                "n_rows": len(sub_df),
                "pred_std": round(float(sub_df["prediction"].std()), 4),
                "used_hypercore": used_hypercore if variant in ("hl_macro_hc", "hl_metaresid") else False,
                "used_meta_residual": used_meta_residual if variant == "hl_metaresid" else False,
            }
        )

    return {
        "live_date": live_date,
        "n_symbols": len(expected_symbols),
        "n_features": len(feat_cols),
        "n_macro_interactions": len(macro_inter_cols),
        "used_hypercore": used_hypercore,
        "used_meta_residual": used_meta_residual,
        "hl_live_overlap": hl_live_overlap,
        "models": outputs,
    }


def _load_or_refresh_hl_panel(
    cfg: NumeraiCryptoConfig,
    symbols: Sequence[str],
    train_dates: Sequence[pd.Timestamp],
    live_date: pd.Timestamp,
    *,
    refresh_hypercore: bool,
) -> pd.DataFrame | None:
    cc_cfg = CrowdCentConfig(
        cache_dir=cfg.crowdcent_cache_dir,
        hypercore_cache_dir=cfg.crowdcent_cache_dir / "hypercore",
    )
    candle_dir = cc_cfg.hypercore_cache_dir / "candles"
    funding_dir = cc_cfg.hypercore_cache_dir / "funding"
    cached_coins = {p.stem.upper() for p in candle_dir.glob("*.parquet")} if candle_dir.is_dir() else set()
    universe_symbols = sorted({s.upper() for s in symbols if str(s).strip()})
    overlap_coins = sorted(cached_coins & set(universe_symbols))
    if not overlap_coins:
        if not refresh_hypercore or not universe_symbols:
            return None
        overlap_coins = universe_symbols

    candles_by_coin: dict[str, pd.DataFrame] = {}
    funding_by_coin: dict[str, pd.DataFrame] = {}
    if refresh_hypercore:
        try:
            end_ms = int(live_date.value // 1_000_000) + MS_PER_DAY
            start_ms = end_ms - 180 * MS_PER_DAY
            candles_by_coin, funding_by_coin = fetch_hypercore_universe_panel(
                overlap_coins,
                start_ms=start_ms,
                end_ms=end_ms,
                cfg=cc_cfg,
                max_workers=6,
                include_funding=True,
                tail_only=bool(cached_coins),
            )
        except Exception as exc:
            note_degraded(__name__, "refresh_hypercore_for_numerai_crypto", exc)

    if not candles_by_coin:
        for coin in overlap_coins:
            cp = candle_dir / f"{coin}.parquet"
            fp = funding_dir / f"{coin}.parquet"
            if cp.is_file():
                candles_by_coin[coin] = pd.read_parquet(cp)
            if fp.is_file():
                funding_by_coin[coin] = pd.read_parquet(fp)
    if not candles_by_coin:
        return None

    cutoff = live_date - pd.Timedelta(days=185)
    dates_needed = sorted({pd.Timestamp(d) for d in train_dates if pd.Timestamp(d) >= cutoff} | {live_date})
    panel = build_hypercore_feature_panel(
        sorted(candles_by_coin.keys()),
        dates_needed,
        cfg=cc_cfg,
        candles_by_coin=candles_by_coin,
        funding_by_coin=funding_by_coin,
        normalize=False,
    )
    if panel.empty:
        return None
    return panel.rename(columns={"id": "symbol"})


def _read_last_submitted_round(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        val = data.get("round_number")
        return int(val) if val is not None else None
    except (OSError, ValueError, TypeError) as exc:
        note_degraded(__name__, "read_last_numerai_submission", exc)
        return None


def run_daily_numerai_crypto(
    cfg: NumeraiCryptoConfig,
    *,
    submit: bool = True,
    force: bool = False,
    refresh_hypercore: bool = True,
    client: NumeraiCryptoClient | None = None,
) -> dict[str, Any]:
    """Download Numerai Crypto v2.0 data, train both 0-NMR models, and optionally submit."""
    t0 = time.monotonic()
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    cli = client if client is not None else NumeraiCryptoClient(tournament=cfg.tournament)
    try:
        current_round = cli.get_current_round()
        round_num = int(current_round["number"])

        if submit and not force:
            already = [
                name
                for name, _variant in cfg.models
                if _read_last_submitted_round(cfg.cache_dir / f"last_submission_{name}.json") == round_num
            ]
            if len(already) == len(cfg.models):
                return {
                    "skipped": True,
                    "reason": "all_models_already_submitted_for_current_round",
                    "round_number": round_num,
                    "already_submitted_models": already,
                }

        train_path = cfg.cache_dir / "train.parquet"
        if not train_path.is_file() or (time.time() - train_path.stat().st_mtime) > _CACHE_TTL_S:
            cli.download_dataset(_TRAIN_DATASET, train_path)
        live_path = cfg.cache_dir / "live.parquet"
        cli.download_dataset(_LIVE_DATASET, live_path)

        train_df = pd.read_parquet(train_path)
        live_df = pd.read_parquet(live_path)

        meta_hist_df: pd.DataFrame | None = None
        if any(variant == "hl_metaresid" for _name, variant in cfg.models):
            meta_hist_path = cfg.cache_dir / "historical_meta_models.parquet"
            if not meta_hist_path.is_file() or (time.time() - meta_hist_path.stat().st_mtime) > _CACHE_TTL_S:
                try:
                    cli.download_dataset(_META_HIST_DATASET, meta_hist_path)
                except Exception as exc:
                    note_degraded(__name__, "refresh_meta_hist_for_numerai_crypto", exc)
            if meta_hist_path.is_file():
                try:
                    meta_hist_df = pd.read_parquet(meta_hist_path)
                except Exception as exc:
                    note_degraded(__name__, "read_meta_hist_for_numerai_crypto", exc)

        macro_panel: pd.DataFrame | None = None
        try:
            refresh_macro_caches()
            macro_panel = build_macro_regime_panel(lag_days=1)
        except Exception as exc:
            note_degraded(__name__, "refresh_macro_for_numerai_crypto", exc)

        lv_norm = _normalize_symbol_date(live_df)
        tr_norm = _normalize_symbol_date(train_df)
        live_date = pd.Timestamp(lv_norm["date"].max())
        hl_panel: pd.DataFrame | None = None
        try:
            hl_panel = _load_or_refresh_hl_panel(
                cfg,
                lv_norm["symbol"].tolist(),
                tr_norm["date"].unique().tolist(),
                live_date,
                refresh_hypercore=refresh_hypercore,
            )
        except Exception as exc:
            note_degraded(__name__, "load_hypercore_for_numerai_crypto", exc)

        trained = train_and_predict_numerai_crypto(
            cfg,
            train_df=train_df,
            live_df=live_df,
            macro_panel=macro_panel,
            hl_panel=hl_panel,
            meta_hist_df=meta_hist_df,
        )

        submitted: list[dict[str, Any]] = []
        if submit:
            remote_models = {str(m["name"]): str(m["id"]) for m in cli.list_crypto_models()}
            for out in trained["models"]:
                model_name = str(out["model_name"])
                last_path = cfg.cache_dir / f"last_submission_{model_name}.json"
                if not force and _read_last_submitted_round(last_path) == round_num:
                    continue
                model_id = remote_models.get(model_name)
                if not model_id:
                    raise NumeraiCryptoError(
                        f"Model '{model_name}' not found in Numerai Crypto (tournament={cfg.tournament})"
                    )
                receipt = cli.submit_predictions(Path(str(out["submission_path"])), model_id=model_id)
                entry = {
                    **out,
                    "round_number": round_num,
                    "receipt": receipt,
                }
                write_json_atomic(last_path, entry)
                submitted.append(entry)

        return {
            "skipped": False,
            "submit": bool(submit),
            "round_number": round_num,
            "wall_seconds": round(time.monotonic() - t0, 2),
            **trained,
            "submitted_models": submitted,
        }
    finally:
        if owns_client:
            cli.close()
