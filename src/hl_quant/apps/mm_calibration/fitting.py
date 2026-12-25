"""Per-coin calibration helpers: size decimals, causal +5s T-KAN fit, legacy-row toxicity backfill, atomic writes.

Moved verbatim from ``scripts/analytics/run_hl_mm_calibration.py``, which stays the CLI entrypoint.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from hl_quant import hl_lob_tkan as tkan
from hl_quant import hl_mm_avellaneda_stoikov as mm


_KNOWN_SZ_DECIMALS: dict[str, int] = {
    "BTC": 5,
    "ETH": 4,
    "SOL": 2,
    "HYPE": 2,
    "AVAX": 2,
    "AAVE": 3,
    "BNB": 3,
    "TAO": 3,
    "XMR": 3,
    "PAXG": 3,
    "LINK": 1,
    "NEAR": 1,
    "ATOM": 2,
    "DOGE": 0,
    "XRP": 0,
    "WIF": 0,
    "SUI": 1,
    "ARB": 1,
    "OP": 1,
    "JUP": 0,
    "TRUMP": 1,
}


def _infer_sz_decimals(coin: str, mid_px: float) -> int:
    if coin in _KNOWN_SZ_DECIMALS:
        return _KNOWN_SZ_DECIMALS[coin]
    if coin.startswith("k"):
        return 0
    if mid_px >= 10_000:
        return 5
    if mid_px >= 500:
        return 4
    if mid_px >= 20:
        return 2
    if mid_px >= 1:
        return 1
    return 0


def _fit_coin_tkan_model(l2_c: pd.DataFrame, coin: str = "") -> dict | None:
    """Fit a causal +5s T-KAN spline forecaster on captured L2 ticks for online MM tilting."""
    if len(l2_c) < 30:
        return None
    ts_col = "book_time_ms" if "book_time_ms" in l2_c.columns else ("recv_ms" if "recv_ms" in l2_c.columns else None)
    if ts_col is None or "best_bid" not in l2_c.columns or "best_ask" not in l2_c.columns:
        return None
    ts_raw = pd.to_numeric(l2_c[ts_col], errors="coerce").to_numpy(dtype=np.float64)
    valid_ts = np.isfinite(ts_raw)
    if int(np.sum(valid_ts)) < 30:
        return None
    order = np.argsort(ts_raw[valid_ts], kind="mergesort")
    df = l2_c.iloc[np.flatnonzero(valid_ts)[order]].reset_index(drop=True)
    ts = ts_raw[valid_ts][order].astype(np.int64)
    bb = pd.to_numeric(df["best_bid"], errors="coerce").to_numpy(dtype=np.float64)
    ba = pd.to_numeric(df["best_ask"], errors="coerce").to_numpy(dtype=np.float64)
    bsz1 = pd.to_numeric(df.get("bid_sz1", pd.Series(np.ones(len(df)))), errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    asz1 = pd.to_numeric(df.get("ask_sz1", pd.Series(np.ones(len(df)))), errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    imb5 = pd.to_numeric(df.get("imbalance5", pd.Series(np.zeros(len(df)))), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

    # Resample variable-rate ticks onto a uniform 1s grid when the capture spans >= 30 distinct seconds
    # so lags=(0, 1, 4) matches exact 0s/1s/4s online inference cadence instead of irregular tick counts.
    sec_buckets = ts // 1_000
    unique_secs = np.unique(sec_buckets)
    resampled_1s = bool(len(unique_secs) >= 30 and int(unique_secs[-1] - unique_secs[0]) <= 86_400)
    if resampled_1s:
        res_df = pd.DataFrame(
            {"sec": sec_buckets, "bb": bb, "ba": ba, "bsz1": bsz1, "asz1": asz1, "imb5": imb5}
        ).groupby("sec", sort=True).last()
        full_grid = pd.Index(np.arange(int(unique_secs[0]), int(unique_secs[-1]) + 1, dtype=np.int64), name="sec")
        res_df = res_df.reindex(full_grid).ffill(limit=3)
        ts = res_df.index.to_numpy(dtype=np.int64) * 1_000
        bb = res_df["bb"].to_numpy(dtype=np.float64)
        ba = res_df["ba"].to_numpy(dtype=np.float64)
        bsz1 = res_df["bsz1"].to_numpy(dtype=np.float64)
        asz1 = res_df["asz1"].to_numpy(dtype=np.float64)
        imb5 = res_df["imb5"].to_numpy(dtype=np.float64)

    bb = np.where(np.isfinite(bb) & (bb > 0.0), bb, np.nan)
    ba = np.where(np.isfinite(ba) & (ba > 0.0), ba, np.nan)
    mid = 0.5 * (bb + ba)
    bsz1 = np.where(np.isfinite(bsz1) & (bsz1 >= 0.0), bsz1, np.nan)
    asz1 = np.where(np.isfinite(asz1) & (asz1 >= 0.0), asz1, np.nan)
    imb5 = np.where(np.isfinite(imb5), imb5, 0.0)
    tot1 = np.maximum(bsz1 + asz1, 1e-12)
    imb1 = (bsz1 - asz1) / tot1
    micro = (bb * asz1 + ba * bsz1) / tot1
    valid_mid = np.isfinite(mid) & (mid > 0.0)
    safe_mid = np.where(valid_mid, mid, 1.0)
    micro_disp_bps = np.where(valid_mid, (micro - mid) / safe_mid * 1e4, np.nan)
    spread_bps = np.where(valid_mid, (ba - bb) / safe_mid * 1e4, np.nan)

    target_ts = ts + 5_000
    fwd_idx = np.searchsorted(ts, target_ts, side="left")
    valid_fwd = (fwd_idx < len(ts)) & valid_mid
    y_fwd = np.full(len(ts), np.nan, dtype=np.float64)
    y_fwd[valid_fwd] = (mid[fwd_idx[valid_fwd]] - mid[valid_fwd]) / safe_mid[valid_fwd] * 1e4

    feat_df = pd.DataFrame(
        {
            "imbalance1": imb1,
            "imbalance5": imb5,
            "micro_disp_bps": micro_disp_bps,
            "spread_bps": spread_bps,
        }
    )
    eff_lag_grid_sec = 1.0 if resampled_1s else 0.0
    eff_coin_str = str(coin or "").strip()
    if not eff_coin_str and "coin" in l2_c.columns and not l2_c.empty:
        eff_coin_str = str(l2_c["coin"].iloc[0] or "").strip()
    is_hip3_book = ":" in eff_coin_str
    eff_lags = (0, 1, 3) if is_hip3_book else (0, 2)
    eff_ridge = 120.0 if is_hip3_book else 35.0
    eff_max_pred = 2.5 if is_hip3_book else 5.0
    fc = tkan.TemporalKANSplineForecaster(
        n_knots=5, lags=eff_lags, ridge_alpha=eff_ridge, max_pred_bps=eff_max_pred, lag_grid_sec=eff_lag_grid_sec
    )
    X, names = fc.build_lagged_matrix(feat_df)
    valid_mask = np.isfinite(y_fwd) & np.all(np.isfinite(X), axis=1)
    valid_idx = np.flatnonzero(valid_mask)
    if int(np.sum(np.isfinite(y_fwd))) < 20 or len(valid_idx) < 10:
        return None
    warmup_pairs: list[list[float]] = []
    n_valid = len(valid_idx)
    if n_valid >= 30:
        ho_count = min(50, max(20, int(np.ceil(0.25 * n_valid))))
        ho_count = min(ho_count, n_valid - 10)
    else:
        ho_count = max(1, min(50, int(np.ceil(0.20 * n_valid))))
    split = n_valid - ho_count
    ho_idx = valid_idx[split:]
    ho_start_row = int(ho_idx[0]) if len(ho_idx) > 0 else len(ts)
    ho_start_ts = int(ts[ho_start_row]) if len(ho_idx) > 0 else 0
    max_lag = max(fc.lags) if fc.lags else 0
    ffill_pad = 3 if resampled_1s else 0
    # Strict temporal purge + lag/ffill embargo:
    # every training sample must have its +5s forward target AND feature/ffill window end strictly before ho_idx[0].
    train_idx = np.asarray(
        [
            int(i)
            for i in valid_idx[:split]
            if int(fwd_idx[i]) < ho_start_row
            and int(ts[i]) + 5_000 <= ho_start_ts
            and (int(i) + max_lag + ffill_pad) < ho_start_row
        ],
        dtype=np.int64,
    )
    purged_boundary_samples = int(split - len(train_idx))
    ho_ic: float | None = None
    if len(train_idx) >= 10 and len(ho_idx) >= 1:
        fc_ho = tkan.TemporalKANSplineForecaster(
            n_knots=5, lags=eff_lags, ridge_alpha=eff_ridge, max_pred_bps=eff_max_pred, lag_grid_sec=eff_lag_grid_sec
        )
        fc_ho.fit(X[train_idx], y_fwd[train_idx], feature_names=names)
        ho_preds = fc_ho.predict_batch(X[ho_idx])
        ho_real = y_fwd[ho_idx]
        ho_ts = ts[ho_idx]
        fin_ho = np.isfinite(ho_preds) & np.isfinite(ho_real)
        if int(np.sum(fin_ho)) >= 5:
            p_v = ho_preds[fin_ho]
            r_v = ho_real[fin_ho]
            if float(np.std(p_v)) > 1e-9 and float(np.std(r_v)) > 1e-9:
                ho_ic = float(np.corrcoef(p_v, r_v)[0, 1])
        # Decimate holdout warmup pairs to non-overlapping 5s windows when duration supports >= 10 points.
        decimated_pairs: list[list[float]] = []
        last_w_ts = -1
        for t_pt, p, r in zip(ho_ts, ho_preds, ho_real, strict=False):
            if not (np.isfinite(p) and np.isfinite(r)):
                continue
            if last_w_ts < 0 or (int(t_pt) - last_w_ts) >= 5_000:
                decimated_pairs.append([round(float(p), 6), round(float(r), 6)])
                last_w_ts = int(t_pt)
        if len(decimated_pairs) >= 10:
            warmup_pairs = decimated_pairs[-50:]
        else:
            warmup_pairs = [
                [round(float(p), 6), round(float(r), 6)]
                for p, r in zip(ho_preds[-50:], ho_real[-50:], strict=False)
                if np.isfinite(p) and np.isfinite(r)
            ]
    meta = fc.fit(X, y_fwd, feature_names=names)
    if is_hip3_book and ho_ic is not None and math.isfinite(ho_ic) and ho_ic <= 0.0:
        # Attenuate HIP-3 equity/index spline tilt when purged holdout OOS IC is non-positive.
        # The bias goes too: ``from_dict`` lifts ``max_pred_bps`` to its 0.5 bps floor and would let it through.
        fc.max_pred_bps = 0.0
        fc._bias = 0.0
        if fc._weights_dm is not None:
            fc._weights_dm = np.zeros_like(fc._weights_dm)
        fc._pred_specs = ()
    meta["is_hip3_book"] = is_hip3_book
    meta["holdout_ic"] = round(float(ho_ic), 4) if (ho_ic is not None and math.isfinite(ho_ic)) else None
    meta["holdout_purged"] = True
    meta["holdout_train_samples"] = int(len(train_idx))
    meta["holdout_eval_samples"] = int(len(ho_idx))
    meta["purged_boundary_samples"] = purged_boundary_samples
    meta["warmup_ic_source"] = "purged_holdout" if warmup_pairs else "none"
    out = fc.to_dict()
    out["fit_meta"] = meta
    out["warmup_ic_pairs"] = warmup_pairs
    return out


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _safe_float(val: object, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def _safe_int(val: object, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return int(out) if np.isfinite(out) else default


def _effective_cal_min_book_spread_bps(min_book_spread_bps: float, *, is_growth: bool) -> float:
    raw = max(0.0, _safe_float(min_book_spread_bps, 0.0))
    if raw <= 0.0:
        return 0.0
    if is_growth:
        hip3_floor = round(2.0 * mm.HIP3_GROWTH_MAKER_FEE_BPS + 0.5, 2)
        return min(raw, hip3_floor)
    return raw


def _backfill_legacy_calibration_toxicity(
    coin: str,
    prev_row: dict,
    *,
    hip3_growth_mode: bool,
    min_book_spread_bps: float,
) -> dict:
    """Backfill ``toxic_at_calibration`` / ``calibration_ok`` on legacy carried-forward rows."""
    carried = dict(prev_row)
    if carried.get("toxic_at_calibration") is not None:
        return carried
    prev_is_gm = (
        bool(carried["is_growth_mode"])
        if carried.get("is_growth_mode") is not None
        else bool(hip3_growth_mode and mm.is_hip3_growth_market(coin))
    )
    eff_min_sp = _effective_cal_min_book_spread_bps(min_book_spread_bps, is_growth=prev_is_gm)
    tox = mm.evaluate_calibration_toxicity(
        coin,
        adverse_fill_share=_safe_float(carried.get("adverse_fill_share"), 0.0),
        r2_fit=_safe_float(carried.get("r2_fit"), 0.0),
        implied_min_half_spread_bps=_safe_float(carried.get("implied_min_half_spread_bps"), 0.0),
        median_book_spread_bps=_safe_float(carried.get("median_book_spread_bps"), 0.0),
        n_windows=_safe_int(carried.get("n_windows"), 0),
        fit_points=_safe_int(carried.get("fit_points"), 0),
        is_growth_mode=prev_is_gm,
        config=mm.CalibrationToxicityConfig(min_book_spread_bps=eff_min_sp),
    )
    carried["is_growth_mode"] = prev_is_gm
    carried["toxic_at_calibration"] = tox.toxic_at_calibration
    carried["calibration_ok"] = tox.calibration_ok
    carried["calibration_reject_reason"] = None if tox.calibration_ok else tox.reason
    return carried
