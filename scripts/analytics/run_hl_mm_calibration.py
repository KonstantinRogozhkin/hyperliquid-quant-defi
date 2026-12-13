#!/usr/bin/env python3
"""Record real Hyperliquid WebSocket L2 + trades, calibrate Avellaneda–Stoikov (kappa, A, sigma),
and run a (gamma, kappa) parameter sweep on the captured tick stream.

Read-only public market data (default: Mainnet WS for deep liquidity calibration); zero orders sent.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
import typer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hl_quant import hl_lob_tkan as tkan  # noqa: E402
from hl_quant import hl_microstructure as ms  # noqa: E402
from hl_quant import hl_mm_avellaneda_stoikov as mm  # noqa: E402
from hl_quant import hl_testnet_executor as ex  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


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
        # Attenuate HIP-3 equity/index spline tilt when purged holdout OOS IC is non-positive
        fc.max_pred_bps = 0.0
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


def load_fresh_bus_books(
    data_root: Path,
    *,
    max_age_sec: float = 30.0,
    now_ms: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Load fresh order-book snapshots from ``hl_market_data_bus/snapshot.json`` (and ``hot_snapshot.json``)."""
    eff_now = int(now_ms if now_ms is not None else time.time() * 1000)
    max_age_ms = max(0, int(round(max(0.0, float(max_age_sec)) * 1000.0)))
    bus_dir = Path(data_root) / "hl_market_data_bus"
    merged: dict[str, dict[str, Any]] = {}
    for fname in ("snapshot.json", "hot_snapshot.json"):
        path = bus_dir / fname
        if not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, Mapping) or doc.get("ws_connected") is False:
            continue
        snap_ts = _safe_int(doc.get("ts_ms"), 0)
        if snap_ts <= 0 or (eff_now - snap_ts) > max_age_ms:
            continue
        books = doc.get("books_by_coin")
        if isinstance(books, Mapping):
            for raw_coin, raw_bk in books.items():
                if not isinstance(raw_bk, Mapping):
                    continue
                coin = str(raw_bk.get("coin") or raw_coin).strip()
                bb = _safe_float(raw_bk.get("best_bid"), 0.0)
                ba = _safe_float(raw_bk.get("best_ask"), 0.0)
                if not coin or bb <= 0.0 or ba <= bb:
                    continue
                mid = _safe_float(raw_bk.get("mid_px"), 0.5 * (bb + ba))
                sp = _safe_float(raw_bk.get("spread_bps"), ((ba - bb) / max(mid, 1e-12)) * 1e4)
                bk_ts = _safe_int(raw_bk.get("ts_ms"), snap_ts) or snap_ts
                if (eff_now - bk_ts) > max_age_ms:
                    continue
                prev = merged.get(coin)
                if prev is not None and _safe_int(prev.get("ts_ms"), 0) > bk_ts:
                    continue
                merged[coin] = {
                    "coin": coin,
                    "best_bid": bb,
                    "best_ask": ba,
                    "mid_px": mid,
                    "spread_bps": sp,
                    "bid_sz1": _safe_float(raw_bk.get("bid_sz1"), 1.0),
                    "ask_sz1": _safe_float(raw_bk.get("ask_sz1"), 1.0),
                    "imbalance5": _safe_float(raw_bk.get("imbalance5"), 0.0),
                    "ts_ms": bk_ts,
                }
        bbo_map = doc.get("bbo_by_coin")
        if isinstance(bbo_map, Mapping):
            for raw_coin, raw_bbo in bbo_map.items():
                coin = str(raw_coin).strip()
                if not coin or coin in merged or not isinstance(raw_bbo, (list, tuple)) or len(raw_bbo) < 2:
                    continue
                bb = _safe_float(raw_bbo[0], 0.0)
                ba = _safe_float(raw_bbo[1], 0.0)
                if bb <= 0.0 or ba <= bb:
                    continue
                bk_ts = _safe_int(raw_bbo[2], snap_ts) if len(raw_bbo) >= 3 else snap_ts
                if (eff_now - bk_ts) > max_age_ms:
                    continue
                mid = 0.5 * (bb + ba)
                merged[coin] = {
                    "coin": coin,
                    "best_bid": bb,
                    "best_ask": ba,
                    "mid_px": mid,
                    "spread_bps": ((ba - bb) / mid) * 1e4,
                    "bid_sz1": 1.0,
                    "ask_sz1": 1.0,
                    "imbalance5": 0.0,
                    "ts_ms": bk_ts,
                }
    return merged


def prefilter_candidates_by_live_bbo(
    coins: list[str],
    *,
    min_bbo_bps: float = 1.4,
    bus_books: Mapping[str, Mapping[str, Any]] | None = None,
    client: httpx.Client | None = None,
    info_url: str = "https://api.hyperliquid.xyz/info",
) -> tuple[list[str], dict[str, float]]:
    """Filter out compressed calibration candidates with live BBO spread ``< min_bbo_bps``.

    Reuses ``bus_books`` (from ``hl_market_data_bus/snapshot.json``) first to avoid redundant
    REST calls, falling back to public ``l2Book`` only for coins missing from the bus.
    Fails open for coins whose live BBO cannot be fetched.
    """
    eff_min = max(0.0, _safe_float(min_bbo_bps, 0.0))
    if eff_min <= 0.0 or not coins:
        return list(coins), {}
    kept: list[str] = []
    skipped: dict[str, float] = {}
    books_src = bus_books or {}
    for coin in coins:
        live_sp: float | None = None
        bk = books_src.get(coin)
        if isinstance(bk, Mapping):
            sp_val = _safe_float(bk.get("spread_bps"), -1.0)
            if sp_val >= 0.0:
                live_sp = sp_val
            else:
                bb = _safe_float(bk.get("best_bid"), 0.0)
                ba = _safe_float(bk.get("best_ask"), 0.0)
                if bb > 0.0 and ba > bb:
                    live_sp = ((ba - bb) / (0.5 * (bb + ba))) * 1e4
        if live_sp is None and client is not None:
            try:
                resp = client.post(info_url, json={"type": "l2Book", "coin": coin})
                if resp.status_code == 200 and isinstance(resp.json(), dict):
                    levels = resp.json().get("levels") or [[], []]
                    bids = levels[0] or []
                    asks = levels[1] or []
                    if bids and asks:
                        bb = _safe_float(bids[0].get("px"), 0.0)
                        ba = _safe_float(asks[0].get("px"), 0.0)
                        if bb > 0.0 and ba > bb:
                            live_sp = ((ba - bb) / (0.5 * (bb + ba))) * 1e4
            except Exception:
                live_sp = None
        if live_sp is not None and live_sp < eff_min:
            skipped[coin] = round(live_sp, 3)
            continue
        kept.append(coin)
    return kept, skipped


def record_from_bus_snapshots(
    coins: list[str],
    *,
    data_root: Path,
    duration_sec: float,
    output_dir: Path,
    poll_interval_sec: float = 0.25,
    max_stale_sec: float = 10.0,
) -> dict[str, Any] | None:
    """Capture calibration ticks by reusing fresh ``hl_market_data_bus`` snapshots (zero duplicate WS).

    Returns recording metadata dict when fresh bus snapshots cover all ``coins`` and produce
    valid ticks; returns ``None`` so callers seamlessly fall back to direct WS recording.
    """
    if not coins:
        return None
    bus_dir = Path(data_root) / "hl_market_data_bus"
    snap_paths = [p for p in (bus_dir / "hot_snapshot.json", bus_dir / "snapshot.json") if p.is_file()]
    if not snap_paths:
        return None
    initial_books = load_fresh_bus_books(data_root, max_age_sec=max_stale_sec)
    if not all(c in initial_books for c in coins):
        return None

    target_set = set(coins)
    l2_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    last_book_sig: dict[str, tuple[int, float, float]] = {}
    seen_trades: set[tuple[str, str]] = set()
    stat_cache: dict[Path, tuple[int, int]] = {}
    started = time.monotonic()
    deadline = started + max(0.0, float(duration_sec))
    poll_s = max(0.05, float(poll_interval_sec))
    max_stale_ms = max(1_000, int(round(max(1.0, float(max_stale_sec)) * 1000.0)))

    def _ingest_doc(doc: Mapping[str, Any], recv_ms: int) -> bool:
        if doc.get("ws_connected") is False:
            return False
        snap_ts = _safe_int(doc.get("ts_ms"), 0)
        if snap_ts <= 0 or (recv_ms - snap_ts) > max_stale_ms:
            return False
        books = doc.get("books_by_coin")
        if isinstance(books, Mapping):
            for c in coins:
                bk = books.get(c)
                if not isinstance(bk, Mapping):
                    continue
                bb = _safe_float(bk.get("best_bid"), 0.0)
                ba = _safe_float(bk.get("best_ask"), 0.0)
                if bb <= 0.0 or ba <= bb:
                    continue
                bk_ts = _safe_int(bk.get("ts_ms"), snap_ts) or snap_ts
                sig = (bk_ts, bb, ba)
                if last_book_sig.get(c) == sig:
                    continue
                last_book_sig[c] = sig
                mid = _safe_float(bk.get("mid_px"), 0.5 * (bb + ba))
                sp = _safe_float(bk.get("spread_bps"), ((ba - bb) / max(mid, 1e-12)) * 1e4)
                l2_rows.append(
                    {
                        "coin": c,
                        "recv_ms": recv_ms,
                        "book_time_ms": bk_ts,
                        "best_bid": bb,
                        "best_ask": ba,
                        "bid_sz1": _safe_float(bk.get("bid_sz1"), 1.0),
                        "ask_sz1": _safe_float(bk.get("ask_sz1"), 1.0),
                        "imbalance5": _safe_float(bk.get("imbalance5"), 0.0),
                        "mid_px": mid,
                        "spread_bps": sp,
                        "source": "bbo",
                    }
                )
        trades_map = doc.get("recent_trades_by_coin")
        if isinstance(trades_map, Mapping):
            for c, tlist in trades_map.items():
                if c not in target_set or not isinstance(tlist, list):
                    continue
                for tr in tlist:
                    if not isinstance(tr, Mapping):
                        continue
                    px = _safe_float(tr.get("px"), 0.0)
                    sz = abs(_safe_float(tr.get("sz"), 0.0))
                    t_ms = _safe_int(tr.get("time", tr.get("trade_time_ms")), 0)
                    if px <= 0.0 or sz <= 0.0 or t_ms <= 0:
                        continue
                    tid = str(tr.get("tid") or "")
                    side_raw = str(tr.get("side") or "").strip().upper()
                    side = "buy" if side_raw in {"B", "BUY"} else ("sell" if side_raw in {"A", "S", "SELL"} else side_raw.lower())
                    dedup = (c, tid if tid else f"{t_ms}:{side}:{px}:{sz}")
                    if dedup in seen_trades:
                        continue
                    seen_trades.add(dedup)
                    trade_rows.append(
                        {
                            "coin": c,
                            "recv_ms": recv_ms,
                            "trade_time_ms": t_ms,
                            "px": px,
                            "sz": sz,
                            "side": side,
                            "tid": tid,
                        }
                    )
        return True

    while True:
        recv_ms = int(time.time() * 1000)
        any_fresh = False
        for sp_path in snap_paths:
            try:
                st = sp_path.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
            if stat_cache.get(sp_path) == sig and l2_rows:
                any_fresh = True
                continue
            stat_cache[sp_path] = sig
            try:
                doc = json.loads(sp_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(doc, Mapping) and _ingest_doc(doc, recv_ms):
                any_fresh = True
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        if not any_fresh and (time.monotonic() - started) >= min(5.0, max(1.0, float(duration_sec) * 0.5)):
            return None
        time.sleep(min(poll_s, remaining))

    if not l2_rows:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    l2_df = pd.DataFrame(l2_rows)
    trades_df = pd.DataFrame(trade_rows)
    l2_path = output_dir / "l2_ticks.parquet"
    l2_tmp = l2_path.with_suffix(".parquet.tmp")
    l2_df.to_parquet(l2_tmp, index=False)
    l2_tmp.replace(l2_path)
    trades_path = output_dir / "trades.parquet"
    trades_tmp = trades_path.with_suffix(".parquet.tmp")
    trades_df.to_parquet(trades_tmp, index=False)
    trades_tmp.replace(trades_path)
    meta = {
        "source": "market_data_bus",
        "coins": list(coins),
        "duration_sec": round(time.monotonic() - started, 2),
        "l2_rows": len(l2_df),
        "trade_rows": len(trades_df),
        "output_dir": str(output_dir),
    }
    _atomic_write_text(output_dir / "recording_meta.json", json.dumps(meta, indent=2))
    return meta


def load_active_paper_mm_coins(
    capture_dir: Path,
    *,
    hip3_growth_mode: bool = True,
) -> list[str]:
    """Read active non-dropped coins from ``hl_mm_universe.json`` and ``hl_mm_paper_queue/summary.json``."""
    active: list[str] = []
    seen: set[str] = set()
    uni_path = capture_dir.parent / "hl_mm_universe.json"
    if uni_path.is_file():
        try:
            udoc = json.loads(uni_path.read_text(encoding="utf-8"))
            if isinstance(udoc, dict):
                for key in ("active_coins", "active_paper_coins", "candidate_coins"):
                    raw_list = udoc.get(key)
                    if not isinstance(raw_list, list):
                        continue
                    for raw_c in raw_list:
                        coin = str(raw_c or "").strip()
                        if not coin or coin in seen:
                            continue
                        if hip3_growth_mode and (
                            not mm.is_hip3_growth_market(coin)
                            or coin.split(":", 1)[-1].upper() in mm._DEFAULT_COMPRESSED_HIP3_INDICES
                        ):
                            continue
                        seen.add(coin)
                        active.append(coin)
        except Exception:
            pass
    candidates = (
        capture_dir.parent / "hl_mm_paper_queue" / "summary.json",
        capture_dir.parent / "hl_mm_testnet" / "summary.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        raw_universe = doc.get("active_universe")
        has_active_universe = isinstance(raw_universe, list)
        if has_active_universe:
            for raw_c in raw_universe:
                coin = str(raw_c or "").strip()
                if not coin or coin in seen:
                    continue
                if hip3_growth_mode and (
                    not mm.is_hip3_growth_market(coin)
                    or coin.split(":", 1)[-1].upper() in mm._DEFAULT_COMPRESSED_HIP3_INDICES
                ):
                    continue
                seen.add(coin)
                active.append(coin)
        summaries = doc.get("summaries")
        if isinstance(summaries, dict):
            for coin_k, c_sum in summaries.items():
                if not isinstance(c_sum, dict):
                    continue
                coin = str(c_sum.get("coin") or coin_k).strip()
                if not coin or coin in seen:
                    continue
                halt_reason = str(c_sum.get("halt_reason") or "").strip()
                if halt_reason == "dropped_from_universe_unwind" or halt_reason.startswith("non_hip3_growth_fee_excluded:"):
                    continue
                if has_active_universe:
                    try:
                        inv_usd = abs(float(c_sum.get("inventory_usd") or 0.0))
                    except (TypeError, ValueError):
                        inv_usd = 0.0
                    if inv_usd <= 1e-6:
                        continue
                if hip3_growth_mode and (
                    not mm.is_hip3_growth_market(coin)
                    or coin.split(":", 1)[-1].upper() in mm._DEFAULT_COMPRESSED_HIP3_INDICES
                ):
                    continue
                seen.add(coin)
                active.append(coin)
        if active:
            break
    return active


def resolve_calibration_coins(
    raw_coins: str,
    *,
    capture_dir: Path,
    hip3_growth_mode: bool = True,
    sync_paper_universe: bool = True,
    max_coins: int = 16,
    min_book_spread_bps: float = 2.5,
) -> list[str]:
    """Resolve calibration coins synced to active HIP-3 Growth Mode markets (never wasted on dropped majors)."""
    cleaned = raw_coins.strip()
    if not cleaned:
        raise typer.BadParameter("coins must be non-empty")

    active_paper = load_active_paper_mm_coins(capture_dir, hip3_growth_mode=hip3_growth_mode) if sync_paper_universe else []
    parsed = [c.strip() for c in cleaned.split(",") if c.strip()]
    legacy_majors = {c.upper() for c in mm._DEFAULT_COMPRESSED_MAJORS}
    is_legacy_majors_only = bool(
        hip3_growth_mode
        and sync_paper_universe
        and parsed
        and all(c.upper() in legacy_majors for c in parsed)
    )

    if cleaned.upper() == "AUTO" or is_legacy_majors_only:
        discovered: list[str] = []
        eff_min_sp = max(0.0, float(min_book_spread_bps))
        try:
            with httpx.Client(timeout=10.0) as client:
                if hip3_growth_mode:
                    discovered = list(
                        mm.discover_mm_target_coins(
                            client,
                            include_hip3_growth=True,
                            include_mid_liq_alts=False,
                            min_book_spread_bps=eff_min_sp,
                            hip3_min_book_spread_bps=eff_min_sp,
                        )
                    )
                else:
                    discovered = list(
                        mm.discover_mm_target_coins(
                            client,
                            min_book_spread_bps=eff_min_sp,
                            hip3_min_book_spread_bps=eff_min_sp,
                        )
                    )
        except Exception:
            if hip3_growth_mode:
                discovered = [
                    c
                    for c in mm.DEFAULT_MM_RETARGET_COINS
                    if mm.is_hip3_growth_market(c)
                    and c.split(":", 1)[-1].upper() not in mm._DEFAULT_COMPRESSED_HIP3_INDICES
                ]
            else:
                discovered = list(mm.DEFAULT_MM_RETARGET_COINS)
        uni = mm.resolve_mm_universe(
            data_root=capture_dir.parent,
            requested_coins=active_paper or None,
            discovered_coins=discovered,
            hip3_growth_mode=hip3_growth_mode,
            hip3_growth_only=hip3_growth_mode,
            max_coins=max_coins,
            allow_fresh_fallback=False,
        )
        merged: list[str] = []
        seen: set[str] = set()
        for c in (*active_paper, *uni["candidate_coins"], *discovered):
            if hip3_growth_mode and not mm.is_hip3_growth_market(c):
                continue
            if c not in seen:
                seen.add(c)
                merged.append(c)
        eff_max = max(1, int(max_coins), len(active_paper))
        return merged[:eff_max]

    return parsed


@app.command()
def main(
    coins: str = typer.Option(
        "AUTO",
        "--coins",
        envvar="HL_MM_CALIBRATION_COINS",
        help="Comma-separated coins to record & calibrate (or 'AUTO' for active HIP-3 Growth Mode discovery + paper queue sync)",
    ),
    duration_sec: float = typer.Option(60.0, help="Seconds of live WebSocket L2 + trades to capture"),
    ws_network: str = typer.Option("mainnet", help="Public read-only WS source: 'mainnet' (deeper flow) or 'testnet'"),
    horizon_sec: float = typer.Option(30.0, help="Avellaneda–Stoikov inventory horizon tau (seconds)"),
    window_sec: float = typer.Option(5.0, help="Poisson hazard window length (seconds) for kappa fit"),
    adverse_horizon_sec: float | None = typer.Option(
        None,
        "--adverse-horizon-sec",
        help="Adverse-selection markout horizon in seconds (defaults to horizon_sec, i.e. 30s)",
    ),
    capture_dir: Path = typer.Option(ROOT / "data/paper/hl_mm_calibration", help="Directory for raw ticks & calibration outputs"),
    reuse_existing: bool = typer.Option(False, help="Skip WS recording and calibrate from existing parquet files in capture_dir"),
    report_path: Path | None = typer.Option(None, help="Optional markdown report path (e.g. docs/reports/YYYY-MM-DD/...)"),
    hip3_growth_mode: bool = typer.Option(
        True,
        "--hip3-growth-mode/--no-hip3-growth-mode",
        envvar="HL_MM_HIP3_GROWTH_MODE",
        help="Use HIP-3 Growth Mode 0.30 bps maker fee tier on HIP-3 markets instead of Tier-0 1.5 bps",
    ),
    sync_paper_universe: bool = typer.Option(
        True,
        "--sync-paper-universe/--no-sync-paper-universe",
        envvar="HL_MM_CALIBRATION_SYNC_PAPER_UNIVERSE",
        help="Sync calibration coins with active HIP-3 Growth Mode coins in hl_mm_paper_queue/summary.json and skip dropped majors",
    ),
    min_book_spread_bps: float = typer.Option(
        2.5,
        "--min-book-spread-bps",
        envvar="HL_MM_MIN_BOOK_SPREAD_BPS",
        help="Minimum median book spread (bps) passed to MM coin discovery so calibration matches paper queue",
    ),
    min_bbo_bps: float = typer.Option(
        1.4,
        "--min-bbo-bps",
        envvar="HL_MM_CALIBRATION_MIN_BBO_BPS",
        help="Pre-filter calibration candidates requiring live BBO spread >= this threshold (bps) before WS recording",
    ),
    reuse_bus_snapshots: bool = typer.Option(
        True,
        "--reuse-bus-snapshots/--no-reuse-bus-snapshots",
        envvar="HL_MM_CALIBRATION_REUSE_BUS_SNAPSHOTS",
        help="Reuse fresh hl_market_data_bus/snapshot.json order books for BBO pre-filtering and capture when available",
    ),
) -> None:
    coin_list = resolve_calibration_coins(
        coins,
        capture_dir=capture_dir,
        hip3_growth_mode=hip3_growth_mode,
        sync_paper_universe=sync_paper_universe,
        min_book_spread_bps=min_book_spread_bps,
    )
    if not coin_list:
        raise typer.BadParameter("coins must be non-empty")

    l2_path = capture_dir / "l2_ticks.parquet"
    trades_path = capture_dir / "trades.parquet"
    if not (reuse_existing and l2_path.is_file()):
        bus_books = load_fresh_bus_books(capture_dir.parent) if reuse_bus_snapshots else {}
        if min_bbo_bps > 0.0:
            missing_bus = [c for c in coin_list if c not in bus_books]
            if missing_bus:
                try:
                    with httpx.Client(timeout=6.0) as bbo_client:
                        coin_list, skipped_bbo = prefilter_candidates_by_live_bbo(
                            coin_list,
                            min_bbo_bps=min_bbo_bps,
                            bus_books=bus_books,
                            client=bbo_client,
                        )
                except Exception:
                    coin_list, skipped_bbo = prefilter_candidates_by_live_bbo(
                        coin_list,
                        min_bbo_bps=min_bbo_bps,
                        bus_books=bus_books,
                        client=None,
                    )
            else:
                coin_list, skipped_bbo = prefilter_candidates_by_live_bbo(
                    coin_list,
                    min_bbo_bps=min_bbo_bps,
                    bus_books=bus_books,
                    client=None,
                )
            if skipped_bbo:
                typer.echo(
                    f"Pre-filtered {len(skipped_bbo)} compressed coins (< {min_bbo_bps:.2f} bps BBO): "
                    f"{json.dumps(skipped_bbo)}",
                    err=True,
                )
        if coin_list:
            meta: dict[str, Any] | None = None
            if reuse_bus_snapshots and ws_network.lower() == "mainnet" and all(c in bus_books for c in coin_list):
                typer.echo(
                    f"Reusing fresh hl_market_data_bus snapshots for {duration_sec:.0f}s calibration on {coin_list}...",
                    err=True,
                )
                meta = record_from_bus_snapshots(
                    coin_list,
                    data_root=capture_dir.parent,
                    duration_sec=duration_sec,
                    output_dir=capture_dir,
                )
            if meta is None:
                ws_url = ms.MAINNET_WS_URL if ws_network.lower() == "mainnet" else ms.TESTNET_WS_URL
                typer.echo(
                    f"Recording {duration_sec:.0f}s of public HL {ws_network} WS L2 + trades for {coin_list}...",
                    err=True,
                )
                meta = asyncio.run(
                    ms.record_hl_microstructure(
                        coin_list,
                        duration_sec=duration_sec,
                        output_dir=capture_dir,
                        ws_url=ws_url,
                    )
                )
            typer.echo(f"Captured: {json.dumps(meta)}", err=True)

    l2_all = pd.read_parquet(l2_path) if (coin_list and l2_path.is_file()) else pd.DataFrame()
    trades_all = pd.read_parquet(trades_path) if (coin_list and trades_path.is_file()) else pd.DataFrame()

    queue_summary_path = capture_dir.parent / "hl_mm_paper_queue" / "summary.json"
    online_summaries: dict[str, dict] = {}
    if queue_summary_path.is_file():
        try:
            loaded_qs = json.loads(queue_summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded_qs, dict) and isinstance(loaded_qs.get("summaries"), dict):
                online_summaries = loaded_qs["summaries"]
        except Exception:
            online_summaries = {}

    prior_calibrations: dict[str, dict] = {}
    prior_cal_path = capture_dir / "calibration.json"
    if prior_cal_path.is_file():
        try:
            loaded_prior_cal = json.loads(prior_cal_path.read_text(encoding="utf-8"))
            if isinstance(loaded_prior_cal, dict):
                prior_calibrations = {
                    str(k): v for k, v in loaded_prior_cal.items() if isinstance(v, dict)
                }
        except Exception:
            prior_calibrations = {}
    prior_tkan_models: dict[str, dict] = {}
    prior_tkan_path = capture_dir / "tkan_models.json"
    if prior_tkan_path.is_file():
        try:
            loaded_prior_tkan = json.loads(prior_tkan_path.read_text(encoding="utf-8"))
            if isinstance(loaded_prior_tkan, dict):
                prior_tkan_models = {
                    str(k): v for k, v in loaded_prior_tkan.items() if isinstance(v, dict)
                }
        except Exception:
            prior_tkan_models = {}

    calibrations: dict[str, dict] = {}
    tkan_models: dict[str, dict] = {}
    md_lines = [
        "# Калибровка Avellaneda–Stoikov (γ, κ) на реальных тиках Hyperliquid WebSocket",
        "",
        f"- Источник тиков: публичный read-only WebSocket `{ws_network}` · окно оценки λ(δ): `{window_sec:.0f}с`, горизонт τ: `{horizon_sec:.0f}с`",
        "",
        "## Эмпирическая калибровка интенсивности прихода ордеров λ(δ) = A · exp(-κ · δ)",
        "",
        "| Монета | Тиков L2 | Сделок | Мед. спред | σ_1s | σ_τ | κ (1/б.п.) | A (1/с) | R² | Мин. полуспред 1/κ+fee (б.п.) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    hip3_fee_by_coin: dict[str, float] = {}
    if not reuse_existing and hip3_growth_mode and any(":" in c for c in coin_list):
        try:
            from hl_quant.hl_hip3_builder_arb import fetch_hip3_builders_and_markets

            with httpx.Client(timeout=8.0) as fee_client:
                _, h3_mkts = fetch_hip3_builders_and_markets(fee_client, min_day_vol_usd=0.0)
            for hm in h3_mkts:
                if getattr(hm, "full_symbol", ""):
                    hip3_fee_by_coin[str(hm.full_symbol)] = float(getattr(hm, "est_maker_fee_bps", mm.HIP3_GROWTH_MAKER_FEE_BPS))
        except Exception:
            hip3_fee_by_coin = {}

    sweep_blocks: list[str] = []
    for coin in coin_list:
        l2_c = l2_all[l2_all["coin"] == coin].copy() if "coin" in l2_all.columns else l2_all.copy()
        if "source" in l2_c.columns and (l2_c["source"] == "bbo").any() and (l2_c["source"] == "l2Book").any():
            dedup_col = "book_time_ms" if "book_time_ms" in l2_c.columns else "recv_ms"
            l2_c = l2_c.sort_values([dedup_col, "source"]).drop_duplicates(subset=[dedup_col], keep="last")
        tr_c = trades_all[trades_all["coin"] == coin].copy() if (not trades_all.empty and "coin" in trades_all.columns) else pd.DataFrame()
        if not l2_c.empty and not tr_c.empty:
            if "book_time_ms" in l2_c.columns and "trade_time_ms" in tr_c.columns:
                tr_c = tr_c[tr_c["trade_time_ms"] >= int(l2_c["book_time_ms"].min()) - 1_000].copy()
            if "recv_ms" in l2_c.columns and "recv_ms" in tr_c.columns:
                tr_c = tr_c[tr_c["recv_ms"] >= int(l2_c["recv_ms"].min())].copy()
        if l2_c.empty:
            continue
        coin_hip3_growth = bool(hip3_growth_mode and mm.is_hip3_growth_market(coin))
        coin_maker_fee_bps = (
            hip3_fee_by_coin[coin]
            if coin in hip3_fee_by_coin
            else (mm.HIP3_GROWTH_MAKER_FEE_BPS if coin_hip3_growth else 1.5)
        )
        eff_adv_horizon = float(adverse_horizon_sec) if adverse_horizon_sec is not None else float(horizon_sec)
        cal_min_book_sp = _effective_cal_min_book_spread_bps(
            min_book_spread_bps,
            is_growth=coin_hip3_growth,
        )
        cal = mm.calibrate_as_arrival_intensity(
            l2_c,
            tr_c,
            coin=coin,
            horizon_sec=horizon_sec,
            window_sec=window_sec,
            adverse_horizon_sec=eff_adv_horizon,
            maker_fee_bps=coin_maker_fee_bps,
            is_growth_mode=coin_hip3_growth,
            min_book_spread_bps=cal_min_book_sp,
        )
        cal_dict = cal.to_dict()
        online_c = online_summaries[coin] if isinstance(online_summaries.get(coin), dict) else None
        if online_c:
            if online_c.get("ewma_kappa") is not None:
                cal_dict["online_ewma_kappa"] = float(online_c["ewma_kappa"])
            if online_c.get("ewma_markout_bps") is not None:
                cal_dict["online_ewma_markout_bps"] = float(online_c["ewma_markout_bps"])
        calibrations[coin] = cal_dict
        try:
            tkan_doc = _fit_coin_tkan_model(l2_c, coin=coin)
            if tkan_doc is not None:
                tkan_models[coin] = tkan_doc
        except Exception:
            pass
        md_lines.append(
            f"| **{coin}** | {cal.l2_ticks} | {cal.trades_count} | {cal.median_book_spread_bps:.2f} б.п. | "
            f"{cal.empirical_sigma_1s_bps:.2f} б.п. | {cal.empirical_sigma_tau_bps:.1f} б.п. | "
            f"**{cal.kappa_per_bp:.3f}** | {cal.arrival_a_per_sec:.3f} | {cal.r2_fit:.2f} | {cal.implied_min_half_spread_bps:.2f} |"
        )

        med_mid = float((pd.to_numeric(l2_c["best_bid"], errors="coerce") + pd.to_numeric(l2_c["best_ask"], errors="coerce")).median() * 0.5)
        spec = ex.AssetSpec(coin=coin, sz_decimals=_infer_sz_decimals(coin, med_mid), max_leverage=25)
        k_grid = tuple(sorted({round(cal.kappa_per_bp, 3), round(cal.kappa_per_bp * 0.5, 3), round(cal.kappa_per_bp * 1.5, 3), 0.35}))
        base_p = mm.ASParams(
            horizon_sec=horizon_sec,
            default_sigma_bps=max(4.0, cal.empirical_sigma_tau_bps),
            base_order_usd=40.0,
            max_inventory_usd=120.0,
            maker_fee_bps=coin_maker_fee_bps,
            hip3_growth_mode=coin_hip3_growth,
            min_half_spread_bps=2.0,
            requote_threshold_bps=1.0,
        )
        sw = mm.sweep_as_parameters_on_l2(l2_c, spec, trades_df=tr_c, gammas=(0.01, 0.03, 0.08, 0.15), kappas=k_grid, base_params=base_p)
        capture_dir.mkdir(parents=True, exist_ok=True)
        sw_tmp = capture_dir / f".sweep_{coin}.tmp.{os.getpid()}.parquet"
        sw.to_parquet(sw_tmp, index=False)
        sw_tmp.replace(capture_dir / f"sweep_{coin}.parquet")

        sweep_blocks += [
            "",
            f"## Реплей-сетка (γ, κ) на реальных тиках · {coin} (топ-8 по Net PnL)",
            "",
            "| γ | κ | Сделок (B/S) | Оборот ($) | Полуспред | Пик инв. ($) | Spread PnL | MTM | Комиссия | Net PnL | Markout +5s |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in sw.head(8).itertuples(index=False):
            mk5 = f"{r.markout_5s_bps:+.2f} б.п." if bool(pd.notna(r.markout_5s_bps)) else "—"
            sweep_blocks.append(
                f"| {r.gamma:.2f} | {r.kappa:.3f} | {r.fills} ({r.buy_fills}/{r.sell_fills}) | ${r.volume_usd:,.0f} | "
                f"{r.avg_half_spread_bps:.2f} б.п. | ${r.max_abs_inv_usd:,.0f} | {r.spread_pnl_usd:+.4f}$ | "
                f"{r.mtm_pnl_usd:+.4f}$ | {r.fees_usd:+.4f}$ | **{r.net_pnl_usd:+.4f}$** | {mk5} |"
            )

    now_ms = int(time.time() * 1000)
    preserve_max_age_ms = 48 * 3_600_000
    for coin, prev_row in prior_calibrations.items():
        if coin not in calibrations:
            prev_obs_ms = int(prev_row.get("observed_at_ms") or 0)
            prev_ticks = int(prev_row.get("l2_ticks") or 0)
            if prev_ticks > 0 and prev_obs_ms > 0 and (now_ms - prev_obs_ms) <= preserve_max_age_ms:
                calibrations[coin] = _backfill_legacy_calibration_toxicity(
                    coin,
                    prev_row,
                    hip3_growth_mode=hip3_growth_mode,
                    min_book_spread_bps=min_book_spread_bps,
                )
                if coin not in tkan_models and coin in prior_tkan_models:
                    tkan_models[coin] = prior_tkan_models[coin]

    if not calibrations and prior_calibrations:
        calibrations = {
            coin: _backfill_legacy_calibration_toxicity(
                coin,
                prev_row,
                hip3_growth_mode=hip3_growth_mode,
                min_book_spread_bps=min_book_spread_bps,
            )
            for coin, prev_row in prior_calibrations.items()
        }

    md = "\n".join(md_lines + sweep_blocks) + "\n"
    capture_dir.mkdir(parents=True, exist_ok=True)
    if calibrations or not prior_cal_path.is_file():
        _atomic_write_text(capture_dir / "calibration.json", json.dumps(calibrations, indent=2))
    if tkan_models:
        _atomic_write_text(capture_dir / "tkan_models.json", json.dumps(tkan_models, indent=2))
    _atomic_write_text(capture_dir / "calibration_report.md", md)
    if report_path is not None:
        _atomic_write_text(report_path, md)
    typer.echo(md)


if __name__ == "__main__":
    app()
