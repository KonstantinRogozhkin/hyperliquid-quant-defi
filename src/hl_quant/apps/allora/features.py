"""Strictly causal feature engineering for Allora 15m Volatility topics.

Pure NumPy/Pandas module: zero wall-clock reads and zero network I/O.
Implements the winning Sprint 1 ablation recipe:
- Linear leg (HAR-SHAR-Clock Ridge): spot HAR-RV, RS+/RS- leverage asymmetry,
  Bipower Variation + Jump vol, Parkinson/Garman-Klass range vol, volume surges,
  and exact market-clock Gaussian proximity kernels (no cross-asset collinear features).
- Nonlinear leg (HGB Gamma): all linear features plus strictly causal completed-5m
  Binance Futures microstructure (Perp-Spot Basis, ΔOI, deleveraging flush proxy,
  taker buy/sell imbalance, perp/spot volume ratio).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

MS_PER_MINUTE = 60_000
MS_PER_5M = 300_000
SQRT_15 = math.sqrt(15.0)
PI_OVER_2 = math.pi / 2.0

HAR_WINDOWS: tuple[int, ...] = (5, 15, 30, 60, 240, 1440)
SEMI_WINDOWS: tuple[int, ...] = (5, 15, 30, 60, 240)
JUMP_WINDOWS: tuple[int, ...] = (15, 60, 240)
RANGE_WINDOWS: tuple[int, ...] = (15, 60, 240)

MICRO_COLUMNS: tuple[str, ...] = (
    "perp_spot_basis",
    "abs_basis",
    "basis_chg_15m",
    "basis_z_24h",
    "oi_chg_5m",
    "oi_chg_15m",
    "oi_chg_60m",
    "abs_oi_chg_15m",
    "delev_flush",
    "taker_imbalance",
    "abs_taker_imbalance",
    "taker_imb_15m",
    "perp_vs_spot_vol_ratio",
)

BTC_SPILLOVER_COLUMNS: tuple[str, ...] = (
    "btc_rv_5m",
    "btc_rv_15m",
    "btc_rv_60m",
    "btc_rs_neg_15m",
    "btc_vol_z_24h",
)
_BTC_SPILLOVER_SRC_MAP: dict[str, str] = {
    "rv_5m": "btc_rv_5m",
    "rv_15m": "btc_rv_15m",
    "rv_60m": "btc_rv_60m",
    "rs_neg_15m": "btc_rs_neg_15m",
    "vol_z_24h": "btc_vol_z_24h",
}


def compute_volatility_target(close: pd.Series, horizon_bars: int = 15) -> pd.Series:
    """Exact Allora Forge target: ``std(r_{t+1}..r_{t+H}, ddof=1) * sqrt(H)``."""
    if horizon_bars < 2:
        raise ValueError(f"horizon_bars must be >= 2, got {horizon_bars}")
    arr = close.to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(arr > 0.0, np.log(arr), np.nan)
    r = pd.Series(log_c, index=close.index).diff(1)
    # Shift backwards by horizon_bars so row t aggregates r_{t+1}..r_{t+horizon_bars}.
    fwd_std = r.rolling(horizon_bars, min_periods=horizon_bars).std(ddof=1).shift(-horizon_bars)
    return fwd_std * math.sqrt(float(horizon_bars))


def _circular_minute_distance(minutes_of_day: np.ndarray, event_minute: int) -> np.ndarray:
    diff = np.abs(minutes_of_day - float(event_minute))
    return np.minimum(diff, 1440.0 - diff)


def _gauss_kernel(dist: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * (dist / sigma) ** 2)


def _prepare_spot_frame(df_1m: pd.DataFrame) -> pd.DataFrame:
    required = {"open_ms", "open", "high", "low", "close", "volume"}
    missing = required - set(df_1m.columns)
    if missing:
        raise ValueError(f"Missing required 1m OHLCV columns: {sorted(missing)}")
    df = df_1m.loc[:, ["open_ms", "open", "high", "low", "close", "volume"]].copy()
    df["open_ms"] = pd.to_numeric(df["open_ms"], errors="coerce").astype("int64")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    return df.sort_values("open_ms").drop_duplicates("open_ms", keep="last").reset_index(drop=True)


def build_spot_vol_features(
    df_1m: pd.DataFrame,
    *,
    dvol_daily: pd.Series | None = None,
    funding_1h: pd.Series | None = None,
) -> pd.DataFrame:
    """Build strictly causal ``HAR-SHAR-Clock`` spot features indexed like ``df_1m``."""
    df = _prepare_spot_frame(df_1m)
    open_ms = df["open_ms"].to_numpy(dtype=np.int64)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    lo = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    vol = np.clip(df["volume"].to_numpy(dtype=np.float64), 0.0, None)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(c > 0.0, np.log(c), np.nan)
        log_hl = np.where((h > 0.0) & (lo > 0.0) & (h >= lo), np.log(h / lo), 0.0)
        log_co = np.where((c > 0.0) & (o > 0.0), np.log(c / o), 0.0)

    r_s = pd.Series(log_c).diff(1)
    r_arr = r_s.to_numpy(dtype=np.float64)
    r_pos_sq = pd.Series(np.where(np.isfinite(r_arr) & (r_arr > 0.0), r_arr**2, 0.0))
    r_neg_sq = pd.Series(np.where(np.isfinite(r_arr) & (r_arr < 0.0), r_arr**2, 0.0))
    abs_r = r_s.abs()
    bp_prod = abs_r * abs_r.shift(1)

    feats: dict[str, np.ndarray] = {}
    rv_map: dict[int, np.ndarray] = {}
    for w in HAR_WINDOWS:
        min_p = max(3, w // 2)
        rv = (r_s.rolling(w, min_periods=min_p).std(ddof=1) * SQRT_15).to_numpy(dtype=np.float64)
        rv_map[w] = rv
        feats[f"rv_{w}m"] = rv
        feats[f"log_rv_{w}m"] = np.log(np.clip(rv, 1e-8, None))

    for w in SEMI_WINDOWS:
        min_p = max(3, w // 2)
        rs_pos = np.asarray(np.sqrt(r_pos_sq.rolling(w, min_periods=min_p).mean()) * SQRT_15, dtype=np.float64)
        rs_neg = np.asarray(np.sqrt(r_neg_sq.rolling(w, min_periods=min_p).mean()) * SQRT_15, dtype=np.float64)
        feats[f"rs_pos_{w}m"] = rs_pos
        feats[f"rs_neg_{w}m"] = rs_neg
        feats[f"lev_diff_{w}m"] = rs_neg - rs_pos
        feats[f"lev_share_{w}m"] = rs_neg / (rv_map[w] + 1e-8)

    for w in JUMP_WINDOWS:
        min_p = max(4, w // 2)
        bv = (np.sqrt(PI_OVER_2 * bp_prod.rolling(w, min_periods=min_p).mean()) * SQRT_15).to_numpy(dtype=np.float64)
        rv_sq = rv_map[w] ** 2
        bv_sq = bv**2
        feats[f"bv_{w}m"] = bv
        feats[f"jump_{w}m"] = np.sqrt(np.maximum(rv_sq - bv_sq, 0.0))

    feats["rv_ratio_5_60"] = rv_map[5] / (rv_map[60] + 1e-8)
    feats["rv_ratio_15_240"] = rv_map[15] / (rv_map[240] + 1e-8)
    feats["rv_ratio_60_1440"] = rv_map[60] / (rv_map[1440] + 1e-8)
    feats["ret_15m_abs"] = np.abs(pd.Series(log_c).diff(15).to_numpy(dtype=np.float64))

    # Parkinson & Garman-Klass intrabar range volatility.
    pk_var = pd.Series((log_hl**2) / (4.0 * math.log(2.0)))
    gk_var = pd.Series(0.5 * (log_hl**2) - (2.0 * math.log(2.0) - 1.0) * (log_co**2)).clip(lower=0.0)
    for w in RANGE_WINDOWS:
        min_p = max(4, w // 2)
        feats[f"pk_{w}m"] = np.asarray(np.sqrt(pk_var.rolling(w, min_periods=min_p).mean()) * SQRT_15, dtype=np.float64)
        feats[f"gk_{w}m"] = np.asarray(np.sqrt(gk_var.rolling(w, min_periods=min_p).mean()) * SQRT_15, dtype=np.float64)

    # Volume surges & 24h z-score.
    log_vol = pd.Series(np.log1p(vol))
    v15 = log_vol.rolling(15, min_periods=5).mean()
    v60 = log_vol.rolling(60, min_periods=15).mean()
    v240 = log_vol.rolling(240, min_periods=60).mean()
    v1440 = log_vol.rolling(1440, min_periods=240).mean()
    v1440_std = log_vol.rolling(1440, min_periods=240).std(ddof=1)
    feats["vol_surge_15_240"] = (v15 - v240).to_numpy(dtype=np.float64)
    feats["vol_surge_60_1440"] = (v60 - v1440).to_numpy(dtype=np.float64)
    feats["vol_z_24h"] = ((log_vol - v1440) / (v1440_std + 1e-8)).to_numpy(dtype=np.float64)

    # Exact Market Clock (UTC harmonics + event-proximity Gaussian kernels).
    ts = pd.to_datetime(open_ms, unit="ms", utc=True)
    mod = (ts.hour * 60 + ts.minute).to_numpy(dtype=np.float64)
    dow = ts.day_of_week.to_numpy(dtype=np.float64)
    feats["tod_sin"] = np.sin(2.0 * math.pi * mod / 1440.0)
    feats["tod_cos"] = np.cos(2.0 * math.pi * mod / 1440.0)
    feats["tod2_sin"] = np.sin(4.0 * math.pi * mod / 1440.0)
    feats["tod2_cos"] = np.cos(4.0 * math.pi * mod / 1440.0)
    feats["dow_sin"] = np.sin(2.0 * math.pi * dow / 7.0)
    feats["dow_cos"] = np.cos(2.0 * math.pi * dow / 7.0)

    feats["clk_us_open_1330"] = _gauss_kernel(_circular_minute_distance(mod, 13 * 60 + 30), 20.0)
    feats["clk_us_open_1430"] = _gauss_kernel(_circular_minute_distance(mod, 14 * 60 + 30), 20.0)
    feats["clk_us_close_2000"] = _gauss_kernel(_circular_minute_distance(mod, 20 * 60), 20.0)
    feats["clk_us_close_2100"] = _gauss_kernel(_circular_minute_distance(mod, 21 * 60), 20.0)
    d_fund = np.minimum.reduce([
        _circular_minute_distance(mod, 0),
        _circular_minute_distance(mod, 8 * 60),
        _circular_minute_distance(mod, 16 * 60),
    ])
    feats["clk_funding_8h"] = _gauss_kernel(d_fund, 15.0)
    feats["clk_deribit_0800"] = _gauss_kernel(_circular_minute_distance(mod, 8 * 60), 15.0)
    min_mod_hour = mod % 60.0
    d_hour = np.minimum(min_mod_hour, 60.0 - min_mod_hour)
    feats["clk_hl_hourly"] = _gauss_kernel(d_hour, 8.0)

    # Optional strictly prior-day DVOL and lagged 1h funding (UTC-safe timestamp lag).
    if dvol_daily is not None and not dvol_daily.empty:
        feats["dvol_lag1d"] = _align_utc_lagged_series(
            dvol_daily, ts, floor_freq="D", lag=pd.Timedelta(days=1)
        )
    if funding_1h is not None and not funding_1h.empty:
        fr_clean = _align_utc_lagged_series(
            funding_1h, ts, floor_freq="h", lag=pd.Timedelta(hours=1)
        )
        feats["fund_1h_lag"] = fr_clean
        feats["abs_fund_1h_lag"] = np.abs(fr_clean)

    out = pd.DataFrame(feats, index=df.index)
    return out.replace([np.inf, -np.inf], np.nan)


def _align_utc_lagged_series(
    series: pd.Series,
    target_index: pd.DatetimeIndex,
    *,
    floor_freq: str,
    lag: pd.Timedelta,
) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(series.index))
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    s = pd.Series(pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64), index=idx.floor(floor_freq))
    avail = s.dropna().sort_index().groupby(level=0).last()
    avail.index = pd.DatetimeIndex(avail.index) + lag
    aligned = avail.reindex(target_index.floor(floor_freq), method="ffill")
    return np.nan_to_num(aligned.to_numpy(dtype=np.float64), nan=0.0)


def _merge_completed_5m(
    bar_open_ms: pd.Series,
    table_5m: pd.DataFrame | None,
    cols: list[str],
    *,
    ts_col: str = "open_ms",
    add_bar_duration: bool = True,
) -> pd.DataFrame:
    empty = pd.DataFrame({c: 0.0 for c in cols}, index=bar_open_ms.index)
    if table_5m is None or table_5m.empty or ts_col not in table_5m.columns:
        return empty
    keep = [c for c in cols if c in table_5m.columns]
    if not keep:
        return empty
    rhs = table_5m[[ts_col, *keep]].copy()
    rhs["avail_ms"] = pd.to_numeric(rhs[ts_col], errors="coerce").astype("int64")
    if add_bar_duration:
        rhs["avail_ms"] = rhs["avail_ms"] + MS_PER_5M
    rhs = rhs.sort_values("avail_ms").drop_duplicates("avail_ms", keep="last")
    lhs = pd.DataFrame({"open_ms": bar_open_ms.to_numpy(dtype=np.int64)}).sort_values("open_ms")
    merged = pd.merge_asof(lhs, rhs[["avail_ms", *keep]], left_on="open_ms", right_on="avail_ms", direction="backward")
    out = pd.DataFrame(index=bar_open_ms.index)
    for c in cols:
        out[c] = (
            pd.to_numeric(merged[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if c in merged.columns
            else 0.0
        )
    return out


def build_microstructure_features(
    df_1m: pd.DataFrame,
    *,
    perp_5m: pd.DataFrame | None = None,
    oi_5m: pd.DataFrame | None = None,
    taker_5m: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly causal completed-5m futures microstructure features aligned to 1m bars."""
    df = _prepare_spot_frame(df_1m)
    bar_open_ms = df["open_ms"]
    spot_close = df["close"].to_numpy(dtype=np.float64)
    spot_vol_5m = df["volume"].rolling(5, min_periods=1).sum().to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret_15m_abs = np.abs(pd.Series(np.where(spot_close > 0.0, np.log(spot_close), np.nan)).diff(15).fillna(0.0).to_numpy(dtype=np.float64))

    out = pd.DataFrame(0.0, index=df.index, columns=list(MICRO_COLUMNS), dtype=np.float64)

    if perp_5m is not None and not perp_5m.empty and {"open_ms", "close", "volume"}.issubset(perp_5m.columns):
        pm = _merge_completed_5m(bar_open_ms, perp_5m, ["close", "volume"], ts_col="open_ms", add_bar_duration=True)
        p_close = pm["close"].to_numpy(dtype=np.float64)
        p_vol = pm["volume"].to_numpy(dtype=np.float64)
        valid_px = (p_close > 0.0) & (spot_close > 0.0)
        basis = np.where(valid_px, (p_close - spot_close) / np.where(spot_close > 0.0, spot_close, 1.0), 0.0)
        basis_s = pd.Series(basis)
        out["perp_spot_basis"] = basis
        out["abs_basis"] = np.abs(basis)
        out["basis_chg_15m"] = basis_s.diff(15).fillna(0.0).to_numpy(dtype=np.float64)
        b_mean = basis_s.rolling(1440, min_periods=120).mean()
        b_std = basis_s.rolling(1440, min_periods=120).std(ddof=1)
        out["basis_z_24h"] = ((basis_s - b_mean) / (b_std + 1e-8)).fillna(0.0).to_numpy(dtype=np.float64)
        out["perp_vs_spot_vol_ratio"] = np.where(
            spot_vol_5m > 0.0,
            np.clip(p_vol / np.where(spot_vol_5m > 0.0, spot_vol_5m, 1.0), 0.0, 20.0),
            0.0,
        )

    if oi_5m is not None and not oi_5m.empty and "open_ms" in oi_5m.columns and "open_interest" in oi_5m.columns:
        oi_df = oi_5m.copy().sort_values("open_ms").drop_duplicates("open_ms", keep="last")
        oi_val = pd.to_numeric(oi_df["open_interest"], errors="coerce")
        oi_df["oi_chg_5m"] = oi_val.pct_change(1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        oi_df["oi_chg_15m"] = oi_val.pct_change(3).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        oi_df["oi_chg_60m"] = oi_val.pct_change(12).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        oi_m = _merge_completed_5m(
            bar_open_ms, oi_df, ["oi_chg_5m", "oi_chg_15m", "oi_chg_60m"], ts_col="open_ms", add_bar_duration=True
        )
        out["oi_chg_5m"] = oi_m["oi_chg_5m"].to_numpy(dtype=np.float64)
        out["oi_chg_15m"] = oi_m["oi_chg_15m"].to_numpy(dtype=np.float64)
        out["oi_chg_60m"] = oi_m["oi_chg_60m"].to_numpy(dtype=np.float64)
        out["abs_oi_chg_15m"] = np.abs(out["oi_chg_15m"].to_numpy(dtype=np.float64))
        out["delev_flush"] = np.maximum(-out["oi_chg_15m"].to_numpy(dtype=np.float64), 0.0) * ret_15m_abs

    if taker_5m is not None and not taker_5m.empty and "open_ms" in taker_5m.columns and "taker_imbalance" in taker_5m.columns:
        tk_df = taker_5m.copy().sort_values("open_ms").drop_duplicates("open_ms", keep="last")
        tk_val = pd.to_numeric(tk_df["taker_imbalance"], errors="coerce").fillna(0.0)
        tk_df["taker_imbalance"] = tk_val
        tk_df["taker_imb_15m"] = tk_val.rolling(3, min_periods=1).mean()
        # Binance takerlongshortRatio timestamps match bar open_time_ms -> shift by +5m for completion.
        tk_m = _merge_completed_5m(
            bar_open_ms, tk_df, ["taker_imbalance", "taker_imb_15m"], ts_col="open_ms", add_bar_duration=True
        )
        imb = tk_m["taker_imbalance"].to_numpy(dtype=np.float64)
        out["taker_imbalance"] = imb
        out["abs_taker_imbalance"] = np.abs(imb)
        out["taker_imb_15m"] = tk_m["taker_imb_15m"].to_numpy(dtype=np.float64)

    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def build_btc_spillover_features(
    df_1m: pd.DataFrame,
    btc_df_1m: pd.DataFrame | None,
) -> pd.DataFrame:
    """Build strictly causal BTC volatility spillover features aligned to ``df_1m`` bars."""
    if btc_df_1m is None or btc_df_1m.empty:
        return pd.DataFrame(0.0, index=df_1m.index, columns=list(BTC_SPILLOVER_COLUMNS), dtype=np.float64)

    df = _prepare_spot_frame(df_1m)
    btc = _prepare_spot_frame(btc_df_1m)
    btc_spot = build_spot_vol_features(btc)
    src_cols = list(_BTC_SPILLOVER_SRC_MAP.keys())
    rhs = btc_spot[src_cols].copy()
    rhs["open_ms"] = btc["open_ms"].to_numpy(dtype=np.int64)
    rhs = rhs.rename(columns=_BTC_SPILLOVER_SRC_MAP).sort_values("open_ms").drop_duplicates("open_ms", keep="last")

    lhs = pd.DataFrame({"open_ms": df["open_ms"].to_numpy(dtype=np.int64)}).sort_values("open_ms")
    merged = pd.merge_asof(lhs, rhs, on="open_ms", direction="backward")
    out = pd.DataFrame(index=df.index)
    for col in BTC_SPILLOVER_COLUMNS:
        out[col] = (
            pd.to_numeric(merged[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if col in merged.columns
            else 0.0
        )
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)
