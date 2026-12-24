"""Strictly causal signal generators for the 6 Google Colab orthogonal champion alphas.

All six run inside the isolated 0%-capital forward-paper OOS tracker (outside PAP):
1. ``Carry_rmom_48h`` (S4 ``4B_bn_carry_rmom_48h`` + ``DVOL-VRP`` overlay)
2. ``HIP3_pead_opt_10d`` (S8 ``8C_hip3_pead_dp_opt_10d`` on real ``xyz:*`` US-equity perps)
3. ``Xfund_spread_24h`` (S7 ``7A_2_xfund_spread_24h``, HL 1h x 8 minus CEX 8h funding)
4. ``Cascade_absorb_24h`` (S6 ``S6B_cascade_absorb_24h``, 4h liquidation cascade snapback)
5. ``UW_borrow_tilt_48h`` (S2 ``s2_2c_borrow_fee_tilt_48h``, UW crypto-proxy borrow-fee tilt)
6. ``MV_carry_48h`` (cleaned S1 ``s1_1d_comp_eq_r48h`` without ``TBR_div24h``)

Return contract for all functions:
- ``None``: insufficient data / missing feed -> skip rebalance (keep prior positions).
- ``{}``: valid explicit flat target -> close existing positions cleanly.
- ``dict[str, float]``: dollar-neutral (or event long for Cascade) target weights.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np
import pandas as pd

from hl_quant.data.uw_feed import CRYPTO_PROXY_TICKERS


def _to_utc_ts(ts: pd.Timestamp) -> pd.Timestamp:
    out = pd.Timestamp(ts)
    return out.tz_localize("UTC") if out.tzinfo is None else out.tz_convert("UTC")


def _cs_z_array(vals: np.ndarray) -> np.ndarray:
    if len(vals) == 0:
        return vals
    mu = float(np.nanmean(vals))
    sd = float(np.nanstd(vals))
    if not math.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(vals, dtype=float)
    return np.clip((vals - mu) / sd, -4.0, 4.0)


def _clip_neutral_weights(
    w_raw: np.ndarray,
    *,
    gross_target: float,
    max_weight: float,
) -> np.ndarray:
    abs_sum = float(np.sum(np.abs(w_raw)))
    if abs_sum < 1e-12 or gross_target <= 0.0:
        return np.zeros_like(w_raw)
    w = w_raw * (gross_target / abs_sum)
    for _ in range(4):
        w = np.clip(w, -max_weight, max_weight)
        w = w - float(np.mean(w))
        s = float(np.sum(np.abs(w)))
        if s > gross_target and s > 1e-12:
            w = w * (gross_target / s)
    return w


def _ols_beta_neutral_weights(
    coins: list[str],
    raw: np.ndarray,
    betas: np.ndarray | None,
    *,
    gross_target: float,
    max_weight: float,
) -> dict[str, float]:
    if float(np.std(raw)) < 1e-12:
        return {}
    y = raw - float(np.mean(raw))
    if betas is not None and float(np.std(betas)) > 1e-12:
        b_c = betas - float(np.mean(betas))
        denom = float(np.dot(b_c, b_c))
        if denom > 1e-12:
            y = y - b_c * (float(np.dot(y, b_c)) / denom)
    y = y - float(np.mean(y))
    w = _clip_neutral_weights(y, gross_target=gross_target, max_weight=max_weight)
    return {c: round(float(val), 6) for c, val in zip(coins, w, strict=True) if abs(val) > 1e-5}


def compute_carry_rmom_48h_weights(
    perp_daily: pd.DataFrame,
    hl_funding_hourly: pd.DataFrame,
    dvol_daily: pd.DataFrame | None = None,
    *,
    as_of_utc: pd.Timestamp,
    min_coins: int = 8,
    gross_target: float = 1.0,
    max_weight: float = 0.15,
    min_perp_quote_vol: float = 2_000_000.0,
) -> dict[str, float] | None:
    """Champion #1 (S4): Carry-Aligned Residual Momentum + optional Deribit DVOL-VRP overlay."""
    if perp_daily.empty or hl_funding_hourly.empty:
        return None
    if not {"hour_utc", "coin", "funding_rate"}.issubset(hl_funding_hourly.columns):
        return None

    as_of = _to_utc_ts(as_of_utc)
    cutoff_day = as_of.floor("D")
    cutoff_hour = as_of.floor("h")

    pdf = perp_daily.copy()
    pdf["day"] = pd.to_datetime(pdf["day"], utc=True, errors="coerce").dt.floor("D")
    pdf = pdf.dropna(subset=["day"])
    pdf = pdf[pdf["day"] < cutoff_day]
    if pdf.empty:
        return None

    close = pdf.pivot_table(index="day", columns="coin", values="close", aggfunc="last").sort_index().astype(float)
    qvol = pdf.pivot_table(index="day", columns="coin", values="quote_vol", aggfunc="last").reindex_like(close).astype(float)
    if len(close) < 32 or "BTC" not in close.columns:
        return None

    hf = hl_funding_hourly.copy()
    hf["hour_utc"] = pd.to_datetime(hf["hour_utc"], utc=True, errors="coerce").dt.floor("h")
    hf = hf.dropna(subset=["hour_utc"])
    hf = hf[(hf["hour_utc"] < cutoff_hour) & (hf["hour_utc"] >= cutoff_hour - pd.Timedelta(days=14))]
    if hf.empty:
        return None

    f_stats = hf.groupby("coin")["funding_rate"].agg(count="count", mean="mean")
    f_stats = f_stats[f_stats["count"] >= 24]
    if len(f_stats) < min_coins:
        return None

    r1d = close.pct_change(fill_method=None)
    btc_r = r1d["BTC"]
    btc_var = btc_r.rolling(28, min_periods=14).var().replace(0.0, np.nan)
    bv_last = btc_var.iloc[-1]
    if not np.isfinite(bv_last):
        return None
    btc_ret14 = float(close["BTC"].iloc[-1] / close["BTC"].iloc[-15] - 1.0) if pd.notna(close["BTC"].iloc[-15]) and close["BTC"].iloc[-15] > 0 else float("nan")
    if not math.isfinite(btc_ret14):
        return None

    coins: list[str] = []
    rmom_vals: list[float] = []
    fund_vals: list[float] = []
    betas: list[float] = []
    for coin in sorted(str(c) for c in f_stats.index):
        if coin not in close.columns:
            continue
        qv = float(qvol[coin].iloc[-1]) if pd.notna(qvol[coin].iloc[-1]) else 0.0
        p_now = float(close[coin].iloc[-1]) if pd.notna(close[coin].iloc[-1]) else 0.0
        p_14 = float(close[coin].iloc[-15]) if pd.notna(close[coin].iloc[-15]) else 0.0
        if qv < min_perp_quote_vol or p_now <= 0.0 or p_14 <= 0.0:
            continue
        cov_last = r1d[coin].rolling(28, min_periods=14).cov(btc_r).iloc[-1]
        if not np.isfinite(cov_last):
            continue
        beta_val = float(cov_last / bv_last)
        resid_s = r1d[coin] - beta_val * btc_r
        rvol = resid_s.rolling(30, min_periods=14).std().iloc[-1]
        if not np.isfinite(rvol):
            continue
        ret14 = p_now / p_14 - 1.0
        rmom = (ret14 - beta_val * btc_ret14) / max(float(rvol), 1e-4)
        coins.append(coin)
        rmom_vals.append(float(rmom))
        fund_vals.append(float(f_stats.loc[coin, "mean"]))
        betas.append(beta_val)

    if len(coins) < min_coins:
        return None

    z_rmom = _cs_z_array(np.asarray(rmom_vals, dtype=float))
    z_fund = _cs_z_array(np.asarray(fund_vals, dtype=float))
    raw = z_rmom * (1.0 - 0.5 * np.tanh(z_fund)) - 0.4 * z_fund

    # Optional Deribit BTC DVOL - RV21 < 0 regime scaler (1.0 normal, 0.35 stressed).
    eff_gross = float(gross_target)
    if dvol_daily is not None and not dvol_daily.empty and {"day", "currency", "close"}.issubset(dvol_daily.columns):
        dv = dvol_daily.copy()
        dv["day"] = pd.to_datetime(dv["day"], utc=True, errors="coerce").dt.floor("D")
        dv["currency"] = dv["currency"].astype(str).str.upper()
        dv = dv.dropna(subset=["day"])
        dv = dv[(dv["day"] < cutoff_day) & (dv["currency"] == "BTC")].sort_values("day")
        if not dv.empty:
            dvol_last = float(dv["close"].iloc[-1])
            btc_log_r = pd.Series(np.log(close["BTC"].where(close["BTC"] > 0.0)), index=close.index, dtype=float).diff()
            rv21 = btc_log_r.rolling(21, min_periods=14).std().iloc[-1] * math.sqrt(365.0) * 100.0
            if math.isfinite(dvol_last) and math.isfinite(float(rv21)) and (dvol_last - float(rv21)) < 0.0:
                eff_gross = 0.35 * float(gross_target)

    return _ols_beta_neutral_weights(
        coins,
        raw,
        np.asarray(betas, dtype=float),
        gross_target=eff_gross,
        max_weight=float(max_weight),
    )


def compute_cascade_absorb_24h_weights(
    hl_perp_4h: pd.DataFrame,
    hl_funding_hourly: pd.DataFrame,
    *,
    as_of_utc: pd.Timestamp,
    hold_bars: int = 6,
    gross_target: float = 1.0,
    max_weight: float = 0.25,
) -> dict[str, float] | None:
    """Champion #2 (S6): Event-driven 4h liquidation cascade snapback (explicit {} when no trigger)."""
    if hl_perp_4h.empty or hl_funding_hourly.empty:
        return None
    if not {"bar_utc", "coin", "close", "quote_vol"}.issubset(hl_perp_4h.columns):
        return None
    if not {"hour_utc", "coin", "funding_rate"}.issubset(hl_funding_hourly.columns):
        return None

    as_of = _to_utc_ts(as_of_utc)
    cutoff_4h = as_of.floor("4h")

    bars = hl_perp_4h.copy()
    bars["bar_utc"] = pd.to_datetime(bars["bar_utc"], utc=True, errors="coerce").dt.floor("4h")
    bars = bars.dropna(subset=["bar_utc"])
    bars = bars[bars["bar_utc"] < cutoff_4h]
    if bars.empty:
        return None

    close = bars.pivot_table(index="bar_utc", columns="coin", values="close", aggfunc="last").sort_index().astype(float)
    qvol = bars.pivot_table(index="bar_utc", columns="coin", values="quote_vol", aggfunc="last").reindex_like(close).astype(float)
    if len(close) < 30:
        return None

    hf = hl_funding_hourly.copy()
    hf["hour_utc"] = pd.to_datetime(hf["hour_utc"], utc=True, errors="coerce").dt.floor("h")
    hf = hf.dropna(subset=["hour_utc"])
    hf = hf[hf["hour_utc"] < cutoff_4h]
    if hf.empty:
        return None
    hf["bar_utc"] = hf["hour_utc"].dt.floor("4h")
    fr_4h = hf.pivot_table(index="bar_utc", columns="coin", values="funding_rate", aggfunc="mean").reindex_like(close)
    if "premium" in hf.columns:
        prem_4h = hf.pivot_table(index="bar_utc", columns="coin", values="premium", aggfunc="mean").reindex_like(close)
    else:
        return None

    ret = close.pct_change(fill_method=None)
    sigma = ret.shift(1).rolling(42, min_periods=24).std().replace(0.0, np.nan)
    vol_med = qvol.shift(1).rolling(42, min_periods=24).median().replace(0.0, np.nan)

    valid_any = bool((sigma.iloc[-1].notna() & vol_med.iloc[-1].notna()).any())
    if not valid_any:
        return None

    cond_drop = ret < (-2.5 * sigma)
    cond_vol = qvol > (3.0 * vol_med)
    cond_disc = prem_4h < 0.0
    cond_fund = fr_4h < 0.0
    trig = (cond_drop & cond_vol & cond_disc & cond_fund).fillna(False)

    tail = trig.iloc[-max(1, int(hold_bars)):]
    active_coins = sorted(str(c) for c in tail.columns if bool(tail[c].any()))
    if not active_coins:
        return {}

    per_w = min(float(gross_target) / len(active_coins), float(max_weight))
    return {c: round(per_w, 6) for c in active_coins}


def compute_xfund_spread_24h_weights(
    perp_daily: pd.DataFrame,
    hl_funding_hourly: pd.DataFrame,
    cex_funding_8h: pd.DataFrame,
    *,
    as_of_utc: pd.Timestamp,
    smooth_hours: int = 8,
    min_coins: int = 8,
    gross_target: float = 1.0,
    max_weight: float = 0.15,
    min_perp_quote_vol: float = 2_000_000.0,
) -> dict[str, float] | None:
    """Champion #3 (S7): Cross-venue funding spread fade (8 x HL 1h funding minus CEX 8h funding).

    CEX contracts settle every 1/2/4/8h, so the last CEX rate is scaled to 8h by the interval between settlements.
    """
    if perp_daily.empty or hl_funding_hourly.empty or cex_funding_8h.empty:
        return None
    if not {"hour_utc", "coin", "funding_rate"}.issubset(hl_funding_hourly.columns):
        return None
    if not {"time_utc", "coin", "funding_rate"}.issubset(cex_funding_8h.columns):
        return None

    as_of = _to_utc_ts(as_of_utc)
    cutoff_hour = as_of.floor("h")
    cutoff_day = as_of.floor("D")

    hf = hl_funding_hourly.copy()
    hf["hour_utc"] = pd.to_datetime(hf["hour_utc"], utc=True, errors="coerce").dt.floor("h")
    hf = hf.dropna(subset=["hour_utc"])
    hf = hf[(hf["hour_utc"] < cutoff_hour) & (hf["hour_utc"] >= cutoff_hour - pd.Timedelta(hours=smooth_hours))]
    if hf.empty:
        return None
    hl_stats = hf.groupby("coin")["funding_rate"].agg(count="count", mean="mean")
    hl_stats = hl_stats[hl_stats["count"] >= 2]
    if len(hl_stats) < min_coins:
        return None

    cf = cex_funding_8h.copy()
    cf["time_utc"] = pd.to_datetime(cf["time_utc"], utc=True, errors="coerce")
    cf = cf.dropna(subset=["time_utc"])
    cf = cf[(cf["time_utc"] < cutoff_hour) & (cf["time_utc"] >= cutoff_hour - pd.Timedelta(hours=24))]
    if cf.empty:
        return None
    # Hour resolution: settlement stamps carry a few ms of jitter, and venues may overlap in the cache.
    cf["time_utc"] = cf["time_utc"].dt.round("h")
    cf = cf.sort_values("time_utc", kind="stable").drop_duplicates(subset=["coin", "time_utc"], keep="last")
    interval_h = cf.groupby("coin")["time_utc"].agg(lambda t: t.diff().min().total_seconds() / 3600.0)
    cex_last = cf.groupby("coin")["funding_rate"].last() * (8.0 / interval_h.fillna(8.0).clip(1.0, 8.0))

    pdf = perp_daily.copy()
    pdf["day"] = pd.to_datetime(pdf["day"], utc=True, errors="coerce").dt.floor("D")
    pdf = pdf.dropna(subset=["day"])
    pdf = pdf[pdf["day"] < cutoff_day]
    if pdf.empty:
        return None
    close = pdf.pivot_table(index="day", columns="coin", values="close", aggfunc="last").sort_index().astype(float)
    qvol = pdf.pivot_table(index="day", columns="coin", values="quote_vol", aggfunc="last").reindex_like(close).astype(float)
    if len(close) < 16 or "BTC" not in close.columns:
        return None

    r1d = close.pct_change(fill_method=None)
    btc_r = r1d["BTC"]
    btc_var = btc_r.rolling(28, min_periods=14).var().replace(0.0, np.nan)
    bv_last = btc_var.iloc[-1]
    if not np.isfinite(bv_last):
        return None

    coins: list[str] = []
    raw_vals: list[float] = []
    betas: list[float] = []
    for coin in sorted(set(str(c) for c in hl_stats.index) & set(str(c) for c in cex_last.index)):
        if coin not in close.columns:
            continue
        qv = float(qvol[coin].iloc[-1]) if pd.notna(qvol[coin].iloc[-1]) else 0.0
        px = float(close[coin].iloc[-1]) if pd.notna(close[coin].iloc[-1]) else 0.0
        if qv < min_perp_quote_vol or px <= 0.0:
            continue
        cov_last = r1d[coin].rolling(28, min_periods=14).cov(btc_r).iloc[-1]
        if not np.isfinite(cov_last):
            continue
        spread = 8.0 * float(hl_stats.loc[coin, "mean"]) - float(cex_last.loc[coin])
        coins.append(coin)
        raw_vals.append(-spread)
        betas.append(float(cov_last / bv_last))

    if len(coins) < min_coins:
        return None

    return _ols_beta_neutral_weights(
        coins,
        np.asarray(raw_vals, dtype=float),
        np.asarray(betas, dtype=float),
        gross_target=float(gross_target),
        max_weight=float(max_weight),
    )


def _series_cs_z(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").dropna()
    if len(vals) < 3:
        return pd.Series(dtype=float)
    sd = float(vals.std(ddof=0))
    if not math.isfinite(sd) or sd < 1e-12:
        return pd.Series(0.0, index=vals.index)
    return ((vals - float(vals.mean())) / sd).clip(-4.0, 4.0)


def compute_hip3_pead_opt_10d_weights(
    hip3_marks: Mapping[str, float],
    uw_tables: Mapping[str, pd.DataFrame],
    *,
    as_of_utc: pd.Timestamp,
    decay_days: float = 10.0,
    min_tickers: int = 6,
    gross_target: float = 1.0,
    max_weight: float = 0.15,
) -> dict[str, float] | None:
    """Champion #4 (S8): Native HIP-3 US-equity perp PEAD + options/darkpool/estimates composite.

    Keys in ``hip3_marks`` and the returned dict are ``"xyz:<TICKER>"``.
    Strict causality: filters every UW table to ``available_at <= as_of_utc`` (or ``date < as_of_day``).
    Dynamically renormalizes weights over whichever UW tables are present and fresh.
    """
    if not hip3_marks:
        return None
    sym_by_ticker: dict[str, str] = {}
    for sym, px in hip3_marks.items():
        if not sym.startswith("xyz:") or px <= 0.0:
            continue
        tk = sym.split(":", 1)[1].upper()
        sym_by_ticker[tk] = sym
    if len(sym_by_ticker) < min_tickers:
        return None
    tickers = sorted(sym_by_ticker)

    as_of = _to_utc_ts(as_of_utc)
    as_of_day = as_of.floor("D")

    def _causal_filter(df: pd.DataFrame | None, date_col: str) -> pd.DataFrame:
        if df is None or df.empty or "ticker" not in df.columns:
            return pd.DataFrame()
        sub = df.copy()
        sub["ticker"] = sub["ticker"].astype(str).str.upper()
        sub = sub[sub["ticker"].isin(tickers)]
        if sub.empty:
            return pd.DataFrame()
        if "available_at" in sub.columns:
            sub["_dt"] = pd.to_datetime(sub["available_at"], utc=True, errors="coerce")
            sub = sub.dropna(subset=["_dt"])
            sub = sub[sub["_dt"] <= as_of]
        elif date_col in sub.columns:
            sub["_dt"] = pd.to_datetime(sub[date_col], utc=True, errors="coerce").dt.floor("D")
            sub = sub.dropna(subset=["_dt"])
            sub = sub[sub["_dt"] < as_of_day]
        else:
            return pd.DataFrame()
        return sub

    components: list[tuple[str, float, pd.Series]] = []

    # 1. Earnings PEAD surprise (decayed 10d half-life, max 30d window).
    ed = _causal_filter(uw_tables.get("earnings_dates"), "report_date")
    if not ed.empty and {"actual_eps", "street_mean_est"}.issubset(ed.columns):
        ed = ed.copy()
        act = pd.to_numeric(ed["actual_eps"], errors="coerce")
        est = pd.to_numeric(ed["street_mean_est"], errors="coerce")
        ed["surp"] = ((act - est) / (est.abs() + 0.10)).clip(-3.0, 3.0)
        ed["age_d"] = (as_of - ed["_dt"]).dt.total_seconds() / 86_400.0
        ed = ed.dropna(subset=["surp"])
        ed = ed[(ed["age_d"] >= 0.0) & (ed["age_d"] <= 30.0)]
        if not ed.empty:
            ed["decayed"] = ed["surp"] * np.power(0.5, ed["age_d"] / max(1.0, float(decay_days)))
            earn_s = ed.sort_values("_dt").groupby("ticker")["decayed"].last()
            z_earn = _series_cs_z(earn_s)
            if not z_earn.empty:
                components.append(("earn", 0.40, z_earn))

    # 2. Options volume bullish/bearish flow (5d window).
    ov = _causal_filter(uw_tables.get("options_volume"), "date")
    has_opt = False
    if not ov.empty and {"bullish_premium", "bearish_premium"}.issubset(ov.columns):
        ov = ov[ov["_dt"] >= as_of - pd.Timedelta(days=10)].sort_values("_dt")
        if not ov.empty:
            bp = pd.to_numeric(ov["bullish_premium"], errors="coerce").fillna(0.0)
            br = pd.to_numeric(ov["bearish_premium"], errors="coerce").fillna(0.0)
            ov["imb"] = (bp - br) / (bp + br + 1e4)
            opt_s = ov.groupby("ticker")["imb"].apply(lambda s: float(s.ewm(span=5, min_periods=1).mean().iloc[-1]))
            z_opt = _series_cs_z(opt_s)
            if not z_opt.empty:
                components.append(("opt", 0.25, z_opt))
                has_opt = True

    # 3. Darkpool institutional ask/bid flow (max 7d staleness).
    dp = _causal_filter(uw_tables.get("darkpool"), "date")
    has_dp = False
    if not dp.empty and {"net_ask_bid_premium", "total_premium"}.issubset(dp.columns):
        dp = dp[dp["_dt"] >= as_of - pd.Timedelta(days=7)].sort_values("_dt")
        if not dp.empty:
            net_p = pd.to_numeric(dp["net_ask_bid_premium"], errors="coerce").fillna(0.0)
            tot_p = pd.to_numeric(dp["total_premium"], errors="coerce").fillna(0.0)
            ask_col = dp["ask_share"] if "ask_share" in dp.columns else pd.Series(0.5, index=dp.index, dtype=float)
            ask_sh = pd.to_numeric(ask_col, errors="coerce").fillna(0.5) - 0.5
            dp["score"] = (net_p / (tot_p + 1e4)) + 0.5 * ask_sh
            dp_s = dp.groupby("ticker")["score"].apply(lambda s: float(s.ewm(span=5, min_periods=1).mean().iloc[-1]))
            z_dp = _series_cs_z(dp_s)
            if not z_dp.empty:
                components.append(("dp", 0.25, z_dp))
                has_dp = True

    # 4. Earnings estimates dispersion & revision delta (max 14d staleness).
    ee = _causal_filter(uw_tables.get("earnings_estimates"), "date")
    if not ee.empty and {"eps_estimate_average", "eps_estimate_high", "eps_estimate_low"}.issubset(ee.columns):
        ee = ee[ee["_dt"] >= as_of - pd.Timedelta(days=14)].sort_values(["ticker", "_dt"])
        if not ee.empty:
            avg = pd.to_numeric(ee["eps_estimate_average"], errors="coerce")
            hi = pd.to_numeric(ee["eps_estimate_high"], errors="coerce")
            lo = pd.to_numeric(ee["eps_estimate_low"], errors="coerce")
            ee["disp"] = ((hi - lo) / (avg.abs() + 0.10)).clip(0.0, 3.0).fillna(0.0)
            ee["rev"] = (
                ee.groupby("ticker")["eps_estimate_average"].apply(
                    lambda s: pd.to_numeric(s, errors="coerce").diff() / (pd.to_numeric(s, errors="coerce").shift(1).abs() + 0.10)
                ).reset_index(level=0, drop=True)
            ).clip(-2.0, 2.0).fillna(0.0)
            ee["ee_score"] = -ee["disp"] + 2.0 * ee["rev"]
            z_est = _series_cs_z(ee.groupby("ticker")["ee_score"].last())
            if not z_est.empty:
                components.append(("est", 0.10, z_est))

    # 5. Live fallback when options_volume & darkpool are not yet pulled into hl_uw_feed:
    #    negative short-borrow fee z-score avoids crowded squeeze shorts.
    if not has_opt and not has_dp:
        brw = _causal_filter(uw_tables.get("borrow"), "date")
        if not brw.empty and "fee_rate_mean" in brw.columns:
            brw = brw[brw["_dt"] >= as_of - pd.Timedelta(days=7)].sort_values("_dt")
            if not brw.empty:
                brw_s = -pd.to_numeric(brw.groupby("ticker")["fee_rate_mean"].last(), errors="coerce")
                z_brw = _series_cs_z(brw_s)
                if not z_brw.empty:
                    components.append(("borrow", 0.50, z_brw))

    if not components:
        return None

    total_w = sum(w for _, w, _ in components)
    active_tickers: set[str] = set()
    for _, _, ser in components:
        active_tickers.update(ser.index)
    if len(active_tickers) < min_tickers:
        return None

    ordered = sorted(active_tickers)
    comb = np.zeros(len(ordered), dtype=float)
    for _, w, ser in components:
        aligned = ser.reindex(ordered).fillna(0.0).to_numpy(dtype=float)
        comb += (w / total_w) * aligned

    w_vec = _clip_neutral_weights(
        comb - float(np.mean(comb)),
        gross_target=float(gross_target),
        max_weight=float(max_weight),
    )
    return {
        sym_by_ticker[tk]: round(float(val), 6)
        for tk, val in zip(ordered, w_vec, strict=True)
        if abs(val) > 1e-5
    }


def compute_uw_borrow_tilt_48h_weights(
    perp_daily: pd.DataFrame,
    borrow_df: pd.DataFrame | None,
    *,
    as_of_utc: pd.Timestamp,
    min_coins: int = 6,
    min_proxy_tickers: int = 3,
    gross_target: float = 0.80,
    max_weight: float = 0.10,
    deadband: float = 0.20,
    beta_window: int = 60,
    beta_min_periods: int = 25,
    borrow_window: int = 60,
    borrow_min_periods: int = 20,
    lag_days: int = 1,
    ffill_limit: int = 5,
    min_perp_quote_vol: float = 2_000_000.0,
) -> dict[str, float] | None:
    """Champion #5 (S2): UW crypto-proxy short-borrow fee z-score -> crypto beta tilt."""
    if perp_daily.empty or borrow_df is None or borrow_df.empty or "ticker" not in borrow_df.columns:
        return None
    if not {"day", "coin", "close"}.issubset(perp_daily.columns):
        return None

    as_of = _to_utc_ts(as_of_utc)
    as_of_day = as_of.floor("D")
    target_day = as_of_day - pd.Timedelta(days=max(0, int(lag_days)))

    sub = borrow_df.copy()
    sub["ticker"] = sub["ticker"].astype(str).str.upper()
    sub = sub[sub["ticker"].isin(CRYPTO_PROXY_TICKERS)]
    fee_col = "fee_rate_mean" if "fee_rate_mean" in sub.columns else ("fee_rate_last" if "fee_rate_last" in sub.columns else "")
    if sub.empty or not fee_col:
        return None

    if "available_at" in sub.columns:
        ts = pd.to_datetime(sub["available_at"], utc=True, errors="coerce")
        keep = ts.notna() & (ts <= as_of)
        sub = sub.loc[keep].copy()
        sub["avail_day"] = ts.loc[keep].dt.floor("D")
        sub = sub[sub["avail_day"] <= target_day]
    elif "date" in sub.columns:
        avail_day = pd.to_datetime(sub["date"], utc=True, errors="coerce").dt.floor("D")
        keep = avail_day.notna() & (avail_day <= target_day)
        sub = sub.loc[keep].copy()
        sub["avail_day"] = avail_day.loc[keep]
    else:
        return None
    if sub.empty:
        return None

    sub["log_fee"] = np.log1p(pd.to_numeric(sub[fee_col], errors="coerce").clip(lower=0.0))
    piv = (
        sub.groupby(["avail_day", "ticker"], as_index=False)["log_fee"]
        .mean()
        .pivot(index="avail_day", columns="ticker", values="log_fee")
        .sort_index()
    )
    if piv.empty:
        return None

    full_idx = pd.date_range(piv.index.min(), target_day, freq="D", tz="UTC")
    piv = piv.reindex(full_idx).ffill(limit=ffill_limit)
    mu = piv.rolling(window=borrow_window, min_periods=borrow_min_periods).mean()
    sd = piv.rolling(window=borrow_window, min_periods=borrow_min_periods).std(ddof=1).replace(0.0, np.nan)
    z = ((piv - mu) / sd).clip(-4.0, 4.0)

    if target_day not in z.index:
        return None
    last_z = z.loc[target_day]
    if int(last_z.notna().sum()) < int(min_proxy_tickers):
        return None
    macro_sig = float(last_z.median(skipna=True))
    if not math.isfinite(macro_sig):
        return None
    if abs(macro_sig) < float(deadband):
        return {}
    direction = 1.0 if macro_sig >= float(deadband) else -1.0

    pdf = perp_daily.copy()
    pdf["day"] = pd.to_datetime(pdf["day"], utc=True, errors="coerce").dt.floor("D")
    pdf = pdf.dropna(subset=["day"])
    pdf = pdf[pdf["day"] < as_of_day]
    if pdf.empty:
        return None
    close = pdf.pivot_table(index="day", columns="coin", values="close", aggfunc="last").sort_index().astype(float)
    qvol = (
        pdf.pivot_table(index="day", columns="coin", values="quote_vol", aggfunc="last").reindex_like(close).astype(float)
        if "quote_vol" in pdf.columns
        else None
    )
    if "BTC" not in close.columns or len(close) < int(beta_min_periods) + 1:
        return None

    ret = close.pct_change(fill_method=None)
    btc_r = ret["BTC"]
    btc_var = btc_r.rolling(window=beta_window, min_periods=beta_min_periods).var(ddof=1).replace(0.0, np.nan)
    bv_last = btc_var.iloc[-1]
    if not np.isfinite(bv_last):
        return None

    coins: list[str] = []
    sigs: list[float] = []
    for coin in sorted(str(c) for c in close.columns):
        px = float(close[coin].iloc[-1]) if pd.notna(close[coin].iloc[-1]) else 0.0
        if px <= 0.0:
            continue
        if qvol is not None:
            qv = float(qvol[coin].iloc[-1]) if pd.notna(qvol[coin].iloc[-1]) else 0.0
            if qv < float(min_perp_quote_vol):
                continue
        cov_last = ret[coin].rolling(window=beta_window, min_periods=beta_min_periods).cov(btc_r).iloc[-1]
        if not np.isfinite(cov_last):
            continue
        beta = float(np.clip(cov_last / bv_last, -1.0, 4.0))
        coins.append(coin)
        sigs.append(direction * beta)

    if len(coins) < int(min_coins):
        return None

    arr = np.asarray(sigs, dtype=float)
    w_vec = _clip_neutral_weights(
        arr - float(np.mean(arr)),
        gross_target=float(gross_target),
        max_weight=float(max_weight),
    )
    return {c: round(float(val), 6) for c, val in zip(coins, w_vec, strict=True) if abs(val) > 1e-5}


def compute_mv_carry_48h_weights(
    venue_daily: pd.DataFrame,
    perp_daily: pd.DataFrame,
    hl_funding_hourly: pd.DataFrame,
    *,
    as_of_utc: pd.Timestamp,
    venues: Sequence[str] = ("coinbase", "kraken", "upbit", "bitfinex"),
    min_coins: int = 6,
    gross_target: float = 1.0,
    max_weight: float = 0.15,
    mv_window: int = 30,
    mv_min_periods: int = 10,
    min_perp_quote_vol: float = 2_000_000.0,
) -> dict[str, float] | None:
    """Champion #6 (cleaned S1): Multi-venue spot volume surge + negative 24h HL funding carry.

    Drops the unprofitable ``TBR_div24h`` leg from ``s1_1d_comp_eq_r48h`` and renormalizes
    the remaining ``0.40 : 0.20`` weights to ``2/3 : 1/3``.
    """
    if venue_daily.empty or perp_daily.empty or hl_funding_hourly.empty:
        return None
    if not {"day", "coin", "close", "quote_vol"}.issubset(perp_daily.columns):
        return None
    if not {"day", "venue", "coin", "quote_vol"}.issubset(venue_daily.columns):
        return None
    if not {"hour_utc", "coin", "funding_rate"}.issubset(hl_funding_hourly.columns):
        return None

    as_of = _to_utc_ts(as_of_utc)
    cutoff_day = as_of.floor("D")
    cutoff_hour = as_of.floor("h")

    pdf = perp_daily.copy()
    pdf["day"] = pd.to_datetime(pdf["day"], utc=True, errors="coerce").dt.floor("D")
    pdf = pdf.dropna(subset=["day"])
    pdf = pdf[pdf["day"] < cutoff_day]
    if pdf.empty:
        return None

    close = pdf.pivot_table(index="day", columns="coin", values="close", aggfunc="last").sort_index().astype(float)
    qvol = pdf.pivot_table(index="day", columns="coin", values="quote_vol", aggfunc="last").reindex_like(close).astype(float)
    all_days = close.index
    all_coins = sorted(str(c) for c in close.columns)
    close = close.reindex(index=all_days, columns=all_coins)
    qvol = qvol.reindex(index=all_days, columns=all_coins)
    if len(all_days) < max(int(mv_min_periods) + 1, 16) or "BTC" not in close.columns:
        return None

    sv = venue_daily.copy()
    sv["day"] = pd.to_datetime(sv["day"], utc=True, errors="coerce").dt.floor("D")
    sv = sv.dropna(subset=["day"])
    sv = sv[sv["day"] < cutoff_day]
    if sv.empty:
        return None

    venue_rows: list[np.ndarray] = []
    for v in venues:
        sub = sv[sv["venue"] == v]
        if sub.empty:
            continue
        qv = (
            sub.pivot_table(index="day", columns="coin", values="quote_vol", aggfunc="last")
            .reindex(index=all_days, columns=all_coins)
            .astype(float)
        )
        min_q = 1e7 if v == "upbit" else 1e4
        qv = qv.where(qv >= min_q)
        log_qv = pd.DataFrame(np.log1p(qv.clip(lower=0.0)), index=all_days, columns=all_coins, dtype=float)
        mu = log_qv.rolling(window=mv_window, min_periods=mv_min_periods).mean()
        sd = log_qv.rolling(window=mv_window, min_periods=mv_min_periods).std(ddof=1).replace(0.0, np.nan)
        z_v = ((log_qv - mu) / sd).clip(-4.0, 4.0)
        venue_rows.append(z_v.iloc[-1].to_numpy(dtype=float))
    if not venue_rows:
        return None

    with np.errstate(invalid="ignore"):
        mv_last = np.nanmean(np.stack(venue_rows, axis=0), axis=0)
    mv_by_coin = {c: float(val) for c, val in zip(all_coins, mv_last, strict=True)}

    hf = hl_funding_hourly.copy()
    hf["hour_utc"] = pd.to_datetime(hf["hour_utc"], utc=True, errors="coerce").dt.floor("h")
    hf = hf.dropna(subset=["hour_utc"])
    hf = hf[(hf["hour_utc"] < cutoff_hour) & (hf["hour_utc"] >= cutoff_hour - pd.Timedelta(hours=24))]
    if hf.empty:
        return None
    f_stats = hf.groupby("coin")["funding_rate"].agg(count="count", mean="mean")
    f_stats = f_stats[f_stats["count"] >= 6]
    if len(f_stats) < int(min_coins):
        return None

    r1d = close.pct_change(fill_method=None)
    btc_r = r1d["BTC"]
    btc_var = btc_r.rolling(28, min_periods=14).var().replace(0.0, np.nan)
    bv_last = btc_var.iloc[-1]
    if not np.isfinite(bv_last):
        return None

    coins: list[str] = []
    mv_vals: list[float] = []
    nfund_vals: list[float] = []
    betas: list[float] = []
    for coin in sorted(str(c) for c in f_stats.index):
        if coin not in close.columns:
            continue
        px = float(close[coin].iloc[-1]) if pd.notna(close[coin].iloc[-1]) else 0.0
        qv_p = float(qvol[coin].iloc[-1]) if pd.notna(qvol[coin].iloc[-1]) else 0.0
        mv_val = mv_by_coin.get(coin, float("nan"))
        if px <= 0.0 or qv_p < float(min_perp_quote_vol) or not math.isfinite(mv_val):
            continue
        cov_last = r1d[coin].rolling(28, min_periods=14).cov(btc_r).iloc[-1]
        if not np.isfinite(cov_last):
            continue
        coins.append(coin)
        mv_vals.append(mv_val)
        nfund_vals.append(-float(f_stats.loc[coin, "mean"]))
        betas.append(float(cov_last / bv_last))

    if len(coins) < int(min_coins):
        return None

    z_mv = _cs_z_array(np.asarray(mv_vals, dtype=float))
    z_nfund = _cs_z_array(np.asarray(nfund_vals, dtype=float))
    raw = (2.0 / 3.0) * z_mv + (1.0 / 3.0) * z_nfund
    return _ols_beta_neutral_weights(
        coins,
        raw,
        np.asarray(betas, dtype=float),
        gross_target=float(gross_target),
        max_weight=float(max_weight),
    )
