"""Strictly causal pure-NumPy/Pandas/SciPy signal kernels for Super-Alpha 2.0.

All 14 kernels run with zero ML framework dependencies (no torch/mlx/lightgbm/xgboost),
zero wall-clock reads, strict ``day < cutoff_day`` causality (``shift(1)``), and exclude
``CL=F``, ``CL``, ``GOLD``, ``SNDK``, ``PAXG``, and ``earnings_estimates``.

Return contract matches ``goal100_signals.py``:
- ``None``: required feed/history missing -> skip rebalance.
- ``{}``: valid explicit flat target.
- ``dict[str, float]``: bounded target weights keyed by ``<COIN>``, ``yf:<T>``, or ``xyz:<T>``.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from hl_quant.alpha.forward_paper.goal100_catalog import Goal100Spec, load_goal100_catalog, resolve_universe
from hl_quant.alpha.forward_paper.goal100_signals import (
    _beta_neutralize,
    _clip_scale_weights,
    _cs_z_series,
    _to_utc_ts,
    _traded_days,
)
from hl_quant.alpha.forward_paper.super_alpha_catalog import load_super_alpha_catalog
from hl_quant.alpha.forward_paper.venues import MarketSnapshot

_EXCLUDED_EQ = frozenset({"CL", "CL=F", "GOLD", "SNDK"})
_EXCLUDED_COINS = frozenset({"PAXG"})


def _hl_panel(snapshot: MarketSnapshot, col: str, cutoff_day: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for df in (snapshot.hl_ext_daily, snapshot.perp_daily):  # the bars downloaded on this tick win over the cache
        if df is not None and not df.empty and {"day", "coin", col}.issubset(df.columns):
            frames.append(df[["day", "coin", col]])
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    raw["day"] = pd.to_datetime(raw["day"], utc=True).dt.floor("D")
    raw = raw[(raw["day"] < cutoff_day) & (~raw["coin"].isin(_EXCLUDED_COINS))]
    if raw.empty:
        return pd.DataFrame()
    raw = raw.drop_duplicates(subset=["day", "coin"], keep="last")
    return raw.pivot(index="day", columns="coin", values=col).sort_index()


def _yf_close(snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> pd.DataFrame:
    df = snapshot.yf_daily
    if df is None or df.empty or not {"day", "ticker", "close"}.issubset(df.columns):
        return pd.DataFrame()
    sub = df[["day", "ticker", "close"]].copy()
    sub["day"] = pd.to_datetime(sub["day"], utc=True).dt.floor("D")
    sub = sub[(sub["day"] < cutoff_day) & (~sub["ticker"].isin(_EXCLUDED_EQ))]
    if sub.empty:
        return pd.DataFrame()
    sub = sub.drop_duplicates(subset=["day", "ticker"], keep="last")
    return _traded_days(sub.pivot(index="day", columns="ticker", values="close").sort_index())


def _btc_betas(close: pd.DataFrame, window: int = 30) -> pd.Series:
    if "BTC" not in close.columns or len(close) < max(12, window // 2):
        return pd.Series(1.0, index=close.columns, dtype=float)
    rets = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).tail(window)
    var_b = float(rets["BTC"].var(ddof=1))
    if not math.isfinite(var_b) or var_b < 1e-12:
        return pd.Series(1.0, index=close.columns, dtype=float)
    cov = rets.apply(lambda s: float(s.cov(rets["BTC"])) if s.notna().sum() >= 10 else np.nan)
    return (cov / var_b).clip(-1.0, 4.0).fillna(1.0)


def _rank_norm(s: pd.Series) -> pd.Series:
    clean = pd.to_numeric(s, errors="coerce").dropna()
    if len(clean) < 4:
        return pd.Series(dtype=float)
    return clean.rank(pct=True) - 0.5


def _ols_orth_series(y: pd.Series, *controls: pd.Series) -> pd.Series:
    cols: dict[str, pd.Series] = {"y": y}
    for i, c in enumerate(controls):
        cols[f"x{i}"] = c
    df = pd.DataFrame(cols).dropna()
    if len(df) < 6:
        return y
    yv = df["y"].to_numpy(dtype=float)
    x_mat = np.column_stack([np.ones(len(df))] + [df[f"x{i}"].to_numpy(dtype=float) for i in range(len(controls))])
    coef, *_ = np.linalg.lstsq(x_mat, yv, rcond=None)
    resid = yv - x_mat @ coef
    return pd.Series(resid, index=df.index, dtype=float)


def _ticker_key(tk: str, snapshot: MarketSnapshot) -> str:
    xk = f"xyz:{tk}"
    if xk in snapshot.hip3_marks:
        return xk
    yk = f"yf:{tk}"
    if yk in snapshot.yf_marks:
        return yk
    return xk


def _sa2_unified_carry(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WB_01: delta-neutral positive persistent funding-carry (short perp + paired long spot hedge)."""
    fr = snapshot.cex_funding_8h
    if fr is None or fr.empty or not {"time_utc", "coin", "funding_rate"}.issubset(fr.columns):
        return None
    df = fr[["time_utc", "coin", "funding_rate"]].copy()
    df["day"] = pd.to_datetime(df["time_utc"], utc=True).dt.floor("D")
    df = df[(df["day"] < cutoff_day) & (~df["coin"].isin(_EXCLUDED_COINS))]
    if df.empty:
        return None
    daily = df.groupby(["day", "coin"])["funding_rate"].sum().unstack("coin").sort_index()
    if len(daily) < 2:
        return None
    ema_s = daily.ewm(span=21, min_periods=1).mean().iloc[-1]
    pos_frac = (daily.tail(30) > 0.0).mean()
    # Select coins with positive persistent carry; short perp paired with equal long spot leg.
    score = (ema_s * pos_frac).where((ema_s > 0.00005) & (pos_frac >= 0.55)).dropna()
    if score.empty:
        return {}
    inv_vol = 1.0 / (daily.tail(30)[score.index].std(ddof=1).fillna(1e-4).clip(lower=1e-5))
    raw = {str(c): -float(v) for c, v in (score * inv_vol).items() if str(c) in snapshot.hl_all_marks or str(c) in snapshot.marks}
    perp_w = _clip_scale_weights(
        raw,
        gross_target=0.5 * float(spec.params.get("gross", 1.0)),
        max_weight=float(spec.params.get("max_w", 0.12)),
    )
    if not perp_w:
        return {}
    hedged: dict[str, float] = {}
    for coin, w in perp_w.items():
        hedged[coin] = w
        hedged[f"spot:{coin}"] = round(-w, 6)
    return hedged


def _sa2_xv_fund_hyst(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WA_02: HL minus CEX daily funding spread with persistent hysteresis gate."""
    hl_fr = snapshot.hl_funding_hourly
    cex_fr = snapshot.cex_funding_8h
    if hl_fr.empty or cex_fr.empty:
        return None
    h = hl_fr.copy()
    h["day"] = pd.to_datetime(h["hour_utc"], utc=True).dt.floor("D")
    h = h[(h["day"] < cutoff_day) & (~h["coin"].isin(_EXCLUDED_COINS))]
    c = cex_fr.copy()
    c["day"] = pd.to_datetime(c["time_utc"], utc=True).dt.floor("D")
    c = c[(c["day"] < cutoff_day) & (~c["coin"].isin(_EXCLUDED_COINS))]
    if h.empty or c.empty:
        return None
    hd = h.groupby(["day", "coin"])["funding_rate"].sum().unstack("coin").sort_index()
    cd = c.groupby(["day", "coin"])["funding_rate"].sum().unstack("coin").sort_index()
    common = sorted((set(hd.columns) & set(cd.columns)) - _EXCLUDED_COINS)
    if len(common) < 5 or len(hd) < 2 or len(cd) < 2:
        return None
    spread = (hd[common] - cd[common]).ewm(span=14, min_periods=1).mean().iloc[-1].dropna()
    gated = spread[spread.abs() >= 0.0001]
    if gated.empty:
        return {}
    raw = {str(k): -float(v) for k, v in gated.items() if str(k) in snapshot.hl_all_marks or str(k) in snapshot.marks}
    return _clip_scale_weights(raw, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.14)), demean=True)


def _sa2_uw_table_clean(uw_tables: Mapping[str, pd.DataFrame], name: str, cutoff_day: pd.Timestamp) -> pd.DataFrame:
    df = uw_tables.get(name)
    if df is None or df.empty or "ticker" not in df.columns:
        return pd.DataFrame()
    dcol = "available_at" if "available_at" in df.columns else ("date" if "date" in df.columns else None)
    if dcol is None:
        return pd.DataFrame()
    out = df.copy()
    out["_dt"] = pd.to_datetime(out[dcol], utc=True, errors="coerce").dt.floor("D")
    out = out[out["_dt"].notna() & (out["_dt"] < cutoff_day) & (~out["ticker"].isin(_EXCLUDED_EQ))]
    return out


def _uw_greek_series(gk: pd.DataFrame, net_col: str, call_col: str, put_col: str) -> pd.Series | None:
    if {call_col, put_col}.issubset(gk.columns):
        c_s = pd.to_numeric(gk[call_col], errors="coerce")
        p_s = pd.to_numeric(gk[put_col], errors="coerce")
        return pd.concat([c_s, p_s], axis=1).sum(axis=1, min_count=1)
    if net_col in gk.columns:
        return pd.to_numeric(gk[net_col], errors="coerce")
    return None


def _sa2_uw_mp4_ortho(spec: Goal100Spec, snapshot: MarketSnapshot, uw_tables: Mapping[str, pd.DataFrame], cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WB_05: +corr(dp_flow, ret), -corr(dp_bid, next_ret), charm-vanna co-move, borrow depletion."""
    yf_c = _yf_close(snapshot, cutoff_day)
    dp = _sa2_uw_table_clean(uw_tables, "darkpool", cutoff_day)
    gk = _sa2_uw_table_clean(uw_tables, "greek_exposure", cutoff_day)
    br = _sa2_uw_table_clean(uw_tables, "borrow", cutoff_day)
    if yf_c.empty or (dp.empty and gk.empty and br.empty):
        return None
    rets = yf_c.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).tail(60)
    pillars: list[pd.Series] = []
    if not dp.empty:
        dp_work = dp.copy()
        p1_col: str | None = None
        if "mid_share" in dp_work.columns:
            p1_col = "mid_share"
        elif {"net_ask_bid_premium", "total_premium"}.issubset(dp_work.columns):
            nab = pd.to_numeric(dp_work["net_ask_bid_premium"], errors="coerce")
            tot = pd.to_numeric(dp_work["total_premium"], errors="coerce").replace(0.0, np.nan)
            dp_work["_dp_imbal"] = (nab / tot).clip(-1.0, 1.0)
            p1_col = "_dp_imbal"
        elif "ask_share" in dp_work.columns:
            p1_col = "ask_share"
        if p1_col is not None:
            mpiv = dp_work.pivot_table(index="_dt", columns="ticker", values=p1_col, aggfunc="last").sort_index().tail(60)
            idx = mpiv.index.intersection(rets.index)
            if len(idx) >= 20:
                cols = [t for t in mpiv.columns if t in rets.columns and t not in _EXCLUDED_EQ]
                c_mid = pd.Series({t: mpiv.loc[idx, t].corr(rets.loc[idx, t]) for t in cols}).dropna()
                if len(c_mid) >= 5:
                    pillars.append(_rank_norm(c_mid))

        p2_col: str | None = None
        if "bid_share" in dp_work.columns:
            p2_col = "bid_share"
        elif "ask_share" in dp_work.columns:
            dp_work["_bid_proxy"] = 1.0 - pd.to_numeric(dp_work["ask_share"], errors="coerce")
            p2_col = "_bid_proxy"
        if p2_col is not None:
            bpiv = dp_work.pivot_table(index="_dt", columns="ticker", values=p2_col, aggfunc="last").sort_index().tail(60)
            idx_b = bpiv.index.intersection(rets.index)
            if len(idx_b) >= 20:
                nret = rets.shift(-1)
                cols_b = [t for t in bpiv.columns if t in nret.columns and t not in _EXCLUDED_EQ]
                c_bid = pd.Series({t: -bpiv.loc[idx_b, t].corr(nret.loc[idx_b, t]) for t in cols_b}).dropna()
                if len(c_bid) >= 5:
                    pillars.append(_rank_norm(c_bid))
    if not gk.empty:
        ch_s = _uw_greek_series(gk, "charm", "call_charm", "put_charm")
        va_s = _uw_greek_series(gk, "vanna", "call_vanna", "put_vanna")
        if ch_s is not None and va_s is not None:
            gk_work = gk.copy()
            gk_work["_charm"] = ch_s
            gk_work["_vanna"] = va_s
            ch = gk_work.pivot_table(index="_dt", columns="ticker", values="_charm", aggfunc="last").sort_index().tail(60)
            va = gk_work.pivot_table(index="_dt", columns="ticker", values="_vanna", aggfunc="last").sort_index().tail(60)
            idx_g = ch.index.intersection(va.index).intersection(rets.index)
            if len(idx_g) >= 20:
                cols_g = [t for t in ch.columns if t in va.columns and t in rets.columns and t not in _EXCLUDED_EQ]
                cv = pd.Series({t: (ch.loc[idx_g, t].corr(rets.loc[idx_g, t]) or 0.0) - (va.loc[idx_g, t].corr(rets.loc[idx_g, t]) or 0.0) for t in cols_g}).dropna()
                if len(cv) >= 5:
                    pillars.append(_rank_norm(cv))
    if not br.empty:
        avail_col = "short_shares_available_last" if "short_shares_available_last" in br.columns else ("available" if "available" in br.columns else None)
        if avail_col is not None:
            bp = br.pivot_table(index="_dt", columns="ticker", values=avail_col, aggfunc="last").sort_index().tail(60)
            depl = -bp.pct_change(fill_method=None)
            idx_r = depl.index.intersection(rets.index)
            if len(idx_r) >= 20:
                cols_r = [t for t in depl.columns if t in rets.columns and t not in _EXCLUDED_EQ]
                cb = pd.Series({t: depl.loc[idx_r, t].corr(rets.loc[idx_r, t]) for t in cols_r}).dropna()
                if len(cb) >= 5:
                    pillars.append(_rank_norm(cb))
    if not pillars:
        return None
    comb = pd.concat(pillars, axis=1).mean(axis=1).dropna()
    z = _cs_z_series(comb)
    if z.empty:
        return {}
    raw = {_ticker_key(str(t), snapshot): float(v) for t, v in z.items() if _ticker_key(str(t), snapshot) in snapshot.hip3_marks or _ticker_key(str(t), snapshot) in snapshot.yf_marks}
    return _clip_scale_weights(raw, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.08)), demean=True)


def _sa2_uw_mp6_lowto(spec: Goal100Spec, snapshot: MarketSnapshot, uw_tables: Mapping[str, pd.DataFrame], cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WA_06: Rank-normalized low-turnover UW multi-pillar equity composite."""
    dp = _sa2_uw_table_clean(uw_tables, "darkpool", cutoff_day)
    gk = _sa2_uw_table_clean(uw_tables, "greek_exposure", cutoff_day)
    br = _sa2_uw_table_clean(uw_tables, "borrow", cutoff_day)
    ov = _sa2_uw_table_clean(uw_tables, "options_volume", cutoff_day)
    pillars: list[pd.Series] = []
    if not dp.empty and "ask_share" in dp.columns:
        piv = dp.pivot_table(index="_dt", columns="ticker", values="ask_share", aggfunc="last").sort_index().tail(20)
        if len(piv) >= 5:
            pillars.append(_rank_norm(piv.mean()))
    if not gk.empty:
        va_s = _uw_greek_series(gk, "vanna", "call_vanna", "put_vanna")
        if va_s is not None:
            gk_work = gk.copy()
            gk_work["_vanna"] = va_s
            piv = gk_work.pivot_table(index="_dt", columns="ticker", values="_vanna", aggfunc="last").sort_index().tail(20)
            if len(piv) >= 5:
                pillars.append(_rank_norm(piv.mean()))
    if not br.empty:
        fee_col = next((c for c in ("fee_rate_mean", "fee_rate_last", "fee_rate") if c in br.columns), None)
        if fee_col is not None:
            piv = br.pivot_table(index="_dt", columns="ticker", values=fee_col, aggfunc="last").sort_index().tail(20)
            if len(piv) >= 5:
                pillars.append(_rank_norm(-piv.mean()))
    if not ov.empty and {"bullish_premium", "bearish_premium"}.issubset(ov.columns):
        tmp = ov.copy()
        bp = pd.to_numeric(tmp["bullish_premium"], errors="coerce").fillna(0.0)
        brp = pd.to_numeric(tmp["bearish_premium"], errors="coerce").fillna(0.0)
        tmp["bb"] = (bp - brp) / (bp + brp + 1e3)
        piv = tmp.pivot_table(index="_dt", columns="ticker", values="bb", aggfunc="last").sort_index().tail(20)
        if len(piv) >= 5:
            pillars.append(_rank_norm(piv.mean()))
    if not pillars:
        return None
    comb = pd.concat(pillars, axis=1).mean(axis=1).dropna()
    z = _cs_z_series(comb)
    if z.empty:
        return {}
    raw = {_ticker_key(str(t), snapshot): float(v) for t, v in z.items() if _ticker_key(str(t), snapshot) in snapshot.hip3_marks or _ticker_key(str(t), snapshot) in snapshot.yf_marks}
    return _clip_scale_weights(raw, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.08)), demean=True)


def _sa2_4h_semivar_ob7(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WB_06: 4H upside-minus-downside semivariance asymmetry orthogonalized vs 7d mom & funding."""
    h4 = snapshot.hl_perp_4h
    if h4 is None or h4.empty or not {"bar_utc", "coin", "close"}.issubset(h4.columns):
        return None
    df = h4[["bar_utc", "coin", "close"]].copy()
    df["bar_utc"] = pd.to_datetime(df["bar_utc"], utc=True)
    df = df[(df["bar_utc"] < cutoff_day) & (~df["coin"].isin(_EXCLUDED_COINS))]
    if df.empty:
        return None
    piv = df.drop_duplicates(subset=["bar_utc", "coin"], keep="last").pivot(index="bar_utc", columns="coin", values="close").sort_index()
    lb = int(spec.params.get("lookback_bars", 48))
    if len(piv) < max(30, lb // 2):
        return None
    rets = piv.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).tail(lb)
    up_sv = (rets.clip(lower=0.0) ** 2).mean()
    dn_sv = (rets.clip(upper=0.0) ** 2).mean()
    sv_asym = (up_sv - dn_sv) / (up_sv + dn_sv + 1e-10)
    mom7 = (piv.iloc[-1] / piv.iloc[max(0, len(piv) - 43)] - 1.0).replace([np.inf, -np.inf], np.nan)
    fr_lvl = pd.Series(0.0, index=sv_asym.index, dtype=float)
    hf = snapshot.hl_funding_hourly
    if hf is not None and not hf.empty and {"hour_utc", "coin", "funding_rate"}.issubset(hf.columns):
        hc = hf[["hour_utc", "coin", "funding_rate"]].copy()
        hc["hour_utc"] = pd.to_datetime(hc["hour_utc"], utc=True, errors="coerce")
        hc = hc[hc["hour_utc"].notna() & (hc["hour_utc"] < cutoff_day) & (hc["hour_utc"] >= cutoff_day - pd.Timedelta(days=14))]
        if not hc.empty:
            fr_lvl = hc.groupby("coin")["funding_rate"].mean().reindex(sv_asym.index).fillna(0.0)
    sig = _ols_orth_series(sv_asym, mom7, fr_lvl)
    z = _cs_z_series(sig)
    if z.empty:
        return {}
    close_d = _hl_panel(snapshot, "close", cutoff_day)
    if not close_d.empty:
        z = _beta_neutralize(z, _btc_betas(close_d, 30))
    raw = {str(k): float(v) for k, v in z.items() if str(k) in snapshot.hl_all_marks or str(k) in snapshot.marks}
    return _clip_scale_weights(raw, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.12)), demean=True)


def _sa2_ats_breakout_db(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WA_01: HL-65 ATS breakout upgrade with deadband-friendly smoothed ranking."""
    close = _hl_panel(snapshot, "close", cutoff_day)
    qvol = _hl_panel(snapshot, "quote_vol", cutoff_day)
    trades = _hl_panel(snapshot, "num_trades", cutoff_day)
    if close.empty or qvol.empty or trades.empty or len(close) < 25:
        return None
    g_u, _ = load_goal100_catalog()
    univ = [c for c in resolve_universe(g_u, str(spec.params.get("universe", "hl_65"))) if c in close.columns and c in qvol.columns and c in trades.columns]
    if len(univ) < 8:
        return None
    w = int(spec.params.get("window", 14))
    ats = (qvol[univ] / trades[univ].replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    ats_z = (ats.iloc[-1] - ats.tail(30).mean()) / ats.tail(30).std(ddof=1).replace(0.0, np.nan)
    hi = close[univ].tail(w).max()
    lo = close[univ].tail(w).min()
    pos_rng = ((close[univ].iloc[-1] - lo) / (hi - lo).replace(0.0, np.nan)) - 0.5
    sig = _cs_z_series((ats_z.fillna(0.0) * 0.5 + pos_rng.fillna(0.0) * 0.5))
    if sig.empty:
        return {}
    sig = _beta_neutralize(sig, _btc_betas(close[univ], 30))
    raw = {str(k): float(v) for k, v in sig.items() if str(k) in snapshot.hl_all_marks or str(k) in snapshot.marks}
    return _clip_scale_weights(raw, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.10)), demean=True)


def _sa2_crypto_5p_7y(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WB_03: Low-TO multi-pillar crypto pod (range-expansion x flow + wick snapback + funding decel)."""
    close = _hl_panel(snapshot, "close", cutoff_day)
    high = _hl_panel(snapshot, "high", cutoff_day)
    low = _hl_panel(snapshot, "low", cutoff_day)
    qvol = _hl_panel(snapshot, "quote_vol", cutoff_day)
    if close.empty or high.empty or low.empty or len(close) < 40:
        return None
    cols = [c for c in close.columns if c in high.columns and c in low.columns and c not in _EXCLUDED_COINS]
    if len(cols) < 10:
        return None
    rng = ((high[cols] - low[cols]) / close[cols].replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    rng_exp = rng.ewm(span=10, min_periods=5).mean().iloc[-1] / rng.ewm(span=40, min_periods=10).mean().iloc[-1].replace(0.0, np.nan)
    body_lo = close[cols].where(close[cols] <= close[cols].shift(1), close[cols].shift(1))
    dn_wick = ((body_lo - low[cols]) / (high[cols] - low[cols]).replace(0.0, np.nan)).clip(0.0, 1.0)
    wick_sig = dn_wick.tail(5).mean()
    mom_mid = close[cols].pct_change(21, fill_method=None).iloc[-1]
    pillars = [_rank_norm(rng_exp * np.sign(mom_mid.fillna(0.0))), _rank_norm(wick_sig)]
    if not qvol.empty:
        qcols = [c for c in cols if c in qvol.columns]
        if len(qcols) >= 10:
            v_ratio = (qvol[qcols].tail(7).mean() / qvol[qcols].tail(30).mean().replace(0.0, np.nan))
            pillars.append(_rank_norm(v_ratio * np.sign(close[qcols].pct_change(7, fill_method=None).iloc[-1].fillna(0.0))))
    fr = snapshot.cex_funding_8h
    if fr is not None and not fr.empty:
        fd = fr.copy()
        fd["day"] = pd.to_datetime(fd["time_utc"], utc=True).dt.floor("D")
        fd = fd[fd["day"] < cutoff_day].groupby(["day", "coin"])["funding_rate"].sum().unstack("coin").sort_index()
        if len(fd) >= 21:
            decel = -(fd.ewm(span=5, min_periods=2).mean().iloc[-1] - fd.ewm(span=21, min_periods=7).mean().iloc[-1])
            pillars.append(_rank_norm(decel))
    comb = pd.concat(pillars, axis=1).mean(axis=1).dropna()
    z = _cs_z_series(comb)
    if z.empty:
        return {}
    z = _beta_neutralize(z, _btc_betas(close[cols], 30))
    raw = {str(k): float(v) for k, v in z.items() if str(k) in snapshot.hl_all_marks or str(k) in snapshot.marks}
    return _clip_scale_weights(raw, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.08)), demean=True)


def _sa2_spot_perp_3p(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WA_04: Cross-venue spot-perp share rotation & big-ticket fade proxy."""
    vd = snapshot.venue_daily
    qvol = _hl_panel(snapshot, "quote_vol", cutoff_day)
    close = _hl_panel(snapshot, "close", cutoff_day)
    if vd is None or vd.empty or qvol.empty or close.empty:
        return None
    v = vd.copy()
    v["day"] = pd.to_datetime(v["day"], utc=True).dt.floor("D")
    v = v[(v["day"] < cutoff_day) & (~v["coin"].isin(_EXCLUDED_COINS))]
    if v.empty:
        return None
    # Normalize Upbit KRW quote volume passively via within-venue z-score
    v_sum = v.groupby(["day", "venue", "coin"])["quote_vol"].sum().reset_index()
    parts: list[pd.Series] = []
    for vn in ("coinbase", "kraken", "bitfinex"):
        sub = v_sum[v_sum["venue"] == vn]
        if sub.empty:
            continue
        piv = sub.pivot(index="day", columns="coin", values="quote_vol").sort_index()
        idx = piv.index.intersection(qvol.index)
        if len(idx) < 15:
            continue
        cols = [c for c in piv.columns if c in qvol.columns]
        ratio = (piv.loc[idx, cols] / qvol.loc[idx, cols].replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
        rz = (ratio.tail(3).mean() - ratio.tail(30).mean()) / ratio.tail(30).std(ddof=1).replace(0.0, np.nan)
        parts.append(_rank_norm(rz))
    if not parts:
        return None
    comb = pd.concat(parts, axis=1).mean(axis=1).dropna()
    z = _cs_z_series(comb)
    if z.empty:
        return {}
    z = _beta_neutralize(z, _btc_betas(close, 30))
    raw = {str(k): float(v) for k, v in z.items() if str(k) in snapshot.hl_all_marks or str(k) in snapshot.marks}
    return _clip_scale_weights(raw, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.12)), demean=True)


def _sa2_ward_cluster_rv(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WA_11: Causal 60d correlation Ward-clustering (K=6) inter+intra 21d RV momentum."""
    close = _hl_panel(snapshot, "close", cutoff_day)
    if close.empty or len(close) < 40:
        return None
    cols = [c for c in close.columns if close[c].notna().sum() >= 35 and c not in _EXCLUDED_COINS]
    if len(cols) < 12:
        return None
    rets = close[cols].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).tail(60).fillna(0.0)
    corr = rets.corr().fillna(0.0).clip(-1.0, 1.0).to_numpy(dtype=float, copy=True)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    k = min(int(spec.params.get("k_clusters", 6)), max(2, len(cols) // 3))
    labels = fcluster(linkage(squareform(dist, checks=False), method="ward"), t=k, criterion="maxclust")
    lb = min(int(spec.params.get("lookback", 21)), len(close) - 1)
    mom = (close[cols].iloc[-1] / close[cols].iloc[-1 - lb] - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    cl_s = pd.Series(labels, index=cols)
    cl_mean = mom.groupby(cl_s).transform("mean")
    inter_sig = cl_mean - float(cl_mean.mean())
    intra_sig = mom - cl_mean
    rv = rets.tail(30).std(ddof=1).replace(0.0, np.nan).fillna(rets.std(ddof=1).median() or 0.03)
    z_inter = _cs_z_series(inter_sig / rv)
    z_intra = _cs_z_series(intra_sig / rv)
    w_inter = float(spec.params.get("inter_weight", 0.5))
    w_intra = float(spec.params.get("intra_weight", 1.0 - w_inter))
    combined = (w_inter * z_inter.reindex(cols).fillna(0.0)) + (w_intra * z_intra.reindex(cols).fillna(0.0))
    sig = _cs_z_series(combined)
    if sig.empty:
        return {}
    sig = _beta_neutralize(sig, _btc_betas(close[cols], 30))
    raw = {str(k_c): float(v) for k_c, v in sig.items() if str(k_c) in snapshot.hl_all_marks or str(k_c) in snapshot.marks}
    return _clip_scale_weights(raw, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.08)), demean=True)


def _sa2_attn_rmom_4h(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WA_M4GPU_1: Pure-NumPy peer-attention stripped idiosyncratic residual momentum 4H."""
    h4 = snapshot.hl_perp_4h
    if h4 is None or h4.empty or not {"bar_utc", "coin", "close"}.issubset(h4.columns):
        return None
    df = h4[["bar_utc", "coin", "close"]].copy()
    df["bar_utc"] = pd.to_datetime(df["bar_utc"], utc=True)
    df = df[(df["bar_utc"] < cutoff_day) & (~df["coin"].isin(_EXCLUDED_COINS))]
    if df.empty:
        return None
    piv = df.drop_duplicates(subset=["bar_utc", "coin"], keep="last").pivot(index="bar_utc", columns="coin", values="close").sort_index()
    if len(piv) < 60:
        return None
    rets = piv.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).tail(84).fillna(0.0)
    cols = [c for c in rets.columns if rets[c].std(ddof=1) > 1e-6]
    if len(cols) < 8:
        return None
    r_mat = rets[cols].to_numpy(dtype=float)
    z_mat = (r_mat - r_mat.mean(axis=0, keepdims=True)) / (r_mat.std(axis=0, keepdims=True) + 1e-8)
    sim = (z_mat.T @ z_mat) / max(1.0, float(len(z_mat)))
    np.fill_diagonal(sim, -1e9)
    # Softmax peer-attention weights
    logits = np.clip(sim * 3.0, -20.0, 20.0)
    logits -= logits.max(axis=1, keepdims=True)
    attn = np.exp(logits)
    attn /= attn.sum(axis=1, keepdims=True) + 1e-12
    peer_r = r_mat @ attn.T
    resid = r_mat - peer_r
    rmom = resid[-30:].sum(axis=0) / (resid[-60:].std(axis=0) * math.sqrt(30.0) + 1e-6)
    raw14 = r_mat[-42:].sum(axis=0)
    sig = _ols_orth_series(pd.Series(rmom, index=cols), pd.Series(raw14, index=cols))
    z = _cs_z_series(sig)
    if z.empty:
        return {}
    raw = {str(k): float(v) for k, v in z.items() if str(k) in snapshot.hl_all_marks or str(k) in snapshot.marks}
    return _clip_scale_weights(raw, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.12)), demean=True)


def _sa2_liq_wick_48h(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WA_05: Liquidation cascade downside-wick absorption 48h hold."""
    close = _hl_panel(snapshot, "close", cutoff_day)
    high = _hl_panel(snapshot, "high", cutoff_day)
    low = _hl_panel(snapshot, "low", cutoff_day)
    qvol = _hl_panel(snapshot, "quote_vol", cutoff_day)
    if close.empty or high.empty or low.empty or qvol.empty or len(close) < 25:
        return None
    cols = [c for c in close.columns if c in high.columns and c in low.columns and c in qvol.columns and c not in _EXCLUDED_COINS]
    if len(cols) < 8:
        return None
    rng = (high[cols] - low[cols]).replace(0.0, np.nan)
    body_lo = close[cols].where(close[cols] <= close[cols].shift(1), close[cols].shift(1))
    lower_wick = (body_lo - low[cols]) / rng
    vol_surge = qvol[cols] / qvol[cols].rolling(20, min_periods=5).median().replace(0.0, np.nan)
    ev = ((lower_wick >= 0.45) & (vol_surge >= 1.8)).tail(2).any()
    if not ev.any():
        return {}
    score = (lower_wick.tail(2).max() * vol_surge.tail(2).max()).where(ev).dropna()
    raw = {str(k): float(v) for k, v in score.items() if str(k) in snapshot.hl_all_marks or str(k) in snapshot.marks}
    return _clip_scale_weights(raw, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.15)), demean=False)


def _sa2_macro_6p_9y(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WB_02: Self-financing 6-pillar cross-asset macro pod (ex CL=F, PAXG, USO)."""
    px = _yf_close(snapshot, cutoff_day)
    if px.empty or len(px) < 100:
        return None
    s_weights: dict[str, float] = {}

    def _add_pair(a: str, b: str, sign: float, w: float) -> None:
        if a in px.columns and b in px.columns:
            s_weights[f"yf:{a}"] = s_weights.get(f"yf:{a}", 0.0) + sign * w
            s_weights[f"yf:{b}"] = s_weights.get(f"yf:{b}", 0.0) - sign * w

    # S1: Monetary metals vs grains 126d momentum
    for m in ("GLD", "SLV"):
        for g in ("CORN", "SOYB", "WEAT"):
            if m in px.columns and g in px.columns:
                ratio = (px[m] / px[g]).dropna()
                if len(ratio) >= 127:
                    _add_pair(m, g, float(np.sign(ratio.iloc[-1] / ratio.iloc[-127] - 1.0)), 0.04)
    # S2: Credit convexity & inflation-duration 84d momentum
    for a, b in (("CWB", "SPY"), ("AMLP", "HYG"), ("LQD", "HYG"), ("EMB", "TLT"), ("DBA", "TLT"), ("DBC", "TLT")):
        if a in px.columns and b in px.columns:
            ratio = (px[a] / px[b]).dropna()
            if len(ratio) >= 85:
                _add_pair(a, b, float(np.sign(ratio.iloc[-1] / ratio.iloc[-85] - 1.0)), 0.04)
    # S3: Defensive bond-proxy sectors vs cyclicals 84d MR
    for d in ("XLU", "XLP"):
        for cy in ("XLF", "XLK", "XLY", "XLI", "XLB", "IWM", "KRE"):
            if d in px.columns and cy in px.columns:
                ratio = (px[d] / px[cy]).dropna()
                if len(ratio) >= 85:
                    z = float((ratio.iloc[-1] - ratio.tail(84).mean()) / (ratio.tail(84).std(ddof=1) or 1.0))
                    _add_pair(d, cy, -float(np.sign(z)), 0.015)
    # S4: Global country ETF 84d dollar-neutral MR
    cty = [t for t in ("EWJ", "EWG", "EWU", "EWC", "EWA", "EWY", "EWT", "EWZ", "EWW", "EEM", "VGK", "ASHR") if t in px.columns]
    if len(cty) >= 6:
        mr = -px[cty].pct_change(84, fill_method=None).iloc[-1]
        z = _cs_z_series(mr)
        for t, val in z.items():
            s_weights[f"yf:{t}"] = s_weights.get(f"yf:{t}", 0.0) + float(val) * 0.03
    if not s_weights:
        return None
    avail = {k: v for k, v in s_weights.items() if k in snapshot.yf_marks}
    return _clip_scale_weights(avail, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.12)), demean=True)


def _sa2_etf_4f_rmom_vix(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WB_04: Zero-survivorship industry ETF 4F-beta-neutral residual momentum + dVIX tilt."""
    px = _yf_close(snapshot, cutoff_day)
    if px.empty or len(px) < 150:
        return None
    factors = [f for f in ("SPY", "IEF", "UUP", "USO") if f in px.columns]
    if len(factors) < 3:
        return None
    _u, _ = load_super_alpha_catalog()
    univ = [t for t in _u.get("sa2_industry_etfs", ()) if t in px.columns and t not in factors]
    if len(univ) < 10:
        return None
    rets = px[univ + factors].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).tail(126).fillna(0.0)
    f_mat = np.column_stack([np.ones(len(rets))] + [rets[f].to_numpy(dtype=float) for f in factors])
    rmom: dict[str, float] = {}
    for t in univ:
        y = rets[t].to_numpy(dtype=float)
        coef, *_ = np.linalg.lstsq(f_mat, y, rcond=None)
        # Keep intercept (idiosyncratic alpha) + residual: strip ONLY factor-beta exposures!
        ex_factor = y - f_mat[:, 1:] @ coef[1:]
        sd = float(np.std(ex_factor, ddof=1))
        if sd > 1e-8:
            rmom[t] = float(np.sum(ex_factor) / (sd * math.sqrt(len(ex_factor))))
    rmom_s = _cs_z_series(pd.Series(rmom))
    if rmom_s.empty:
        return {}
    sig = rmom_s
    if "^VIX" in px.columns:
        vix_chg = px["^VIX"].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).tail(126)
        vix_b = pd.Series({t: rets[t].corr(vix_chg.reindex(rets.index).fillna(0.0)) for t in univ}).fillna(0.0)
        v_z = _cs_z_series(vix_b)
        if not v_z.empty:
            sig = _cs_z_series(0.8 * rmom_s + 0.2 * v_z.reindex(rmom_s.index).fillna(0.0))
    raw = {f"yf:{t}": float(v) for t, v in sig.items() if f"yf:{t}" in snapshot.yf_marks}
    return _clip_scale_weights(raw, gross_target=float(spec.params.get("gross", 1.0)), max_weight=float(spec.params.get("max_w", 0.10)), demean=True)


def _sa2_dvol_vrp_alts(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    """WA_08: Continuous z60(BTC_DVOL - RV21) BTC/ETH vs inv-vol alts spread."""
    dv = snapshot.deribit_dvol
    close = _hl_panel(snapshot, "close", cutoff_day)
    if dv is None or dv.empty or close.empty or "BTC" not in close.columns or "ETH" not in close.columns or len(close) < 40:
        return None
    btc_dv = dv[dv["currency"] == "BTC"].copy() if "currency" in dv.columns else dv.copy()
    if btc_dv.empty:
        return None
    btc_dv["day"] = pd.to_datetime(btc_dv["day"], utc=True).dt.floor("D")
    btc_dv = btc_dv[btc_dv["day"] < cutoff_day].drop_duplicates(subset=["day"], keep="last").set_index("day")["close"].sort_index()
    rv21 = close["BTC"].pct_change(fill_method=None).rolling(21, min_periods=10).std(ddof=1) * math.sqrt(365.0) * 100.0
    vrp = (btc_dv - rv21.reindex(btc_dv.index)).dropna()
    if len(vrp) < 25:
        return None
    z60 = float((vrp.iloc[-1] - vrp.tail(60).mean()) / (vrp.tail(60).std(ddof=1) or 1.0))
    scale = float(np.clip(z60 / 1.5, -1.0, 1.0))
    if abs(scale) < 1e-6:
        return {}
    cand_alts = [c for c in close.columns if c not in ("BTC", "ETH") and c not in _EXCLUDED_COINS and (c in snapshot.hl_all_marks or c in snapshot.marks)]
    qvol = _hl_panel(snapshot, "quote_vol", cutoff_day)
    if not qvol.empty:
        liq = qvol.tail(30).mean().reindex(cand_alts).fillna(0.0)
        alts = [str(c) for c in liq.sort_values(ascending=False).index[:18]]
    else:
        alts = cand_alts[:18]
    if len(alts) < 4:
        return None
    iv = 1.0 / close[alts].pct_change(fill_method=None).tail(30).std(ddof=1).replace(0.0, np.nan).dropna()
    if iv.empty:
        return {}
    iv = iv / float(iv.sum())
    raw: dict[str, float] = {"BTC": 0.25 * scale, "ETH": 0.25 * scale}
    for c, w in iv.items():
        raw[str(c)] = -0.5 * scale * float(w)
    gross_eff = float(spec.params.get("gross", 1.0)) * float(abs(scale))
    return _clip_scale_weights(raw, gross_target=gross_eff, max_weight=float(spec.params.get("max_w", 0.25)), demean=False)


def compute_super_alpha_target_weights(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    regime_df: pd.DataFrame,
    uw_tables: Mapping[str, pd.DataFrame],
    *,
    as_of_utc: pd.Timestamp,
) -> dict[str, float] | None:
    """Compute strictly causal pure-NumPy target weights for one Super-Alpha 2.0 strategy."""
    del regime_df  # All SA2 specs are ALL-phase or self-gated via VIX/DVOL inside kernels
    cutoff_day = _to_utc_ts(as_of_utc).floor("D")
    k = spec.kernel
    if k == "sa2_unified_carry":
        return _sa2_unified_carry(spec, snapshot, cutoff_day)
    if k == "sa2_xv_fund_hyst":
        return _sa2_xv_fund_hyst(spec, snapshot, cutoff_day)
    if k == "sa2_uw_mp4_ortho":
        return _sa2_uw_mp4_ortho(spec, snapshot, uw_tables, cutoff_day)
    if k == "sa2_uw_mp6_lowto":
        return _sa2_uw_mp6_lowto(spec, snapshot, uw_tables, cutoff_day)
    if k == "sa2_4h_semivar_ob7":
        return _sa2_4h_semivar_ob7(spec, snapshot, cutoff_day)
    if k == "sa2_ats_breakout_db":
        return _sa2_ats_breakout_db(spec, snapshot, cutoff_day)
    if k == "sa2_crypto_5p_7y":
        return _sa2_crypto_5p_7y(spec, snapshot, cutoff_day)
    if k == "sa2_spot_perp_3p":
        return _sa2_spot_perp_3p(spec, snapshot, cutoff_day)
    if k == "sa2_ward_cluster_rv":
        return _sa2_ward_cluster_rv(spec, snapshot, cutoff_day)
    if k == "sa2_attn_rmom_4h":
        return _sa2_attn_rmom_4h(spec, snapshot, cutoff_day)
    if k == "sa2_liq_wick_48h":
        return _sa2_liq_wick_48h(spec, snapshot, cutoff_day)
    if k == "sa2_macro_6p_9y":
        return _sa2_macro_6p_9y(spec, snapshot, cutoff_day)
    if k == "sa2_etf_4f_rmom_vix":
        return _sa2_etf_4f_rmom_vix(spec, snapshot, cutoff_day)
    if k == "sa2_dvol_vrp_alts":
        return _sa2_dvol_vrp_alts(spec, snapshot, cutoff_day)
    return None
