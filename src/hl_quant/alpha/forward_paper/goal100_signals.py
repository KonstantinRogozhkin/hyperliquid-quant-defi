"""Strictly causal signal kernels for the 100 orthogonal Goal-100 forward-paper strategies.

Six clean, stateless kernels cover all 100 specs:
1. ``vol_hedged_pair`` — single pairs, multi-pair baskets, EMA spread trend, DD rebound, cross-proxy
2. ``basket_trend_carry`` — inverse-vol carry, phase/VIX-gated trend, FX trio, LST carry, breadth
3. ``cs_equity_factor`` — Amihud, downside beta, AMP value, short rev, residual mom, EM mom
4. ``cs_crypto_1d_factor`` — MAX rev, range coil, GK breakout, kurtosis, RV exp, body, ATS, flow ML
5. ``cs_crypto_4h_factor`` — continuous trend, US taker buy, Asia reversal, US-vs-EU session LPS
6. ``uw_hip3_factor`` — skew, vanna/charm+borrow, pre/post earnings, options OI/BB, insider flow

Return contract:
- ``None``: required feed/history missing -> skip rebalance (keep prior / pending).
- ``{}``: valid explicit flat target (e.g. outside target phase or hysteresis flat) -> tracks flat.
- ``dict[str, float]``: target weights keyed by ``<COIN>``, ``yf:<TICKER>``, or ``xyz:<TICKER>``.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.alpha.forward_paper.goal100_catalog import Goal100Spec, load_goal100_catalog, resolve_universe
from hl_quant.alpha.forward_paper.venues import MarketSnapshot

_ZERO_WEIGHT_EPS = 1e-5


def _to_utc_ts(ts: pd.Timestamp) -> pd.Timestamp:
    out = pd.Timestamp(ts)
    return out.tz_localize("UTC") if out.tzinfo is None else out.tz_convert("UTC")


def _clip_scale_weights(
    raw: dict[str, float],
    *,
    gross_target: float = 1.0,
    max_weight: float = 0.25,
    demean: bool = False,
) -> dict[str, float]:
    clean = {k: float(v) for k, v in raw.items() if math.isfinite(float(v)) and abs(float(v)) > _ZERO_WEIGHT_EPS}
    if not clean or gross_target <= 0.0:
        return {}
    keys = sorted(clean)
    arr = np.asarray([clean[k] for k in keys], dtype=float)
    if demean and len(arr) >= 2:
        arr = arr - float(np.mean(arr))
    abs_sum = float(np.sum(np.abs(arr)))
    if abs_sum < 1e-12:
        return {}
    w = arr * (gross_target / abs_sum)
    for _ in range(4):
        w = np.clip(w, -max_weight, max_weight)
        if demean and len(w) >= 2:
            w = w - float(np.mean(w))
        s = float(np.sum(np.abs(w)))
        if s > gross_target and s > 1e-12:
            w = w * (gross_target / s)
    return {k: round(float(val), 6) for k, val in zip(keys, w, strict=True) if abs(val) > _ZERO_WEIGHT_EPS}


def _no_signal(sig: pd.Series) -> bool:
    """Too few values for a cross-section. That is missing data, not a flat target: keep the book and try again."""
    return int(pd.to_numeric(sig, errors="coerce").notna().sum()) < 3


def _cs_z_series(s: pd.Series) -> pd.Series:
    vals = pd.to_numeric(s, errors="coerce").dropna()
    if len(vals) < 3:
        return pd.Series(dtype=float)
    sd = float(vals.std(ddof=0))
    if not math.isfinite(sd) or sd < 1e-12:
        return pd.Series(dtype=float)
    return ((vals - float(vals.mean())) / sd).clip(-4.0, 4.0)


def _beta_neutralize(sig: pd.Series, betas: pd.Series) -> pd.Series:
    df = pd.concat([sig.rename("y"), betas.rename("b")], axis=1).dropna()
    if len(df) < 4:
        return sig
    y = df["y"].to_numpy(dtype=float)
    b = df["b"].to_numpy(dtype=float)
    y = y - float(np.mean(y))
    if float(np.std(b)) > 1e-12:
        bc = b - float(np.mean(b))
        denom = float(np.dot(bc, bc))
        if denom > 1e-12:
            y = y - bc * (float(np.dot(y, bc)) / denom)
    y = y - float(np.mean(y))
    return pd.Series(y, index=df.index, dtype=float)


def _hysteresis_pos_from_z(z_vals: np.ndarray, *, entry_z: float, exit_z: float, mode: str) -> float:
    pos = 0.0
    for z in z_vals:
        if not math.isfinite(z):
            continue
        if mode == "mr":
            if pos == 0.0:
                if z >= entry_z:
                    pos = -1.0
                elif z <= -entry_z:
                    pos = 1.0
            elif pos > 0.0 and z >= -exit_z:
                pos = 0.0
            elif pos < 0.0 and z <= exit_z:
                pos = 0.0
        else:
            if pos == 0.0:
                if z >= entry_z:
                    pos = 1.0
                elif z <= -entry_z:
                    pos = -1.0
            elif pos > 0.0 and z <= exit_z:
                pos = 0.0
            elif pos < 0.0 and z >= -exit_z:
                pos = 0.0
    return pos


def _hysteresis_sign(vals: np.ndarray, *, confirm_days: int = 5) -> float:
    cur = 0.0
    pending = 0.0
    streak = 0
    for raw in vals:
        if not math.isfinite(raw):
            continue
        s = 1.0 if raw > 0.0 else (-1.0 if raw < 0.0 else 0.0)
        if s == cur:
            pending = cur
            streak = 0
        elif s == pending:
            streak += 1
            if streak >= confirm_days:
                cur = s
                streak = 0
        else:
            pending = s
            streak = 1
    return cur


def _pivot_yf(yf_daily: pd.DataFrame, col: str, cutoff_day: pd.Timestamp) -> pd.DataFrame:
    if yf_daily.empty or not {"day", "ticker", col}.issubset(yf_daily.columns):
        return pd.DataFrame()
    df = yf_daily.copy()
    df["day"] = pd.to_datetime(df["day"], utc=True, errors="coerce").dt.floor("D")
    df = df.dropna(subset=["day"])
    df = df[df["day"] < cutoff_day]
    if df.empty:
        return pd.DataFrame()
    return df.pivot_table(index="day", columns="ticker", values=col, aggfunc="last").sort_index().astype(float)


def _traded_days(px: pd.DataFrame) -> pd.DataFrame:
    """Days on which most of these tickers have a price.

    The Yahoo cache joins several calendars: on Sundays and US holidays, and until the first stock bar of a day comes
    in, only currencies have a row. Kept as the last row it turns every stock return into NaN and closes the book.
    """
    return px[px.notna().mean(axis=1) >= 0.5]


def _combined_crypto_daily(snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(close, high, low, open_, qvol)`` strictly before ``cutoff_day``."""
    parts: list[pd.DataFrame] = []
    # ``perp_daily`` is downloaded on every tick and wins over the cached ``hl_ext_daily``, but it has no open, high or low.
    for src in (snapshot.hl_ext_daily, snapshot.perp_daily):
        if src is not None and not src.empty and {"day", "coin", "close"}.issubset(src.columns):
            d = src.copy()
            d["day"] = pd.to_datetime(d["day"], utc=True, errors="coerce").dt.floor("D")
            d = d.dropna(subset=["day"])
            d = d[d["day"] < cutoff_day]
            if not d.empty:
                parts.append(d.reindex(columns=["day", "coin", "open", "high", "low", "close", "quote_vol"]))
    if not parts:
        empty = pd.DataFrame()
        return empty, empty, empty, empty, empty
    all_df = pd.concat(parts, ignore_index=True).groupby(["day", "coin"], as_index=False).last()  # last known value per column
    for col in ("open", "high", "low"):
        all_df[col] = all_df[col].fillna(all_df["close"])
    all_df["quote_vol"] = all_df["quote_vol"].fillna(0.0)
    close = all_df.pivot_table(index="day", columns="coin", values="close", aggfunc="last").sort_index().astype(float)
    high = all_df.pivot_table(index="day", columns="coin", values="high", aggfunc="last").reindex_like(close).astype(float)
    low = all_df.pivot_table(index="day", columns="coin", values="low", aggfunc="last").reindex_like(close).astype(float)
    open_ = all_df.pivot_table(index="day", columns="coin", values="open", aggfunc="last").reindex_like(close).astype(float)
    qvol = all_df.pivot_table(index="day", columns="coin", values="quote_vol", aggfunc="last").reindex_like(close).astype(float)
    return close, high, low, open_, qvol


def _eval_gates(params: Mapping[str, Any], regime_df: pd.DataFrame, cutoff_day: pd.Timestamp) -> bool | None:
    """Return True if active, False if cleanly gated off (flat), None if regime unavailable."""
    gate = params.get("phase_gate") or ["ALL"]
    gate_list = [str(g).upper() for g in gate] if isinstance(gate, (list, tuple)) else [str(gate).upper()]
    need_phase = "ALL" not in gate_list
    vix_ts_max = params.get("vix_ts_max")

    if not need_phase and vix_ts_max is None:
        return True
    if regime_df.empty:
        return None
    sub = regime_df[regime_df.index <= cutoff_day]
    if sub.empty:
        return None
    row = sub.iloc[-1]
    if need_phase:
        col = "phase" if bool(params.get("use_raw_phase", False)) else "phase_hyst3"
        cur_phase = str(row.get(col) or "").upper()
        if not cur_phase:
            return None
        if cur_phase not in gate_list:
            return False
    if vix_ts_max is not None:
        vts = row.get("vix_ts")
        if vts is None or not math.isfinite(float(vts)):
            return None
        if float(vts) >= float(vix_ts_max):
            return False
    return True


def _scale_book(raw: dict[str, float], *, gross_target: float) -> dict[str, float]:
    """Scale a pair book down to ``gross_target`` with one factor for all legs, never up.

    A cap per leg would undo the volatility hedge, and scaling a small book up would undo its size.
    """
    gross = sum(abs(v) for v in raw.values())
    k = min(1.0, gross_target / gross) if gross > 1e-12 else 0.0
    return {s: round(v * k, 6) for s, v in raw.items() if abs(v * k) > _ZERO_WEIGHT_EPS}


def _hedged_spread(ra: pd.Series, rb: pd.Series, *, hedge: str | None, win: int) -> tuple[pd.Series, float]:
    """Cumulative return of leg A against leg B, hedged with yesterday's ratio, and the ratio to trade today."""
    if hedge == "beta":
        cov = ra.rolling(win, min_periods=max(20, win // 2)).cov(rb)
        ratio = (cov / rb.rolling(win, min_periods=max(20, win // 2)).var().replace(0.0, np.nan)).clip(0.1, 4.0)
    elif hedge == "vol":
        sd_b = rb.rolling(win, min_periods=max(15, win // 2)).std(ddof=1).replace(0.0, np.nan)
        ratio = (ra.rolling(win, min_periods=max(15, win // 2)).std(ddof=1) / sd_b).clip(0.2, 5.0)
    else:
        ratio = pd.Series(1.0, index=ra.index)
    spread = (ra - ratio.shift(1).fillna(1.0) * rb).fillna(0.0).cumsum()
    return spread, float(ratio.fillna(1.0).iloc[-1])


def _trend_strength(spread: pd.Series, *, fast: int, slow: int, win: int) -> float:
    """``tanh`` of the EMA gap measured in its own deviations."""
    gap = spread.ewm(span=fast, adjust=False).mean() - spread.ewm(span=slow, adjust=False).mean()
    sd = float(gap.rolling(win, min_periods=max(15, win // 2)).std(ddof=1).iloc[-1])
    return math.tanh(float(gap.iloc[-1]) / sd / 1.5) if math.isfinite(sd) and sd > 1e-12 else 0.0


def _pair_leg_weights(
    sa: pd.Series,
    sb: pd.Series,
    *,
    key_a: str,
    key_b: str,
    pos: float,
    vol_win: int,
    scale: float = 1.0,
) -> dict[str, float]:
    if pos == 0.0:
        return {}
    ra = sa.pct_change(fill_method=None).tail(vol_win)
    rb = sb.pct_change(fill_method=None).tail(vol_win)
    va = float(ra.std(ddof=1)) if len(ra.dropna()) >= max(10, vol_win // 3) else float("nan")
    vb = float(rb.std(ddof=1)) if len(rb.dropna()) >= max(10, vol_win // 3) else float("nan")
    if not (math.isfinite(va) and math.isfinite(vb) and va > 1e-8 and vb > 1e-8):
        ia, ib = 0.5, 0.5
    else:
        inv_a, inv_b = 1.0 / va, 1.0 / vb
        tot = inv_a + inv_b
        ia, ib = inv_a / tot, inv_b / tot
    return {key_a: pos * scale * ia, key_b: -pos * scale * ib}


def _kernel_vol_hedged_pair(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    cutoff_day: pd.Timestamp,
) -> dict[str, float] | None:
    p = spec.params
    mode = str(p.get("mode") or "hmr_pair")
    is_crypto = bool(p.get("is_crypto", False))
    vol_win = int(p.get("vol_win", 30 if is_crypto else 60))
    lb = int(p.get("lookback", 60))
    gross = float(p.get("gross_target", 1.0))
    hedge = p.get("hedge")

    if mode == "mr_cross_proxy":
        yf_c = _pivot_yf(snapshot.yf_daily, "close", cutoff_day)
        hl_c, *_ = _combined_crypto_daily(snapshot, cutoff_day)
        if yf_c.empty or hl_c.empty:
            return None
        long_yf = list(p.get("long_yf") or ["HOOD"])
        short_hl = list(p.get("short_hl") or ["SOL", "BTC"])
        if any(t not in yf_c.columns for t in long_yf) or any(c not in hl_c.columns for c in short_hl):
            return None
        legs = pd.concat([yf_c[long_yf], hl_c[short_hl]], axis=1).dropna()  # days on which both markets traded
        if len(legs) < lb + 5:
            return None
        ret = legs.pct_change(fill_method=None).apply(np.log1p)
        spread, ratio = _hedged_spread(ret[long_yf].mean(axis=1), ret[short_hl].mean(axis=1), hedge=hedge, win=60)
        sd = float(spread.tail(lb).std(ddof=1))
        if not math.isfinite(sd) or sd < 1e-12:
            return {}
        pos = float(-math.tanh(float(spread.iloc[-1] - spread.tail(lb).mean()) / sd / 2.0))
        out = {f"yf:{t}": pos / (1.0 + ratio) / len(long_yf) for t in long_yf}
        out |= {c: -pos * ratio / (1.0 + ratio) / len(short_hl) for c in short_hl}
        return _scale_book(out, gross_target=gross)

    close = _combined_crypto_daily(snapshot, cutoff_day)[0] if is_crypto else _pivot_yf(snapshot.yf_daily, "close", cutoff_day)
    if close.empty:
        return None
    prefix = "" if is_crypto else "yf:"

    if mode in ("ema_basket", "dd_rebound_basket"):
        long_leg = [t for t in (p.get("long_leg") or []) if t in close.columns]
        short_leg = [t for t in (p.get("short_leg") or []) if t in close.columns]
        if not long_leg or not short_leg:
            return None
        ratio = 1.0
        if mode == "ema_basket":
            slow = int(p.get("slow", 60))
            ret = close[[*long_leg, *short_leg]].dropna().pct_change(fill_method=None).apply(np.log1p)
            if len(ret) < slow + 2:
                return None
            spread, ratio = _hedged_spread(ret[long_leg].mean(axis=1), ret[short_leg].mean(axis=1), hedge=hedge, win=vol_win)
            pos = _trend_strength(spread, fast=int(p.get("fast", 20)), slow=slow, win=vol_win)
        else:
            px_l = _traded_days(close[long_leg]).mean(axis=1)
            dd = float((px_l.iloc[-1] / px_l.rolling(lb, min_periods=15).max().iloc[-1]) - 1.0)
            pos = 1.0 if dd <= -0.05 else 0.0
        if pos == 0.0:
            return {}
        out: dict[str, float] = {}
        for t in long_leg:
            out[f"{prefix}{t}"] = pos / (1.0 + ratio) / len(long_leg)
        for t in short_leg:
            out[f"{prefix}{t}"] = -pos * ratio / (1.0 + ratio) / len(short_leg)
        return _scale_book(out, gross_target=gross)

    pairs = p.get("pairs") or []
    if not pairs:
        return None
    agg: dict[str, float] = {}
    valid_pairs = 0
    for item in pairs:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        a, b = str(item[0]), str(item[1])
        if a not in close.columns or b not in close.columns:
            continue
        df_p = close[[a, b]].dropna()
        min_bars = max(40, lb + 2) if mode != "tsmom_pair" else max(40, lb + 5)
        if len(df_p) < min_bars:
            continue
        valid_pairs += 1
        sa = df_p[a].astype(float)
        sb = df_p[b].astype(float)
        ratio = (sa / sb.replace(0.0, np.nan)).dropna()
        if len(ratio) < min_bars:
            continue
        spread = pd.Series(np.log(ratio.where(ratio > 0.0)), index=ratio.index, dtype=float).dropna()
        if len(spread) < min_bars:
            continue

        if mode in ("hmr_pair", "hmr_basket", "hmom_pair"):
            mu = spread.rolling(lb, min_periods=max(20, lb // 2)).mean()
            sd = spread.rolling(lb, min_periods=max(20, lb // 2)).std(ddof=1).replace(0.0, np.nan)
            z_s = (spread - mu) / sd
            if p.get("score") == "tstat":  # move over the window in its own deviations, not distance from the mean
                z_s = spread.diff(lb) / (spread.diff().rolling(lb, min_periods=max(20, lb // 2)).std(ddof=1) * math.sqrt(lb))
            z_s = z_s.replace([np.inf, -np.inf], np.nan).dropna().tail(120)
            pos = _hysteresis_pos_from_z(
                z_s.to_numpy(dtype=float),
                entry_z=float(p.get("entry_z", 1.25)),
                exit_z=float(p.get("exit_z", 0.25)),
                mode="mom" if mode == "hmom_pair" else "mr",
            )
            if is_crypto and pos != 0.0:  # crypto pairs follow the size of z, stock pairs keep full size
                toward = 1.0 if mode == "hmom_pair" else -1.0  # momentum holds the side of z, reversion the opposite one
                pos *= min(1.0, max(0.0, toward * pos * float(z_s.iloc[-1]) / 2.0))
        elif mode == "mr_z" or mode == "mr_basket":
            mu = spread.rolling(lb, min_periods=max(20, lb // 2)).mean().iloc[-1]
            sd = spread.rolling(lb, min_periods=max(20, lb // 2)).std(ddof=1).iloc[-1]
            if not math.isfinite(float(sd)) or float(sd) < 1e-12:
                pos = 0.0
            else:
                z_val = float((spread.iloc[-1] - mu) / sd)
                pos = float(-np.clip(z_val / float(p.get("z_cap", 2.0)), -1.0, 1.0))
        elif mode == "tsmom_pair":
            ret_lb = spread.diff(lb).dropna()
            if len(ret_lb) < 5:
                pos = 0.0
            elif "hyst_days" in p:
                pos = _hysteresis_sign(ret_lb.tail(60).to_numpy(dtype=float), confirm_days=int(p["hyst_days"]))
                rv = float(ratio.pct_change(fill_method=None).tail(vol_win).std(ddof=1)) * math.sqrt(252.0)
                pos *= min(float(p.get("max_scale", 1.5)), float(p.get("vol_target", 0.10)) / rv) if rv > 1e-4 else 0.0
            else:
                step_sd = float(spread.diff().tail(vol_win).std(ddof=1)) * math.sqrt(lb)
                z_mom = float(ret_lb.iloc[-1]) / step_sd if step_sd > 1e-12 else 0.0
                pos = float(np.clip(z_mom / 2.0, -1.0, 1.0)) if abs(z_mom) >= 0.35 else 0.0
        else:
            pos = 0.0

        pair_w = _pair_leg_weights(
            sa,
            sb,
            key_a=f"{prefix}{a}",
            key_b=f"{prefix}{b}",
            pos=pos,
            vol_win=vol_win,
            scale=1.0 / float(p.get("pair_budget", len(pairs))),
        )
        for k, v in pair_w.items():
            agg[k] = agg.get(k, 0.0) + v

    if valid_pairs == 0:
        return None
    if not agg:
        return {}
    return _scale_book(agg, gross_target=gross)


def _kernel_basket_trend_carry(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    cutoff_day: pd.Timestamp,
) -> dict[str, float] | None:
    p = spec.params
    mode = str(p.get("mode") or "invvol_long")
    gross = float(p.get("gross_target", 1.0))
    max_w = float(p.get("max_weight", 0.50))
    vol_win = int(p.get("vol_win", 60))

    if mode == "lst_carry":
        if not snapshot.lst_apy:
            return None
        hf = snapshot.hl_funding_hourly
        if hf.empty or not {"hour_utc", "coin", "funding_rate"}.issubset(hf.columns):
            return None
        hc = hf.copy()
        hc["hour_utc"] = pd.to_datetime(hc["hour_utc"], utc=True, errors="coerce")
        hc = hc[hc["hour_utc"].notna() & (hc["hour_utc"] >= cutoff_day - pd.Timedelta(days=14)) & (hc["hour_utc"] < cutoff_day)]
        out: dict[str, float] = {}
        half_w = 0.25 * gross
        for coin in ("ETH", "SOL"):
            apy = snapshot.lst_apy.get(coin)
            if apy is None:
                continue
            sub = hc[hc["coin"] == coin]["funding_rate"]
            if len(sub) < 12:
                continue
            fund_ann = float(sub.mean()) * 24.0 * 365.0
            if apy + fund_ann > 0.0:
                out[coin] = round(-half_w, 6)
                out[f"lst:{coin}"] = round(half_w, 6)
        return out if out else {}

    if mode == "venue_breadth":
        sv = snapshot.venue_daily
        hl_c, *_ = _combined_crypto_daily(snapshot, cutoff_day)
        if sv.empty or hl_c.empty or "BTC" not in hl_c.columns or len(hl_c) < 35:
            return None
        btc = hl_c["BTC"].dropna()
        if float(btc.iloc[-1]) <= float(btc.rolling(30, min_periods=15).mean().iloc[-1]):
            return {}
        svc = sv.copy()
        svc["day"] = pd.to_datetime(svc["day"], utc=True, errors="coerce").dt.floor("D")
        svc = svc[svc["day"].notna() & (svc["day"] < cutoff_day)]
        recent_days = svc["day"].sort_values().unique()
        if len(recent_days) == 0:
            return None
        last_d = recent_days[-1]
        sub = svc[svc["day"] == last_d]
        n_active = int(sub["coin"].nunique()) if "coin" in sub.columns else 0
        if n_active < 8:
            return {}
        coins = [c for c in (p.get("coins") or []) if c in snapshot.marks or c in snapshot.hl_all_marks]
        if not coins:
            return None
        return _clip_scale_weights({c: 1.0 / len(coins) for c in coins}, gross_target=gross, max_weight=max_w)

    if mode == "btc_mr_z":
        hl_c, *_ = _combined_crypto_daily(snapshot, cutoff_day)
        if hl_c.empty or "BTC" not in hl_c.columns:
            return None
        btc = hl_c["BTC"].dropna()
        lb = int(p.get("lookback", 4))
        z_win = int(p.get("z_win", 30))
        entry_z = float(p.get("entry_z", 0.7))
        if len(btc) < z_win + lb + 2:
            return None
        r4 = btc.pct_change(lb, fill_method=None).dropna()
        mu = float(r4.rolling(z_win).mean().iloc[-1])
        sd = float(r4.rolling(z_win).std(ddof=1).iloc[-1])
        if not math.isfinite(sd) or sd < 1e-12:
            return {}
        z = (float(r4.iloc[-1]) - mu) / sd
        if abs(z) <= entry_z:
            return {}
        w_btc = float(np.clip(-z / 1.5, -1.0, 1.0)) * gross
        return {"BTC": round(w_btc, 6)}

    yf_c = _pivot_yf(snapshot.yf_daily, "close", cutoff_day)
    if yf_c.empty:
        return None

    if mode == "invvol_long":
        tks = [t for t in (p.get("tickers") or []) if t in yf_c.columns]
        if not tks:
            return None
        vols = _traded_days(yf_c[tks]).pct_change(fill_method=None).tail(vol_win).std(ddof=1).replace(0.0, np.nan).dropna()
        if vols.empty:
            return None
        iv = 1.0 / vols
        return _clip_scale_weights({f"yf:{t}": float(v) for t, v in iv.items()}, gross_target=gross, max_weight=max_w)

    if mode == "invvol_ls":
        ll = [t for t in (p.get("long_leg") or []) if t in yf_c.columns]
        sl = [t for t in (p.get("short_leg") or []) if t in yf_c.columns]
        if not ll or not sl:
            return None
        out = {}
        for leg, sgn in ((ll, 1.0), (sl, -1.0)):
            vols = _traded_days(yf_c[leg]).pct_change(fill_method=None).tail(vol_win).std(ddof=1).replace(0.0, np.nan).dropna()
            if vols.empty:
                return None
            iv = 1.0 / vols
            tot = float(iv.sum())
            for t, v in iv.items():
                out[f"yf:{t}"] = sgn * 0.5 * float(v) / tot
        return _clip_scale_weights(out, gross_target=gross, max_weight=max_w)

    if mode in ("trend_lf", "trend_ls"):
        tks = [t for t in (p.get("tickers") or []) if t in yf_c.columns]
        if not tks:
            return None
        tk = tks[0]
        s = yf_c[tk].dropna()
        lb = int(p.get("lookback", 126))
        if len(s) < lb + 10:
            return None
        ret_lb = s.pct_change(lb, fill_method=None).dropna()
        hyst_d = int(p.get("hyst_days", 5))
        pos = _hysteresis_sign(ret_lb.tail(60).to_numpy(dtype=float), confirm_days=hyst_d)
        if mode == "trend_lf" and pos < 0.0:
            pos = 0.0
        if pos == 0.0:
            return {}
        rv = float(s.pct_change(fill_method=None).tail(60).std(ddof=1)) * math.sqrt(252.0)
        vt = float(p.get("vol_target", 0.10))
        scale = min(1.5, vt / rv) if (math.isfinite(rv) and rv > 1e-4) else 1.0
        return {f"yf:{tk}": round(float(pos * scale * gross), 6)}

    if mode == "fx_trio":
        universes, _ = load_goal100_catalog()
        em = [t for t in resolve_universe(universes, str(p.get("universe") or "fx_em")) if t in yf_c.columns]
        out = {}
        if len(em) >= 3:
            r10 = _traded_days(yf_c[em]).pct_change(10, fill_method=None).iloc[-1]
            z = _cs_z_series(-r10)
            if not z.empty:
                w_em = _clip_scale_weights({f"yf:{k}": float(v) for k, v in z.items()}, gross_target=0.333, max_weight=0.15, demean=True)
                out.update(w_em)
        if "EURGBP=X" in yf_c.columns and len(yf_c["EURGBP=X"].dropna()) >= 70:
            eg = yf_c["EURGBP=X"].dropna()
            z_eg = (eg - eg.rolling(60).mean()) / eg.rolling(60).std(ddof=1).replace(0.0, np.nan)
            pos_eg = _hysteresis_pos_from_z(z_eg.dropna().tail(90).to_numpy(dtype=float), entry_z=1.0, exit_z=0.25, mode="mr")
            if pos_eg != 0.0:
                out["yf:EURGBP=X"] = round(pos_eg * 0.333, 6)
        if "EURCHF=X" in yf_c.columns:
            out["yf:EURCHF=X"] = -0.333
        return out if out else {}

    return None


def _kernel_cs_equity_factor(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    cutoff_day: pd.Timestamp,
) -> dict[str, float] | None:
    p = spec.params
    mode = str(p.get("mode") or "amihud_illiq")
    universes, _ = load_goal100_catalog()
    raw_u = list(resolve_universe(universes, str(p.get("universe") or "")))
    close = _pivot_yf(snapshot.yf_daily, "close", cutoff_day)
    if close.empty:
        return None
    cols = [t for t in raw_u if t in close.columns]
    if len(cols) < 5:
        return None
    c = _traded_days(close[cols])
    if c.empty:
        return None
    close = close.loc[c.index]  # benchmarks on the same days
    r1 = c.pct_change(fill_method=None)
    gross = float(p.get("gross_target", 1.0))
    max_w = float(p.get("max_weight", 0.15))
    lb = int(p.get("lookback", 60))

    def _num_col(df: pd.DataFrame, col: str) -> pd.Series:
        if col not in df.columns:
            return pd.Series(0.0, index=df.index, dtype=float)
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    sig = pd.Series(dtype=float)
    demean = True
    if mode == "amihud_illiq":
        vol = _pivot_yf(snapshot.yf_daily, "volume", cutoff_day).reindex(index=c.index, columns=cols)
        dvol = (c * vol).where((c * vol) > 0.0)
        amihud = (r1.abs() / dvol).rolling(lb, min_periods=max(10, lb // 2)).mean().iloc[-1]
        sig = pd.Series(np.log(amihud.where(amihud > 0.0)), index=amihud.index, dtype=float)
    elif mode in ("downside_beta", "low_downside_beta"):
        bench_tk = str(p.get("bench") or "SPY")
        if bench_tk not in close.columns or len(c) < lb + 5:
            return None
        bm = close[bench_tk].pct_change(fill_method=None).tail(lb)
        r_tail = r1.tail(lb)
        dn_m = bm < 0.0
        up_m = bm > 0.0
        b_dn_var = float(bm[dn_m].var(ddof=1))
        b_up_var = float(bm[up_m].var(ddof=1))
        vals: dict[str, float] = {}
        for t in cols:
            st = r_tail[t]
            if dn_m.sum() >= 15 and math.isfinite(b_dn_var) and b_dn_var > 1e-12:
                b_dn = float(st[dn_m].cov(bm[dn_m]) / b_dn_var)
                if mode == "low_downside_beta":
                    vals[t] = -b_dn
                elif up_m.sum() >= 15 and math.isfinite(b_up_var) and b_up_var > 1e-12:
                    b_up = float(st[up_m].cov(bm[up_m]) / b_up_var)
                    vals[t] = b_dn - b_up
        sig = pd.Series(vals, dtype=float)
    elif mode == "short_rev":
        sig = -c.pct_change(lb, fill_method=None).iloc[-1]
    elif mode == "amp_value_234y":
        rets: list[pd.Series] = []
        for win in (252, 360, 450):
            if len(c) >= win + 5:
                rets.append(-c.pct_change(win, fill_method=None).iloc[-1])
        if not rets:
            return None
        sig = pd.concat(rets, axis=1).mean(axis=1)
    elif mode == "resid_mom":
        bench_tk = str(p.get("bench") or "QQQ")
        skip = int(p.get("skip", 21))
        if bench_tk not in close.columns or len(c) < lb + skip + 5:
            return None
        bm = close[bench_tk].pct_change(fill_method=None)
        resid = r1.sub(bm, axis=0)
        sig = resid.iloc[-(lb + skip) : -skip].sum()
    elif mode == "em_vol_mom":
        ret = c.pct_change(lb, fill_method=None).iloc[-1]
        vol = r1.tail(lb).std(ddof=1).replace(0.0, np.nan)
        sig = ret / vol
    elif mode == "vol_adj_mom_lo":
        ret = c.pct_change(lb, fill_method=None).iloc[-1]
        vol = r1.tail(lb).std(ddof=1).replace(0.0, np.nan)
        score = (ret / vol).dropna().sort_values(ascending=False)
        k = max(3, int(round(len(score) * float(p.get("top_pct", 0.15)))))
        top = score.iloc[:k]
        inv_v = (1.0 / vol.reindex(top.index)).dropna()
        if inv_v.empty:
            return None
        return _clip_scale_weights({f"yf:{t}": float(v) for t, v in inv_v.items()}, gross_target=gross, max_weight=max_w)

    if _no_signal(sig):
        return None
    z = _cs_z_series(sig)
    if z.empty:
        return {}
    if bool(p.get("beta_neutral", False)) and "SPY" in close.columns and len(c) >= 65:
        bm = close["SPY"].pct_change(fill_method=None).tail(60)
        b_var = float(bm.var(ddof=1))
        if math.isfinite(b_var) and b_var > 1e-12:
            betas = pd.Series({t: float(r1[t].tail(60).cov(bm) / b_var) for t in z.index}, dtype=float)
            z = _beta_neutralize(z, betas)
    return _clip_scale_weights({f"yf:{t}": float(v) for t, v in z.items()}, gross_target=gross, max_weight=max_w, demean=demean)


def _kernel_cs_crypto_1d_factor(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    cutoff_day: pd.Timestamp,
) -> dict[str, float] | None:
    p = spec.params
    mode = str(p.get("mode") or "low_kurt")
    universes, _ = load_goal100_catalog()
    raw_u = list(resolve_universe(universes, str(p.get("universe") or "hl_65")))
    close, high, low, open_, qvol = _combined_crypto_daily(snapshot, cutoff_day)
    if close.empty:
        return None
    cols = [c for c in raw_u if c in close.columns]
    if "rank_lo" in p or "rank_hi" in p:
        vol_rank = qvol[cols].tail(30).mean().sort_values(ascending=False)
        lo = int(p.get("rank_lo", 0))
        hi = int(p.get("rank_hi", len(vol_rank)))
        cols = list(vol_rank.index[lo:hi])  # nothing left of the slice: no signal, never the whole list
    if len(cols) < 5:
        return None

    c = close[cols]
    r1 = c.pct_change(fill_method=None)
    log_r = pd.DataFrame(np.log(c.where(c > 0.0)), index=c.index, columns=cols, dtype=float).diff()
    gross = float(p.get("gross_target", 1.0))
    max_w = float(p.get("max_weight", 0.12))
    def _num_col(df: pd.DataFrame, col: str) -> pd.Series:
        if col not in df.columns:
            return pd.Series(0.0, index=df.index, dtype=float)
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    sig = pd.Series(dtype=float)

    if mode == "max_ret_rev":
        lb = int(p.get("lookback", 30))
        sig = -r1.tail(lb).max()
    elif mode == "range_compression":
        fast, slow = int(p.get("fast", 7)), int(p.get("slow", 28))
        rng = (high[cols] - low[cols]) / c.replace(0.0, np.nan)
        sig = -(rng.tail(fast).mean() / rng.tail(slow).mean().replace(0.0, np.nan))
    elif mode == "gk_breakout":
        fast, slow = int(p.get("fast", 7)), int(p.get("slow", 60))
        hl = pd.DataFrame(np.log((high[cols] / low[cols].replace(0.0, np.nan)).where(lambda x: x > 0.0)), index=c.index, columns=cols)
        co = pd.DataFrame(np.log((c / open_[cols].replace(0.0, np.nan)).where(lambda x: x > 0.0)), index=c.index, columns=cols)
        gk = 0.5 * hl.pow(2) - (2.0 * math.log(2.0) - 1.0) * co.pow(2)
        ratio = gk.tail(slow).mean() / gk.tail(fast).mean().replace(0.0, np.nan)
        sig = ratio * c.pct_change(fast, fill_method=None).iloc[-1]
    elif mode in ("amihud_liq_flight", "amihud_illiq"):
        lb = int(p.get("lookback", 20))
        amihud = (r1.abs() / qvol[cols].where(qvol[cols] > 0.0)).tail(lb).mean()
        s_log = pd.Series(np.log(amihud.where(amihud > 0.0)), index=amihud.index, dtype=float)
        sig = -s_log if mode == "amihud_liq_flight" else s_log
    elif mode == "low_kurt":
        lb = int(p.get("lookback", 21))
        sig = -log_r.tail(lb).kurt()
    elif mode == "rv_expansion":
        fast, slow = int(p.get("fast", 10)), int(p.get("slow", 40))
        sig = log_r.tail(fast).std(ddof=1) / log_r.tail(slow).std(ddof=1).replace(0.0, np.nan)
    elif mode == "body_ratio":
        lb = int(p.get("lookback", 14))
        br = (c - open_[cols]).abs() / (high[cols] - low[cols]).replace(0.0, np.nan)
        sig = br.tail(lb).mean()
    elif mode == "broad_breakout_ats":
        fast, slow = int(p.get("fast", 14)), int(p.get("slow", 60))
        ret = c.pct_change(fast, fill_method=None).iloc[-1]
        ats = qvol[cols]
        ats_r = pd.Series(np.log((ats.tail(fast).mean() / ats.tail(slow).mean().replace(0.0, np.nan)).where(lambda x: x > 0.0)), index=cols)
        sig = _cs_z_series(ret).sub(_cs_z_series(ats_r), fill_value=0.0)
    elif mode == "beta_asym_fade":
        if "BTC" not in close.columns:
            return None
        lb = int(p.get("lookback", 60))
        bm = close["BTC"].pct_change(fill_method=None).tail(lb)
        up_m, dn_m = bm > 0.0, bm < 0.0
        uv, dv = float(bm[up_m].var(ddof=1)), float(bm[dn_m].var(ddof=1))
        vals: dict[str, float] = {}
        for cn in cols:
            if up_m.sum() >= 10 and dn_m.sum() >= 10 and uv > 1e-12 and dv > 1e-12:
                vals[cn] = -float((r1[cn].tail(lb)[up_m].cov(bm[up_m]) / uv) - (r1[cn].tail(lb)[dn_m].cov(bm[dn_m]) / dv))
        sig = pd.Series(vals, dtype=float)
    elif mode == "carry_voladj":
        hf = snapshot.hl_funding_hourly
        if hf.empty or not {"hour_utc", "coin", "funding_rate"}.issubset(hf.columns):
            return None
        hc = hf.copy()
        hc["hour_utc"] = pd.to_datetime(hc["hour_utc"], utc=True, errors="coerce")
        hc = hc[hc["hour_utc"].notna() & (hc["hour_utc"] < cutoff_day)]
        if hc.empty:
            return None
        if "fund_win" in p:
            hc = hc[hc["hour_utc"] >= cutoff_day - pd.Timedelta(days=int(p["fund_win"]))]
        f_mean = hc.groupby("coin")["funding_rate"].mean() * 24.0
        rv = log_r.tail(int(p.get("vol_win", 21))).std(ddof=1).replace(0.0, np.nan)
        sig = (-f_mean.reindex(cols)) / rv
    elif mode == "hl_cex_vol_share":
        sv = snapshot.venue_daily
        if sv.empty or not {"day", "coin", "quote_vol"}.issubset(sv.columns):
            return None
        svc = sv.copy()
        svc["day"] = pd.to_datetime(svc["day"], utc=True, errors="coerce").dt.floor("D")
        svc = svc[svc["day"].notna() & (svc["day"] < cutoff_day)]
        if svc.empty:
            return None
        # Upbit reports turnover in KRW: value its base volume at the HL close, so every venue is in USD.
        if {"venue", "volume"}.issubset(svc.columns):
            px = close.rename_axis(index="day", columns="coin").reset_index().melt(id_vars="day", value_name="px")
            svc = svc.merge(px, on=["day", "coin"], how="left")
            svc["quote_vol"] = svc["quote_vol"].where(svc["venue"] != "upbit", svc["volume"] * svc["px"])
        cex_q = svc.groupby(["day", "coin"])["quote_vol"].sum().unstack("coin").reindex(columns=cols).sort_index()
        hl_q = qvol[cols].reindex(index=cex_q.index).fillna(0.0)
        share = hl_q / (hl_q + cex_q).replace(0.0, np.nan)
        if len(share) < 35:
            return None
        mu = share.rolling(180, min_periods=20).mean()
        sd = share.rolling(180, min_periods=20).std(ddof=1).replace(0.0, np.nan)
        sig = ((share.tail(30).mean() - mu.iloc[-1]) / sd.iloc[-1]).clip(-4.0, 4.0)
    elif mode == "vov_pk":
        lb = int(p.get("lookback", 45))
        hl = pd.DataFrame(np.log((high[cols] / low[cols].replace(0.0, np.nan)).where(lambda x: x > 0.0)), index=c.index, columns=cols)
        pk = hl.abs() / math.sqrt(4.0 * math.log(2.0))
        pk_tail = pk.tail(lb)
        sig = -(pk_tail.std(ddof=1) / pk_tail.mean().replace(0.0, np.nan))
    elif mode == "resid_sharpe":
        if "BTC" not in close.columns:
            return None
        lb = int(p.get("lookback", 90))
        bm = close["BTC"].pct_change(fill_method=None)
        res = r1.sub(bm, axis=0)
        sig = res.tail(lb).sum() / res.tail(int(p.get("vol_win", 60))).std(ddof=1).replace(0.0, np.nan)
    elif mode == "flow_enet":
        # Lightweight causal volume/momentum composite using trailing completed bars.
        r5 = c.pct_change(5, fill_method=None).iloc[-1]
        r20 = c.pct_change(20, fill_method=None).iloc[-1]
        qv_z = (qvol[cols].tail(5).mean() / qvol[cols].tail(30).mean().replace(0.0, np.nan)) - 1.0
        sig = 0.5 * _cs_z_series(r5).add(0.5 * _cs_z_series(r20), fill_value=0.0).add(0.5 * _cs_z_series(qv_z), fill_value=0.0)

    if _no_signal(sig):
        return None
    z = _cs_z_series(sig)
    if z.empty:
        return {}
    if "BTC" in close.columns and len(close) >= 35:
        bm = close["BTC"].pct_change(fill_method=None).tail(45)
        bv = float(bm.var(ddof=1))
        if math.isfinite(bv) and bv > 1e-12:
            betas = pd.Series({cn: float(r1[cn].tail(45).cov(bm) / bv) for cn in z.index}, dtype=float)
            z = _beta_neutralize(z, betas)
    return _clip_scale_weights({str(k): float(v) for k, v in z.items()}, gross_target=gross, max_weight=max_w, demean=True)


def _kernel_cs_crypto_4h_factor(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    cutoff_day: pd.Timestamp,
) -> dict[str, float] | None:
    p = spec.params
    mode = str(p.get("mode") or "cont_trend_jump")
    b4 = snapshot.hl_perp_4h
    if b4.empty or not {"bar_utc", "coin", "close"}.issubset(b4.columns):
        return None
    df = b4.copy()
    df["bar_utc"] = pd.to_datetime(df["bar_utc"], utc=True, errors="coerce").dt.floor("4h")
    df = df.dropna(subset=["bar_utc"])
    df = df[df["bar_utc"] < cutoff_day]
    if df.empty:
        return None
    close = df.pivot_table(index="bar_utc", columns="coin", values="close", aggfunc="last").sort_index().astype(float)
    qvol = (
        df.pivot_table(index="bar_utc", columns="coin", values="quote_vol", aggfunc="last").reindex_like(close).astype(float)
        if "quote_vol" in df.columns
        else pd.DataFrame(1.0, index=close.index, columns=close.columns)
    )
    if len(close) < 24 or close.shape[1] < 5:
        return None
    r = close.pct_change(fill_method=None)
    hrs = pd.DatetimeIndex(close.index).hour
    gross = float(p.get("gross_target", 1.0))
    max_w = float(p.get("max_weight", 0.12))

    def _num_col(df: pd.DataFrame, col: str) -> pd.Series:
        if col not in df.columns:
            return pd.Series(0.0, index=df.index, dtype=float)
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    sig = pd.Series(dtype=float)
    if mode == "cont_trend_jump":
        lb = int(p.get("lookback", 30))
        jw = int(p.get("jump_win", 36))
        r_tail = r.tail(jw)
        jump_ratio = r_tail.abs().max() / r_tail.abs().sum().replace(0.0, np.nan)
        sig = (1.0 - jump_ratio) * close.pct_change(min(lb, len(close) - 1), fill_method=None).iloc[-1]
    elif mode == "us_tb_imbalance":
        us_mask = (hrs >= 16) & (hrs < 24)
        if us_mask.sum() < 6:
            return None
        n_bars = 2 * int(p.get("lookback_days", 21))  # two 4h bars per session
        r_us = r.loc[us_mask].fillna(0.0)
        q_us = qvol.loc[us_mask].fillna(0.0)
        signed_v = pd.DataFrame(np.sign(r_us.to_numpy(dtype=float)) * q_us.to_numpy(dtype=float), index=r_us.index, columns=r_us.columns).tail(n_bars)
        tot_v = qvol.loc[us_mask].tail(n_bars).sum().replace(0.0, np.nan)
        sig = signed_v.sum() / tot_v
    elif mode == "asia_session_rev":
        as_mask = (hrs >= 0) & (hrs < 8)
        if as_mask.sum() < 6:
            return None
        sig = -r.loc[as_mask].tail(2 * int(p.get("lookback_days", 15))).sum()  # two 4h bars per session
    elif mode == "us_minus_eu_lps":
        us_mask = (hrs >= 16) & (hrs < 24)
        eu_mask = (hrs >= 8) & (hrs < 16)
        if us_mask.sum() < 6 or eu_mask.sum() < 6:
            return None
        sig = r.loc[us_mask].tail(60).mean() - r.loc[eu_mask].tail(60).mean()

    if _no_signal(sig):
        return None
    z = _cs_z_series(sig)
    if z.empty:
        return {}
    return _clip_scale_weights({str(k): float(v) for k, v in z.items()}, gross_target=gross, max_weight=max_w, demean=True)


def _ticker_out_key(tk: str, snapshot: MarketSnapshot) -> str:
    hip_key = f"xyz:{tk}"
    if hip_key in snapshot.hip3_marks:
        return hip_key
    return f"yf:{tk}"


def _kernel_uw_hip3_factor(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    uw_tables: Mapping[str, pd.DataFrame],
    cutoff_day: pd.Timestamp,
) -> dict[str, float] | None:
    p = spec.params
    mode = str(p.get("mode") or "")
    universes, _ = load_goal100_catalog()
    u_set = set(resolve_universe(universes, str(p.get("universe") or "uw_50")))
    gross = float(p.get("gross_target", 1.0))
    max_w = float(p.get("max_weight", 0.15))

    def _tbl(name: str, date_col: str = "date") -> pd.DataFrame:
        df = uw_tables.get(name)
        if df is None or df.empty or "ticker" not in df.columns or date_col not in df.columns:
            return pd.DataFrame()
        out = df.copy()
        out["ticker"] = out["ticker"].astype(str).str.upper()
        out["_dt"] = pd.to_datetime(out[date_col], utc=True, errors="coerce").dt.floor("D")
        out = out.dropna(subset=["_dt"])
        out = out[(out["_dt"] < cutoff_day) & out["ticker"].isin(u_set)]
        return out

    def _num_col(df: pd.DataFrame, col: str) -> pd.Series:
        if col not in df.columns:
            return pd.Series(0.0, index=df.index, dtype=float)
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    sig = pd.Series(dtype=float)
    if mode in ("skew_rr25_chg", "skew_term_slope"):
        sk = _tbl("skew_cm")
        if not {"rr25_cm30", "rr25_cm60"}.issubset(sk.columns):
            return None
        sk = sk.dropna(subset=["rr25_cm30", "rr25_cm60"])
        if sk.empty:
            return None
        piv60 = sk.pivot_table(index="_dt", columns="ticker", values="rr25_cm60", aggfunc="last").sort_index()
        if mode == "skew_rr25_chg":
            lb = int(p.get("lookback", 20))
            if len(piv60) < lb + 1:
                return None
            sig = piv60.iloc[-1] - piv60.iloc[-(lb + 1)]
        else:
            piv30 = sk.pivot_table(index="_dt", columns="ticker", values="rr25_cm30", aggfunc="last").reindex_like(piv60)
            sig = piv30.iloc[-1] - piv60.iloc[-1]
    elif mode == "vc_borrow_comp":
        gr = _tbl("greek_exposure")
        br = _tbl("borrow")
        if gr.empty or br.empty:
            return None
        gr["vc"] = _num_col(gr, "call_charm") + _num_col(gr, "put_charm")
        gr["vn"] = _num_col(gr, "call_vanna") + _num_col(gr, "put_vanna")
        g_piv = gr.pivot_table(index="_dt", columns="ticker", values="vc", aggfunc="last").sort_index().tail(10).mean()
        v_piv = gr.pivot_table(index="_dt", columns="ticker", values="vn", aggfunc="last").sort_index().tail(10).mean()
        b_piv = br.pivot_table(index="_dt", columns="ticker", values="fee_rate_mean", aggfunc="last").sort_index()
        if len(b_piv) < 20:
            return None
        b_z = (b_piv.iloc[-1] - b_piv.tail(60).mean()) / b_piv.tail(60).std(ddof=1).replace(0.0, np.nan)
        sig = 0.5 * _cs_z_series(g_piv).add(0.5 * _cs_z_series(v_piv), fill_value=0.0).sub(0.6 * _cs_z_series(b_z), fill_value=0.0)
    elif mode == "hip3_borrow_chg":
        br = _tbl("borrow")
        if br.empty:
            return None
        b_piv = br.pivot_table(index="_dt", columns="ticker", values="fee_rate_mean", aggfunc="last").sort_index()
        lb = int(p.get("lookback", 10))
        if len(b_piv) < lb + 5:
            return None
        log_b = pd.DataFrame(np.log1p(b_piv.clip(lower=0.0)), index=b_piv.index, columns=b_piv.columns)
        sig = -log_b.diff(lb).iloc[-1]
    elif mode == "ins_buy_hyst":
        ins = _tbl("insider", date_col="filing_date")
        if ins.empty:
            return None
        ins = ins[ins["_dt"] >= cutoff_day - pd.Timedelta(days=60)]
        if ins.empty:
            return {}
        buy = _num_col(ins, "purchases")
        sell = _num_col(ins, "sells")
        ins["net"] = buy - sell
        ins["tot"] = buy + sell
        grp = ins.groupby("ticker")[["net", "tot"]].sum()
        sig = grp["net"] / (grp["tot"] + 1.0)
    elif mode in ("opt_cpoi_p4", "opt_bb_fade_p3", "opt_bb_20d"):
        ov = _tbl("options_volume")
        if ov.empty:
            return None
        if mode == "opt_cpoi_p4":
            coi = ov.pivot_table(index="_dt", columns="ticker", values="call_open_interest", aggfunc="last").sort_index()
            poi = ov.pivot_table(index="_dt", columns="ticker", values="put_open_interest", aggfunc="last").reindex_like(coi)
            ratio = coi / poi.replace(0.0, np.nan)
            if len(ratio) < 15:
                return None
            sig = (ratio.iloc[-1] - ratio.tail(60).mean()) / ratio.tail(60).std(ddof=1).replace(0.0, np.nan)
        else:
            bp = _num_col(ov, "bullish_premium")
            brp = _num_col(ov, "bearish_premium")
            ov["bb"] = (bp - brp) / (bp + brp + 1e3)
            lb = int(p.get("lookback", 5 if mode == "opt_bb_fade_p3" else 20))
            piv = ov.pivot_table(index="_dt", columns="ticker", values="bb", aggfunc="last").sort_index()
            sig = -piv.tail(lb).mean() if mode == "opt_bb_fade_p3" else piv.tail(lb).mean()
    elif mode in ("earn_pre_opt_surge", "earn_est_cycle_pre_mom", "earn_post_dp_ask_pead", "em_comp_pead"):
        ed = _tbl("earnings_dates", date_col="report_date")
        if ed.empty:
            return None
        last_rep = ed.groupby("ticker")["_dt"].max()
        days_since = (cutoff_day - last_rep).dt.days
        lo, hi = int(p.get("win_lo", 70)), int(p.get("win_hi", 95))
        if mode == "earn_post_dp_ask_pead":
            dp = _tbl("darkpool")
            if dp.empty:
                return None
            in_win = set(days_since[(days_since >= lo) & (days_since <= hi)].index)
            if not in_win:
                return {}
            dp = dp[(dp["_dt"] >= cutoff_day - pd.Timedelta(days=15)) & dp["ticker"].isin(in_win)]
            ask_s = pd.to_numeric(dp["ask_share"], errors="coerce").dropna() if "ask_share" in dp.columns else pd.Series(dtype=float)
            if ask_s.empty:
                return {}
            sig = dp.groupby("ticker")["ask_share"].mean() - 0.5
        elif mode == "earn_pre_opt_surge":
            ov = _tbl("options_volume")
            if ov.empty:
                return None
            in_win = set(days_since[(days_since >= lo) & (days_since <= hi)].index)
            if not in_win:
                return {}
            ov = ov[ov["ticker"].isin(in_win)].sort_values("_dt").groupby("ticker").tail(1)
            cv = pd.to_numeric(ov["avg_7_day_call_volume"], errors="coerce").fillna(0.0) / (pd.to_numeric(ov["avg_30_day_call_volume"], errors="coerce").fillna(0.0) + 1.0)
            pv = pd.to_numeric(ov["avg_7_day_put_volume"], errors="coerce").fillna(0.0) / (pd.to_numeric(ov["avg_30_day_put_volume"], errors="coerce").fillna(0.0) + 1.0)
            sig = pd.Series((cv - pv).to_numpy(dtype=float), index=ov["ticker"].to_numpy(), dtype=float)
        elif mode == "earn_est_cycle_pre_mom":
            yf_c = _pivot_yf(snapshot.yf_daily, "close", cutoff_day)
            if yf_c.empty:
                return None
            in_win = [t for t in days_since[(days_since >= lo) & (days_since <= hi)].index if t in yf_c.columns]
            if not in_win:
                return {}
            sig = _traded_days(yf_c[in_win]).pct_change(int(p.get("mom_win", 20)), fill_method=None).iloc[-1]
        else:
            in_win = set(days_since[(days_since >= 0) & (days_since <= 15)].index)
            yf_c = _pivot_yf(snapshot.yf_daily, "close", cutoff_day)
            if yf_c.empty:
                return None
            if not in_win:
                return {}
            tks = [t for t in in_win if t in yf_c.columns]
            if not tks:
                return {}
            sig = _traded_days(yf_c[tks]).pct_change(15, fill_method=None).iloc[-1]
    else:
        return None

    z = _cs_z_series(sig)
    if z.empty:
        return {}
    raw_out: dict[str, float] = {}
    for tk, val in z.items():
        tk_s = str(tk)
        out_k = _ticker_out_key(tk_s, snapshot)
        if out_k in snapshot.hip3_marks or out_k in snapshot.yf_marks:
            raw_out[out_k] = float(val)
    if not raw_out:
        return {}
    return _clip_scale_weights(raw_out, gross_target=gross, max_weight=max_w, demean=True)


def compute_goal100_target_weights(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    regime_df: pd.DataFrame,
    uw_tables: Mapping[str, pd.DataFrame],
    *,
    as_of_utc: pd.Timestamp,
) -> dict[str, float] | None:
    """Compute strictly causal target weights for one Goal-100 strategy."""
    cutoff_day = _to_utc_ts(as_of_utc).floor("D")
    gate = _eval_gates(spec.params, regime_df, cutoff_day)
    if gate is False:
        return {}
    if gate is None:
        return None

    k = spec.kernel
    if k == "vol_hedged_pair":
        return _kernel_vol_hedged_pair(spec, snapshot, cutoff_day)
    if k == "basket_trend_carry":
        return _kernel_basket_trend_carry(spec, snapshot, cutoff_day)
    if k == "cs_equity_factor":
        return _kernel_cs_equity_factor(spec, snapshot, cutoff_day)
    if k == "cs_crypto_1d_factor":
        return _kernel_cs_crypto_1d_factor(spec, snapshot, cutoff_day)
    if k == "cs_crypto_4h_factor":
        return _kernel_cs_crypto_4h_factor(spec, snapshot, cutoff_day)
    if k == "uw_hip3_factor":
        return _kernel_uw_hip3_factor(spec, snapshot, uw_tables, cutoff_day)
    return None
