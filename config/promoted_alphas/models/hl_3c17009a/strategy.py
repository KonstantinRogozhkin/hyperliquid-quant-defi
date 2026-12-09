import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def _xs_rank_centered(df):
    r = df.rank(axis=1, pct=True)
    return r.sub(r.mean(axis=1), axis=0)


def _project_out(sig, beta):
    S = sig.values.astype(float)
    B = beta.values.astype(float)
    out = np.zeros_like(S)
    for i in range(S.shape[0]):
        s = S[i]
        b = B[i]
        m = np.isfinite(s) & np.isfinite(b)
        k = int(m.sum())
        if k < 4:
            continue
        y = s[m]
        if np.all(np.abs(y) < 1e-15):
            continue
        X = np.column_stack([np.ones(k), b[m]])
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        out[i, m] = y - X.dot(coef)
    return pd.DataFrame(out, index=sig.index, columns=sig.columns)


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    idx = close.index
    cols = close.columns

    carry_hl = float(config.get("carry_hl", 72))
    pers_win = int(config.get("pers_win", 168))
    shock_k = float(config.get("shock_k", 0.5))
    beta_win = int(config.get("beta_win", 336))
    vol_win = int(config.get("vol_win", 168))
    smooth_hl = float(config.get("smooth_hl", 24))
    target_gross = float(config.get("target_gross", 0.9))
    max_w = float(config.get("max_w", 0.2))

    px = close.ffill()
    ret = px.pct_change().replace([np.inf, -np.inf], np.nan)
    mkt = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    mkt = mkt.fillna(0.0)

    bmin = max(48, beta_win // 4)
    mx = ret.rolling(beta_win, min_periods=bmin).mean()
    my = mkt.rolling(beta_win, min_periods=bmin).mean()
    mxy = ret.mul(mkt, axis=0).rolling(beta_win, min_periods=bmin).mean()
    myy = (mkt * mkt).rolling(beta_win, min_periods=bmin).mean()
    cov = mxy.sub(mx.mul(my, axis=0))
    var_m = (myy - my * my).where(lambda v: v > 1e-12)
    beta = cov.div(var_m, axis=0).clip(-1.0, 3.0).fillna(1.0)

    resid = ret.sub(beta.mul(mkt, axis=0))
    vol = resid.rolling(vol_win, min_periods=48).std()
    vol_floor = vol.median(axis=1) * 0.3
    vol = vol.clip(lower=vol_floor, axis=0).clip(lower=1e-5)

    rate = view.hl_rate_h.reindex(index=idx, columns=cols).astype(float)
    ema_slow = rate.ewm(halflife=carry_hl, min_periods=24).mean()
    carry = -_xs_rank_centered(ema_slow)

    pers = np.sign(rate).rolling(pers_win, min_periods=48).mean().abs()
    pers = pers.fillna(0.0)

    ema_fast = rate.ewm(halflife=12, min_periods=12).mean()
    ema_long = rate.ewm(halflife=168, min_periods=48).mean()
    rstd = rate.rolling(336, min_periods=72).std()
    rstd = rstd.where(rstd > 1e-12)
    shock = (ema_fast - ema_long).div(rstd)
    shock = shock.replace([np.inf, -np.inf], np.nan).fillna(0.0).abs().clip(upper=5.0)
    damp = 1.0 / (1.0 + shock_k * shock)

    raw = carry * (0.5 + 0.5 * pers) * damp / vol
    raw = raw.replace([np.inf, -np.inf], np.nan)

    proj = _project_out(raw, beta)
    sm = proj.ewm(halflife=smooth_hl, min_periods=1).mean()
    sm = _project_out(sm.where(raw.notna()), beta)

    g = sm.abs().sum(axis=1)
    g = g.where(g > 1e-9)
    w = sm.div(g, axis=0) * target_gross

    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    max_abs = w.abs().max(axis=1)
    sc = (max_w / max_abs).where(max_abs > max_w, 1.0)
    w = w.mul(sc, axis=0)
    gross = w.abs().sum(axis=1)
    sc2 = (1.0 / gross).where(gross > 1.0, 1.0)
    w = w.mul(sc2, axis=0)
    w = w.reindex(index=idx, columns=cols).fillna(0.0)
    return w
