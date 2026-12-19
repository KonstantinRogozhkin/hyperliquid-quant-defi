import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def _causal_btc_resid(close, beta_win=168):
    c = close.astype(float).where(close.astype(float) > 0.0)
    ret = np.log(c).diff().clip(-0.4, 0.4)
    mkt = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    var_m = mkt.rolling(beta_win, min_periods=48).var().replace(0.0, np.nan)
    cov_im = ret.rolling(beta_win, min_periods=48).cov(mkt)
    beta = cov_im.div(var_m, axis=0).clip(-1.0, 4.0).fillna(0.0)
    resid = ret.sub(beta.mul(mkt, axis=0))
    vol = resid.rolling(beta_win, min_periods=48).std().clip(lower=0.002)
    return ret, resid, beta, vol


def _xs_rank(df):
    return 2.0 * df.rank(axis=1, pct=True) - 1.0


def _xs_orth(y, xs, ridge=0.02):
    yv = y.to_numpy(dtype=np.float64, copy=True)
    xvs = [x.to_numpy(dtype=np.float64, copy=False) for x in xs]
    T, N = yv.shape
    out = np.full_like(yv, np.nan)
    k = len(xvs)
    for t in range(T):
        row_y = yv[t]
        valid = np.isfinite(row_y)
        for xv in xvs:
            valid &= np.isfinite(xv[t])
        m = int(valid.sum())
        if m < k + 4:
            continue
        yy = row_y[valid] - row_y[valid].mean()
        X = np.column_stack([xv[t, valid] - xv[t, valid].mean() for xv in xvs])
        sd = X.std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Xn = X / sd
        G = Xn.T @ Xn + ridge * m * np.eye(k)
        coef = np.linalg.solve(G, Xn.T @ yy)
        out[t, valid] = yy - Xn @ coef
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def _neutralize_vec(xv, bv, target_gross, max_w):
    x = xv.copy()
    b = bv - bv.mean()
    bb = float(np.dot(b, b))
    for _ in range(6):
        x = x - x.mean()
        if bb > 1e-12:
            x = x - (float(np.dot(x, b)) / bb) * b
        x = x - x.mean()
        g = float(np.abs(x).sum())
        if g <= 1e-12:
            return np.zeros_like(x)
        x = np.clip(x * (target_gross / g), -max_w, max_w)
    x = x - x.mean()
    if bb > 1e-12:
        x = x - (float(np.dot(x, b)) / bb) * b
    x = x - x.mean()
    g = float(np.abs(x).sum())
    if g <= 1e-12:
        return np.zeros_like(x)
    scale = min(target_gross / g, max_w / max(float(np.max(np.abs(x))), 1e-12))
    return x * scale


def _project_slow(signal, beta, vol, notional, hours_ms, config):
    sign = float(config.get("sign", 1.0))
    rebal_h = max(1, int(config.get("rebal_h", 48)))
    ema_alpha = float(config.get("ema_alpha", 0.10))
    deadband = float(config.get("deadband", 0.08))
    target_gross = float(config.get("target_gross", 0.90))
    max_w = float(config.get("max_w", 0.14))
    min_assets = int(config.get("min_assets", 8))

    sig = (signal * sign).replace([np.inf, -np.inf], np.nan)
    liq = notional.astype(float).fillna(0.0).rolling(24, min_periods=1).mean() > 0.0
    sig = sig.where(liq & vol.notna())

    u = _xs_rank(sig)
    inv_v = (1.0 / vol.clip(lower=0.002)).where(u.notna())
    raw = (u * inv_v).to_numpy(dtype=np.float64, copy=True)
    bv = beta.to_numpy(dtype=np.float64, copy=False)
    lv = liq.to_numpy(dtype=bool, copy=False)
    epoch_h = np.asarray(hours_ms, dtype=np.int64) // 3_600_000

    T, N = raw.shape
    out = np.zeros((T, N), dtype=np.float64)
    cur = np.zeros(N, dtype=np.float64)
    ema = np.zeros(N, dtype=np.float64)
    initialized = False

    for t in range(T):
        row = raw[t]
        valid = np.isfinite(row) & lv[t]
        if int(valid.sum()) < min_assets:
            out[t] = 0.0
            cur = np.zeros(N, dtype=np.float64)
            ema = np.zeros(N, dtype=np.float64)
            initialized = False
            continue
        is_rebal = (not initialized) or (int(epoch_h[t]) % rebal_h == 0)
        lost_valid = initialized and bool(np.any((np.abs(cur) > 1e-9) & (~valid)))
        if not is_rebal and not lost_valid:
            out[t] = cur
            continue
        xv = _neutralize_vec(row[valid], bv[t, valid], target_gross, max_w)
        if float(np.abs(xv).sum()) <= 1e-12:
            out[t] = cur
            continue
        tgt = np.zeros(N, dtype=np.float64)
        tgt[valid] = xv
        if not initialized or lost_valid:
            ema = tgt.copy()
            cur = tgt.copy()
            initialized = True
        else:
            ema = (1.0 - ema_alpha) * ema + ema_alpha * tgt
            cand = np.zeros(N, dtype=np.float64)
            cand[valid] = _neutralize_vec(ema[valid], bv[t, valid], target_gross, max_w)
            if float(np.abs(cand - cur).sum()) >= deadband:
                cur = cand
        out[t] = cur
    return pd.DataFrame(out, index=signal.index, columns=signal.columns)


def generate_weights(view, config):
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    ntl = view.hl_notional.astype(float).fillna(0.0).clip(lower=0.0)
    rate = view.hl_rate_h.astype(float).fillna(0.0)
    trd = view.hl_trades.astype(float)
    ret, resid, beta, vol = _causal_btc_resid(close)

    vol336 = ret.rolling(336, min_periods=112).std().clip(lower=1e-4)
    cv = (-rate.rolling(168, min_periods=72).mean() / vol336).replace([np.inf, -np.inf], np.nan)
    lk = (-ret.rolling(504, min_periods=168).kurt().clip(-5.0, 50.0)).replace([np.inf, -np.inf], np.nan)
    ats = (ntl / trd.clip(lower=1.0)).where(trd > 0.0)
    w_ats = np.log((ats.rolling(72, min_periods=24).mean() + 1.0) / (ats.rolling(336, min_periods=112).mean() + 1.0))

    ltrd = np.log(trd.clip(lower=1.0))
    raw = resid.abs().rolling(504, min_periods=252).corr(ltrd)
    sig = _xs_orth(_xs_rank(raw), [_xs_rank(vol), _xs_rank(cv), _xs_rank(lk), _xs_rank(w_ats)])
    return _project_slow(sig, beta, vol, ntl, view.hours, config)
