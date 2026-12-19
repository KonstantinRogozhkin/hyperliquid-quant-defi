import math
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


def _xs_orth(y, xs, ridge=0.05):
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
        yy = row_y[valid]
        yy = yy - yy.mean()
        X = np.column_stack([xv[t, valid] - xv[t, valid].mean() for xv in xvs])
        sd = X.std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Xn = X / sd
        G = Xn.T @ Xn + ridge * m * np.eye(k)
        coef = np.linalg.solve(G, Xn.T @ yy)
        out[t, valid] = yy - Xn @ coef
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def _neutralize_vec(xv, b, target_gross, max_w):
    b0 = b - b.mean()
    bb = float(np.dot(b0, b0))
    for _ in range(5):
        xv = xv - xv.mean()
        if bb > 1e-12:
            xv = xv - (float(np.dot(xv, b0)) / bb) * b0
        xv = xv - xv.mean()
        g = float(np.abs(xv).sum())
        if g < 1e-12:
            return np.zeros_like(xv)
        xv = xv * (target_gross / g)
        if float(np.max(np.abs(xv))) <= max_w + 1e-9:
            break
        xv = np.clip(xv, -max_w, max_w)
    xv = xv - xv.mean()
    if bb > 1e-12:
        xv = xv - (float(np.dot(xv, b0)) / bb) * b0
    xv = xv - xv.mean()
    g = float(np.abs(xv).sum())
    if g > target_gross:
        xv = xv * (target_gross / g)
    return xv


def _project_slow(signal, beta, vol, notional, hours_ms, config):
    sign = float(config.get("sign", 1.0))
    rebal_h = max(1, int(config.get("rebal_h", 24)))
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
    prev = np.zeros(N, dtype=np.float64)
    has_prev = False
    for t in range(T):
        row = raw[t]
        valid = np.isfinite(row) & lv[t]
        if int(valid.sum()) < min_assets:
            out[t] = 0.0
            prev = np.zeros(N, dtype=np.float64)
            has_prev = False
            continue
        is_rebal = (not has_prev) or (int(epoch_h[t]) % rebal_h == 0)
        lost_valid = has_prev and bool(np.any((np.abs(prev) > 1e-9) & (~valid)))
        if not is_rebal and not lost_valid:
            out[t] = prev
            continue
        xv = _neutralize_vec(row[valid].copy(), bv[t, valid], target_gross, max_w)
        if float(np.abs(xv).sum()) < 1e-12:
            out[t] = prev if has_prev else np.zeros(N, dtype=np.float64)
            continue
        x = np.zeros(N, dtype=np.float64)
        x[valid] = xv
        if has_prev and not lost_valid:
            cand_v = _neutralize_vec(
                (1.0 - ema_alpha) * prev[valid] + ema_alpha * xv,
                bv[t, valid],
                target_gross,
                max_w,
            )
            cand = np.zeros(N, dtype=np.float64)
            cand[valid] = cand_v
            if float(np.abs(cand - prev).sum()) < deadband:
                out[t] = prev
                continue
            prev = cand
        else:
            prev = x
        has_prev = True
        out[t] = prev
    return pd.DataFrame(out, index=signal.index, columns=signal.columns)


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    ntl = view.hl_notional.astype(float).fillna(0.0).clip(lower=0.0)
    _, resid, beta, vol = _causal_btc_resid(close)
    r72 = resid.rolling(72, min_periods=24).sum() / (vol * math.sqrt(72.0))
    r168 = resid.rolling(168, min_periods=48).sum() / (vol * math.sqrt(168.0))
    r336 = resid.rolling(336, min_periods=96).sum() / (vol * math.sqrt(336.0))
    r504 = resid.rolling(504, min_periods=144).sum() / (vol * math.sqrt(504.0))
    pf336 = (resid > 0.0).astype(float).rolling(336, min_periods=96).mean()
    u72, u168, u336, u504 = _xs_rank(r72), _xs_rank(r168), _xs_rank(r336), _xs_rank(r504)
    coh = (u72 * u168 + u168 * u336 + u336 * u504) / 3.0
    sig = _xs_orth(coh, [r168, r336, r504, pf336]).ewm(span=168, min_periods=72).mean()
    return _project_slow(sig, beta, vol, ntl, view.hours, config)
