"""Slow Top-3 Return PCA Eigen-Portfolio Residual — slow-turnover strictly causal HyperCore orthogonal alpha."""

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


def _xs_z(df):
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-3.5, 3.5)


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
        xv = row[valid]
        xv = xv - xv.mean()
        b = bv[t, valid]
        b = b - b.mean()
        bb = float(np.dot(b, b))
        if bb > 1e-12:
            xv = xv - (float(np.dot(xv, b)) / bb) * b
        xv = xv - xv.mean()
        gross = float(np.abs(xv).sum())
        if gross < 1e-12:
            out[t] = prev if has_prev else np.zeros(N, dtype=np.float64)
            continue
        xv = xv * (target_gross / gross)
        for _ in range(4):
            xv = np.clip(xv, -max_w, max_w)
            xv = xv - xv.mean()
            g = float(np.abs(xv).sum())
            if g > target_gross:
                xv = xv * (target_gross / g)
        x = np.zeros(N, dtype=np.float64)
        x[valid] = xv
        if has_prev and not lost_valid:
            cand = (1.0 - ema_alpha) * prev + ema_alpha * x
            if int(valid.sum()) > 0:
                cand[valid] = cand[valid] - cand[valid].mean()
            cg = float(np.abs(cand).sum())
            if cg > 1e-12:
                cand = cand * min(1.0, target_gross / cg)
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
    close = view.hl_close
    ntl = view.hl_notional
    ret, _, beta, vol = _causal_btc_resid(close)
    z = (ret / vol).clip(-5.0, 5.0).fillna(0.0)
    zv = z.to_numpy(dtype=np.float64, copy=False)
    y168 = (z.rolling(168, min_periods=72).sum() / np.sqrt(168.0)).to_numpy(dtype=np.float64, copy=False)
    liq = (ntl.astype(float).fillna(0.0).rolling(24, min_periods=1).mean() > 0.0).to_numpy(dtype=bool, copy=False)
    epoch_h = np.asarray(view.hours, dtype=np.int64) // 3_600_000

    W = 336
    K = 3
    shrink = 0.10
    T, N = zv.shape
    sig = np.full((T, N), np.nan, dtype=np.float64)
    last_row = np.full(N, np.nan, dtype=np.float64)
    for t in range(W, T):
        if (int(epoch_h[t]) % 24 != 0) and np.isfinite(last_row).any():
            sig[t] = last_row
            continue
        valid = liq[t] & np.isfinite(y168[t]) & (np.abs(zv[t - W : t]).sum(axis=0) > 1e-8)
        m = int(valid.sum())
        if m < 10:
            last_row = np.full(N, np.nan, dtype=np.float64)
            continue
        Zw = zv[t - W : t, valid]
        Zw = Zw - Zw.mean(axis=0, keepdims=True)
        cov = (Zw.T @ Zw) / float(W)
        d = np.sqrt(np.clip(np.diag(cov), 1e-8, None))
        corr = (1.0 - shrink) * (cov / np.outer(d, d)) + shrink * np.eye(m)
        _, evecs = np.linalg.eigh(corr)
        Vk = evecs[:, -min(K, m - 2) :]
        y_vec = y168[t, valid]
        resid_p = y_vec - Vk @ (Vk.T @ y_vec)
        eta = np.clip(1.0 - np.sum(Vk * Vk, axis=1), 0.1, 1.0)
        row = np.full(N, np.nan, dtype=np.float64)
        row[valid] = np.sqrt(eta) * resid_p
        last_row = row
        sig[t] = row
    sig_df = pd.DataFrame(sig, index=close.index, columns=close.columns)
    r336 = z.rolling(336, min_periods=96).sum() / np.sqrt(336.0)
    sig_orth = _xs_orth(sig_df, [r336])
    return _project_slow(sig_orth, beta, vol, ntl, view.hours, config)
