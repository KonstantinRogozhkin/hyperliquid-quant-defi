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

    def neut(xv, b):
        xv = xv - xv.mean()
        bc = b - b.mean()
        bb = float(np.dot(bc, bc))
        if bb > 1e-12:
            xv = xv - (float(np.dot(xv, bc)) / bb) * bc
        return xv - xv.mean()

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
        b = bv[t, valid]
        xv = neut(row[valid], b)
        gross = float(np.abs(xv).sum())
        if gross < 1e-12:
            out[t] = prev if has_prev else np.zeros(N, dtype=np.float64)
            continue
        xv = xv * (target_gross / gross)
        for _ in range(5):
            xv = np.clip(xv, -max_w, max_w)
            xv = neut(xv, b)
            g = float(np.abs(xv).sum())
            if g > target_gross:
                xv = xv * (target_gross / g)
        x = np.zeros(N, dtype=np.float64)
        x[valid] = xv
        if has_prev and not lost_valid:
            cand = (1.0 - ema_alpha) * prev + ema_alpha * x
            cv = neut(cand[valid], b)
            cv = np.clip(cv, -max_w, max_w)
            cv = neut(cv, b)
            cg = float(np.abs(cv).sum())
            if cg > 1e-12:
                cv = cv * min(1.0, target_gross / cg)
            cand_full = np.zeros(N, dtype=np.float64)
            cand_full[valid] = cv
            if float(np.abs(cand_full - prev).sum()) < deadband:
                out[t] = prev
                continue
            prev = cand_full
        else:
            prev = x
        has_prev = True
        out[t] = prev
    return pd.DataFrame(out, index=signal.index, columns=signal.columns)


def generate_weights(view, config):
    close = view.hl_close
    ntl = view.hl_notional.astype(float).fillna(0.0).clip(lower=0.0)
    ret, _, beta, vol = _causal_btc_resid(close)
    z = (ret.fillna(0.0) / vol).clip(-5.0, 5.0).fillna(0.0)
    zv = z.to_numpy(dtype=np.float64, copy=False)
    liq = (ntl.rolling(24, min_periods=1).mean() > 0.0).to_numpy(dtype=bool, copy=False)
    epoch_h = np.asarray(view.hours, dtype=np.int64) // 3_600_000

    W = 336
    L = 1
    T, N = zv.shape
    sig = np.full((T, N), np.nan, dtype=np.float64)
    last_row = np.full(N, np.nan, dtype=np.float64)
    for t in range(W + 6, T):
        if (int(epoch_h[t]) % 24 != 0) and np.isfinite(last_row).any():
            sig[t] = last_row
            continue
        valid = liq[t] & (np.abs(zv[t - W : t]).sum(axis=0) > 1e-8)
        m = int(valid.sum())
        if m < 8:
            last_row = np.full(N, np.nan, dtype=np.float64)
            continue
        Zp = zv[t - W - L : t - L, valid]
        Zc = zv[t - W : t, valid]
        Zp = Zp - Zp.mean(axis=0, keepdims=True)
        Zc = Zc - Zc.mean(axis=0, keepdims=True)
        sp = np.sqrt(np.clip((Zp * Zp).mean(axis=0), 1e-8, None))
        sc = np.sqrt(np.clip((Zc * Zc).mean(axis=0), 1e-8, None))
        M = (Zp.T @ Zc) / (float(W) * np.outer(sp, sc))
        np.fill_diagonal(M, 0.0)
        row = np.full(N, np.nan, dtype=np.float64)
        row[valid] = M.sum(axis=0) / float(m - 1)
        last_row = row
        sig[t] = row

    sig_df = pd.DataFrame(sig, index=close.index, columns=close.columns)
    sig_orth = _xs_orth(sig_df, [beta, vol])
    return _project_slow(sig_orth, beta, vol, ntl, view.hours, config)
