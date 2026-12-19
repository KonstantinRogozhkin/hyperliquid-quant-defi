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


def _xs_rank_orth(y, xs, ridge=0.03):
    yr = _xs_rank(y)
    xrs = [_xs_rank(x) for x in xs]
    yv = yr.to_numpy(dtype=np.float64, copy=True)
    xvs = [x.to_numpy(dtype=np.float64, copy=False) for x in xrs]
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


def _project_slow(signal, beta, vol, notional, hours_ms, config):
    sign = float(config.get("sign", 1.0))
    rebal_h = max(1, int(config.get("rebal_h", 48)))
    ema_alpha = float(config.get("ema_alpha", 0.10))
    deadband = float(config.get("deadband", 0.08))
    target_gross = float(config.get("target_gross", 0.90))
    max_w = float(config.get("max_w", 0.14))
    min_assets = int(config.get("min_assets", 8))
    vol_pow = float(config.get("vol_pow", 1.0))
    use_rank = bool(config.get("use_rank", True))

    sig = (signal * sign).replace([np.inf, -np.inf], np.nan)
    liq = notional.astype(float).fillna(0.0).rolling(24, min_periods=1).mean() > 0.0
    sig = sig.where(liq & vol.notna())

    if use_rank:
        u = _xs_rank(sig)
    else:
        u = sig.sub(sig.mean(axis=1), axis=0).div(sig.std(axis=1).replace(0.0, np.nan), axis=0).clip(-2.5, 2.5)
    inv_v = (1.0 / (vol.clip(lower=0.002) ** vol_pow)).where(u.notna()) if vol_pow > 0.0 else pd.DataFrame(1.0, index=u.index, columns=u.columns).where(u.notna())
    raw = (u * inv_v).to_numpy(dtype=np.float64, copy=True)
    bv = beta.to_numpy(dtype=np.float64, copy=False)
    lv = liq.to_numpy(dtype=bool, copy=False)
    epoch_h = np.asarray(hours_ms, dtype=np.int64) // 3_600_000

    T, N = raw.shape
    out = np.zeros((T, N), dtype=np.float64)
    prev = np.zeros(N, dtype=np.float64)
    has_prev = False

    def _neut(xv, b):
        xv = xv - xv.mean()
        bc = b - b.mean()
        bb = float(np.dot(bc, bc))
        if bb > 1e-12:
            xv = xv - (float(np.dot(xv, bc)) / bb) * bc
        xv = xv - xv.mean()
        gross = float(np.abs(xv).sum())
        if gross < 1e-12:
            return None
        xv = xv * (target_gross / gross)
        for _ in range(4):
            xv = np.clip(xv, -max_w, max_w)
            xv = xv - xv.mean()
            if bb > 1e-12:
                xv = xv - (float(np.dot(xv, bc)) / bb) * bc
                xv = xv - xv.mean()
            g = float(np.abs(xv).sum())
            if g > target_gross:
                xv = xv * (target_gross / g)
        return xv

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
        xv = _neut(row[valid], bv[t, valid])
        if xv is None:
            out[t] = prev if has_prev else np.zeros(N, dtype=np.float64)
            continue
        x = np.zeros(N, dtype=np.float64)
        x[valid] = xv
        if has_prev and not lost_valid:
            cand = (1.0 - ema_alpha) * prev + ema_alpha * x
            cv = _neut(cand[valid], bv[t, valid])
            if cv is None:
                out[t] = prev
                continue
            cand = np.zeros(N, dtype=np.float64)
            cand[valid] = cv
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
    op = view.hl_open.astype(float)
    hi = view.hl_high.astype(float)
    lo = view.hl_low.astype(float)
    cl = view.hl_close.astype(float)
    ntl = view.hl_notional.astype(float).fillna(0.0).clip(lower=0.0)
    ret, resid, beta, vol = _causal_btc_resid(cl)

    flip = (np.sign(resid) != np.sign(resid.shift(1))).astype(np.float64).rolling(504, min_periods=168).mean()
    valid = (op > 0) & (hi > 0) & (lo > 0) & (cl > 0)
    v_pk = (np.log((hi / lo).where(valid)) ** 2) / (4.0 * np.log(2.0))
    v_gk = (0.5 * (np.log((hi / lo).where(valid)) ** 2) - (2.0 * np.log(2.0) - 1.0) * (np.log((cl / op).where(valid)) ** 2)).clip(lower=0.0)
    pk_cc = np.log(np.sqrt(v_pk.rolling(168, min_periods=48).mean() + 1e-10) / np.sqrt((ret ** 2).rolling(168, min_periods=48).mean() + 1e-10))
    gk_pk = np.log(np.sqrt(v_gk.rolling(168, min_periods=48).mean() + 1e-10) / np.sqrt(v_pk.rolling(168, min_periods=48).mean() + 1e-10))
    kurt = ret.rolling(504, min_periods=168).kurt().clip(-5.0, 50.0)
    sig = _xs_rank_orth(flip, [kurt, pk_cc, gk_pk])
    return _project_slow(sig, beta, vol, ntl, view.hours, config)
