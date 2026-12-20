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
    T, _ = yv.shape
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


def _project_conc(signal, beta, vol, notional, hours_ms, config):
    sign = float(config.get("sign", 1.0))
    q_frac = float(config.get("q_frac", 0.25))
    q_mode = str(config.get("q_mode", "hard"))
    vol_pow = float(config.get("vol_pow", 0.0))
    rebal_h = max(1, int(config.get("rebal_h", 24)))
    ema_alpha = float(config.get("ema_alpha", 0.12))
    deadband = float(config.get("deadband", 0.08))
    target_gross = float(config.get("target_gross", 0.92))
    max_w = float(config.get("max_w", 0.18))
    min_assets = int(config.get("min_assets", 8))

    sig = (signal * sign).replace([np.inf, -np.inf], np.nan)
    liq = notional.astype(float).fillna(0.0).rolling(24, min_periods=1).mean() > 0.0
    sig = sig.where(liq & vol.notna())
    r = _xs_rank(sig)
    thr = 1.0 - 2.0 * q_frac
    if q_mode == "soft":
        u = (np.sign(r) * (r.abs() - thr).clip(lower=0.0)).where(r.notna())
    else:
        u = pd.DataFrame(
            np.where(r >= thr, 1.0, np.where(r <= -thr, -1.0, 0.0)),
            index=r.index,
            columns=r.columns,
        ).where(r.notna())

    if vol_pow > 0.0:
        inv_v = (1.0 / (vol.clip(lower=0.002) ** vol_pow)).where(u.notna())
    else:
        inv_v = pd.DataFrame(1.0, index=u.index, columns=u.columns).where(u.notna())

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
        for _ in range(5):
            xv = np.clip(xv, -max_w, max_w)
            xv = xv - xv.mean()
            if bb > 1e-12:
                xv = xv - (float(np.dot(xv, bc)) / bb) * bc
                xv = xv - xv.mean()
            g = float(np.abs(xv).sum())
            if g > target_gross:
                xv = xv * (target_gross / g)
        if float(np.abs(xv).sum()) < 1e-12:
            return None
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
        supp = valid & (np.abs(row) > 1e-12)
        mask_use = supp if int(supp.sum()) >= 6 else valid
        xv = _neut(row[mask_use], bv[t, mask_use])
        if xv is None:
            out[t] = prev if has_prev else np.zeros(N, dtype=np.float64)
            continue
        x = np.zeros(N, dtype=np.float64)
        x[mask_use] = xv
        if has_prev and not lost_valid:
            cand = (1.0 - ema_alpha) * prev + ema_alpha * x
            csupp = valid & (np.abs(cand) > 1e-12)
            cmask = csupp if int(csupp.sum()) >= 6 else valid
            cv = _neut(cand[cmask], bv[t, cmask])
            if cv is None:
                out[t] = prev
                continue
            cand = np.zeros(N, dtype=np.float64)
            cand[cmask] = cv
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
    cl = view.hl_close.astype(float)
    ntl = view.hl_notional.astype(float).fillna(0.0).clip(lower=0.0)
    fr = view.hl_rate_h.astype(float).fillna(0.0)
    ret, resid, beta, vol = _causal_btc_resid(cl)

    bar_h = int(config.get("bar_hours", 6))
    win = int(config.get("window_hours", 240))
    mp = max(48, win // 3)
    res_k = resid.rolling(bar_h, min_periods=max(2, bar_h // 2)).sum()
    fr_k = fr.rolling(bar_h, min_periods=max(2, bar_h // 2)).mean()
    raw = fr_k.rolling(win, min_periods=mp).corr(res_k)

    vol336 = ret.rolling(336, min_periods=112).std().clip(lower=1e-4)
    carry_vol = fr.rolling(168, min_periods=48).mean() / vol336
    clamp_brk = (fr.sub(1.25e-5).abs() > 2e-6).astype(float).rolling(336, min_periods=112).mean()
    sig = _xs_rank_orth(raw, [carry_vol, clamp_brk])
    return _project_conc(sig, beta, vol, ntl, view.hours, config)
