import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def _rolling_2f_ols(lret, win, min_p):
    if "BTC" not in lret.columns or "ETH" not in lret.columns:
        nan_df = pd.DataFrame(np.nan, index=lret.index, columns=lret.columns)
        return {"beta_btc": nan_df, "eps": nan_df}
    btc = lret["BTC"].astype(float)
    eth = lret["ETH"].astype(float)
    ok_b = btc.notna().astype(float).rolling(win, min_periods=1).sum() >= min_p
    ok_e = eth.notna().astype(float).rolling(win, min_periods=1).sum() >= min_p
    sxx = btc.rolling(win, min_periods=min_p).var().fillna(0.0).to_numpy(dtype=float)
    syy = eth.rolling(win, min_periods=min_p).var().fillna(0.0).to_numpy(dtype=float)
    sxy = btc.rolling(win, min_periods=min_p).cov(eth).fillna(0.0).to_numpy(dtype=float)
    mb = btc.rolling(win, min_periods=min_p).mean().fillna(0.0).to_numpy(dtype=float)
    me = eth.rolling(win, min_periods=min_p).mean().fillna(0.0).to_numpy(dtype=float)
    bv = btc.fillna(0.0).to_numpy(dtype=float)
    ev = eth.fillna(0.0).to_numpy(dtype=float)
    det = (sxx + 1e-8) * (syy + 1e-8) - sxy * sxy
    arr = lret.to_numpy(dtype=float)
    T, N = arr.shape
    beta1 = np.full((T, N), np.nan, dtype=float)
    beta2 = np.full((T, N), np.nan, dtype=float)
    alpha = np.full((T, N), np.nan, dtype=float)
    r2 = np.full((T, N), np.nan, dtype=float)
    ok_base = (ok_b & ok_e).to_numpy(dtype=bool) & (det > 1e-16)
    for j in range(N):
        s_col = lret.iloc[:, j]
        cnt = s_col.notna().astype(float).rolling(win, min_periods=1).sum().to_numpy(dtype=float)
        ok_j = ok_base & (cnt >= min_p)
        if not np.any(ok_j):
            continue
        sxb = s_col.rolling(win, min_periods=min_p).cov(btc).fillna(0.0).to_numpy(dtype=float)
        sye = s_col.rolling(win, min_periods=min_p).cov(eth).fillna(0.0).to_numpy(dtype=float)
        mi = s_col.rolling(win, min_periods=min_p).mean().fillna(0.0).to_numpy(dtype=float)
        vi = s_col.rolling(win, min_periods=min_p).var().fillna(0.0).to_numpy(dtype=float)
        b1 = ((syy + 1e-8) * sxb - sxy * sye) / np.where(det > 1e-16, det, 1.0)
        b2 = ((sxx + 1e-8) * sye - sxy * sxb) / np.where(det > 1e-16, det, 1.0)
        a0 = mi - b1 * mb - b2 * me
        var_hat = b1 * b1 * sxx + b2 * b2 * syy + 2.0 * b1 * b2 * sxy
        r2_j = np.clip(var_hat / np.maximum(vi, 1e-12), 0.0, 1.0)
        beta1[ok_j, j] = b1[ok_j]
        beta2[ok_j, j] = b2[ok_j]
        alpha[ok_j, j] = a0[ok_j]
        r2[ok_j, j] = r2_j[ok_j]
    valid = np.isfinite(beta1) & np.isfinite(beta2)
    eps = np.where(np.isfinite(arr), arr - (alpha + beta1 * bv[:, None] + beta2 * ev[:, None]), np.nan)
    pure = valid & (r2 < 0.995)
    return {
        "beta_btc": pd.DataFrame(np.where(valid, np.clip(beta1, -2.0, 4.0), np.nan), index=lret.index, columns=lret.columns),
        "eps": pd.DataFrame(np.where(pure, eps, np.nan), index=lret.index, columns=lret.columns),
    }


def generate_weights(view, config):
    """Helium Wave-2 Slow XS (dbeta_btc_2f, BTC-beta-neutral, zero-sum, unit gross)."""
    coins = [str(x) for x in view.coins]
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    if "BTC" not in close.columns or len(close) == 0:
        return pd.DataFrame(0.0, index=close.index, columns=coins)

    rebal_h = max(1, int(config.get("rebal_h", 48)))
    ema_alpha = float(config.get("ema_alpha", 0.02))
    deadband = float(config.get("deadband", 0.1))
    max_w = float(config.get("max_w", 0.16))
    min_coins = int(config.get("min_coins", 8))

    lret = np.log(close).diff().clip(-0.40, 0.40)
    ret1 = np.log(close).diff().clip(-0.5, 0.5)
    notional = view.hl_notional.astype(float).fillna(0.0).clip(lower=0.0)
    btc = ret1["BTC"].fillna(0.0)
    b72 = ret1.rolling(72, min_periods=24).cov(btc).div(btc.rolling(72, min_periods=24).var().clip(lower=1e-12), axis=0)
    b168 = ret1.rolling(168, min_periods=48).cov(btc).div(btc.rolling(168, min_periods=48).var().clip(lower=1e-12), axis=0)
    beta_btc = (0.5 * b72.fillna(b168) + 0.5 * b168).replace([np.inf, -np.inf], np.nan).clip(-1.0, 4.0)
    resid = ret1 - beta_btc.mul(btc, axis=0)
    vol72 = resid.rolling(72, min_periods=24).std().clip(lower=0.002)
    day_ntl = notional.rolling(24, min_periods=12).sum()

    ws, mps = int(config.get("win_short", 168)), int(config.get("min_p_short", 60))
    wl, mpl = int(config.get("win_long", 504)), int(config.get("min_p_long", 180))
    sig = _rolling_2f_ols(lret, ws, mps)["beta_btc"] - _rolling_2f_ols(lret, wl, mpl)["beta_btc"]
    sig = sig.reindex(index=close.index, columns=coins).replace([np.inf, -np.inf], np.nan)
    bv_arr = (close.notna() & beta_btc.notna() & vol72.notna() & (day_ntl > 0.0)).to_numpy(dtype=bool)
    sr_arr = sig.to_numpy(dtype=float)
    vol_arr = vol72.to_numpy(dtype=float)
    b_arr = beta_btc.fillna(1.0).to_numpy(dtype=float)

    idx_vals = np.asarray(close.index, dtype=np.int64)
    if len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000:
        epoch_h = idx_vals // 3_600_000
    else:
        epoch_h = np.arange(len(close), dtype=np.int64)
    reb_idx = np.flatnonzero((epoch_h % rebal_h) == 0)
    T, N = sr_arr.shape
    n_reb = len(reb_idx)
    if n_reb == 0:
        return pd.DataFrame(0.0, index=close.index, columns=coins)

    bv = bv_arr[reb_idx]
    sr = sr_arr[reb_idx]
    m = bv & np.isfinite(sr)
    ok_row = m.sum(axis=1) >= min_coins
    m &= ok_row[:, None]

    x = np.zeros((n_reb, N), dtype=float)
    for i in range(n_reb):
        if not ok_row[i]:
            continue
        mi = m[i]
        vi = sr[i, mi]
        n_i = len(vi)
        order = np.argsort(vi, kind="mergesort")
        ranks = np.empty(n_i, dtype=float)
        ranks[order] = (np.arange(n_i, dtype=float) + 0.5) / n_i
        x[i, mi] = 2.0 * ranks - 1.0

    vr = np.where(m, np.maximum(vol_arr[reb_idx], 0.002), 1.0)
    x = np.where(m, x / vr, 0.0)
    b = b_arr[reb_idx]
    cnt_safe = np.maximum(m.sum(axis=1, keepdims=True), 1)
    bm = np.where(m, b, 0.0).sum(axis=1, keepdims=True) / cnt_safe
    bc = np.where(m, b - bm, 0.0)
    b_den = np.sum(bc * bc, axis=1, keepdims=True)
    b_den_ok = b_den > 1e-12

    for _ in range(6):
        xm = x.sum(axis=1, keepdims=True) / cnt_safe
        x = np.where(m, x - xm, 0.0)
        dot = np.sum(x * bc, axis=1, keepdims=True)
        coef = np.where(b_den_ok, dot / np.where(b_den_ok, b_den, 1.0), 0.0)
        x = np.where(m, x - bc * coef, 0.0)
        xm = x.sum(axis=1, keepdims=True) / cnt_safe
        x = np.where(m, x - xm, 0.0)
        g = np.sum(np.abs(x), axis=1, keepdims=True)
        g_ok = g > 1e-12
        x = np.where(g_ok, np.clip(x / np.where(g_ok, g, 1.0), -max_w, max_w), x)

    xm = x.sum(axis=1, keepdims=True) / cnt_safe
    x = np.where(m, x - xm, 0.0)
    dot = np.sum(x * bc, axis=1, keepdims=True)
    coef = np.where(b_den_ok, dot / np.where(b_den_ok, b_den, 1.0), 0.0)
    x = np.where(m, x - bc * coef, 0.0)
    xm = x.sum(axis=1, keepdims=True) / cnt_safe
    x = np.where(m, x - xm, 0.0)
    g = np.sum(np.abs(x), axis=1, keepdims=True)
    mx = np.maximum(np.max(np.abs(x), axis=1, keepdims=True), 1e-12)
    sc = np.minimum(1.0 / np.where(g > 1e-12, g, 1.0), max_w / mx)
    raw_r = np.where((g > 1e-12) & ok_row[:, None], x * sc, 0.0)

    step_alpha = 1.0 - (1.0 - min(1.0, max(0.002, ema_alpha))) ** max(1, rebal_h)
    out_r = np.zeros((n_reb, N), dtype=float)
    cur = np.zeros(N, dtype=float)
    ema = np.zeros(N, dtype=float)
    init = False
    for i in range(n_reb):
        tgt = raw_r[i]
        gt = float(np.abs(tgt).sum())
        if not init and gt > 1e-8:
            ema = tgt.copy()
            init = True
        elif init and gt > 1e-8:
            ema = step_alpha * tgt + (1.0 - step_alpha) * ema
        elif init and gt <= 1e-8:
            ema = np.zeros(N, dtype=float)
        cand = ema.copy()
        act_c = np.abs(cand) > 1e-9
        if int(act_c.sum()) >= min_coins:
            xa = cand[act_c]
            xa = xa - xa.mean()
            ba = b[i, act_c]
            bca = ba - ba.mean()
            dena = float(np.dot(bca, bca))
            if dena > 1e-12:
                xa = xa - bca * (float(np.dot(xa, bca)) / dena)
            xa = xa - xa.mean()
            ga = float(np.abs(xa).sum())
            if ga > 1e-12:
                xa = xa / ga
                for _ in range(4):
                    if np.max(np.abs(xa)) <= max_w + 1e-12:
                        break
                    xa = np.clip(xa, -max_w, max_w)
                    xa = xa - xa.mean()
                    ga2 = float(np.abs(xa).sum())
                    if ga2 > 1e-12:
                        xa = xa / ga2
                xa = xa - xa.mean()
                xa = xa / float(np.abs(xa).sum())
                cand = np.zeros(N, dtype=float)
                cand[act_c] = xa
            else:
                cand = np.zeros(N, dtype=float)
        else:
            cand = np.zeros(N, dtype=float)
        if float(np.abs(cand - cur).sum()) >= deadband or (float(np.abs(cand).sum()) <= 1e-9 and float(np.abs(cur).sum()) > 1e-9):
            cur = cand
        out_r[i] = cur

    w_full = np.zeros((T, N), dtype=float)
    for i in range(n_reb):
        t0 = int(reb_idx[i])
        t1 = int(reb_idx[i + 1]) if i + 1 < n_reb else T
        row = out_r[i]
        rg = float(np.abs(row).sum())
        if rg > 1e-8:
            w_full[t0:t1] = row / rg
    return pd.DataFrame(w_full, index=close.index, columns=coins)
