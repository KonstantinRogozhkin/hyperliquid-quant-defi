import math
import numpy as np
import pandas as pd
from scipy.special import erf

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Wave-3 2F Ridge Residual MFB: [BNB,AVAX] vs [BTC,ETH], BVC signed orderflow (168h), zero-mean z-score."""
    C = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    O = view.hl_open.astype(float).where(view.hl_open.astype(float) > 0.0)
    H = view.hl_high.astype(float).where(view.hl_high.astype(float) > 0.0)
    L = view.hl_low.astype(float).where(view.hl_low.astype(float) > 0.0)
    ntl = view.hl_notional.astype(float).fillna(0.0).clip(lower=0.0)
    cols = list(C.columns)
    cidx = {c: i for i, c in enumerate(cols)}
    T, N = len(C), len(cols)
    out = pd.DataFrame(0.0, index=C.index, columns=cols)
    if T == 0:
        return out

    leg_a = list(config.get("leg_a", ['BNB', 'AVAX']))
    factors = list(config.get("factors", ['BTC', 'ETH']))
    ridge = float(config.get("ridge", 0.25))
    beta_h = int(config.get("beta_hours", 336))
    sm_h = int(config.get("smooth_hours", 12))
    norm_h = int(config.get("norm_hours", 336))
    sign_dir = float(config.get("sign", -1.0))
    rebal_h = max(1, int(config.get("rebal_h", 24)))
    ema_alpha = float(config.get("ema_alpha", 0.15))
    deadband = float(config.get("deadband", 0.08))
    scale = float(config.get("scale", 0.68))
    max_abs_u = float(config.get("max_abs_u", 0.35))
    pos_mode = str(config.get("pos_mode", "tanh"))

    if any(c not in C.columns for c in leg_a) or any(f not in C.columns for f in factors):
        return out

    idx_vals = np.asarray(C.index, dtype=np.int64)
    bar_h = max(1, int(round(float(np.median(np.diff(idx_vals))) / 3_600_000.0))) if len(idx_vals) >= 2 else 1
    def wb(h):
        return max(2, h // bar_h)

    lret = np.log(C).diff().clip(-0.4, 0.4)
    ln_co = np.log((C / O).clip(lower=1e-6)).fillna(0.0)
    sig_bar = lret.rolling(wb(72), min_periods=wb(24)).std().clip(lower=1e-4)
    z_bar = (ln_co / sig_bar).clip(-5.0, 5.0).fillna(0.0)
    bvc_sign = pd.DataFrame(erf(z_bar.to_numpy(dtype=float) / math.sqrt(2.0)), index=C.index, columns=C.columns)
    fmat = (bvc_sign * np.log1p(ntl)).rolling(wb(168), min_periods=wb(56)).mean()

    ok_a = C[leg_a].notna().to_numpy(dtype=bool)
    ok_f = C[factors].notna().to_numpy(dtype=bool)
    valid_base = (ok_a.sum(axis=1) == len(leg_a)) & (ok_f.sum(axis=1) == len(factors))
    wa = np.where(ok_a, 1.0 / float(len(leg_a)), 0.0)
    y = pd.Series((lret[leg_a].fillna(0.0).to_numpy(dtype=float) * wa).sum(axis=1), index=C.index)

    K = len(factors)
    bw = max(12, beta_h // bar_h)
    mp = max(6, bw // 2)
    cov_xx = np.zeros((T, K, K), dtype=float)
    cov_xy = np.zeros((T, K), dtype=float)
    ok = y.notna().astype(float).rolling(bw, min_periods=1).sum().to_numpy(dtype=float) >= mp
    for i, fi in enumerate(factors):
        xi = lret[fi]
        ok &= xi.notna().astype(float).rolling(bw, min_periods=1).sum().to_numpy(dtype=float) >= mp
        cov_xy[:, i] = np.nan_to_num(y.rolling(bw, min_periods=mp).cov(xi).to_numpy(dtype=float), nan=0.0)
        for j in range(i, K):
            cij = np.nan_to_num(xi.rolling(bw, min_periods=mp).cov(lret[factors[j]]).to_numpy(dtype=float), nan=0.0)
            cov_xx[:, i, j] = cij
            cov_xx[:, j, i] = cij
    tr = np.trace(cov_xx, axis1=1, axis2=2) / float(K)
    lam = np.maximum(ridge * tr, 1e-12)
    A = cov_xx.copy()
    didx = np.arange(K)
    A[:, didx, didx] += lam[:, None]
    betas = np.clip(np.linalg.solve(A, cov_xy[:, :, None])[:, :, 0], -0.5, 1.8)
    betas[~ok] = np.nan
    betas_lag = np.full_like(betas, np.nan)
    betas_lag[1:] = betas[:-1]
    valid = np.all(np.isfinite(betas_lag), axis=1) & valid_base
    betas_lag[~valid] = 0.0

    u = np.zeros((T, N), dtype=float)
    for j, c in enumerate(leg_a):
        u[:, cidx[c]] += wa[:, j]
    for k, f in enumerate(factors):
        u[:, cidx[f]] -= betas_lag[:, k]
    u[:, cidx[factors[0]]] -= u.sum(axis=1)
    u[~valid] = 0.0

    g = np.abs(u).sum(axis=1)
    nz = g > 1e-12
    u_unit = np.zeros_like(u)
    if np.any(nz):
        arr = u[nz] / g[nz, None]
        for _ in range(8):
            arr = np.clip(arr, -max_abs_u, max_abs_u)
            pos_m = np.maximum(arr, 0.0)
            neg_m = np.minimum(arr, 0.0)
            sp = pos_m.sum(axis=1, keepdims=True)
            sn = -neg_m.sum(axis=1, keepdims=True)
            good = np.minimum(sp, sn)[:, 0] > 1e-12
            arr = np.where(good[:, None], np.where(arr > 0, pos_m * (0.5 / np.maximum(sp, 1e-12)), neg_m * (0.5 / np.maximum(sn, 1e-12))), 0.0)
            if float(np.abs(arr).max()) <= max_abs_u + 1e-12:
                break
        g2 = np.abs(arr).sum(axis=1, keepdims=True)
        u_unit[nz] = np.where(g2 > 1e-12, arr / np.maximum(g2, 1e-12), 0.0)

    bpos = np.clip(betas_lag, 0.0, 2.0)
    bsum = bpos.sum(axis=1, keepdims=True)
    af_w = np.where(bsum > 1e-6, bpos / np.maximum(bsum, 1e-6), 1.0 / float(K))
    fa = (fmat[leg_a].fillna(0.0).to_numpy(dtype=float) * wa).sum(axis=1)
    fb = (fmat[factors].fillna(0.0).to_numpy(dtype=float) * af_w).sum(axis=1)
    dv = pd.Series(fa - fb, index=C.index).where(valid)
    ws = max(1, sm_h // bar_h)
    wn = max(12, norm_h // bar_h)
    fast = dv.rolling(ws, min_periods=max(1, ws // 2)).mean() if ws > 1 else dv
    mu = dv.rolling(wn, min_periods=max(12, wn // 3)).mean()
    sd = dv.rolling(wn, min_periods=max(12, wn // 3)).std().replace(0.0, np.nan)
    zv = (((fast - mu) / sd).clip(-5.0, 5.0).to_numpy(dtype=float)) * sign_dir

    epoch_h = (idx_vals // 3_600_000) if (len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000) else np.arange(T, dtype=np.int64)
    step_idx = np.flatnonzero((epoch_h % rebal_h) == 0)
    if len(step_idx) == 0:
        return out
    z_step = zv[step_idx]
    p_step = np.zeros(len(z_step), dtype=float)
    cur_z = np.nan
    cur_p = 0.0
    for k, val in enumerate(z_step):
        if np.isfinite(val):
            cur_z = float(val) if not np.isfinite(cur_z) else (ema_alpha * float(val) + (1.0 - ema_alpha) * cur_z)
            if pos_mode == "tanh":
                tgt = math.tanh(cur_z / 0.8)
            else:
                tgt = 1.0 if cur_z > 0.08 else (-1.0 if cur_z < -0.08 else 0.0)
            if abs(tgt - cur_p) >= deadband or abs(cur_p) < 1e-9:
                cur_p = tgt
        else:
            cur_z = np.nan
            cur_p = 0.0
        p_step[k] = cur_p

    pos = np.repeat(p_step, np.diff(np.append(step_idx, T)))
    if step_idx[0] > 0:
        pos = np.concatenate([np.zeros(int(step_idx[0]), dtype=float), pos])
    pos = np.where(valid & (np.abs(pos) > 1e-6), pos, 0.0)
    w_arr = u_unit * (pos[:, None] * scale)
    return pd.DataFrame(w_arr, index=C.index, columns=cols).fillna(0.0)
