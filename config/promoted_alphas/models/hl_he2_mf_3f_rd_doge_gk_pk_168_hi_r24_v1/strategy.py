import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Helium Wave-2 MFB (mf_3f_ridge, gk_pk_168, leg_a=['DOGE'] vs leg_b=['BTC', 'ETH', 'SOL'], rebal=24h)."""
    C = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    O = view.hl_open.astype(float).where(view.hl_open.astype(float) > 0.0)
    H = view.hl_high.astype(float).where(view.hl_high.astype(float) > 0.0)
    L = view.hl_low.astype(float).where(view.hl_low.astype(float) > 0.0)
    cols = list(C.columns)
    cidx = {c: i for i, c in enumerate(cols)}
    T, N = len(C), len(cols)
    out = pd.DataFrame(0.0, index=C.index, columns=cols)
    if T == 0:
        return out

    leg_a = list(config.get("leg_a", ['DOGE']))
    factors = list(config.get("factors", ['BTC', 'ETH', 'SOL']))
    ridge = float(config.get("ridge", 0.25))
    beta_h = int(config.get("beta_hours", 336))
    sm_h = int(config.get("smooth_hours", 42))
    norm_h = int(config.get("norm_hours", 336))
    sign_dir = float(config.get("sign", 1))
    z_ent = float(config.get("z_entry", 0.02))
    rebal_h = max(1, int(config.get("rebal_h", 24)))
    scale = float(config.get("scale", 0.48))
    max_abs_u = float(config.get("max_abs_u", 0.5))

    idx_vals = np.asarray(C.index, dtype=np.int64)
    bar_h = max(1, int(round(float(np.median(np.diff(idx_vals))) / 3_600_000.0))) if len(idx_vals) >= 2 else 1
    def wb(h):
        return max(2, h // bar_h)

    lret = np.log(C).diff().clip(-0.4, 0.4)
    ln_hl = np.log((H / L).clip(lower=1.0)).fillna(0.0); ln_co = np.log((C / O).clip(lower=1e-6)).fillna(0.0); gv = np.sqrt((0.5 * ln_hl * ln_hl - (2.0 * np.log(2.0) - 1.0) * ln_co * ln_co).clip(lower=1e-12)); pk = ln_hl / (2.0 * np.sqrt(np.log(2.0))); fmat = np.log((gv.rolling(wb(168), min_periods=wb(56)).mean() + 1e-6) / (pk.rolling(wb(168), min_periods=wb(56)).mean() + 1e-6))
    coin_t = leg_a[0]
    if coin_t not in C.columns or any(f not in C.columns for f in factors):
        return out
    bw = max(12, beta_h // bar_h)
    mp = max(6, bw // 2)
    K = len(factors)
    y = lret[coin_t]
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
    valid = np.all(np.isfinite(betas_lag), axis=1) & C[coin_t].notna().to_numpy(dtype=bool)
    for f in factors:
        valid &= C[f].notna().to_numpy(dtype=bool)
    betas_lag[~valid] = 0.0
    u_raw = np.zeros((T, N), dtype=float)
    u_raw[:, cidx[coin_t]] = 1.0
    for k, f in enumerate(factors):
        u_raw[:, cidx[f]] -= betas_lag[:, k]
    u_raw[:, cidx[factors[0]]] -= u_raw.sum(axis=1)
    u_raw[~valid] = 0.0
    bpos = np.clip(betas_lag, 0.0, 2.0)
    bsum = bpos.sum(axis=1, keepdims=True)
    af_w = np.where(bsum > 1e-6, bpos / np.maximum(bsum, 1e-6), 1.0 / float(K))
    fa = fmat[coin_t].fillna(0.0).to_numpy(dtype=float)
    fb = (fmat[factors].fillna(0.0).to_numpy(dtype=float) * af_w).sum(axis=1)
    diff = pd.Series(fa - fb, index=C.index)
    g = np.abs(u_raw).sum(axis=1)
    nz = g > 1e-12
    u_unit = np.zeros_like(u_raw)
    if np.any(nz):
        arr = u_raw[nz] / g[nz, None]
        if max_abs_u < 0.50:
            for _ in range(8):
                arr = np.clip(arr, -max_abs_u, max_abs_u)
                pos = np.maximum(arr, 0.0)
                neg = np.minimum(arr, 0.0)
                sp_p = pos.sum(axis=1, keepdims=True)
                sn_n = -neg.sum(axis=1, keepdims=True)
                good = np.minimum(sp_p, sn_n)[:, 0] > 1e-12
                arr = np.where(good[:, None], np.where(arr > 0, pos * (0.5 / np.maximum(sp_p, 1e-12)), neg * (0.5 / np.maximum(sn_n, 1e-12))), 0.0)
                if float(np.abs(arr).max()) <= max_abs_u + 1e-12:
                    break
            arr = np.clip(arr, -max_abs_u, max_abs_u)
        else:
            arr -= arr.mean(axis=1, keepdims=True)
        g3 = np.abs(arr).sum(axis=1, keepdims=True)
        u_unit[nz] = np.where(g3 > 1e-12, arr / np.maximum(g3, 1e-12), 0.0)

    dv = diff.where(valid)
    ws = max(1, sm_h // bar_h)
    wn = max(4, norm_h // bar_h)
    num = dv.rolling(ws, min_periods=max(1, ws // 2)).mean() if ws > 1 else dv
    den = dv.rolling(wn, min_periods=max(4, wn // 3)).std().replace(0.0, np.nan)
    zv = ((num / den).clip(-5.0, 5.0).to_numpy(dtype=float)) * sign_dir

    epoch_h = (idx_vals // 3_600_000) if (len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000) else np.arange(T, dtype=np.int64)
    step_h = rebal_h if bar_h == 1 else (bar_h if rebal_h <= 6 else rebal_h)
    step_idx = np.flatnonzero((epoch_h % step_h) == 0)
    if len(step_idx) == 0:
        return out
    eff_h = float(bar_h if (bar_h > 1 and rebal_h <= 6) else rebal_h)
    alpha_step = 1.0 - (1.0 - 0.35) ** (eff_h / 6.0)
    z_step = zv[step_idx]
    z_sm = np.full(len(z_step), np.nan, dtype=float)
    cur = np.nan
    for k, val in enumerate(z_step):
        if np.isfinite(val):
            cur = float(val) if not np.isfinite(cur) else (alpha_step * float(val) + (1.0 - alpha_step) * cur)
        else:
            cur = np.nan
        z_sm[k] = cur
    p_step = np.where(np.isfinite(z_sm) & (z_sm > z_ent), 1.0, np.where(np.isfinite(z_sm) & (z_sm < -z_ent), -1.0, 0.0))
    pos = np.repeat(p_step, np.diff(np.append(step_idx, T)))
    if step_idx[0] > 0:
        pos = np.concatenate([np.zeros(int(step_idx[0]), dtype=float), pos])
    pos = np.where(valid & (np.abs(pos) > 1e-6), pos, 0.0)
    w_arr = u_unit * (pos[:, None] * scale)
    return pd.DataFrame(w_arr, index=C.index, columns=cols).fillna(0.0)
