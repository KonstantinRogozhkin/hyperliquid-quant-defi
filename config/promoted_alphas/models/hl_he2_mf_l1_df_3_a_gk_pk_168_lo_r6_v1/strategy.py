import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Helium Wave-2 MFB (basket_3v3, gk_pk_168, leg_a=['SOL', 'AVAX', 'ADA'] vs leg_b=['AAVE', 'ENA', 'HYPE'], rebal=6h)."""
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

    leg_a = list(config.get("leg_a", ['SOL', 'AVAX', 'ADA']))
    leg_b = list(config.get("leg_b", ['AAVE', 'ENA', 'HYPE']))
    beta_h = int(config.get("beta_hours", 336))
    sm_h = int(config.get("smooth_hours", 42))
    norm_h = int(config.get("norm_hours", 336))
    sign_dir = float(config.get("sign", -1))
    z_ent = float(config.get("z_entry", 0.02))
    rebal_h = max(1, int(config.get("rebal_h", 6)))
    scale = float(config.get("scale", 0.48))
    max_abs_u = float(config.get("max_abs_u", 0.24))

    idx_vals = np.asarray(C.index, dtype=np.int64)
    bar_h = max(1, int(round(float(np.median(np.diff(idx_vals))) / 3_600_000.0))) if len(idx_vals) >= 2 else 1
    def wb(h):
        return max(2, h // bar_h)

    lret = np.log(C).diff().clip(-0.4, 0.4)
    ln_hl = np.log((H / L).clip(lower=1.0)).fillna(0.0); ln_co = np.log((C / O).clip(lower=1e-6)).fillna(0.0); gv = np.sqrt((0.5 * ln_hl * ln_hl - (2.0 * np.log(2.0) - 1.0) * ln_co * ln_co).clip(lower=1e-12)); pk = ln_hl / (2.0 * np.sqrt(np.log(2.0))); fmat = np.log((gv.rolling(wb(168), min_periods=wb(56)).mean() + 1e-6) / (pk.rolling(wb(168), min_periods=wb(56)).mean() + 1e-6))
    if any(c not in C.columns for c in leg_a) or any(c not in C.columns for c in leg_b):
        return out
    ok_a = C[leg_a].notna().to_numpy(dtype=bool)
    ok_b = C[leg_b].notna().to_numpy(dtype=bool)
    valid = (ok_a.sum(axis=1) == len(leg_a)) & (ok_b.sum(axis=1) == len(leg_b))
    wa = np.where(ok_a, 1.0 / float(len(leg_a)), 0.0)
    wb_s = np.where(ok_b, 1.0 / float(len(leg_b)), 0.0)
    ra = pd.Series((lret[leg_a].fillna(0.0).to_numpy(dtype=float) * wa).sum(axis=1), index=C.index)
    rb = pd.Series((lret[leg_b].fillna(0.0).to_numpy(dtype=float) * wb_s).sum(axis=1), index=C.index)
    rav, rbv = ra.where(valid), rb.where(valid)
    bw = max(12, beta_h // bar_h)
    mp = max(6, bw // 3)
    beta = (rav.rolling(bw, min_periods=mp).cov(rbv) / rbv.rolling(bw, min_periods=mp).var().clip(lower=1e-12)).clip(0.3, 2.5).fillna(1.0)
    b_np = beta.shift(1).fillna(1.0).to_numpy(dtype=float)
    u_raw = np.zeros((T, N), dtype=float)
    ua = wa / (1.0 + b_np)[:, None]
    ub = -wb_s * (b_np / (1.0 + b_np))[:, None]
    for j, c in enumerate(leg_a):
        u_raw[:, cidx[c]] += ua[:, j]
    for j, c in enumerate(leg_b):
        u_raw[:, cidx[c]] += ub[:, j]
    u_raw[~valid] = 0.0
    fa = pd.Series((fmat[leg_a].fillna(0.0).to_numpy(dtype=float) * wa).sum(axis=1), index=C.index)
    fb = pd.Series((fmat[leg_b].fillna(0.0).to_numpy(dtype=float) * wb_s).sum(axis=1), index=C.index)
    diff = fa - fb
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
