import math
import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Wave-3 Interop/DeFi Butterfly: [ZRO] vs [AAVE,UNI], Rogers-Satchell/Parkinson drift ratio (72h), zero-mean z-score, BTC-hedged."""
    C = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    O = view.hl_open.astype(float).where(view.hl_open.astype(float) > 0.0)
    H = view.hl_high.astype(float).where(view.hl_high.astype(float) > 0.0)
    L = view.hl_low.astype(float).where(view.hl_low.astype(float) > 0.0)
    ntl = view.hl_notional.astype(float).fillna(0.0).clip(lower=0.0)
    rate = view.hl_rate_h.astype(float).fillna(0.0)
    cols = list(C.columns)
    cidx = {c: i for i, c in enumerate(cols)}
    T, N = len(C), len(cols)
    out = pd.DataFrame(0.0, index=C.index, columns=cols)
    if T == 0:
        return out

    leg_a = list(config.get("leg_a", ['ZRO']))
    leg_b = list(config.get("leg_b", ['AAVE', 'UNI']))
    beta_h = int(config.get("beta_hours", 336))
    sm_h = int(config.get("smooth_hours", 12))
    norm_h = int(config.get("norm_hours", 336))
    sign_dir = float(config.get("sign", -1.0))
    rebal_h = max(1, int(config.get("rebal_h", 24)))
    ema_alpha = float(config.get("ema_alpha", 0.3))
    deadband = float(config.get("deadband", 0.08))
    scale = float(config.get("scale", 0.5))
    max_abs_u = float(config.get("max_abs_u", 0.48))
    pos_mode = str(config.get("pos_mode", "sign"))

    if any(c not in C.columns for c in leg_a) or any(c not in C.columns for c in leg_b) or "BTC" not in C.columns:
        return out

    idx_vals = np.asarray(C.index, dtype=np.int64)
    bar_h = max(1, int(round(float(np.median(np.diff(idx_vals))) / 3_600_000.0))) if len(idx_vals) >= 2 else 1
    def wb(h):
        return max(2, h // bar_h)

    lret = np.log(C).diff().clip(-0.4, 0.4)
    ln_hl = np.log((H / L).clip(lower=1.0)).fillna(0.0)
    ln_ho = np.log((H / O).clip(lower=1e-6)).fillna(0.0)
    ln_hc = np.log((H / C).clip(lower=1e-6)).fillna(0.0)
    ln_lo = np.log((L / O).clip(lower=1e-6)).fillna(0.0)
    ln_lc = np.log((L / C).clip(lower=1e-6)).fillna(0.0)
    pk = ln_hl / (2.0 * np.sqrt(np.log(2.0)))
    rs = np.sqrt((ln_ho * ln_hc + ln_lo * ln_lc).clip(lower=0.0))
    fmat = np.log((rs.rolling(wb(72), min_periods=wb(24)).mean() + 1e-6) / (pk.rolling(wb(72), min_periods=wb(24)).mean() + 1e-6))

    ok_a = C[leg_a].notna().to_numpy(dtype=bool)
    ok_b = C[leg_b].notna().to_numpy(dtype=bool)
    valid = (ok_a.sum(axis=1) == len(leg_a)) & (ok_b.sum(axis=1) == len(leg_b)) & C["BTC"].notna().to_numpy(dtype=bool)
    wa = np.where(ok_a, 1.0 / float(len(leg_a)), 0.0)
    wb_s = np.where(ok_b, 1.0 / float(len(leg_b)), 0.0)
    ra = pd.Series((lret[leg_a].fillna(0.0).to_numpy(dtype=float) * wa).sum(axis=1), index=C.index).where(valid)
    rb = pd.Series((lret[leg_b].fillna(0.0).to_numpy(dtype=float) * wb_s).sum(axis=1), index=C.index).where(valid)
    bw = max(12, beta_h // bar_h)
    mp = max(6, bw // 3)
    beta = (ra.rolling(bw, min_periods=mp).cov(rb) / rb.rolling(bw, min_periods=mp).var().clip(lower=1e-12)).clip(0.3, 2.5).shift(1).fillna(1.0).to_numpy(dtype=float)

    u = np.zeros((T, N), dtype=float)
    ua = wa / (1.0 + beta)[:, None]
    ub = -wb_s * (beta / (1.0 + beta))[:, None]
    for j, c in enumerate(leg_a):
        u[:, cidx[c]] += ua[:, j]
    for j, c in enumerate(leg_b):
        u[:, cidx[c]] += ub[:, j]
    if "BTC" not in leg_a and "BTC" not in leg_b:
        spr_r = pd.Series((lret.fillna(0.0).to_numpy(dtype=float) * u).sum(axis=1), index=C.index).where(valid)
        r_btc = lret["BTC"].where(valid)
        b_btc = (spr_r.rolling(bw, min_periods=mp).cov(r_btc) / r_btc.rolling(bw, min_periods=mp).var().clip(lower=1e-12)).clip(-0.8, 0.8).shift(1).fillna(0.0).to_numpy(dtype=float)
        u[:, cidx["BTC"]] -= b_btc
        u[:, cidx["BTC"]] -= u.sum(axis=1)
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

    fa = (fmat[leg_a].fillna(0.0).to_numpy(dtype=float) * wa).sum(axis=1)
    fb = (fmat[leg_b].fillna(0.0).to_numpy(dtype=float) * wb_s).sum(axis=1)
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
