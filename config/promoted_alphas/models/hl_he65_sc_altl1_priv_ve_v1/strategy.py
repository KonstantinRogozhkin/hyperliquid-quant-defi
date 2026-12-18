import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Helium StatArb Basket (sector_rv: ['AVAX', 'SUI', 'NEAR', 'ADA', 'ALGO'] vs ['LTC', 'XMR', 'ZEC'], vol_expand_cont, vexp_42, beta+BTC zero-sum hedged)."""
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    out = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    leg_a = list(config.get("leg_a", ['AVAX', 'SUI', 'NEAR', 'ADA', 'ALGO']))
    leg_b = list(config.get("leg_b", ['LTC', 'XMR', 'ZEC']))
    ma = [c for c in leg_a if c in close.columns]
    mb = [c for c in leg_b if c in close.columns]
    min_a = int(config.get("min_a", 2))
    min_b = int(config.get("min_b", 2))
    if len(ma) < min_a or len(mb) < min_b or "BTC" not in close.columns:
        return out

    beta_h = int(config.get("beta_hours", 336))
    z_ent = float(config.get("z_entry", 0.0))
    scale = float(config.get("scale", 1.2))
    rebal_h = max(1, int(config.get("rebal_hours", 12)))

    lret = np.log(close).diff().clip(-0.4, 0.4)
    ok_a = close[ma].notna().to_numpy(dtype=bool)
    ok_b = close[mb].notna().to_numpy(dtype=bool)
    cnt_a = ok_a.sum(axis=1)
    cnt_b = ok_b.sum(axis=1)
    valid = (cnt_a >= min_a) & (cnt_b >= min_b) & close["BTC"].notna().to_numpy(dtype=bool)

    wa_share = np.where(ok_a, 1.0 / np.maximum(cnt_a[:, None], 1), 0.0)
    wb_share = np.where(ok_b, 1.0 / np.maximum(cnt_b[:, None], 1), 0.0)
    wa_share[~valid] = 0.0
    wb_share[~valid] = 0.0

    ra = pd.Series((lret[ma].fillna(0.0).to_numpy(dtype=float) * wa_share).sum(axis=1), index=close.index)
    rb = pd.Series((lret[mb].fillna(0.0).to_numpy(dtype=float) * wb_share).sum(axis=1), index=close.index)
    ra_v = ra.where(valid)
    rb_v = rb.where(valid)
    beta = (ra_v.rolling(beta_h, min_periods=120).cov(rb_v) / rb_v.rolling(beta_h, min_periods=120).var().clip(lower=1e-12)).clip(0.3, 2.5).fillna(1.0)
    high = view.hl_high.astype(float).where(view.hl_high.astype(float) > 0.0)
    low = view.hl_low.astype(float).where(view.hl_low.astype(float) > 0.0)
    rng = np.log((high / low).clip(lower=1.0)).fillna(0.0)
    vexp = np.log((rng.rolling(72, min_periods=24).mean() + 1e-6) / (rng.rolling(336, min_periods=112).mean() + 1e-6))
    ve_a = pd.Series((vexp[ma].fillna(0.0).to_numpy(dtype=float) * wa_share).sum(axis=1), index=close.index)
    ve_b = pd.Series((vexp[mb].fillna(0.0).to_numpy(dtype=float) * wb_share).sum(axis=1), index=close.index)
    diff = (ve_a - ve_b).where(valid)
    z = (diff.rolling(42, min_periods=21).mean() / diff.rolling(336, min_periods=112).std().replace(0.0, np.nan)).clip(-5.0, 5.0)
    idx_vals = np.asarray(close.index, dtype=np.int64)
    if len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000:
        epoch_h = idx_vals // 3_600_000
    else:
        epoch_h = np.arange(len(close), dtype=np.int64)
    step_idx = np.flatnonzero((epoch_h % rebal_h) == 0)
    if len(step_idx) == 0:
        return out

    zv = z.to_numpy(dtype=float)
    z_step = zv[step_idx]
    alpha_step = 1.0 - (1.0 - 0.35) ** (rebal_h / 6.0)
    z_sm_step = np.full(len(z_step), np.nan, dtype=float)
    cur = np.nan
    for k, val in enumerate(z_step):
        if np.isfinite(val):
            cur = float(val) if not np.isfinite(cur) else (alpha_step * float(val) + (1.0 - alpha_step) * cur)
        else:
            cur = np.nan
        z_sm_step[k] = cur

    _use_z_ent = z_ent
    _use_scale = scale
    p_step = np.where(np.isfinite(z_sm_step) & (np.abs(z_sm_step) > 0.02), np.tanh(z_sm_step / _use_scale), 0.0)
    n_t = len(close)
    pos = np.zeros(n_t, dtype=float)
    for k in range(len(step_idx)):
        s0 = int(step_idx[k])
        s1 = int(step_idx[k + 1]) if k + 1 < len(step_idx) else n_t
        pos[s0:s1] = p_step[k]
    pos = np.where(valid & (np.abs(pos) > 1e-6), pos, 0.0)

    b_np = beta.to_numpy(dtype=float)
    u_a = wa_share / (1.0 + b_np)[:, None]
    u_b = -wb_share * (b_np / (1.0 + b_np))[:, None]
    cols = list(close.columns)
    u_full = np.zeros((n_t, len(cols)), dtype=float)
    ia = [cols.index(c) for c in ma]
    ib = [cols.index(c) for c in mb]
    ibtc = cols.index("BTC")
    for j, ci in enumerate(ia):
        u_full[:, ci] += u_a[:, j]
    for j, ci in enumerate(ib):
        u_full[:, ci] += u_b[:, j]
    u_full[:, ibtc] += -u_full.sum(axis=1)
    u_full[~valid] = 0.0
    g = np.abs(u_full).sum(axis=1)
    nz = g > 1e-12
    u_full[nz] /= g[nz, None]
    u_full[~nz] = 0.0
    w_full = (0.48 * pos)[:, None] * u_full
    return pd.DataFrame(w_full, index=close.index, columns=close.columns).fillna(0.0)
