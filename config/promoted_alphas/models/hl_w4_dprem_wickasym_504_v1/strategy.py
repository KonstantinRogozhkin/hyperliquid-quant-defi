import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def _xs_rank(df):
    return (2.0 * df.rank(axis=1, pct=True) - 1.0).replace([np.inf, -np.inf], np.nan)


def _xs_orth(y, xs, ridge=1e-4):
    yv = y.to_numpy(dtype=np.float64, copy=True)
    xvs = [x.to_numpy(dtype=np.float64, copy=False) for x in xs]
    n_rows, _ = yv.shape
    out = np.full_like(yv, np.nan)
    k = len(xvs)
    for t in range(n_rows):
        row_y = yv[t]
        valid = np.isfinite(row_y)
        for xv in xvs:
            valid &= np.isfinite(xv[t])
        m = int(valid.sum())
        if m < k + 4:
            continue
        yy = row_y[valid] - row_y[valid].mean()
        x_mat = np.column_stack([xv[t, valid] - xv[t, valid].mean() for xv in xvs])
        sd = x_mat.std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        xn = x_mat / sd
        gram = xn.T @ xn + ridge * m * np.eye(k)
        coef = np.linalg.solve(gram, xn.T @ yy)
        out[t, valid] = yy - xn @ coef
    return pd.DataFrame(out, index=y.index, columns=y.columns)


def _neut(x, b, target_gross, max_w):
    bc = b - b.mean()
    denom = float(np.dot(bc, bc))
    for _ in range(6):
        x = x - x.mean()
        if denom > 1e-12:
            x = x - bc * (float(np.dot(x, bc)) / denom)
        x = x - x.mean()
        g = float(np.sum(np.abs(x)))
        if g <= 1e-12:
            return np.zeros_like(x)
        x = np.clip(x * (target_gross / g), -max_w, max_w)
    x = x - x.mean()
    if denom > 1e-12:
        x = x - bc * (float(np.dot(x, bc)) / denom)
    x = x - x.mean()
    g = float(np.sum(np.abs(x)))
    if g <= 1e-12:
        return np.zeros_like(x)
    return x * min(target_gross / g, max_w / max(float(np.max(np.abs(x))), 1e-12))


def _base_inputs(view):
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    high = view.hl_high.astype(float).where(view.hl_high.astype(float) > 0.0)
    low = view.hl_low.astype(float).where(view.hl_low.astype(float) > 0.0)
    opn = view.hl_open.astype(float).where(view.hl_open.astype(float) > 0.0)
    ntl = view.hl_notional.astype(float).fillna(0.0).clip(lower=0.0)
    ret1 = np.log(close).diff().clip(-0.5, 0.5)
    btc = ret1["BTC"].fillna(0.0) if "BTC" in ret1.columns else ret1.mean(axis=1).fillna(0.0)
    var72 = btc.rolling(72, min_periods=24).var().clip(lower=1e-12)
    var168 = btc.rolling(168, min_periods=48).var().clip(lower=1e-12)
    b72 = ret1.rolling(72, min_periods=24).cov(btc).div(var72, axis=0)
    b168 = ret1.rolling(168, min_periods=48).cov(btc).div(var168, axis=0)
    beta = (0.5 * b72.fillna(b168) + 0.5 * b168).replace([np.inf, -np.inf], np.nan).clip(-1.0, 4.0)
    resid = ret1 - beta.mul(btc, axis=0)
    vol72 = resid.rolling(72, min_periods=24).std().clip(lower=0.002)
    day_ntl = ntl.rolling(24, min_periods=12).sum()
    return close, high, low, opn, ntl, ret1, btc, beta, resid, vol72, day_ntl


def _project_weights(close, beta, vol72, day_ntl, signal, orth_dfs, hours, config):
    sign = float(config.get("sign", 1.0))
    rebal_h = max(1, int(config.get("rebal_h", 24)))
    ema_alpha = float(config.get("ema_alpha", 0.014))
    deadband = float(config.get("deadband", 0.14))
    vol_pow = float(config.get("vol_pow", 0.35))
    qonly = bool(config.get("qonly", False))
    q_cut = float(config.get("q_cut", 0.70))
    target_gross = min(0.98, float(config.get("target_gross", 0.96)))
    max_w = min(0.24, float(config.get("max_w", 0.18)))
    min_coins = int(config.get("min_coins", 6))

    sig = (signal * sign).replace([np.inf, -np.inf], np.nan)
    valid = close.notna() & beta.notna() & vol72.notna() & sig.notna() & (day_ntl > 0.0)
    rk = sig.where(valid).rank(axis=1, pct=True)
    if qonly:
        q = pd.DataFrame(0.0, index=rk.index, columns=rk.columns)
        q = q.where(~(rk >= q_cut), (rk - q_cut) / (1.0 - q_cut))
        q = q.where(~(rk <= 1.0 - q_cut), -((1.0 - q_cut) - rk) / (1.0 - q_cut))
        u_df = q.where(valid)
    else:
        u_df = (2.0 * rk - 1.0).where(valid)

    if orth_dfs:
        u_df = _xs_orth(u_df, orth_dfs, ridge=1e-4)

    ranked = u_df.div(vol72 ** vol_pow) if vol_pow > 0.0 else u_df
    score_arr = ranked.to_numpy(dtype=float)
    beta_arr = beta.fillna(1.0).to_numpy(dtype=float)
    valid_arr = (valid & ranked.notna()).to_numpy(dtype=bool)
    n_rows, n_cols = score_arr.shape
    idx_vals = np.asarray(hours, dtype=np.int64)
    is_epoch_ms = len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000
    epoch_h = idx_vals // 3_600_000 if is_epoch_ms else np.arange(n_rows, dtype=np.int64)
    step_alpha = 1.0 - (1.0 - min(1.0, max(0.003, ema_alpha))) ** rebal_h

    out = np.zeros((n_rows, n_cols), dtype=float)
    cur = np.zeros(n_cols, dtype=float)
    ema = np.zeros(n_cols, dtype=float)
    initialized = False

    for t in range(n_rows):
        if (int(epoch_h[t]) % rebal_h) == 0:
            m = valid_arr[t]
            tgt = np.zeros(n_cols, dtype=float)
            if int(m.sum()) >= min_coins and float(np.sum(np.abs(score_arr[t, m]))) > 1e-12:
                tgt[m] = _neut(score_arr[t, m].copy(), beta_arr[t, m].copy(), target_gross, max_w)
            if not initialized and float(np.sum(np.abs(tgt))) > 0.0:
                ema = tgt.copy()
                initialized = True
            elif initialized:
                ema = step_alpha * tgt + (1.0 - step_alpha) * ema
            cand = ema.copy()
            active = np.abs(cand) > 1e-9
            if int(active.sum()) >= min_coins:
                cand[active] = _neut(cand[active].copy(), beta_arr[t, active].copy(), target_gross, max_w)
            else:
                cand = np.zeros(n_cols, dtype=float)
            if float(np.sum(np.abs(cand - cur))) >= deadband or (
                float(np.sum(np.abs(cand))) <= 1e-9 and float(np.sum(np.abs(cur))) > 0.0
            ):
                cur = cand
        out[t] = cur

    return pd.DataFrame(out, index=close.index, columns=close.columns).fillna(0.0)


def generate_weights(view, config):
    close, high, low, opn, ntl, ret1, _, beta, resid, vol72, day_ntl = _base_inputs(view)
    win_h = int(config.get("window_hours", 504))
    mp = max(60, win_h // 3)
    prem = view.hl_premium.astype(float).fillna(0.0)
    rate = view.hl_rate_h.astype(float).fillna(0.0)
    trd = view.hl_trades.astype(float).fillna(0.0).clip(lower=0.0)

    span = (high - low).clip(lower=1e-12)
    up_w = (high - np.maximum(opn, close)) / span
    lo_w = (np.minimum(opn, close) - low) / span
    signal = prem.diff().rolling(win_h, min_periods=mp).corr(up_w - lo_w)

    vol336 = ret1.rolling(336, min_periods=112).std().clip(lower=1e-4)
    cv = (-rate.rolling(168, min_periods=72).mean() / vol336).replace([np.inf, -np.inf], np.nan)
    lk = (-ret1.rolling(504, min_periods=168).kurt().clip(-5.0, 50.0)).replace([np.inf, -np.inf], np.nan)
    ats_raw = (ntl / trd.clip(lower=1.0)).where(trd > 0.0)
    ats72 = ats_raw.rolling(72, min_periods=24).mean() + 1.0
    ats336 = ats_raw.rolling(336, min_periods=112).mean() + 1.0
    w_ats = np.log(ats72 / ats336)
    absres_raw = resid.abs().rolling(504, min_periods=252).corr(np.log(trd.clip(lower=1.0)))
    anc = [_xs_rank(vol72), _xs_rank(cv), _xs_rank(lk), _xs_rank(w_ats)]
    absres = _xs_rank(_xs_orth(_xs_rank(absres_raw), anc, ridge=0.05))
    return _project_weights(close, beta, vol72, day_ntl, signal, [absres], view.hours, config)
