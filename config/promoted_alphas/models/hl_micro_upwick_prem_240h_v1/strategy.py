import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def _project_weights(close, beta, vol72, day_ntl, signal, config, default_ema, default_rebal, default_db, default_qonly=False):
    ema_alpha = float(config.get("ema_alpha", default_ema))
    rebal_hours = int(config.get("rebal_hours", default_rebal))
    deadband = float(config.get("deadband", default_db))
    quartile_only = bool(config.get("quartile_only", default_qonly))
    max_w = min(0.20, float(config.get("max_single_coin_weight", 0.12)))
    target_gross = min(0.95, float(config.get("target_gross", 0.90)))
    min_coins = int(config.get("min_coins", 6))

    valid = close.notna() & beta.notna() & vol72.notna() & signal.notna() & (day_ntl > 0.0)
    rk = signal.where(valid).rank(axis=1, pct=True)
    if quartile_only:
        q = pd.DataFrame(0.0, index=rk.index, columns=rk.columns)
        q = q.where(~(rk >= 0.75), (rk - 0.75) / 0.25)
        q = q.where(~(rk <= 0.25), -(0.25 - rk) / 0.25)
        ranked = q.div(vol72)
    else:
        ranked = (2.0 * rk - 1.0).div(vol72)

    score_arr = ranked.to_numpy(dtype=float)
    beta_arr = beta.fillna(1.0).to_numpy(dtype=float)
    valid_arr = (valid & ranked.notna()).to_numpy(dtype=bool)
    n_rows, n_cols = score_arr.shape

    def _neut(x, b):
        for _ in range(6):
            x = x - x.mean()
            bc = b - b.mean()
            denom = float(np.dot(bc, bc))
            if denom > 1e-12:
                x = x - bc * (float(np.dot(x, bc)) / denom)
            x = x - x.mean()
            g = float(np.sum(np.abs(x)))
            if g <= 1e-12:
                return np.zeros_like(x)
            x = np.clip(x * (target_gross / g), -max_w, max_w)
        x = x - x.mean()
        bc = b - b.mean()
        denom = float(np.dot(bc, bc))
        if denom > 1e-12:
            x = x - bc * (float(np.dot(x, bc)) / denom)
        x = x - x.mean()
        g = float(np.sum(np.abs(x)))
        if g <= 1e-12:
            return np.zeros_like(x)
        return x * min(target_gross / g, max_w / max(float(np.max(np.abs(x))), 1e-12))

    idx_vals = np.asarray(close.index, dtype=np.int64)
    epoch_h = idx_vals // 3_600_000 if (len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000) else np.arange(n_rows, dtype=np.int64)
    step_alpha = 1.0 - (1.0 - min(1.0, max(0.003, ema_alpha))) ** max(1, rebal_hours)

    out = np.zeros((n_rows, n_cols), dtype=float)
    cur = np.zeros(n_cols, dtype=float)
    ema = np.zeros(n_cols, dtype=float)
    initialized = False

    for t in range(n_rows):
        if (int(epoch_h[t]) % max(1, rebal_hours)) == 0:
            m = valid_arr[t]
            tgt = np.zeros(n_cols, dtype=float)
            if int(m.sum()) >= min_coins and float(np.sum(np.abs(score_arr[t, m]))) > 1e-12:
                tgt[m] = _neut(score_arr[t, m].copy(), beta_arr[t, m].copy())
            if not initialized and float(np.sum(np.abs(tgt))) > 0.0:
                ema = tgt.copy()
                initialized = True
            elif initialized:
                ema = step_alpha * tgt + (1.0 - step_alpha) * ema
            cand = ema.copy()
            active = np.abs(cand) > 1e-9
            if int(active.sum()) >= min_coins:
                cand[active] = _neut(cand[active].copy(), beta_arr[t, active].copy())
            else:
                cand = np.zeros(n_cols, dtype=float)
            if float(np.sum(np.abs(cand - cur))) >= deadband or (
                float(np.sum(np.abs(cand))) <= 1e-9 and float(np.sum(np.abs(cur))) > 0.0
            ):
                cur = cand
        out[t] = cur

    return pd.DataFrame(out, index=close.index, columns=close.columns).fillna(0.0)


def _base_inputs(view):
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    notional = view.hl_notional.astype(float).fillna(0.0)
    ret1 = np.log(close).diff().clip(-0.5, 0.5)
    btc = ret1["BTC"].fillna(0.0) if "BTC" in ret1.columns else ret1.mean(axis=1).fillna(0.0)
    b72 = ret1.rolling(72, min_periods=24).cov(btc).div(btc.rolling(72, min_periods=24).var().clip(lower=1e-12), axis=0)
    b168 = ret1.rolling(168, min_periods=48).cov(btc).div(btc.rolling(168, min_periods=48).var().clip(lower=1e-12), axis=0)
    beta = (0.5 * b72.fillna(b168) + 0.5 * b168).replace([np.inf, -np.inf], np.nan).clip(-1.0, 4.0)
    resid = ret1 - beta.mul(btc, axis=0)
    vol72 = resid.rolling(72, min_periods=24).std().clip(lower=0.002)
    day_ntl = notional.rolling(24, min_periods=12).sum()
    return close, notional, beta, resid, vol72, day_ntl


def generate_weights(view, config):
    close, notional, beta, resid, vol72, day_ntl = _base_inputs(view)
    win_h = int(config.get("window_hours", 240))
    open_px = view.hl_open.reindex(index=close.index, columns=close.columns).astype(float).where(close.notna())
    high_px = view.hl_high.reindex(index=close.index, columns=close.columns).astype(float).where(close.notna())
    low_px = view.hl_low.reindex(index=close.index, columns=close.columns).astype(float).where(close.notna())
    prem = view.hl_premium.reindex(index=close.index, columns=close.columns).astype(float).fillna(0.0)
    up_wick = (high_px - np.maximum(open_px, close)) / (high_px - low_px).clip(lower=1e-12)
    signal = (-up_wick.rolling(win_h, min_periods=max(48, win_h // 2)).corr(prem)).replace([np.inf, -np.inf], np.nan)
    return _project_weights(close, beta, vol72, day_ntl, signal, config, 0.010, 12, 0.16, False)
