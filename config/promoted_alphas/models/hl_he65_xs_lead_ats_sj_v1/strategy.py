import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def _xs_ridge_resid(y, xs_list, ridge=0.05):
    idx, cols = y.index, y.columns
    yr = (y.rank(axis=1, pct=True) - 0.5).to_numpy(dtype=float)
    x_arrs = [(x.reindex(index=idx, columns=cols).rank(axis=1, pct=True) - 0.5).to_numpy(dtype=float) for x in xs_list]
    n_rows, n_cols = yr.shape
    k = len(x_arrs)
    out = np.full((n_rows, n_cols), np.nan, dtype=float)
    eye = ridge * np.eye(k + 1)
    eye[0, 0] = 0.0
    for t in range(n_rows):
        yv = yr[t]
        m = np.isfinite(yv)
        for xa in x_arrs:
            m &= np.isfinite(xa[t])
        nm = int(m.sum())
        if nm < max(8, k + 3):
            continue
        ym = yv[m]
        x_mat = np.ones((nm, k + 1), dtype=float)
        for j, xa in enumerate(x_arrs):
            x_mat[:, j + 1] = xa[t, m]
        try:
            coef = np.linalg.solve(x_mat.T @ x_mat + eye, x_mat.T @ ym)
        except np.linalg.LinAlgError:
            continue
        out[t, m] = ym - x_mat @ coef
    return pd.DataFrame(out, index=idx, columns=cols)


def generate_weights(view, config):
    """Helium XS: corr336(logATS_t, r_{t-1}) OLS-residualized on signed_jump_168h."""
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    notional = view.hl_notional.astype(float).fillna(0.0).clip(lower=0.0)
    trades = view.hl_trades.astype(float).replace(0.0, np.nan).clip(lower=1.0)
    win_h = int(config.get("window_hours", 336))
    ema_alpha = float(config.get("ema_alpha", 0.04))
    rebal_hours = int(config.get("rebal_hours", 6))
    deadband = float(config.get("deadband", 0.04))
    max_w = min(0.20, float(config.get("max_single_coin_weight", 0.12)))
    target_gross = min(0.95, float(config.get("target_gross", 0.90)))
    min_coins = int(config.get("min_coins", 6))

    ret1 = np.log(close).diff().clip(-0.5, 0.5)
    lret = ret1.clip(-0.4, 0.4)
    btc_r = ret1["BTC"].fillna(0.0) if "BTC" in ret1.columns else ret1.mean(axis=1).fillna(0.0)
    b72_c = ret1.rolling(72, min_periods=24).cov(btc_r).div(btc_r.rolling(72, min_periods=24).var().clip(lower=1e-12), axis=0)
    b168_c = ret1.rolling(168, min_periods=48).cov(btc_r).div(btc_r.rolling(168, min_periods=48).var().clip(lower=1e-12), axis=0)
    beta_c = (0.5 * b72_c.fillna(b168_c) + 0.5 * b168_c).replace([np.inf, -np.inf], np.nan).clip(-1.0, 4.0)
    resid_c = ret1 - beta_c.mul(btc_r, axis=0)
    rv_p = (resid_c.clip(lower=0.0) ** 2).rolling(168, min_periods=84).sum()
    rv_n = (resid_c.clip(upper=0.0) ** 2).rolling(168, min_periods=84).sum()
    rv_t = (resid_c ** 2).rolling(168, min_periods=84).sum().clip(lower=1e-10)
    signed_jump = ((rv_p - rv_n) / rv_t).clip(-1.0, 1.0)

    ats = (notional / trades).replace([np.inf, -np.inf], np.nan)
    log_ats = np.log(ats.clip(lower=1.0))
    raw_sig = log_ats.rolling(win_h, min_periods=117).corr(lret.shift(1))
    signal = _xs_ridge_resid(raw_sig, [signed_jump], ridge=0.05).replace([np.inf, -np.inf], np.nan)
    btc = ret1["BTC"].fillna(0.0) if "BTC" in ret1.columns else ret1.mean(axis=1).fillna(0.0)
    b72 = ret1.rolling(72, min_periods=24).cov(btc).div(
        btc.rolling(72, min_periods=24).var().clip(lower=1e-12), axis=0
    )
    b168 = ret1.rolling(168, min_periods=48).cov(btc).div(
        btc.rolling(168, min_periods=48).var().clip(lower=1e-12), axis=0
    )
    beta = (0.5 * b72.fillna(b168) + 0.5 * b168).replace([np.inf, -np.inf], np.nan).clip(-1.0, 4.0)
    resid = ret1 - beta.mul(btc, axis=0)
    vol72 = resid.rolling(72, min_periods=24).std().clip(lower=0.002)
    day_ntl = notional.rolling(24, min_periods=12).sum()

    valid = close.notna() & beta.notna() & vol72.notna() & signal.notna() & (day_ntl > 0.0)
    ranked = (2.0 * signal.where(valid).rank(axis=1, pct=True) - 1.0).div(vol72)

    score_arr = ranked.to_numpy(dtype=float)
    beta_arr = beta.fillna(1.0).to_numpy(dtype=float)
    valid_arr = (valid & ranked.notna()).to_numpy(dtype=bool)
    n_rows, n_cols = score_arr.shape

    raw_w = np.zeros((n_rows, n_cols), dtype=float)
    for t in range(n_rows):
        m = valid_arr[t]
        if int(m.sum()) < min_coins:
            continue
        x = score_arr[t, m].copy()
        b = beta_arr[t, m].copy()
        for _ in range(6):
            x -= x.mean()
            bc = b - b.mean()
            denom = float(np.dot(bc, bc))
            if denom > 1e-12:
                x -= bc * (float(np.dot(x, bc)) / denom)
            x -= x.mean()
            g = float(np.sum(np.abs(x)))
            if g <= 1e-12:
                break
            x = np.clip(x * (target_gross / g), -max_w, max_w)
        x -= x.mean()
        bc = b - b.mean()
        denom = float(np.dot(bc, bc))
        if denom > 1e-12:
            x -= bc * (float(np.dot(x, bc)) / denom)
        x -= x.mean()
        g = float(np.sum(np.abs(x)))
        if g > 1e-12:
            scale = min(target_gross / g, max_w / max(float(np.max(np.abs(x))), 1e-12))
            raw_w[t, m] = x * scale

    idx_vals = np.asarray(close.index, dtype=np.int64)
    if len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000:
        epoch_h = idx_vals // 3_600_000
    else:
        epoch_h = np.arange(n_rows, dtype=np.int64)

    step_alpha = 1.0 - (1.0 - min(1.0, max(0.005, ema_alpha))) ** max(1, rebal_hours)
    out = np.zeros((n_rows, n_cols), dtype=float)
    cur = np.zeros(n_cols, dtype=float)
    ema = np.zeros(n_cols, dtype=float)
    initialized = False

    for t in range(n_rows):
        if (int(epoch_h[t]) % max(1, rebal_hours)) == 0:
            tgt = raw_w[t]
            if not initialized and float(np.sum(np.abs(tgt))) > 0.0:
                ema = tgt.copy()
                initialized = True
            elif initialized:
                ema = step_alpha * tgt + (1.0 - step_alpha) * ema
            cand = ema.copy()
            active = np.abs(cand) > 1e-9
            if int(active.sum()) >= min_coins:
                xa = cand[active]
                ba = beta_arr[t, active]
                xa -= xa.mean()
                bc = ba - ba.mean()
                denom = float(np.dot(bc, bc))
                if denom > 1e-12:
                    xa -= bc * (float(np.dot(xa, bc)) / denom)
                xa -= xa.mean()
                g = float(np.sum(np.abs(xa)))
                if g > 1e-12:
                    scale = min(target_gross / g, max_w / max(float(np.max(np.abs(xa))), 1e-12))
                    cand[active] = xa * scale
                else:
                    cand = np.zeros(n_cols, dtype=float)
            else:
                cand = np.zeros(n_cols, dtype=float)
            if float(np.sum(np.abs(cand - cur))) >= deadband or (
                float(np.sum(np.abs(cand))) <= 1e-9 and float(np.sum(np.abs(cur))) > 0.0
            ):
                cur = cand
        out[t] = cur

    return pd.DataFrame(out, index=close.index, columns=close.columns).fillna(0.0)
