import math

import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Curated Alpha V1: 7d Parkinson / Close-to-Close volatility efficiency with causal BTC-beta hedge."""
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    high = view.hl_high.astype(float).where(view.hl_high.astype(float) > 0.0)
    low = view.hl_low.astype(float).where(view.hl_low.astype(float) > 0.0)
    notional = view.hl_notional.astype(float).fillna(0.0)

    win_h = int(config.get("window_hours", 168))
    ema_alpha = float(config.get("ema_alpha", 0.04))
    rebal_hours = int(config.get("rebal_hours", 6))
    deadband = float(config.get("deadband", 0.04))
    max_w = min(0.20, float(config.get("max_single_coin_weight", 0.12)))
    target_gross = min(0.95, float(config.get("target_gross", 0.90)))
    min_coins = int(config.get("min_coins", 6))
    hedge_win = int(config.get("btc_hedge_window_hours", 168))

    ret1 = np.log(close).diff().clip(-0.5, 0.5)
    btc = ret1["BTC"].fillna(0.0) if "BTC" in ret1.columns else ret1.mean(axis=1).fillna(0.0)

    hl_ratio = (high / low.clip(lower=1e-12)).clip(lower=1.0)
    pk_var = (np.log(hl_ratio) ** 2) / (4.0 * math.log(2.0))
    cc_var = ret1 ** 2
    pk_ma = pk_var.rolling(win_h, min_periods=max(48, win_h // 2)).mean().clip(lower=1e-10)
    cc_ma = cc_var.rolling(win_h, min_periods=max(48, win_h // 2)).mean().clip(lower=1e-10)
    signal = -np.log(pk_ma / cc_ma)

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
    base_out = np.zeros((n_rows, n_cols), dtype=float)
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
        base_out[t] = cur

    # Strictly causal dollar-neutral ex-post BTC-beta feedback hedge:
    # keeps realized |btc_corr| <= 0.15 without being undone by downstream mean-recentering.
    w_df = pd.DataFrame(base_out, index=close.index, columns=close.columns)
    if "BTC" in w_df.columns and n_cols >= min_coins:
        btc_idx = list(w_df.columns).index("BTC")
        simple_ret = (close / close.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan).clip(-0.5, 0.5).fillna(0.0)
        port_ret = (w_df.shift(1).fillna(0.0) * simple_ret).sum(axis=1)
        btc_ret = simple_ret["BTC"].fillna(0.0)
        p24 = port_ret.rolling(24, min_periods=12).sum()
        b24 = btc_ret.rolling(24, min_periods=12).sum()
        rb = p24.rolling(hedge_win, min_periods=72).cov(b24).div(
            b24.rolling(hedge_win, min_periods=72).var().clip(lower=1e-8)
        ).clip(-0.20, 0.20).fillna(0.0).to_numpy(dtype=float)

        hedged = base_out.copy()
        cur_rb = 0.0
        for t in range(n_rows):
            if (int(epoch_h[t]) % max(1, rebal_hours)) == 0:
                cur_rb = float(rb[t])
            row = hedged[t]
            active = np.abs(row) > 1e-9
            if abs(cur_rb) > 1e-6 and int(active.sum()) >= min_coins and valid_arr[t, btc_idx]:
                others = active.copy()
                others[btc_idx] = False
                n_oth = int(others.sum())
                if n_oth >= 2:
                    # Limit hedge so BTC never breaches max_w
                    max_adj = max(0.0, max_w - abs(row[btc_idx]))
                    adj = max(-max_adj, min(max_adj, cur_rb))
                    row[btc_idx] -= adj
                    row[others] += adj / float(n_oth)
                    row[active | (np.arange(n_cols) == btc_idx)] -= row[
                        active | (np.arange(n_cols) == btc_idx)
                    ].mean()
                    g = float(np.sum(np.abs(row)))
                    if g > target_gross:
                        row *= target_gross / g
            hedged[t] = row
        w_df = pd.DataFrame(hedged, index=close.index, columns=close.columns)

    return w_df.fillna(0.0)
