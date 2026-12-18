import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Curated 50-Pool Bilateral Pair (TRUMP/XRP, mr_band, 336h, beta+BTC zero-sum hedged)."""
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    out = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    coin_a = str(config.get("coin_a", "TRUMP"))
    coin_b = str(config.get("coin_b", "XRP"))
    if coin_a not in close.columns or coin_b not in close.columns:
        return out

    win_h = int(config.get("window_hours", 336))
    beta_h = int(config.get("beta_hours", 336))
    z_ent = float(config.get("z_entry", 1.75))
    rebal_h = max(1, int(config.get("rebal_hours", 6)))

    lret = np.log(close).diff().clip(-0.4, 0.4)
    ra = lret[coin_a]
    rb = lret[coin_b]
    beta = (
        ra.rolling(beta_h, min_periods=96).cov(rb)
        / rb.rolling(beta_h, min_periods=96).var().clip(lower=1e-12)
    ).clip(0.3, 2.5).fillna(1.0)
    sp_ret = (ra - beta * rb).fillna(0.0)
    sp = sp_ret.cumsum()
    mu = sp.rolling(win_h, min_periods=max(24, win_h // 2)).mean()
    sd = sp.rolling(win_h, min_periods=max(24, win_h // 2)).std().clip(lower=1e-5)
    z = ((sp - mu) / sd).clip(-5.0, 5.0)
    zv = z.to_numpy(dtype=float)
    pv = np.zeros(len(zv), dtype=float)
    st = 0.0
    for idx_i in range(len(zv)):
        zi = zv[idx_i]
        if not np.isfinite(zi):
            pv[idx_i] = 0.0
            continue
        if st == 0.0:
            if zi > z_ent:
                st = -1.0
            elif zi < -z_ent:
                st = 1.0
        elif (st > 0.0 and zi >= -0.25) or (st < 0.0 and zi <= 0.25):
            st = 0.0
        pv[idx_i] = st
    pos = pd.Series(pv, index=z.index)

    idx_vals = np.asarray(close.index, dtype=np.int64)
    if len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000:
        epoch_h = idx_vals // 3_600_000
    else:
        epoch_h = np.arange(len(close), dtype=np.int64)
    step_mask = pd.Series((epoch_h % rebal_h) == 0, index=close.index)
    pos_s = pos.where(step_mask).ffill().fillna(0.0)
    beta_s = beta.where(step_mask).ffill().fillna(1.0)

    has_btc = "BTC" in close.columns
    if coin_a == "BTC" or coin_b == "BTC" or not has_btc:
        wa = 0.24 * pos_s
        wb = -0.24 * pos_s
        g = (wa.abs() + wb.abs()).replace(0.0, np.nan)
        out[coin_a] = (0.48 * wa / g).fillna(0.0)
        out[coin_b] = (0.48 * wb / g).fillna(0.0)
    else:
        wa0 = pos_s / (1.0 + beta_s)
        wb0 = -pos_s * beta_s / (1.0 + beta_s)
        wc0 = -(wa0 + wb0)
        g = (wa0.abs() + wb0.abs() + wc0.abs()).replace(0.0, np.nan)
        out[coin_a] = (0.48 * wa0 / g).fillna(0.0)
        out[coin_b] = (0.48 * wb0 / g).fillna(0.0)
        out["BTC"] = (0.48 * wc0 / g).fillna(0.0)
    return out.fillna(0.0)
