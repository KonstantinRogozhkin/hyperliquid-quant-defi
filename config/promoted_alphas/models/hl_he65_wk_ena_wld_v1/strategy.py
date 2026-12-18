import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Helium FV Pair (ENA/WLD, WK_168_DM, sign=1, rebal=24h, beta336+BTC zero-sum hedged)."""
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    out = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    coin_a = str(config.get("coin_a", "ENA"))
    coin_b = str(config.get("coin_b", "WLD"))
    if coin_a not in close.columns or coin_b not in close.columns:
        return out

    sign_dir = float(config.get("sign", 1))
    beta_h = int(config.get("beta_hours", 336))
    z_ent = float(config.get("z_entry", 0.0))
    scale = float(config.get("scale", 0.9))
    rebal_h = max(1, int(config.get("rebal_hours", 24)))

    lret = np.log(close).diff().clip(-0.4, 0.4)
    ra = lret[coin_a]
    rb = lret[coin_b]
    beta = (
        ra.rolling(beta_h, min_periods=96).cov(rb)
        / rb.rolling(beta_h, min_periods=96).var().clip(lower=1e-12)
    ).clip(0.3, 2.5).fillna(1.0)
    open_px = view.hl_open.astype(float).where(view.hl_open.astype(float) > 0.0)
    high = view.hl_high.astype(float).where(view.hl_high.astype(float) > 0.0)
    low = view.hl_low.astype(float).where(view.hl_low.astype(float) > 0.0)
    def _wk(col):
        df_h, df_l, df_o, df_c = high[col], low[col], open_px[col], close[col]
        hl_d = (df_h - df_l).replace(0.0, np.nan)
        return (((df_h - np.maximum(df_o, df_c)) - (np.minimum(df_o, df_c) - df_l)) / hl_d).clip(-1.0, 1.0)
    raw_d = _wk(coin_a) - _wk(coin_b)
    m = raw_d.rolling(168, min_periods=56).mean()
    mu = m.rolling(336, min_periods=96).mean()
    sd = m.rolling(336, min_periods=96).std().clip(lower=1e-4)
    z = ((m - mu) / sd).clip(-4.0, 4.0)
    z = z.fillna(0.0)
    idx_vals = np.asarray(close.index, dtype=np.int64)
    if len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000:
        epoch_h = idx_vals // 3_600_000
    else:
        epoch_h = np.arange(len(close), dtype=np.int64)
    step_mask = pd.Series((epoch_h % rebal_h) == 0, index=close.index)
    z_s = z.where(step_mask).ffill().fillna(0.0)
    beta_s = beta.where(step_mask).ffill().fillna(1.0)

    az = z_s.abs()
    if z_ent > 0.0:
        pos_mag = np.tanh((az - z_ent).clip(lower=0.0) / scale).where(az > z_ent, 0.0)
        sgn = np.sign(z_s).where(az > z_ent, 0.0)
    else:
        pos_mag = np.tanh(az / scale)
        sgn = np.sign(z_s).where(az > 1e-12, 0.0)
    pos_signed = (sign_dir * sgn * pos_mag).where(close[coin_a].notna() & close[coin_b].notna(), 0.0)

    has_btc = "BTC" in close.columns
    if coin_a == "BTC" or coin_b == "BTC" or not has_btc:
        wa = 0.24 * pos_signed
        wb = -0.24 * pos_signed
        g = (wa.abs() + wb.abs()).replace(0.0, np.nan)
        out[coin_a] = (0.48 * pos_signed.abs() * (wa / g)).fillna(0.0)
        out[coin_b] = (0.48 * pos_signed.abs() * (wb / g)).fillna(0.0)
    else:
        wa0 = pos_signed / (1.0 + beta_s)
        wb0 = -pos_signed * beta_s / (1.0 + beta_s)
        wc0 = -(wa0 + wb0)
        g = (wa0.abs() + wb0.abs() + wc0.abs()).replace(0.0, np.nan)
        mag = 0.48 * pos_signed.abs()
        out[coin_a] = (mag * wa0 / g).fillna(0.0)
        out[coin_b] = (mag * wb0 / g).fillna(0.0)
        out["BTC"] = (mag * wc0 / g).fillna(0.0)
    return out.fillna(0.0)
