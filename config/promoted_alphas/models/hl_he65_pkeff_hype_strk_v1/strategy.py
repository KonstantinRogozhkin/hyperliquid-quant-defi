import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Helium FV Pair (HYPE/STRK, PKEFF_168, sign=-1, rebal=24h, beta336+BTC zero-sum hedged)."""
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    out = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    coin_a = str(config.get("coin_a", "HYPE"))
    coin_b = str(config.get("coin_b", "STRK"))
    if coin_a not in close.columns or coin_b not in close.columns:
        return out

    sign_dir = float(config.get("sign", -1))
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
    high = view.hl_high.astype(float).where(view.hl_high.astype(float) > 0.0)
    low = view.hl_low.astype(float).where(view.hl_low.astype(float) > 0.0)
    r2_a = np.log((high[coin_a] / low[coin_a]).clip(lower=1.0)) ** 2
    r2_b = np.log((high[coin_b] / low[coin_b]).clip(lower=1.0)) ** 2
    pkv_a = np.sqrt((r2_a.rolling(168, min_periods=56).mean() / (4.0 * np.log(2.0))).clip(lower=0.0))
    pkv_b = np.sqrt((r2_b.rolling(168, min_periods=56).mean() / (4.0 * np.log(2.0))).clip(lower=0.0))
    ccv_a = ra.rolling(168, min_periods=56).std()
    ccv_b = rb.rolling(168, min_periods=56).std()
    raw_d = np.log((pkv_a + 1e-6) / (ccv_a + 1e-6)) - np.log((pkv_b + 1e-6) / (ccv_b + 1e-6))
    mu = raw_d.rolling(336, min_periods=96).mean()
    sd = raw_d.rolling(336, min_periods=96).std().clip(lower=1e-4)
    z = ((raw_d - mu).rolling(24, min_periods=7).mean() / sd).clip(-4.0, 4.0)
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
