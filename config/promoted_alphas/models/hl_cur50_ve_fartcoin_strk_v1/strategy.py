import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Curated 50-Pool Bilateral Volatility-Expansion Pair (FARTCOIN/STRK, 72h/336h, beta+BTC zero-sum hedged)."""
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    high = view.hl_high.astype(float).where(view.hl_high.astype(float) > 0.0)
    low = view.hl_low.astype(float).where(view.hl_low.astype(float) > 0.0)
    out = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    coin_a = str(config.get("coin_a", "FARTCOIN"))
    coin_b = str(config.get("coin_b", "STRK"))
    if coin_a not in close.columns or coin_b not in close.columns:
        return out

    win_h = int(config.get("window_hours", 168))
    beta_h = int(config.get("beta_hours", 336))
    z_ent = float(config.get("z_entry", 0.60))
    rebal_h = max(1, int(config.get("rebal_hours", 12)))

    lret = np.log(close).diff().clip(-0.4, 0.4)
    ra = lret[coin_a]
    rb = lret[coin_b]
    beta = (
        ra.rolling(beta_h, min_periods=96).cov(rb)
        / rb.rolling(beta_h, min_periods=96).var().clip(lower=1e-12)
    ).clip(0.3, 2.5).fillna(1.0)

    rng_a = np.log((high[coin_a] / low[coin_a]).clip(lower=1.0))
    rng_b = np.log((high[coin_b] / low[coin_b]).clip(lower=1.0))
    re_a = np.log(
        (rng_a.rolling(72, min_periods=24).mean() + 1e-6)
        / (rng_a.rolling(336, min_periods=96).mean() + 1e-6)
    )
    re_b = np.log(
        (rng_b.rolling(72, min_periods=24).mean() + 1e-6)
        / (rng_b.rolling(336, min_periods=96).mean() + 1e-6)
    )
    diff = (re_a - re_b).rolling(max(12, win_h // 4), min_periods=12).mean()
    sd = (re_a - re_b).rolling(336, min_periods=96).std().clip(lower=1e-4)
    z = (diff / sd).clip(-4.0, 4.0)
    pos = (np.tanh((z.abs() - z_ent).clip(lower=0.0) / 0.8) * np.sign(z)).where(z.abs() > z_ent, 0.0)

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
