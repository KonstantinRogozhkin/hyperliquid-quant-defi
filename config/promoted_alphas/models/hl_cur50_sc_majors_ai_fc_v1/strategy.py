import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Curated 50-Pool Market-Neutral Sector RV Basket (funding_carry, 168h)."""
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    out = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    sec_a = list(config.get("sec_a", ['BTC', 'ETH', 'SOL', 'BNB']))
    sec_b = list(config.get("sec_b", ['TAO', 'WLD', 'FET', 'VVV']))
    ca = [c for c in sec_a if c in close.columns]
    cb = [c for c in sec_b if c in close.columns]
    if len(ca) < 2 or len(cb) < 2:
        return out

    win_h = int(config.get("window_hours", 168))
    rebal_h = max(1, int(config.get("rebal_hours", 12)))
    z_ent = float(config.get('z_entry', 0.45))
    fa = view.hl_rate_h[ca].reindex(close.index).astype(float).ffill().fillna(0.0).mean(axis=1)
    fb = view.hl_rate_h[cb].reindex(close.index).astype(float).ffill().fillna(0.0).mean(axis=1)
    fdiff = (fb - fa).rolling(win_h, min_periods=max(24, win_h // 2)).mean()
    fstd = (fb - fa).rolling(336, min_periods=96).std().clip(lower=1e-6)
    z = (fdiff / fstd).clip(-4.0, 4.0)
    pos = (np.tanh((z.abs() - z_ent).clip(lower=0.0) / 0.8) * np.sign(z)).where(z.abs() > z_ent, 0.0)

    idx_vals = np.asarray(close.index, dtype=np.int64)
    if len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000:
        epoch_h = idx_vals // 3_600_000
    else:
        epoch_h = np.arange(len(close), dtype=np.int64)
    step_mask = pd.Series((epoch_h % rebal_h) == 0, index=close.index)
    pos_s = pos.where(step_mask).ffill().fillna(0.0)
    scale = pos_s.abs().replace(0.0, np.nan)
    unit_pos = (pos_s / scale).fillna(0.0) * pos_s.abs().clip(upper=1.0)
    for co in ca:
        out[co] = 0.24 * unit_pos / len(ca)
    for co in cb:
        out[co] = -0.24 * unit_pos / len(cb)
    return out.fillna(0.0)
