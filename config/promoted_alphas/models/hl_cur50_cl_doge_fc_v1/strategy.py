import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    """Curated 50-Pool Peer-Cluster Funding-Carry Spread (DOGE vs ['kPEPE', 'FARTCOIN', 'TRUMP'], 168h)."""
    close = view.hl_close.astype(float).where(view.hl_close.astype(float) > 0.0)
    out = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    target = str(config.get("target", "DOGE"))
    peers = [c for c in list(config.get("peers", ['kPEPE', 'FARTCOIN', 'TRUMP'])) if c in close.columns]
    if target not in close.columns or len(peers) < 2:
        return out

    win_h = int(config.get("window_hours", 168))
    z_ent = float(config.get("z_entry", 0.50))
    rebal_h = max(1, int(config.get("rebal_hours", 12)))

    ft = view.hl_rate_h[target].reindex(close.index).astype(float).ffill().fillna(0.0)
    fp = view.hl_rate_h[peers].reindex(close.index).astype(float).ffill().fillna(0.0).mean(axis=1)
    fdiff = (fp - ft).rolling(win_h, min_periods=max(24, win_h // 2)).mean()
    fstd = (fp - ft).rolling(336, min_periods=96).std().clip(lower=1e-6)
    z = (fdiff / fstd).clip(-4.0, 4.0)
    pos = (np.tanh((z.abs() - z_ent).clip(lower=0.0) / 0.8) * np.sign(z)).where(z.abs() > z_ent, 0.0)

    idx_vals = np.asarray(close.index, dtype=np.int64)
    if len(idx_vals) > 0 and int(np.max(np.abs(idx_vals))) > 10_000_000:
        epoch_h = idx_vals // 3_600_000
    else:
        epoch_h = np.arange(len(close), dtype=np.int64)
    step_mask = pd.Series((epoch_h % rebal_h) == 0, index=close.index)
    pos_s = pos.where(step_mask).ffill().fillna(0.0)
    out[target] = 0.24 * pos_s
    for co in peers:
        out[co] = -0.24 * pos_s / len(peers)
    return out.fillna(0.0)
