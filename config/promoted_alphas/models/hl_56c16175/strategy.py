import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    # 24-hour cross-sectional reversal
    ret24 = close.pct_change(24).fillna(0.0)
    
    # Cross-sectional demean (rank/zscore alternative)
    raw_w = ret24.sub(ret24.mean(axis=1), axis=0)
    raw_w = raw_w.mul(-1.0)
    
    # Neutralize against BTC if available
    if "BTC" in raw_w.columns:
        btc_col = raw_w["BTC"]
        raw_w = raw_w.sub(btc_col, axis=0)
        raw_w["BTC"] = 0.0

    # Periodic rebalancing mask every 12 hours
    mask_idx = np.arange(len(raw_w)) % 12 == 0
    mask = pd.Series(mask_idx, index=raw_w.index)
    w = raw_w.where(mask, axis=0).ffill().fillna(0.0)
    
    # Zero-mean and gross scaling
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    
    # Cap and final normalization
    max_w = min(float(config.get("max_single_coin_weight", 0.12)), 0.12)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    
    return w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
