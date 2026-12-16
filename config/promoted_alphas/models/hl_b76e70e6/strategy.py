import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    high = view.hl_high
    low = view.hl_low
    
    span_fast = int(config.get("span_fast", 24))
    span_slow = int(config.get("span_slow", 168))
    smooth_w = int(config.get(
        "smooth_w", 24
    ))
    max_w = float(config.get("max_w", 0.12))
    
    twap_fast = close.rolling(span_fast, min_periods=span_fast // 2).mean()
    spread = (close - twap_fast) / close.rolling(span_slow, min_periods=span_slow // 2).std().clip(lower=1e-8)
    
    raw_w = -spread
    
    if smooth_w > 1:
        raw_w = raw_w.rolling(smooth_w, min_periods=1).mean()
    
    cols = raw_w.columns.tolist()
    if "BTC" in cols:
        btc_s = raw_w["BTC"]
        raw_w = raw_w.sub(btc_s, axis=0)
        raw_w["BTC"] = 0.0
    else:
        mean_s = raw_w.mean(axis=1)
        raw_w = raw_w.sub(mean_s, axis=0)
        
    w = raw_w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    
    max_w = min(max_w, 0.12)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    
    max_abs_per_row = w.abs().max(axis=1)
    w = w.mul(max_w / max_abs_per_row.clip(lower=max_w), axis=0)
    
    sum_abs = w.abs().sum(axis=1)
    w = w.mul(1.0 / sum_abs.clip(lower=1.0), axis=0)
    
    mask = pd.Series(np.arange(len(w)) % 12 == 0, index=w.index)
    w = w.where(mask, axis=0).ffill().fillna(0.0)
    
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return w
