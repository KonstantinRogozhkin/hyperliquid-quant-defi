import math
import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    rate = view.hl_rate_h
    notional = view.hl_notional
    
    # 1. Funding Carry (negative sum of rate over 72h, smoothed)
    carry = -rate.rolling(72, min_periods=24).mean()
    
    # 2. Residual return against BTC or cross-sectional mean
    ret = close.pct_change(fill_method=None)
    btc = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    # simple beta-neutral residual over 48h
    res = ret.sub(btc, axis=0)
    rev = -res.rolling(48, min_periods=12).mean()
    
    # 3. Volatility scaling (168h rolling std)
    vol = ret.rolling(168, min_periods=48).std().replace(0, np.nan)
    
    # Combine signals
    signal = (carry.rank(axis=1, pct=True) * 0.5 + rev.rank(axis=1, pct=True) * 0.5)
    signal = signal.sub(signal.mean(axis=1), axis=0).div(vol, axis=0)
    signal = signal.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # Low-turnover smoothing via EMA (halflife=48)
    w = signal.ewm(halflife=48, min_periods=1).mean()
    
    # 4. Neutrality & Caps projection
    max_w = float(config.get("max_single_coin_weight", 0.25))
    gross_target = float(config.get("gross_target", 0.50))
    
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    
    max_abs = w.abs().max(axis=1)
    mask_max = max_abs > max_w
    if mask_max.any():
        w.loc[mask_max] = w.loc[mask_max].mul(max_w / max_abs[mask_max], axis=0)
        
    gross = w.abs().sum(axis=1)
    mask_gross = gross > gross_target
    if mask_gross.any():
        w.loc[mask_gross] = w.loc[mask_gross].mul(gross_target / gross[mask_gross], axis=0)
        
    return w.fillna(0.0)
