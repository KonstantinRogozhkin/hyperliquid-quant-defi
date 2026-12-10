import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    rate = view.hl_rate_h
    notional = view.hl_notional
    
    # 1. Compute rolling funding carry acceleration (e.g. 72h rate vs 24h rate change)
    rate_72 = rate.rolling(72, min_periods=24).mean()
    rate_24 = rate.rolling(24, min_periods=12).mean()
    signal = -(rate_24 - rate_72)
    
    # 2. Add a slow volatility-adjusted momentum component (168h return / vol)
    ret_168 = close.pct_change(168, fill_method=None)
    vol_168 = close.pct_change(1, fill_method=None).rolling(168, min_periods=48).std()
    mom_signal = ret_168.div(vol_168.clip(lower=1e-8), axis=0)
    mom_signal = mom_signal.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # Combine signals
    combined = signal.sub(signal.mean(axis=1), axis=0) + 0.5 * mom_signal.sub(mom_signal.mean(axis=1), axis=0)
    
    # 3. Smooth weights via exponential moving average to suppress turnover (<0.02/hr)
    halflife = int(config.get("halflife", 48))
    w = combined.ewm(halflife=halflife, adjust=False).mean()
    
    # 4. Strict neutrality and cap projection (max single coin weight = 0.15)
    max_w = float(config.get("max_single_coin_weight", 0.15))
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    
    max_abs_w = w.abs().max(axis=1).clip(lower=max_w)
    w = w.mul(max_w / max_abs_w, axis=0)
    
    sum_abs_w = w.abs().sum(axis=1).clip(lower=1.0)
    w = w.div(sum_abs_w, axis=0)
    
    return w
