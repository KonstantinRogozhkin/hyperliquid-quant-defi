import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    rate = view.hl_rate_h
    notional = view.hl_notional
    
    halflife = int(config.get("halflife", 72))
    max_w = float(config.get("max_single_coin_weight", 0.20))
    
    # 1. Compute multi-horizon funding carry (negative rate accumulation)
    carry_72 = -rate.rolling(72, min_periods=24).mean()
    carry_168 = -rate.rolling(168, min_periods=48).mean()
    raw_signal = carry_72 - 0.5 * carry_168
    
    # 2. Volatility scaling to prevent single-coin dominance
    ret = close.pct_change()
    vol = ret.rolling(72, min_periods=24).std().replace(0, np.nan)
    vol_scaled = raw_signal / vol
    
    # 3. Cross-sectional z-score
    mean_cs = vol_scaled.mean(axis=1)
    std_cs = vol_scaled.std(axis=1).replace(0, np.nan)
    z_signal = vol_scaled.sub(mean_cs, axis=0).div(std_cs, axis=0)
    
    # 4. Temporal smoothing (EMA) to control turnover and survive 5bp execution costs
    w = z_signal.ewm(halflife=halflife, min_periods=1).mean()
    
    # 5. Neutralize BTC beta if BTC is present in columns
    if "BTC" in w.columns:
        btc_ret = ret["BTC"]
        # compute rolling covariance/variance against BTC
        cov = ret.rolling(168, min_periods=48).cov(btc_ret)
        var = btc_ret.rolling(168, min_periods=48).var().replace(0, np.nan)
        beta = cov.div(var, axis=0).fillna(0)
        # subtract beta component to enforce market neutrality
        w = w - beta.mul(w.mean(axis=1), axis=0)
    
    # 6. Strict neutrality and cap projection
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    
    max_abs = w.abs().max(axis=1)
    mask_max = max_abs > max_w
    if mask_max.any():
        w.loc[mask_max] = w.loc[mask_max].mul(max_w / max_abs[mask_max], axis=0)
        
    gross = w.abs().sum(axis=1)
    mask_gross = gross > 1.0
    if mask_gross.any():
        w.loc[mask_gross] = w.loc[mask_gross].div(gross[mask_gross], axis=0)
        
    return w.fillna(0.0)
