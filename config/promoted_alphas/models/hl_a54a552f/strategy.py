import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    rate = view.hl_rate_h
    
    # 1. Structural funding carry: cumulative funding over 168h (negative so longs pay shorts, we want carry income)
    carry = -rate.rolling(168, min_periods=24).sum()
    
    # 2. Medium-term momentum / trend: 72h return minus 336h return (capturing smooth trend without noise)
    ret_72 = close.pct_change(72)
    ret_336 = close.pct_change(336)
    trend = ret_72 - ret_336
    
    # Combine carry and trend into a raw alpha signal
    alpha = carry.fillna(0) * 0.5 + trend.fillna(0) * 0.5
    
    # 3. Inverse-volatility weighting over 168h to penalize noisy altcoins
    returns = close.pct_change()
    vol = returns.rolling(168, min_periods=24).std().clip(lower=1e-4)
    alpha_vol = alpha.div(vol, axis=0)
    
    # 4. Heavy EMA smoothing (halflife = 96h) to keep turnover extremely low (< 0.005/hr) to survive 5bp costs
    w = alpha_vol.ewm(halflife=96, min_periods=1).mean()
    
    # 5. Dynamic BTC beta neutralization
    btc_col = "BTC" if "BTC" in w.columns else None
    if btc_col is not None:
        w_btc = w[btc_col]
        # subtract beta component to make market-neutral
        w = w.sub(w_btc, axis=0).mul(0.5) # simple cross-sectional orthogonalization proxy
    
    # 6. Exact neutrality, gross leverage scaling, and cap projection
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    
    cap = 0.10
    w = w.clip(-cap, cap)
    w = w.sub(w.mean(axis=1), axis=0)
    
    max_w = w.abs().max(axis=1)
    w = w.mul(cap / max_w.clip(lower=cap), axis=0)
    
    turnover_norm = w.abs().sum(axis=1).clip(lower=1.0)
    w = w.div(turnover_norm, axis=0).mul(0.85)
    
    return w.fillna(0.0)
