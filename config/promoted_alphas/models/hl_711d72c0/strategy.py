STRATEGY_MODE = "hl_single_venue"

import numpy as np
import pandas as pd

def generate_weights(view, config):
    close = view.hl_close
    notional = view.hl_notional
    
    # 1. Calculate 72-hour cross-sectional momentum (return over 72h)
    ret_72h = close.pct_change(72, fill_method=None)
    
    # 2. Calculate rolling 72h volatility for risk scaling
    vol_72h = close.pct_change(1, fill_method=None).rolling(72, min_periods=24).std()
    
    # 3. Liquidity/volume weight (average 24h notional)
    vol_weights = notional.rolling(24, min_periods=6).mean()
    vol_weights = vol_weights.div(vol_weights.sum(axis=1).clip(lower=1e-8), axis=0)
    
    # 4. Raw signal: momentum divided by volatility, adjusted by volume weight
    signal = ret_72h.div(vol_72h.clip(lower=1e-4), axis=0)
    signal = signal.mul(vol_weights, axis=0)
    
    # 5. Neutralize BTC beta if BTC in columns
    if "BTC" in signal.columns:
        btc_ret = close["BTC"].pct_change(1, fill_method=None)
        # simple regression beta proxy via rolling cov / var
        cov = close.pct_change(1, fill_method=None).rolling(72, min_periods=24).cov(btc_ret)
        var = btc_ret.rolling(72, min_periods=24).var().clip(lower=1e-8)
        beta = cov.div(var, axis=0)
        # subtract beta * btc_signal component or simply orthogonalize signal
        # Here we neutralize cross-sectionally by removing beta-weighted market component
        signal = signal.sub(beta.mul(signal.mean(axis=1), axis=0), axis=0)

    # 6. Smooth target weights using EWM to survive 5bp execution costs
    span = int(config.get("ema_span", 48))
    w = signal.ewm(span=span, adjust=False, min_periods=1).mean()
    
    # 7. Strict projection & normalization to enforce constraints
    max_w = float(config.get("max_single_coin_weight", 0.25))
    
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    
    return w
