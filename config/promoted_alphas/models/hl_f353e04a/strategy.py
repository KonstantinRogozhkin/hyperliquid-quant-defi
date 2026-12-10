STRATEGY_MODE = "hl_single_venue"

import numpy as np
import pandas as pd

def generate_weights(view, config):
    close = view.hl_close
    rate = view.hl_rate_h
    notional = view.hl_notional
    
    # 1. Funding acceleration and cross-sectional dispersion
    rate_change = rate.diff(24)
    rate_accel = rate_change.sub(rate_change.mean(axis=1), axis=0)
    
    # 2. Slow return reversal (72h)
    ret_72 = close.pct_change(72)
    rev_signal = ret_72.mul(-1.0)
    rev_signal = rev_signal.sub(rev_signal.mean(axis=1), axis=0)
    
    # Combined raw signal
    raw = rate_accel.mul(0.6).add(rev_signal.mul(0.4))
    
    # Smooth via EWM to control turnover (span=48)
    w = raw.ewm(span=48, min_periods=12).mean()
    
    # 3. Safe BTC beta neutralization
    if "BTC" in w.columns:
        btc_ret = close["BTC"].pct_change(1).fillna(0.0)
        for col in w.columns:
            if col == "BTC":
                continue
            col_ret = close[col].pct_change(1).fillna(0.0)
            # Rolling covariance / variance for beta
            cov_val = col_ret.rolling(72, min_periods=24).cov(btc_ret)
            var_val = btc_ret.rolling(72, min_periods=24).var()
            beta = cov_val.div(var_val.clip(lower=1e-8)).fillna(0.0)
            w[col] = w[col].sub(w["BTC"].mul(beta, axis=0), axis=0)
    
    # 4. Enforce neutrality, caps, and robust target gross leverage
    max_w = float(config.get("max_single_coin_weight", 0.25))
    
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    
    # Scale to ensure mean gross >= 0.25
    max_abs = w.abs().max(axis=1).clip(lower=max_w)
    w = w.mul(max_w / max_abs, axis=0)
    
    sum_abs = w.abs().sum(axis=1).clip(lower=0.25)
    w = w.mul(0.5 / sum_abs, axis=0)
    
    return w.fillna(0.0)
