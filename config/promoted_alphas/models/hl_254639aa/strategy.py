import numpy as np

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    open_ = view.hl_open
    high = view.hl_high
    low = view.hl_low
    
    # Garman-Klass volatility proxy
    log_hl = np.log(high / low.clip(lower=1e-8))
    log_co = np.log(close / open_.clip(lower=1e-8))
    gk_var = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)
    gk_var = gk_var.clip(lower=1e-8)
    
    # Parkinson volatility proxy
    pk_var = (log_hl ** 2) / (4.0 * np.log(2.0))
    pk_var = pk_var.clip(lower=1e-8)
    
    # Noise ratio: high GK relative to PK indicates shadow/liquidation expansion with small body
    gk_smooth = gk_var.ewm(span=36, min_periods=12).mean()
    pk_smooth = pk_var.ewm(span=36, min_periods=12).mean()
    noise_ratio = gk_smooth / pk_smooth.clip(lower=1e-8)
    
    # Dynamic cross-sectional standardization
    noise_cs_mean = noise_ratio.mean(axis=1)
    noise_cs_std = noise_ratio.std(axis=1).clip(lower=1e-6)
    noise_weight = 1.0 + (noise_ratio.sub(noise_cs_mean, axis=0)).div(noise_cs_std, axis=0).clip(-1.5, 1.5)
    
    # 36h cumulative return relative to market
    ret_36h = close / close.shift(36).clip(lower=1e-8) - 1.0
    mkt_ret_36h = ret_36h.mean(axis=1)
    xs_ret_36h = ret_36h.sub(mkt_ret_36h, axis=0)
    
    # Raw mean reversion signal modulated by noise ratio
    raw_signal = -xs_ret_36h * noise_weight
    
    # Slower smoothed drift with 24h EMA to keep turnover low
    sig_smooth = raw_signal.ewm(span=24, min_periods=12).mean()
    
    # Cross-sectional inverse volatility scaling
    hist_vol = close.pct_change().rolling(72, min_periods=24).std().clip(lower=1e-4)
    inv_vol = 1.0 / hist_vol
    inv_vol = inv_vol.div(inv_vol.sum(axis=1).clip(lower=1e-8), axis=0)
    
    w = sig_smooth * inv_vol
    
    # Exact portfolio projection contract
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    
    max_w = min(0.12, 0.12)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    
    return w
