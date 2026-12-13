import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    max_w = float(config.get("max_single_coin_weight", 0.12))
    trend_window = int(config.get("trend_window", 72))
    pullback_window = int(config.get("pullback_window", 12))
    ema_halflife = float(config.get("ema_halflife", 18.0))
    
    close = view.hl_close
    open_p = view.hl_open
    high = view.hl_high
    low = view.hl_low
    rate_h = view.hl_rate_h
    premium = view.hl_premium
    
    ret_1h = close.pct_change().fillna(0.0)
    btc_ret = ret_1h["BTC"] if "BTC" in ret_1h.columns else ret_1h.mean(axis=1)
    
    # Strictly causal 120h rolling beta against BTC via rolling moments
    mean_xy = ret_1h.mul(btc_ret, axis=0).rolling(120, min_periods=48).mean()
    mean_x = ret_1h.rolling(120, min_periods=48).mean()
    mean_y = btc_ret.rolling(120, min_periods=48).mean()
    cov_xy = mean_xy.sub(mean_x.mul(mean_y, axis=0), axis=0)
    var_y = ((btc_ret ** 2).rolling(120, min_periods=48).mean() - (mean_y ** 2)).clip(lower=1e-8)
    beta = cov_xy.div(var_y, axis=0).fillna(1.0).clip(0.2, 2.5)
    
    # 1. Multi-day residual momentum (trend foundation)
    ret_trend = np.log(close / close.shift(trend_window).clip(lower=1e-6)).fillna(0.0)
    btc_trend = ret_trend["BTC"] if "BTC" in ret_trend.columns else ret_trend.mean(axis=1)
    resid_trend = ret_trend.sub(beta.mul(btc_trend, axis=0), axis=0)
    z_trend = resid_trend.sub(resid_trend.mean(axis=1), axis=0).div(resid_trend.std(axis=1).clip(lower=1e-6), axis=0)
    
    # 2. Intraday pullback (mean-reversion of short-term 12h overextension)
    ret_pb = np.log(close / close.shift(pullback_window).clip(lower=1e-6)).fillna(0.0)
    z_pullback = - ret_pb.sub(ret_pb.mean(axis=1), axis=0).div(ret_pb.std(axis=1).clip(lower=1e-6), axis=0)
    
    # 3. Bar structure: Wick absorption vs rejection
    candle_range = (high - low).clip(lower=1e-6)
    upper_wick = (high - np.maximum(open_p, close)).clip(lower=0.0)
    lower_wick = (np.minimum(open_p, close) - low).clip(lower=0.0)
    wick_asym = (lower_wick - upper_wick) / candle_range
    wick_smooth = wick_asym.ewm(span=24, min_periods=8).mean()
    z_wick = wick_smooth.sub(wick_smooth.mean(axis=1), axis=0).div(wick_smooth.std(axis=1).clip(lower=1e-6), axis=0)
    
    # 4. Close-Location Value (CLV) exhaustion
    clv = (2.0 * close - high - low) / candle_range
    clv_smooth = clv.ewm(span=18, min_periods=6).mean()
    z_clv = - clv_smooth.sub(clv_smooth.mean(axis=1), axis=0).div(clv_smooth.std(axis=1).clip(lower=1e-6), axis=0)
    
    # 5. Basis & funding carry drag penalty
    prem_smooth = premium.ewm(span=24, min_periods=8).mean()
    rate_smooth = rate_h.ewm(span=48, min_periods=12).mean()
    z_prem = prem_smooth.sub(prem_smooth.mean(axis=1), axis=0).div(prem_smooth.std(axis=1).clip(lower=1e-6), axis=0)
    z_rate = rate_smooth.sub(rate_smooth.mean(axis=1), axis=0).div(rate_smooth.std(axis=1).clip(lower=1e-6), axis=0)
    z_basis = 0.5 * z_prem + 0.5 * z_rate
    
    # 6. Parkinson range volatility for risk parity inverse-vol weighting
    park_var = (np.log(high / low.clip(lower=1e-6)) ** 2) / (4.0 * np.log(2.0))
    park_vol = np.sqrt(park_var.rolling(48, min_periods=12).mean()).clip(lower=1e-4)
    inv_vol = 1.0 / park_vol
    inv_vol_w = inv_vol.div(inv_vol.sum(axis=1), axis=0)
    
    # Synthesize composite alpha
    raw_alpha = (
        0.40 * z_trend +
        0.25 * z_pullback +
        0.20 * z_wick +
        0.15 * z_clv -
        0.20 * z_basis
    )
    scaled_alpha = raw_alpha * inv_vol_w
    
    # Low-turnover exponential smoothing
    w = scaled_alpha.ewm(halflife=ema_halflife, min_periods=12).mean()
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # Portfolio neutrality: Dollar-neutral + dynamic beta-neutralization
    w = w.sub(w.mean(axis=1), axis=0)
    port_beta = (w * beta).sum(axis=1)
    beta_dev = beta.sub(beta.mean(axis=1), axis=0)
    beta_denom = (beta_dev ** 2).sum(axis=1).clip(lower=1e-6)
    adj = beta_dev.mul(port_beta / beta_denom, axis=0)
    w = w - adj
    w = w.sub(w.mean(axis=1), axis=0)
    
    # Target gross scaling and strict single-coin cap
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    cap = min(float(max_w), 0.12)
    w = w.clip(-cap, cap)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    
    return w.fillna(0.0)
