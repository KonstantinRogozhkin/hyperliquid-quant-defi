import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    high = view.hl_high
    low = view.hl_low
    notional = view.hl_notional
    trades = view.hl_trades
    
    # 1. Parkinson volatility for robust risk normalization
    hl_ratio = high.div(low.clip(lower=1e-8), axis=0)
    hl_ratio = hl_ratio.replace([np.inf, -np.inf], np.nan).fillna(1.0)
    parkinson_var = (np.log(hl_ratio.clip(lower=1.0)) ** 2) / (4.0 * np.log(2.0))
    vol = parkinson_var.rolling(window=48, min_periods=12).mean().pow(0.5).fillna(1.0)
    vol = vol.clip(lower=1e-4)
    
    # 2. Mean-reversion signal: negative z-score of close relative to 96h EMA
    ema96 = close.ewm(halflife=96, min_periods=24).mean()
    ema96_std = close.rolling(window=96, min_periods=24).std().clip(lower=1e-4)
    zscore = (close - ema96).div(ema96_std, axis=0)
    signal = -zscore  # fade extremes (mean reversion)
    
    # 3. Microstructure flow adjustment: average trade size (notional / trades)
    avg_trade_size = notional.div(trades.clip(lower=1.0), axis=0)
    trade_size_z = avg_trade_size.sub(avg_trade_size.mean(axis=1), axis=0).div(avg_trade_size.std(axis=1).clip(lower=1e-4), axis=0)
    
    # Combine signals and divide by vol
    raw_w = signal.sub(0.2 * trade_size_z.fillna(0), axis=0).div(vol, axis=0)
    raw_w = raw_w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # 4. Low-turnover EMA smoothing (halflife=72h)
    w = raw_w.ewm(halflife=72, min_periods=1).mean()
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # 5. Robust BTC beta-neutralization
    if "BTC" in w.columns:
        btc_s = w["BTC"]
        w = w.sub(btc_s, axis=0)
        w["BTC"] = 0.0
    
    # 6. Strict neutrality & gross leverage scaling
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    
    # 7. Single-coin cap and final normalization
    cap = float(config.get("max_single_coin_weight", 0.08))
    cap = min(cap, 0.12)
    w = w.clip(-cap, cap)
    w = w.sub(w.mean(axis=1), axis=0)
    
    max_w_val = w.abs().max(axis=1)
    w = w.mul(cap / max_w_val.clip(lower=cap), axis=0)
    
    sum_w_abs = w.abs().sum(axis=1)
    w = w.mul(1.0 / sum_w_abs.clip(lower=1.0), axis=0)
    
    return w.fillna(0.0)
