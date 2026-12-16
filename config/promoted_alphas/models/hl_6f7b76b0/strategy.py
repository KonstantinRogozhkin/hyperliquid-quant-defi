STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    import numpy as np
    import pandas as pd
    
    close = view.hl_close
    notional = view.hl_notional
    trades = view.hl_trades.clip(lower=1.0)
    premium = view.hl_premium
    
    avg_trade_size = notional.div(trades)
    
    # Feature: combination of premium divergence and average trade size shock (72h baseline)
    ret_24 = close.pct_change(24)
    vol_72 = notional.rolling(72, min_periods=24).mean()
    trade_shock = avg_trade_size.div(vol_72.clip(lower=1.0)).sub(1.0)
    
    signal = premium.mul(-1.0).add(trade_shock.mul(-0.5)).sub(ret_24.mul(0.5))
    
    # 24h periodic rebalancing mask
    mask = pd.Series(np.arange(len(signal)) % 24 == 0, index=signal.index)
    signal = signal.where(mask, axis=0).ffill().fillna(0.0)
    
    # Zero-mean neutralization
    w = signal.sub(signal.mean(axis=1), axis=0)
    
    # Neutralize beta against BTC if present
    if "BTC" in w.columns:
        btc_s = w["BTC"]
        w = w.sub(btc_s, axis=0)
        w["BTC"] = 0.0
    
    # Gross scaling to 0.85
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    
    # Capping at 0.10 max single coin weight
    max_w = min(float(config.get("max_single_coin_weight", 0.10)), 0.12)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    
    # Scale max to max_w
    max_vals = w.abs().max(axis=1).clip(lower=max_w)
    w = w.mul(max_w / max_vals, axis=0)
    
    # Final gross normalization to 1.0
    total_gross = w.abs().sum(axis=1).clip(lower=1.0)
    w = w.mul(1.0 / total_gross, axis=0)
    
    return w.fillna(0.0)
