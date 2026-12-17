import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    
    # 1. Causal momentum acceleration: return over 24h minus return over previous 24h (reversion)
    ret_24 = close.pct_change(24)
    ret_prev_24 = close.shift(24).pct_change(24)
    accel = ret_24 - ret_prev_24
    
    # 2. Volatility normalization using rolling std of returns
    vol = ret_24.rolling(48, min_periods=12).std().clip(lower=1e-6)
    signal = -accel / vol
    
    # 3. Smooth signal with EMA to lower turnover (costs under 5-10 bps)
    span = int(config.get("ema_span", 24))
    w = signal.ewm(span=span, min_periods=1).mean()
    
    # 4. Periodic rebalancing mask (every 6 hours) to reduce turnover further
    mask = pd.Series(np.arange(len(w)) % 6 == 0, index=w.index)
    w = w.where(mask, axis=0).ffill().fillna(0.0)
    
    # 5. Neutralization and projection to bounds
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    
    # Scale active rows to target gross 0.85 before capping
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    
    max_w = min(float(config.get("max_single_coin_weight", 0.10)), 0.12)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    
    max_abs = w.abs().max(axis=1)
    w = w.mul(max_w / max_abs.clip(lower=max_w), axis=0)
    
    sum_abs = w.abs().sum(axis=1)
    w = w.mul(1.0 / sum_abs.clip(lower=1.0), axis=0)
    
    return w.fillna(0.0)

_hln_daily_target = generate_weights

def generate_weights(view, config):
    import numpy as np
    target = _hln_daily_target(view, config)
    if not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError("non_finite_target")
    active = target.abs().sum(axis=1).gt(0.0)
    return target.rolling(24, min_periods=1).mean().where(active, other=0.0, axis=0)
