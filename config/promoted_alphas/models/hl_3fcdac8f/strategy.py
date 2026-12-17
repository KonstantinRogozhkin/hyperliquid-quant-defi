import numpy as np

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    trades = view.hl_trades
    
    ret_1h = close.pct_change().fillna(0.0)
    btc_ret = ret_1h["BTC"] if "BTC" in ret_1h.columns else ret_1h.mean(axis=1)
    
    mean_xy = ret_1h.mul(btc_ret, axis=0).rolling(168, min_periods=72).mean()
    mean_x = ret_1h.rolling(168, min_periods=72).mean()
    mean_y = btc_ret.rolling(168, min_periods=72).mean()
    cov_xy = mean_xy.sub(mean_x.mul(mean_y, axis=0), axis=0)
    var_y = btc_ret.rolling(168, min_periods=72).var().clip(lower=1e-8)
    beta = cov_xy.div(var_y, axis=0).clip(lower=-0.5, upper=2.5).fillna(1.0)
    
    horizon = int(config.get("horizon", 36))
    log_ret = np.log(close / close.shift(horizon)).fillna(0.0)
    btc_log_ret = log_ret["BTC"] if "BTC" in log_ret.columns else log_ret.mean(axis=1)
    resid_ret = log_ret.sub(beta.mul(btc_log_ret, axis=0), axis=0)
    
    vol = ret_1h.rolling(horizon, min_periods=18).std().mul(np.sqrt(horizon)).clip(lower=1e-4)
    std_resid = resid_ret / vol
    
    tc_short = trades.rolling(horizon, min_periods=18).mean()
    tc_base = trades.rolling(168, min_periods=72).mean().clip(lower=1.0)
    tc_mid = trades.rolling(72, min_periods=24).mean().clip(lower=1.0)
    activity_ratio = 0.5 * (tc_short / tc_base) + 0.5 * (tc_short / tc_mid)
    
    vacuum_factor = np.clip(1.15 - activity_ratio, 0.0, 1.0)
    raw_signal = -std_resid * vacuum_factor
    
    ema_span = int(config.get("ema_span", 20))
    signal = raw_signal.ewm(span=ema_span, min_periods=6).mean().fillna(0.0)
    
    w = signal.copy()
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    
    max_w = min(float(config.get("max_w", 0.11)), 0.12)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    
    return w
