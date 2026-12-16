import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close.replace(0.0, np.nan)
    ret = np.log(close).diff().replace([np.inf, -np.inf], np.nan)
    market = ret['BTC'] if 'BTC' in ret.columns else ret.mean(axis=1)
    window = int(config.get('beta_window', 168))
    min_periods = int(config.get('beta_min_periods', 72))
    cov = ret.rolling(window, min_periods=min_periods).cov(market)
    var = market.rolling(window, min_periods=min_periods).var()
    beta = cov.div(var.where(var > 1e-12), axis=0).clip(-3.0, 3.0)
    residual = ret.sub(beta.mul(market, axis=0))
    vol = residual.rolling(window, min_periods=min_periods).std().clip(lower=1e-4)
    shock = residual.shift(1).div(vol.shift(1)).clip(-5.0, 5.0)
    subsided = residual.abs().lt(residual.shift(1).abs())
    signal = (-shock).where(subsided, 0.0).where(vol.notna() & beta.notna(), 0.0)
    signal = signal.ewm(span=int(config.get('smooth_hours', 24)), adjust=False).mean()
    w = signal.sub(signal.mean(axis=1), axis=0)
    rebalance = int(config.get('rebalance_hours', 24))
    mask = pd.Series(np.arange(len(w)) % rebalance == 0, index=w.index)
    w = w.where(mask, axis=0).ffill().fillna(0.0)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    max_w = min(float(config.get('max_w', 0.12)), 0.12)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w
