import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close.astype(float)
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    btc = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    beta_hours = int(config.get("beta_hours", 168))
    resid_hours = int(config.get("resid_hours", 48))
    liq_hours = int(config.get("liq_hours", 72))
    liq_baseline_hours = int(config.get("liq_baseline_hours", 336))
    smooth_hours = int(config.get("smooth_hours", 24))
    rebalance_hours = int(config.get("rebalance_hours", 6))
    max_w = min(float(config.get("max_single_coin_weight", 0.12)), 0.12)

    cov = ret.rolling(beta_hours, min_periods=max(24, beta_hours // 3)).cov(btc)
    var = btc.rolling(beta_hours, min_periods=max(24, beta_hours // 3)).var().replace(0.0, np.nan)
    beta = cov.div(var, axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    residual = ret.sub(btc, axis=0).mul(beta, axis=0)
    residual = ret - residual
    momentum = residual.rolling(resid_hours, min_periods=max(12, resid_hours // 3)).sum()

    trades = view.hl_trades.astype(float).clip(lower=1.0)
    activity = np.log1p(trades)
    local_activity = activity.rolling(liq_hours, min_periods=max(12, liq_hours // 3)).mean()
    baseline = activity.rolling(liq_baseline_hours, min_periods=max(72, liq_baseline_hours // 3)).mean()
    relative_activity = local_activity - baseline
    attenuation = (-relative_activity).clip(lower=0.0)
    attenuation = attenuation.div(attenuation.rolling(24 * 14, min_periods=72).std().replace(0.0, np.nan), axis=0).clip(upper=2.0)
    score = momentum * (1.0 + attenuation)

    scale = score.abs().mean(axis=1).replace(0.0, np.nan)
    raw = score.div(scale, axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    raw = raw.ewm(span=smooth_hours, adjust=False, min_periods=1).mean()
    w = raw.sub(raw.mean(axis=1), axis=0)
    mask = pd.Series(np.arange(len(w)) % max(1, rebalance_hours) == 0, index=w.index)
    w = w.where(mask, axis=0).ffill().fillna(0.0)

    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w.reindex(index=close.index, columns=close.columns).fillna(0.0)
