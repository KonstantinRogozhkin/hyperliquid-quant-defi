import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close.astype(float)
    ret = np.log(close.clip(lower=1e-12)).diff()
    short_h = int(config.get("short_horizon", 24))
    trend_h = int(config.get("trend_horizon", 168))
    smooth_h = int(config.get("smooth_horizon", 12))
    short_rev = -np.log(close / close.shift(short_h))
    trend = np.log(close / close.shift(trend_h))
    # Cross-sectional rank scaling keeps unlike horizons comparable and resists outliers.
    rev_rank = short_rev.rank(axis=1, pct=True) - 0.5
    trend_rank = trend.rank(axis=1, pct=True) - 0.5
    signal = rev_rank + float(config.get("trend_mix", 0.5)) * trend_rank
    # Remove the BTC market move from each coin's return history before portfolio formation.
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    beta_window = int(config.get("beta_window", 168))
    cov = ret.rolling(beta_window, min_periods=max(24, beta_window // 3)).cov(market)
    var = market.rolling(beta_window, min_periods=max(24, beta_window // 3)).var().replace(0.0, np.nan)
    beta = cov.div(var, axis=0)
    residual_trend = trend - beta.mul(np.log(close["BTC"] / close["BTC"].shift(trend_h)) if "BTC" in close.columns else trend.mean(axis=1), axis=0)
    resid_rank = residual_trend.rank(axis=1, pct=True) - 0.5
    signal = rev_rank + float(config.get("trend_mix", 0.5)) * resid_rank
    # Convert cross-sectional signal to dollar-neutral weights, then smooth causally.
    w = signal.sub(signal.mean(axis=1), axis=0)
    w = w.ewm(span=smooth_h, adjust=False, min_periods=1).mean()
    rebalance = int(config.get("rebalance_hours", 12))
    if rebalance > 1:
        mask = pd.Series(np.arange(len(w)) % rebalance == 0, index=w.index)
        w = w.where(mask, axis=0).ffill().fillna(0.0)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    max_w = min(float(config.get("max_weight", 0.12)), 0.12)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w.reindex(index=close.index, columns=close.columns).fillna(0.0)
