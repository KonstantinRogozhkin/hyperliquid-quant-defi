import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    notional = view.hl_notional.astype(float)
    max_w = float(config.get("max_single_coin_weight", 0.25))
    short_h = int(config.get("short_vol", 24))
    long_h = int(config.get("long_vol", 168))
    trend_h = int(config.get("trend_h", 48))
    volume_h = int(config.get("volume_window", 168))
    beta_h = int(config.get("beta_window", 168))
    smooth_h = float(config.get("smooth_halflife", 36))
    rebalance_h = max(1, int(config.get("rebalance_h", 24)))

    log_price = np.log(close.where(close > 0))
    ret = log_price.diff().replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    market_var = market.rolling(beta_h, min_periods=max(24, beta_h // 2)).var().replace(0, np.nan)
    beta = ret.rolling(beta_h, min_periods=max(24, beta_h // 2)).cov(market).div(market_var, axis=0)
    beta = beta.clip(-3.0, 3.0).fillna(1.0)
    residual = ret.sub(beta.mul(market, axis=0)).fillna(0.0)

    fast_vol = residual.rolling(short_h, min_periods=max(12, short_h // 2)).std()
    slow_vol = residual.rolling(long_h, min_periods=max(48, long_h // 2)).std()
    compression = (slow_vol / fast_vol.replace(0, np.nan)).clip(0.0, 3.0)
    compression = (compression - 1.0).clip(lower=0.0)

    log_volume = np.log(notional.where(notional > 0))
    volume_mean = log_volume.rolling(volume_h, min_periods=max(48, volume_h // 2)).mean()
    volume_std = log_volume.rolling(volume_h, min_periods=max(48, volume_h // 2)).std().replace(0, np.nan)
    volume_shock = ((log_volume - volume_mean) / volume_std).clip(-3.0, 3.0)
    confirmation = volume_shock.clip(lower=0.0).rolling(6, min_periods=1).mean().clip(upper=2.0)

    trend = residual.rolling(trend_h, min_periods=max(12, trend_h // 2)).sum()
    scaled_trend = (trend / (slow_vol * np.sqrt(trend_h)).replace(0, np.nan)).clip(-3.0, 3.0)
    raw = (scaled_trend * compression * confirmation).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    raw = raw.sub(raw.mean(axis=1), axis=0)
    centered_beta = beta.sub(beta.mean(axis=1), axis=0)
    beta_denom = centered_beta.pow(2).sum(axis=1).replace(0, np.nan)
    beta_loading = raw.mul(centered_beta).sum(axis=1).div(beta_denom).fillna(0.0)
    raw = raw.sub(centered_beta.mul(beta_loading, axis=0))
    scale = raw.abs().sum(axis=1).replace(0, np.nan)
    target = raw.div(scale, axis=0).fillna(0.0)
    smooth = target.ewm(halflife=smooth_h, adjust=False).mean()
    rebalance_rows = pd.Series(np.arange(len(smooth)) % rebalance_h == 0, index=smooth.index)
    w = smooth.where(rebalance_rows, np.nan).ffill().fillna(0.0)

    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    max_abs = w.abs().max(axis=1)
    w = w.mul((max_w / max_abs.replace(0, np.nan)).clip(upper=1.0).fillna(1.0), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul((1.0 / gross.replace(0, np.nan)).clip(upper=1.0).fillna(1.0), axis=0)
    return w.reindex(index=close.index, columns=close.columns).fillna(0.0)
