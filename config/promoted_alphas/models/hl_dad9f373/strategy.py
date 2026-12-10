import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close
    beta_h = int(config.get("beta_h", 168))
    trend_h = int(config.get("trend_h", 96))
    pullback_h = int(config.get("pullback_h", 12))
    smooth_h = float(config.get("smooth_h", 18))
    rebal_h = int(config.get("rebal_h", 12))
    target_gross = float(config.get("target_gross", 0.85))
    max_w = float(config.get("max_single_coin_weight", 0.25))

    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    market_var = market.rolling(beta_h, min_periods=72).var()
    beta = ret.rolling(beta_h, min_periods=72).cov(market)
    beta = beta.div(market_var.clip(lower=1e-10), axis=0).clip(-1.0, 4.0)
    residual = ret.sub(beta.mul(market, axis=0))
    vol = residual.rolling(beta_h, min_periods=72).std().clip(lower=0.001)

    # Separate the established trend from the recent countertrend move.
    old_drift = residual.shift(pullback_h).rolling(trend_h, min_periods=trend_h).sum()
    old_vol = vol.shift(pullback_h)
    trend = old_drift.div(old_vol * np.sqrt(trend_h))
    recent = residual.rolling(pullback_h, min_periods=pullback_h).sum()
    pullback = recent.div(vol * np.sqrt(pullback_h))
    direction = np.tanh(trend / 2.0)
    against_trend = (-np.sign(trend) * pullback).clip(lower=0.0, upper=2.0)
    # Trade moderate pullbacks within an established residual trend.
    # Strong trend breaks receive less exposure than moderate pullbacks.
    intact = np.exp(-((-np.sign(trend) * pullback - 2.0).clip(lower=0.0)))
    score = direction * against_trend * intact

    liquidity = view.hl_notional.rolling(72, min_periods=36).mean()
    valid = close.notna() & beta.notna() & vol.notna() & score.notna() & (liquidity > 0.0)
    mask = valid.astype(float)
    count = mask.sum(axis=1).clip(lower=1.0)
    b = beta.fillna(0.0)
    bc = b.sub(b.mul(mask).sum(axis=1).div(count), axis=0).mul(mask)
    beta_norm = bc.pow(2).sum(axis=1).clip(lower=1e-12)

    def neutralize(x):
        x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0).mul(mask)
        x = x.sub(x.sum(axis=1).div(count), axis=0).mul(mask)
        loading = x.mul(bc).sum(axis=1).div(beta_norm)
        return x.sub(bc.mul(loading, axis=0))

    target = neutralize(score.div(np.sqrt(vol)))
    gross = target.abs().sum(axis=1)
    target = target.mul(target_gross / gross.clip(lower=1e-12), axis=0)
    target = target.mul(max_w / target.abs().max(axis=1).clip(lower=max_w), axis=0)
    smooth = target.ewm(halflife=smooth_h, adjust=False).mean()
    w = neutralize(smooth)
    gross = w.abs().sum(axis=1)
    deploy = pd.Series(np.where(gross > 0.03, target_gross / gross.clip(lower=1e-12), 0.0), index=close.index)
    w = w.mul(deploy, axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    # Rebalance on absolute UTC hour boundaries, independent of sample length.
    hour = np.asarray(close.index, dtype=np.int64) // 3600000
    rebalance = pd.Series((hour % rebal_h) == 0, index=close.index)
    w.loc[~rebalance, :] = np.nan
    w = w.ffill().fillna(0.0)

    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w
