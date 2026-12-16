import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close
    high = view.hl_high
    low = view.hl_low
    notional = view.hl_notional

    channel_win = int(config.get("channel_win", 48))
    trend_win = int(config.get("trend_win", 336))
    rebal_interval = int(config.get("rebal_interval", 16))
    max_w = min(float(config.get("max_w", 0.12)), 0.12)

    high_roll = high.rolling(channel_win, min_periods=24).max()
    low_roll = low.rolling(channel_win, min_periods=24).min()
    range_roll = (high_roll - low_roll).clip(lower=1e-6)
    channel_pos = ((close - low_roll) / range_roll).clip(0.0, 1.0)

    channel_dev = channel_pos - 0.5
    channel_dev_xs = channel_dev.sub(channel_dev.mean(axis=1), axis=0).div(
        channel_dev.std(axis=1).clip(lower=1e-6), axis=0
    )
    rev_sig = -channel_dev_xs

    trend_ret = close.pct_change(trend_win).fillna(0.0)
    trend_xs = trend_ret.sub(trend_ret.mean(axis=1), axis=0).div(
        trend_ret.std(axis=1).clip(lower=1e-6), axis=0
    ).clip(-3.0, 3.0)

    vol_fast = notional.rolling(24, min_periods=12).mean()
    vol_slow = notional.rolling(168, min_periods=48).mean()
    liq_ratio = vol_fast / vol_slow.clip(lower=1e-6)
    liq_xs = liq_ratio.sub(liq_ratio.mean(axis=1), axis=0).div(
        liq_ratio.std(axis=1).clip(lower=1e-6), axis=0
    ).clip(-2.0, 2.0)

    climax_mult = 1.0 + 0.4 * liq_xs.clip(lower=-0.5, upper=2.0)
    raw_signal = (rev_sig + 0.30 * trend_xs) * climax_mult

    ret_1h = close.pct_change().fillna(0.0)
    mkt_ret = ret_1h["BTC"] if "BTC" in ret_1h.columns else ret_1h.mean(axis=1)

    mkt_var = mkt_ret.rolling(168, min_periods=48).var().clip(lower=1e-8)
    mkt_mean = mkt_ret.rolling(168, min_periods=48).mean()
    ret_mean = ret_1h.rolling(168, min_periods=48).mean()
    prod_mean = ret_1h.mul(mkt_ret, axis=0).rolling(168, min_periods=48).mean()
    cov = prod_mean.sub(ret_mean.mul(mkt_mean, axis=0), axis=0)
    beta = cov.div(mkt_var, axis=0).clip(-0.5, 2.5).fillna(1.0)

    w = raw_signal.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)

    port_beta = (w * beta).sum(axis=1)
    beta_dem = beta.sub(beta.mean(axis=1), axis=0)
    beta_denom = (beta_dem ** 2).sum(axis=1).clip(lower=1e-6)
    w = w.sub(beta_dem.mul(port_beta / beta_denom, axis=0), axis=0)

    if rebal_interval > 1:
        mask = pd.Series(np.arange(len(w)) % rebal_interval == 0, index=w.index)
        w = w.where(mask, axis=0).ffill().fillna(0.0)

    w = w.ewm(span=6, min_periods=1).mean()
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)

    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)

    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w
