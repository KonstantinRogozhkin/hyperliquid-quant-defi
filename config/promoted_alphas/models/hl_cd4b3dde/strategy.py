import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    volume = view.hl_notional.astype(float).clip(lower=0.0)
    beta_h = int(config.get("beta_h", 336))
    fast_h = int(config.get("fast_h", 24))
    trend_h = int(config.get("trend_h", 168))
    volume_h = int(config.get("volume_h", 168))
    smooth_h = float(config.get("smooth_h", 36.0))
    trend_mix = float(config.get("trend_mix", 0.35))
    gross_target = float(config.get("gross_target", 0.90))
    max_w = min(float(config.get("max_single_coin_weight", 0.25)), float(config.get("position_cap", 0.12)))
    min_beta = max(24, beta_h // 3)

    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    market_mean = market.rolling(beta_h, min_periods=min_beta).mean()
    market_var = market.rolling(beta_h, min_periods=min_beta).var(ddof=0)
    ret_mean = ret.rolling(beta_h, min_periods=min_beta).mean()
    cross_mean = ret.mul(market, axis=0).rolling(beta_h, min_periods=min_beta).mean()
    cov = cross_mean.sub(ret_mean.mul(market_mean, axis=0))
    beta = cov.div(market_var.clip(lower=1e-10), axis=0).clip(-2.0, 4.0)
    residual = ret.sub(beta.mul(market, axis=0))
    sigma = residual.rolling(volume_h, min_periods=max(24, volume_h // 3)).std(ddof=0).clip(lower=1e-5)

    short_move = residual.rolling(fast_h, min_periods=fast_h).sum()
    short_move = short_move.div(sigma * np.sqrt(fast_h))
    old_trend = residual.shift(fast_h).rolling(trend_h, min_periods=trend_h).sum()
    old_trend = old_trend.div(sigma * np.sqrt(trend_h))

    recent_volume = volume.rolling(fast_h, min_periods=fast_h).mean()
    baseline_volume = volume.shift(fast_h).rolling(volume_h, min_periods=volume_h).mean()
    volume_ratio = recent_volume.div(baseline_volume.clip(lower=1.0))
    shock = ((volume_ratio - 1.0) / 1.5).clip(lower=0.0, upper=1.0)

    reversal_rank = short_move.rank(axis=1, pct=True)
    reversal_rank = reversal_rank.sub(reversal_rank.mean(axis=1), axis=0) * -2.0
    trend_rank = old_trend.rank(axis=1, pct=True)
    trend_rank = trend_rank.sub(trend_rank.mean(axis=1), axis=0) * 2.0
    score = reversal_rank.mul(shock) + trend_mix * trend_rank.mul(1.0 - shock)
    valid = close.notna() & beta.notna() & sigma.notna() & old_trend.notna() & volume_ratio.notna()
    score = score.where(valid, 0.0).fillna(0.0)
    eligible = valid.astype(float)

    def neutralize(x, b, mask):
        count = mask.sum(axis=1).clip(lower=1.0)
        x = x.mul(mask)
        x = x.sub(x.sum(axis=1).div(count), axis=0).mul(mask)
        b = b.fillna(0.0).mul(mask)
        b = b.sub(b.sum(axis=1).div(count), axis=0).mul(mask)
        loading = x.mul(b).sum(axis=1).div(b.pow(2).sum(axis=1).clip(lower=1e-12))
        return x.sub(b.mul(loading, axis=0)).mul(mask)

    target = neutralize(score, beta, eligible)
    target = target.div(target.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    target = target * gross_target
    w = target.ewm(halflife=smooth_h, adjust=False).mean()
    w = neutralize(w, beta, eligible)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)

    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w
