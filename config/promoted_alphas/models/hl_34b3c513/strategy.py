import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    max_w = float(config.get("max_single_coin_weight", 0.25))
    bw = int(config.get("beta_window", 168))
    mh = int(config.get("min_history", 72))
    rh = int(config.get("reversal_hours", 24))
    vb = int(config.get("volume_baseline_hours", 168))
    vr = int(config.get("volume_recent_hours", 12))
    half = float(config.get("weight_halflife", 36))

    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    mean_r = ret.rolling(bw, min_periods=mh).mean()
    mean_m = market.rolling(bw, min_periods=mh).mean()
    cross = ret.mul(market, axis=0).rolling(bw, min_periods=mh).mean()
    variance = market.pow(2).rolling(bw, min_periods=mh).mean() - mean_m.pow(2)
    beta = cross.sub(mean_r.mul(mean_m, axis=0)).div(variance.clip(lower=1e-10), axis=0)
    beta = beta.clip(-2.0, 4.0).replace([np.inf, -np.inf], np.nan)
    residual = ret.sub(beta.mul(market, axis=0))
    vol = residual.rolling(bw, min_periods=mh).std().clip(lower=0.001)
    move = residual.rolling(rh, min_periods=rh).sum().div(vol * np.sqrt(rh))
    recent_h = max(2, rh // 4)
    recent = residual.rolling(recent_h, min_periods=recent_h).sum().div(vol * np.sqrt(recent_h))

    volume = view.hl_notional.astype(float).clip(lower=0.0)
    baseline = volume.rolling(vb, min_periods=mh).mean().shift(vr)
    current = volume.rolling(vr, min_periods=vr).mean()
    burst = current.div(baseline.clip(lower=1.0)).clip(lower=0.0, upper=5.0)
    shock = (burst - 1.0).clip(lower=0.0, upper=3.0)
    exhaustion = (1.0 - np.sign(move) * recent).clip(lower=0.0, upper=2.0)
    score = -move.clip(-4.0, 4.0) * shock * exhaustion
    eligible = close.notna() & beta.notna() & vol.notna() & baseline.gt(0.0)
    mask = eligible.astype(float)
    count = mask.sum(axis=1).clip(lower=1.0)
    b = beta.fillna(0.0).mul(mask)
    b = b.sub(b.sum(axis=1).div(count), axis=0).mul(mask)
    bnorm = b.pow(2).sum(axis=1).clip(lower=1e-12)

    def neutralize(x):
        x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0).mul(mask)
        x = x.sub(x.sum(axis=1).div(count), axis=0).mul(mask)
        exposure = x.mul(b).sum(axis=1).div(bnorm)
        return x.sub(b.mul(exposure, axis=0)).mul(mask)

    target = neutralize(score)
    target = target.div(target.abs().sum(axis=1).clip(lower=1e-12), axis=0)
    w = target.ewm(halflife=half, adjust=False).mean()
    w = neutralize(w)
    gross = w.abs().sum(axis=1)
    w = w.mul((0.9 / gross.clip(lower=0.15)).clip(upper=3.0), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)

    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w
