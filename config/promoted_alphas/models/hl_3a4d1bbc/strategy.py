import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    beta_window = int(config.get("beta_window", 240))
    min_history = int(config.get("min_history", 120))
    volume_window = int(config.get("volume_window", 168))
    flow_window = int(config.get("flow_window", 96))
    vol_window = int(config.get("vol_window", 120))
    rebalance_hours = int(config.get("rebalance_hours", 12))
    weight_halflife = float(config.get("weight_halflife", 48))
    target_gross = float(config.get("target_gross", 0.85))
    max_w = min(0.25, float(config.get("max_single_coin_weight", 0.25)))

    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    market_var = market.rolling(beta_window, min_periods=min_history).var()
    beta = ret.rolling(beta_window, min_periods=min_history).cov(market)
    beta = beta.div(market_var.clip(lower=1e-10), axis=0)
    residual = ret.sub(beta.mul(market, axis=0))
    residual_vol = residual.rolling(vol_window, min_periods=48).std().clip(lower=1e-5)
    standardized = residual.div(residual_vol).clip(-5.0, 5.0)

    notional = view.hl_notional.reindex(index=close.index, columns=close.columns)
    log_volume = np.log1p(notional.where(notional >= 0.0))
    prior_volume = log_volume.shift(1)
    volume_mean = prior_volume.rolling(volume_window, min_periods=min_history).mean()
    volume_std = prior_volume.rolling(volume_window, min_periods=min_history).std().clip(lower=0.1)
    volume_z = log_volume.sub(volume_mean).div(volume_std).clip(-3.0, 3.0)

    # Contrast residual drift in high-participation and quiet hours.
    valid = standardized.notna() & volume_z.notna()
    high = volume_z.clip(lower=0.0).where(valid)
    quiet = (-volume_z).clip(lower=0.0).where(valid)
    high_mass = high.rolling(flow_window, min_periods=48).sum()
    quiet_mass = quiet.rolling(flow_window, min_periods=48).sum()
    high_drift = standardized.mul(high).rolling(flow_window, min_periods=48).sum()
    high_drift = high_drift.div(high_mass.where(high_mass >= 8.0))
    quiet_drift = standardized.mul(quiet).rolling(flow_window, min_periods=48).sum()
    quiet_drift = quiet_drift.div(quiet_mass.where(quiet_mass >= 8.0))
    contrast = high_drift.sub(quiet_drift)
    # Only follow a contrast supported by the direction of high-volume drift.
    score = contrast.where(contrast.mul(high_drift) > 0.0, 0.0)
    score = score.where(contrast.notna())
    score = score.ewm(halflife=24, adjust=False, min_periods=12).mean()

    eligible = score.notna() & beta.notna() & residual_vol.notna() & close.notna()
    eligible = eligible & notional.gt(0.0)
    count = eligible.sum(axis=1).astype(float)
    denominator = count.clip(lower=1.0)
    b = beta.where(eligible, 0.0).fillna(0.0)
    bmean = b.sum(axis=1).div(denominator)
    bc = b.sub(bmean, axis=0).where(eligible, 0.0)
    bnorm = bc.pow(2).sum(axis=1).clip(lower=1e-12)

    # Bound outlier influence before inverse-volatility sizing.
    rank_score = score.where(eligible).rank(axis=1, pct=True).sub(0.5)
    target = rank_score.div(residual_vol).where(eligible, 0.0).fillna(0.0)
    target = target.sub(target.sum(axis=1).div(denominator), axis=0).where(eligible, 0.0)
    target = target.sub(bc.mul(target.mul(bc).sum(axis=1).div(bnorm), axis=0))
    target = target.mul(target_gross / target.abs().sum(axis=1).clip(lower=1e-12), axis=0)
    target = target.mul(max_w / target.abs().max(axis=1).clip(lower=max_w), axis=0)
    target = target.mul(count.ge(6).astype(float), axis=0)

    scheduled = pd.Series(np.arange(len(close.index)) % rebalance_hours == 0, index=close.index)
    held = target.copy()
    held.loc[~scheduled, :] = np.nan
    held = held.ffill().fillna(0.0)
    w = held.ewm(halflife=weight_halflife, adjust=False).mean()

    # Re-project smoothed holdings using only current causal beta estimates.
    w = w.where(eligible, 0.0)
    w = w.sub(w.sum(axis=1).div(denominator), axis=0).where(eligible, 0.0)
    w = w.sub(bc.mul(w.mul(bc).sum(axis=1).div(bnorm), axis=0))
    gross = w.abs().sum(axis=1)
    # Limit amplification when opposite historical targets nearly cancel.
    scale = (target_gross / gross.clip(lower=1e-12)).clip(upper=3.0)
    w = w.mul(scale, axis=0).mul(count.ge(6).astype(float), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)

    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w
