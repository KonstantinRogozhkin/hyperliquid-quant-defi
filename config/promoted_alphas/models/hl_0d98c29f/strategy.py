import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close.astype(float)
    rate = view.hl_rate_h.reindex_like(close).astype(float)
    max_w = float(config.get("max_single_coin_weight", 0.25))
    beta_window = int(config.get("beta_window", 168))
    funding_span = int(config.get("funding_span", 72))
    response_span = int(config.get("response_span", 240))
    response_h = int(config.get("response_h", 12))
    smooth_h = int(config.get("smooth_h", 36))
    rebal_h = int(config.get("rebal_h", 24))
    shrinkage = float(config.get("shrinkage", 0.15))
    gross_target = float(config.get("gross_target", 0.85))

    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    market_var = market.rolling(beta_window, min_periods=72).var()
    beta = ret.rolling(beta_window, min_periods=72).cov(market).div(market_var.clip(lower=1e-10), axis=0)
    beta = beta.clip(-2.0, 4.0).fillna(1.0)
    residual = ret - beta.shift(1).mul(market, axis=0)
    vol = residual.rolling(beta_window, min_periods=72).std().clip(lower=0.001)

    relative_rate = rate.sub(rate.median(axis=1), axis=0)
    funding_level = relative_rate.ewm(span=funding_span, min_periods=48, adjust=False).mean()
    innovation = relative_rate - funding_level.shift(1)
    innovation_scale = innovation.ewm(span=168, min_periods=72, adjust=False).std().shift(1).clip(lower=1e-7)
    shock = innovation.div(innovation_scale).clip(-5.0, 5.0)
    # Each event receives a response only after its full horizon is observed.
    event = ((-shock - 0.75) / 2.0).clip(0.0, 1.0)
    completed_event = event.shift(response_h)
    response = residual.rolling(response_h, min_periods=response_h).sum()
    response = response.div(vol.shift(response_h) * np.sqrt(float(response_h))).clip(-4.0, 4.0)
    valid = completed_event.notna() & response.notna()
    event_weight = completed_event.where(valid)
    event_mass = event_weight.ewm(span=response_span, min_periods=96, adjust=False).mean()
    weighted_response = (event_weight * response).ewm(span=response_span, min_periods=96, adjust=False).mean()
    baseline = response.ewm(span=response_span, min_periods=96, adjust=False).mean()
    # Conditional resilience relative to ordinary residual performance.
    resilience = (weighted_response - event_mass * baseline).div(event_mass + shrinkage)
    score = resilience.sub(resilience.mean(axis=1), axis=0)
    score_scale = score.abs().mean(axis=1).clip(lower=1e-8)
    score = score.div(score_scale, axis=0).clip(-2.0, 2.0).div(vol)
    score = score.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    centered_beta = beta.sub(beta.mean(axis=1), axis=0)
    beta_norm = centered_beta.pow(2).sum(axis=1).clip(lower=1e-10)
    score = score.sub(score.mean(axis=1), axis=0)
    exposure = (score * centered_beta).sum(axis=1).div(beta_norm)
    score = score - centered_beta.mul(exposure, axis=0)
    gross = score.abs().sum(axis=1)
    target = score.div(gross.where(gross > 1e-12), axis=0).fillna(0.0) * gross_target
    target = target.ewm(halflife=smooth_h, adjust=False).mean()
    target = target.sub(target.mean(axis=1), axis=0)
    exposure = (target * centered_beta).sum(axis=1).div(beta_norm)
    target = target - centered_beta.mul(exposure, axis=0)
    # Uniform scaling preserves both constraints before scheduled holding.
    target_gross = target.abs().sum(axis=1)
    target = target.div(target_gross.where(target_gross > 1e-12), axis=0).fillna(0.0) * gross_target
    peak = target.abs().max(axis=1)
    target = target.mul((max_w / peak.clip(lower=1e-12)).clip(upper=1.0), axis=0)
    schedule = pd.Series(np.arange(len(close.index)) % rebal_h == 0, index=close.index)
    w = target.where(schedule, axis=0).ffill().fillna(0.0)

    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    max_abs = w.abs().max(axis=1)
    w = w.mul((max_w / max_abs.clip(lower=1e-12)).clip(upper=1.0), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul((1.0 / gross.clip(lower=1e-12)).clip(upper=1.0), axis=0)
    return w.reindex(index=close.index, columns=close.columns)
