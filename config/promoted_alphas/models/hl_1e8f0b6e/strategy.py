import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    max_w = min(0.25, max(0.01, float(config.get("max_single_coin_weight", 0.16))))
    risk_h = int(config.get("risk_h", 336))
    min_h = int(config.get("min_history_h", 96))
    event_half = float(config.get("event_halflife_h", 48))
    smooth_half = float(config.get("weight_halflife_h", 24))
    rebal_h = max(1, int(config.get("rebal_h", 24)))
    target_gross = min(1.0, max(0.0, float(config.get("target_gross", 0.85))))
    shock_threshold = float(config.get("shock_threshold", 0.5))
    shock_cap = float(config.get("shock_cap", 3.0))
    score_cap = float(config.get("score_cap", 2.5))

    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    market_var = market.rolling(risk_h, min_periods=min_h).var()
    cov = ret.rolling(risk_h, min_periods=min_h).cov(market)
    beta = cov.div(market_var.clip(lower=1e-12), axis=0)
    beta = beta.replace([np.inf, -np.inf], np.nan).clip(-3.0, 5.0)

    # Estimate the hedge before each historical return being decomposed.
    residual = ret.sub(beta.shift(1).mul(market, axis=0))
    residual_vol = residual.rolling(risk_h, min_periods=min_h).std().shift(1)
    standardized = residual.div(residual_vol.clip(lower=1e-5)).clip(-5.0, 5.0)

    market_vol = market.rolling(risk_h, min_periods=min_h).std().shift(1)
    market_z = market.div(market_vol.clip(lower=1e-6))
    shock = (-market_z - shock_threshold).clip(lower=0.0, upper=shock_cap).fillna(0.0)

    # Conditional residual weakness, subtracting the asset's ordinary drift.
    event_mass = standardized.notna().astype(float).mul(shock, axis=0)
    event_mass = event_mass.ewm(halflife=event_half, adjust=False, min_periods=min_h).mean()
    event_pnl = standardized.fillna(0.0).mul(shock, axis=0)
    event_pnl = event_pnl.ewm(halflife=event_half, adjust=False, min_periods=min_h).mean()
    ordinary = standardized.ewm(halflife=event_half, adjust=False, min_periods=min_h).mean()
    conditional = event_pnl.div(event_mass.clip(lower=0.03))
    reliability = event_mass.div(event_mass + 0.10)
    score = -(conditional - ordinary).mul(reliability)

    liquidity = view.hl_notional.rolling(24, min_periods=12).mean()
    valid = close.notna() & beta.notna() & residual_vol.notna() & (liquidity > 0.0)
    score = score.where(valid, 0.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    mask = valid.astype(float)
    count = mask.sum(axis=1).clip(lower=1.0)
    score = score.sub(score.sum(axis=1).div(count), axis=0).mul(mask)
    rms = score.pow(2).sum(axis=1).div(count).pow(0.5).clip(lower=1e-8)
    score = score.div(rms, axis=0).clip(-score_cap, score_cap)
    score = score.ewm(halflife=smooth_half, adjust=False).mean().mul(mask)

    # Simultaneous dollar and estimated market-beta neutrality on valid assets.
    b = beta.fillna(0.0).mul(mask)
    b = b.sub(b.sum(axis=1).div(count), axis=0).mul(mask)
    w = score.sub(score.sum(axis=1).div(count), axis=0).mul(mask)
    exposure = w.mul(b).sum(axis=1)
    beta_norm = b.pow(2).sum(axis=1).clip(lower=1e-12)
    w = w.sub(b.mul(exposure.div(beta_norm), axis=0))
    w = w.sub(w.sum(axis=1).div(count), axis=0).mul(mask)

    # Common scaling preserves both linear neutrality constraints.
    gross = w.abs().sum(axis=1)
    scale = target_gross / gross.clip(lower=1e-8)
    w = w.mul(scale, axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul((valid.sum(axis=1) >= 6).astype(float), axis=0)

    # Hold each causal target for a full day; no future rows determine schedules.
    rebalance = pd.Series(np.arange(len(close.index)) % rebal_h == 0, index=close.index)
    w.loc[~rebalance, :] = np.nan
    w = w.ffill().fillna(0.0)

    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w
