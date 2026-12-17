import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    ret = np.log(close / close.shift(1)).replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    beta_window = int(config.get("beta_window", 168))
    beta = ret.rolling(beta_window, min_periods=beta_window // 2).cov(market).div(
        market.rolling(beta_window, min_periods=beta_window // 2).var().replace(0.0, np.nan), axis=0
    )
    residual = ret.sub(beta.mul(market, axis=0), axis=0)

    # Short-lived relative volume shock: current log notional vs its causal 7-day baseline.
    logvol = np.log(view.hl_notional.clip(lower=1.0))
    baseline = logvol.rolling(168, min_periods=84).mean()
    dispersion = logvol.rolling(168, min_periods=84).std().replace(0.0, np.nan)
    vol_shock = ((logvol - baseline) / dispersion).clip(-3.0, 3.0)

    # Exhaustion hypothesis: reverse only recent residual movement following abnormal activity.
    short_resid = residual.rolling(12, min_periods=8).sum()
    shock = vol_shock.clip(lower=0.0)
    raw = -short_resid * shock
    row_scale = raw.abs().mean(axis=1).replace(0.0, np.nan)
    raw = raw.div(row_scale, axis=0)
    w = raw.ewm(span=int(config.get("smooth_span", 24)), adjust=False, min_periods=1).mean()
    rebalance = int(config.get("rebalance_hours", 12))
    mask = pd.Series(np.arange(len(w)) % rebalance == 0, index=w.index)
    w = w.where(mask, axis=0).ffill().fillna(0.0)

    max_w = min(float(config.get("max_weight", 0.12)), 0.12)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w.reindex(index=close.index, columns=close.columns).fillna(0.0)
