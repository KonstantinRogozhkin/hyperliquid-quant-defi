import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close
    max_w = float(config.get("max_single_coin_weight", 0.25))
    gross_target = float(config.get("target_gross", 0.85))
    beta_window = int(config.get("beta_window", 336))
    fast = int(config.get("fast_window", 48))
    slow = int(config.get("slow_window", 168))
    half = float(config.get("weight_halflife", 36.0))
    rebal = int(config.get("rebalance_hours", 12))
    floor = float(config.get("variance_floor", 1e-10))

    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    market_var = market.rolling(beta_window, min_periods=slow).var()
    covariance = ret.rolling(beta_window, min_periods=slow).cov(market)
    beta = covariance.div(market_var.clip(lower=floor), axis=0)
    beta = beta.replace([np.inf, -np.inf], np.nan).clip(-3.0, 5.0)
    residual = ret.sub(beta.mul(market, axis=0))

    upside = residual.clip(lower=0.0).pow(2)
    downside = residual.clip(upper=0.0).pow(2)
    up_fast = upside.rolling(fast, min_periods=fast).mean()
    down_fast = downside.rolling(fast, min_periods=fast).mean()
    up_base = upside.rolling(slow, min_periods=slow).mean().shift(fast)
    down_base = downside.rolling(slow, min_periods=slow).mean().shift(fast)
    up_innovation = np.log(up_fast.add(floor).div(up_base.add(floor))).clip(-3.0, 3.0)
    down_innovation = np.log(down_fast.add(floor).div(down_base.add(floor))).clip(-3.0, 3.0)

    # Relative disappearance of adverse shocks predicts persistent residual drift.
    score = up_innovation.sub(down_innovation)
    residual_vol = residual.rolling(slow, min_periods=slow).std()
    median_vol = residual_vol.median(axis=1).clip(lower=1e-6)
    relative_vol = residual_vol.div(median_vol, axis=0).clip(lower=0.5, upper=2.0)
    score = score.div(relative_vol)
    valid = score.notna() & beta.notna() & close.notna() & close.gt(0.0)
    score = score.where(valid, 0.0)

    # Smooth dimensionless signals before leverage normalization.
    smooth = score.ewm(halflife=half, adjust=False).mean()
    values = smooth.to_numpy(dtype=float)
    betas = beta.fillna(0.0).to_numpy(dtype=float)
    eligible = valid.to_numpy(dtype=bool)
    output = np.zeros(values.shape, dtype=float)
    previous = np.zeros(values.shape[1], dtype=float)

    for t in range(values.shape[0]):
        mask = eligible[t]
        if mask.sum() < 4:
            previous = np.zeros(values.shape[1], dtype=float)
        elif t % rebal == 0 or np.any(np.abs(previous[~mask]) > 0.0):
            s = values[t, mask].copy()
            b = betas[t, mask].copy()
            s = s - s.mean()
            b = b - b.mean()
            denom = np.dot(b, b)
            if denom > 1e-12:
                s = s - b * (np.dot(s, b) / denom)
            s = s - s.mean()
            gross = np.abs(s).sum()
            candidate = np.zeros(values.shape[1], dtype=float)
            if gross > 1e-12:
                s = s * (gross_target / gross)
                peak = np.abs(s).max()
                s = s * min(1.0, max_w / max(peak, 1e-12))
                candidate[mask] = s
            previous = candidate
        output[t] = previous

    w = pd.DataFrame(output, index=close.index, columns=close.columns)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w
