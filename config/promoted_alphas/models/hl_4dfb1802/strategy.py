import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    max_w = float(config.get("max_single_coin_weight", 0.25))
    beta_window = int(config.get("beta_window", 168))
    impact_window = int(config.get("impact_window", 120))
    volume_window = int(config.get("volume_window", 168))
    smooth_h = float(config.get("smooth_h", 24))
    rebal_h = int(config.get("rebal_h", 24))
    trade_band = float(config.get("trade_band", 0.12))
    target_gross = float(config.get("target_gross", 0.85))
    min_side_obs = int(config.get("min_side_obs", 20))
    eps = 1e-12

    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    market_var = market.rolling(beta_window, min_periods=72).var()
    beta = ret.rolling(beta_window, min_periods=72).cov(market)
    beta = beta.div(market_var.where(market_var > eps), axis=0).clip(-1.0, 4.0)
    residual = ret - beta.mul(market, axis=0)
    residual_vol = residual.rolling(beta_window, min_periods=72).std()
    z = residual.div(residual_vol.shift(1).clip(lower=0.001)).clip(-4.0, 4.0)

    notional = view.hl_notional.reindex(index=close.index, columns=close.columns).astype(float)
    notional = notional.where(notional > 0.0)
    reference_volume = notional.rolling(volume_window, min_periods=72).median().shift(1)
    relative_volume = notional.div(reference_volume).clip(0.25, 4.0)
    inverse_liquidity = 1.0 / np.sqrt(relative_volume)
    valid = z.notna() & inverse_liquidity.notna()
    up = (z > 0.0) & valid
    down = (z < 0.0) & valid
    magnitude = z.abs()

    up_count = up.astype(float).rolling(impact_window, min_periods=impact_window).sum()
    down_count = down.astype(float).rolling(impact_window, min_periods=impact_window).sum()
    up_raw = magnitude.where(up, 0.0).rolling(impact_window, min_periods=impact_window).sum()
    down_raw = magnitude.where(down, 0.0).rolling(impact_window, min_periods=impact_window).sum()
    up_impact = (magnitude * inverse_liquidity).where(up, 0.0).rolling(impact_window, min_periods=impact_window).sum()
    down_impact = (magnitude * inverse_liquidity).where(down, 0.0).rolling(impact_window, min_periods=impact_window).sum()

    # Compare liquidity-adjusted directional displacement after removing
    # the corresponding unconditional directional magnitude imbalance.
    up_adjustment = up_impact.div(up_raw.where(up_raw > eps))
    down_adjustment = down_impact.div(down_raw.where(down_raw > eps))
    score = np.log(up_adjustment) - np.log(down_adjustment)
    eligible = (up_count >= min_side_obs) & (down_count >= min_side_obs)
    eligible = eligible & close.notna() & beta.notna() & residual_vol.notna()
    score = score.where(eligible)
    score = score.sub(score.mean(axis=1), axis=0)
    score = score.div(score.std(axis=1).clip(lower=0.025), axis=0).clip(-2.0, 2.0)
    score = score.div(residual_vol.clip(lower=0.002))
    score = score.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    smooth = score.ewm(halflife=smooth_h, adjust=False).mean()

    values = smooth.to_numpy()
    betas = beta.fillna(0.0).to_numpy()
    allowed = eligible.fillna(False).to_numpy()
    result = np.zeros(values.shape, dtype=float)
    previous = np.zeros(len(close.columns), dtype=float)

    for t in range(len(close.index)):
        mask = allowed[t]
        forced = bool(np.any((np.abs(previous) > eps) & (~mask)))
        if t % rebal_h == 0 or forced:
            candidate = np.zeros(len(close.columns), dtype=float)
            if int(mask.sum()) >= 5:
                x = values[t, mask].copy()
                b = betas[t, mask].copy()
                x = x - x.mean()
                b = b - b.mean()
                denominator = float(np.dot(b, b))
                if denominator > eps:
                    x = x - b * (float(np.dot(x, b)) / denominator)
                x = x - x.mean()
                gross = float(np.abs(x).sum())
                if gross > eps:
                    x = x * (target_gross / gross)
                    largest = float(np.abs(x).max())
                    if largest > max_w:
                        x = x * (max_w / largest)
                    candidate[mask] = x
            distance = float(np.abs(candidate - previous).sum())
            if distance >= trade_band or forced or float(np.abs(previous).sum()) < eps:
                previous = candidate
        result[t] = previous

    w = pd.DataFrame(result, index=close.index, columns=close.columns)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    max_abs = w.abs().max(axis=1)
    w = w.mul((max_w / max_abs.clip(lower=eps)).clip(upper=1.0), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul((1.0 / gross.clip(lower=eps)).clip(upper=1.0), axis=0)
    return w
