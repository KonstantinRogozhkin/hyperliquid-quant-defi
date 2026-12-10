import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    max_w = float(config.get("max_single_coin_weight", 0.25))
    gross_target = float(config.get("gross_target", 0.90))
    beta_window = int(config.get("beta_window", 168))
    breadth_window = int(config.get("breadth_window", 168))
    vol_window = int(config.get("vol_window", 72))
    smooth_h = float(config.get("smooth_halflife", 36))
    rebal_h = int(config.get("rebal_h", 12))
    jump_threshold = float(config.get("jump_threshold", 2.0))
    dead_zone = float(config.get("dead_zone", 0.15))
    liquidity_window = int(config.get("liquidity_window", 72))
    n_rows, n_coins = close.shape
    if n_coins == 0:
        return pd.DataFrame(0.0, index=close.index, columns=close.columns)

    prices = close.where(close > 0.0)
    ret = prices.div(prices.shift(1)).sub(1.0)
    ret = ret.replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    min_beta = max(24, beta_window // 2)
    market_mean = market.rolling(beta_window, min_periods=min_beta).mean()
    market_var = market.rolling(beta_window, min_periods=min_beta).var(ddof=0)
    asset_mean = ret.rolling(beta_window, min_periods=min_beta).mean()
    cross_mean = ret.mul(market, axis=0).rolling(beta_window, min_periods=min_beta).mean()
    cov = cross_mean.sub(asset_mean.mul(market_mean, axis=0))
    beta = cov.div(market_var.clip(lower=1e-10), axis=0)
    beta = beta.replace([np.inf, -np.inf], np.nan)
    residual = ret.sub(beta.shift(1).mul(market, axis=0))
    sigma = residual.rolling(vol_window, min_periods=max(24, vol_window // 2)).std(ddof=0).shift(1)
    standardized = residual.div(sigma.clip(lower=1e-5))
    standardized = standardized.replace([np.inf, -np.inf], np.nan)

    # Breadth of moderate residual moves, excluding isolated jumps.
    moderate = standardized.abs().le(jump_threshold)
    votes = np.sign(standardized).where(standardized.abs().ge(dead_zone), 0.0)
    votes = votes.where(moderate, 0.0).where(standardized.notna())
    min_breadth = max(48, breadth_window // 2)
    breadth = votes.rolling(breadth_window, min_periods=min_breadth).mean()
    total_move = residual.abs().rolling(breadth_window, min_periods=min_breadth).sum()
    jump_move = residual.abs().where(~moderate, 0.0).where(residual.notna())
    jump_move = jump_move.rolling(breadth_window, min_periods=min_breadth).sum()
    diffuse_fraction = 1.0 - jump_move.div(total_move.clip(lower=1e-10))
    diffuse_fraction = diffuse_fraction.clip(lower=0.0, upper=1.0)
    score = breadth.mul(diffuse_fraction.pow(2))
    score = score.ewm(halflife=smooth_h, adjust=False, min_periods=24).mean()
    risk = sigma.ewm(halflife=smooth_h, adjust=False).mean()
    score = score.div(risk.clip(lower=1e-4))
    liquidity = view.hl_notional.astype(float).replace([np.inf, -np.inf], np.nan)
    liquidity = liquidity.where(liquidity >= 0.0).rolling(liquidity_window, min_periods=24).mean()
    valid = score.notna() & beta.notna() & liquidity.gt(0.0) & prices.notna() & ret.notna()

    scores = score.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    betas = beta.fillna(0.0).to_numpy()
    eligible = valid.to_numpy()
    result = np.zeros((n_rows, n_coins), dtype=float)
    held = np.zeros(n_coins, dtype=float)
    for t in range(n_rows):
        # Rebalance early if an existing holding loses data eligibility.
        invalid_holding = np.any((np.abs(held) > 0.0) & (~eligible[t]))
        if t % rebal_h == 0 or invalid_holding:
            held = np.zeros(n_coins, dtype=float)
            ids = np.flatnonzero(eligible[t])
            if len(ids) >= 4:
                s = scores[t, ids].copy()
                # Bound outlier scores before dollar/beta projection.
                dispersion = np.sqrt(np.mean((s - np.mean(s)) ** 2))
                if dispersion > 1e-12:
                    s = np.tanh((s - np.mean(s)) / dispersion)
                    s = s - np.mean(s)
                    b = betas[t, ids].copy()
                    b = b - np.mean(b)
                    denom = np.dot(b, b)
                    if denom > 1e-12:
                        s = s - b * (np.dot(s, b) / denom)
                    s = s - np.mean(s)
                    magnitude = np.sum(np.abs(s))
                    if magnitude > 1e-12:
                        s = s * (gross_target / magnitude)
                        # Uniform shrink preserves both linear neutrality constraints.
                        largest = np.max(np.abs(s))
                        if largest > max_w:
                            s = s * (max_w / largest)
                        held[ids] = s
        result[t] = held

    w = pd.DataFrame(result, index=close.index, columns=close.columns)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w
