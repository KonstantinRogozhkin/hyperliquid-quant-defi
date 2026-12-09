import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    funding = view.hl_rate_h.reindex_like(close).astype(float)
    volume = view.hl_notional.reindex_like(close).astype(float)
    max_w = float(config.get("max_single_coin_weight", 0.25))
    gross_target = float(config.get("gross_target", 0.65))
    risk_window = int(config.get("risk_window", 240))
    shock_window = int(config.get("shock_window", 168))
    smooth_h = float(config.get("smooth_halflife", 48))
    rebal_h = int(config.get("rebal_h", 24))
    min_obs = int(config.get("min_obs", 96))
    eps = 1e-12

    ret = close.div(close.shift(1)).sub(1.0)
    ret = ret.replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    market_var = market.rolling(risk_window, min_periods=min_obs).var()
    beta = ret.rolling(risk_window, min_periods=min_obs).cov(market)
    beta = beta.div(market_var.clip(lower=eps), axis=0)
    beta = beta.replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(-1.0, 4.0)
    residual = ret.sub(beta.mul(market, axis=0))
    residual_vol = residual.rolling(risk_window, min_periods=min_obs).std()

    # Compare funding surprises with each coin's preceding funding regime.
    baseline = funding.ewm(halflife=72, min_periods=min_obs, adjust=False).mean().shift(1)
    innovation = funding.sub(baseline)
    scale = innovation.rolling(risk_window, min_periods=min_obs).std().shift(1)
    surprise = innovation.div(scale.clip(lower=1e-7)).clip(-6.0, 6.0)
    upper_tail = surprise.sub(1.0).clip(lower=0.0).pow(2)
    lower_tail = surprise.mul(-1.0).sub(1.0).clip(lower=0.0).pow(2)
    upper_risk = upper_tail.rolling(shock_window, min_periods=min_obs).mean()
    lower_risk = lower_tail.rolling(shock_window, min_periods=min_obs).mean()
    # Short recurring positive funding jumps; long recurring negative jumps.
    # Tail asymmetry targets unstable leverage demand, rather than funding level.
    tail_asymmetry = upper_risk.sub(lower_risk).div(upper_risk.add(lower_risk).add(0.25))
    signal = -tail_asymmetry
    carry = funding.rolling(shock_window, min_periods=min_obs).mean()
    liquidity = volume.rolling(72, min_periods=36).mean()
    eligible = (close.notna() & funding.notna() & signal.notna()
                & residual_vol.gt(0.0) & liquidity.gt(0.0))

    def demean_masked(frame, mask):
        selected = frame.where(mask)
        return selected.sub(selected.mean(axis=1), axis=0).where(mask, 0.0).fillna(0.0)

    beta_center = demean_masked(beta, eligible)
    beta_ss = beta_center.pow(2).sum(axis=1).clip(lower=eps)

    def remove_beta(frame):
        centered = demean_masked(frame, eligible)
        loading = centered.mul(beta_center).sum(axis=1).div(beta_ss)
        return centered.sub(beta_center.mul(loading, axis=0)).where(eligible, 0.0)

    # Orthogonalize to the funding level as well as estimated market beta.
    carry_axis = remove_beta(carry.rank(axis=1, pct=True))
    carry_ss = carry_axis.pow(2).sum(axis=1).clip(lower=eps)
    inv_vol = residual_vol.clip(lower=0.001).rdiv(1.0)
    inv_vol = inv_vol.div(inv_vol.median(axis=1), axis=0).clip(0.5, 2.0)
    liquidity_scale = liquidity.rank(axis=1, pct=True).clip(lower=0.25).pow(0.5)
    target = remove_beta(signal.mul(inv_vol).mul(liquidity_scale))
    carry_loading = target.mul(carry_axis).sum(axis=1).div(carry_ss)
    target = target.sub(carry_axis.mul(carry_loading, axis=0))
    target = target.div(target.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    target = target.ewm(halflife=smooth_h, adjust=False).mean()
    target = remove_beta(target)
    carry_loading = target.mul(carry_axis).sum(axis=1).div(carry_ss)
    target = target.sub(carry_axis.mul(carry_loading, axis=0))
    target = target.div(target.abs().sum(axis=1).replace(0.0, np.nan), axis=0).mul(gross_target).fillna(0.0)
    target = target.mul((max_w / target.abs().max(axis=1).clip(lower=eps)).clip(upper=1.0), axis=0)
    target = target.where(eligible.sum(axis=1).ge(6), 0.0, axis=0)

    # Fixed hourly timestamps avoid dependence on the length of the input.
    hour = np.asarray(close.index, dtype=np.int64) // 3600000
    rebalance = pd.Series(hour % rebal_h == 0, index=close.index)
    w = target.where(rebalance, axis=0).ffill().fillna(0.0)

    # Mandatory exact dollar-neutrality and cap projection.
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    max_abs = w.abs().max(axis=1)
    w = w.mul((max_w / max_abs.clip(lower=eps)).clip(upper=1.0), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul((1.0 / gross.clip(lower=eps)).clip(upper=1.0), axis=0)
    return w.reindex(index=close.index, columns=close.columns)
