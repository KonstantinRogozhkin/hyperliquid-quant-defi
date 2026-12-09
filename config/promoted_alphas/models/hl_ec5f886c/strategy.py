import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    volume = view.hl_notional.reindex_like(close).astype(float)
    max_w = float(config.get("max_single_coin_weight", 0.25))
    beta_window = int(config.get("beta_window", 168))
    impact_window = int(config.get("impact_window", 24))
    seasonal_lag = int(config.get("seasonal_lag", 168))
    signal_half = float(config.get("signal_halflife", 48))
    rebal_h = int(config.get("rebal_h", 24))
    gross_target = float(config.get("gross_target", 0.80))
    trade_band = float(config.get("trade_band", 0.12))
    beta_ridge = float(config.get("beta_ridge", 0.15))

    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    market_var = market.rolling(beta_window, min_periods=72).var()
    covariance = ret.rolling(beta_window, min_periods=72).cov(market)
    beta = covariance.div(market_var.clip(lower=1e-10), axis=0)
    beta = beta.clip(-2.0, 4.0).fillna(1.0)
    residual = ret.sub(beta.mul(market, axis=0))

    # Log price impact: units cancel in within-coin historical differences.
    # A rolling residual-volatility floor prevents near-zero returns dominating.
    vol = residual.rolling(beta_window, min_periods=72).std()
    valid = close.gt(0.0) & volume.gt(0.0) & ret.notna()
    movement = residual.abs().add(vol * 0.10)
    log_impact = np.log(movement.clip(lower=1e-8)) - np.log(volume.where(volume.gt(0.0)))
    log_impact = log_impact.where(valid)
    impact = log_impact.rolling(impact_window, min_periods=18).median()

    # Weekly and daily multiples match the same hour of the day.
    historical = (impact.shift(seasonal_lag) + impact.shift(seasonal_lag + 24) + impact.shift(seasonal_lag + 48)) / 3.0
    improvement = historical - impact
    dispersion = log_impact.rolling(beta_window, min_periods=96).std().clip(lower=0.25)
    raw = improvement.div(dispersion).clip(-3.0, 3.0)
    smooth = raw.ewm(halflife=signal_half, min_periods=24, adjust=False).mean()
    eligible = valid & historical.notna() & vol.gt(0.0) & smooth.notna()
    score = smooth.rank(axis=1, pct=True).sub(0.5).where(eligible, 0.0)

    weights = np.zeros(close.shape, dtype=float)
    current = np.zeros(len(close.columns), dtype=float)
    scores = score.to_numpy(dtype=float)
    betas = beta.to_numpy(dtype=float)
    masks = eligible.to_numpy(dtype=bool)

    for t in range(len(close.index)):
        mask = masks[t]
        force = np.any((np.abs(current) > 1e-12) & (~mask))
        if t % rebal_h == 0 or force:
            target = np.zeros(len(close.columns), dtype=float)
            if int(mask.sum()) >= 6:
                s = scores[t, mask].copy()
                b = betas[t, mask].copy()
                s = s - s.mean()
                b = b - b.mean()
                # Soft removal reduces amplification when betas are nearly equal.
                s = s - b * (np.dot(s, b) / (np.dot(b, b) + beta_ridge))
                # Exact removal of the remaining estimated beta exposure.
                bb = np.dot(b, b)
                if bb > 1e-10:
                    s = s - b * (np.dot(s, b) / bb)
                s = s - s.mean()
                gross = np.abs(s).sum()
                if gross > 1e-12:
                    s = s * (gross_target / gross)
                    peak = np.abs(s).max()
                    if peak > max_w:
                        s = s * (max_w / peak)
                    target[mask] = s
            if force or np.abs(current).sum() < 1e-12 or np.abs(target - current).sum() >= trade_band:
                current = target
        weights[t] = current

    w = pd.DataFrame(weights, index=close.index, columns=close.columns)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    max_abs = w.abs().max(axis=1)
    w = w.mul((max_w / max_abs.clip(lower=1e-12)).clip(upper=1.0), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul((1.0 / gross.clip(lower=1e-12)).clip(upper=1.0), axis=0)
    return w
