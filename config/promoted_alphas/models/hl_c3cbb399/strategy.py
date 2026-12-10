import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close
    fast = int(config.get("fast_hours", 48))
    slow = int(config.get("slow_hours", 240))
    beta_hours = int(config.get("beta_hours", 168))
    half = float(config.get("signal_halflife", 36))
    rebalance = int(config.get("rebalance_hours", 24))
    target_gross = float(config.get("target_gross", 0.9))
    max_w = float(config.get("max_single_coin_weight", 0.15))
    penalty = float(config.get("funding_penalty", 0.6))
    if len(close.columns) < 3:
        return pd.DataFrame(0.0, index=close.index, columns=close.columns)

    volume = view.hl_notional.reindex_like(close).clip(lower=0.0)
    funding = view.hl_rate_h.reindex_like(close)
    eligible = close.gt(0.0) & volume.notna() & funding.notna()
    total_volume = volume.sum(axis=1).replace(0.0, np.nan)
    share = volume.div(total_volume, axis=0)
    # Relative turnover shares remove common venue-wide volume changes.
    recent = share.rolling(fast, min_periods=fast).mean()
    baseline = share.rolling(slow, min_periods=slow).mean()
    migration = np.log(recent.clip(lower=1e-12) / baseline.clip(lower=1e-12))
    migration = migration.where(eligible)
    rank = migration.rank(axis=1, pct=True)
    score = rank.sub(rank.mean(axis=1), axis=0)

    # Funding only discounts the costlier side; it cannot create a position.
    carry = funding.rolling(fast, min_periods=fast).mean()
    carry_rank = carry.rank(axis=1, pct=True)
    carry_rank = carry_rank.sub(carry_rank.mean(axis=1), axis=0) * 2.0
    adverse = (np.sign(score) * carry_rank).clip(lower=0.0, upper=1.0)
    score = score * (1.0 - penalty * adverse)
    smooth = score.ewm(halflife=half, adjust=False, min_periods=1).mean()

    returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = returns["BTC"] if "BTC" in returns.columns else returns.mean(axis=1)
    market_var = market.rolling(beta_hours, min_periods=beta_hours).var()
    beta = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for coin in close.columns:
        covariance = returns[coin].rolling(beta_hours, min_periods=beta_hours).cov(market)
        beta[coin] = covariance / market_var.replace(0.0, np.nan)
    beta = beta.replace([np.inf, -np.inf], np.nan)

    output = np.zeros(close.shape, dtype=float)
    previous = np.zeros(len(close.columns), dtype=float)
    for i in range(len(close.index)):
        if i % rebalance == 0:
            s = smooth.iloc[i].to_numpy(dtype=float)
            b = beta.iloc[i].to_numpy(dtype=float)
            valid = eligible.iloc[i].to_numpy(dtype=bool)
            valid = valid & np.isfinite(s) & np.isfinite(b)
            current = np.zeros(len(close.columns), dtype=float)
            if int(valid.sum()) >= 4:
                sv = s[valid]
                bv = b[valid]
                sv = sv - sv.mean()
                bv = bv - bv.mean()
                denom = float(np.dot(bv, bv))
                if denom > 1e-12:
                    sv = sv - bv * (float(np.dot(sv, bv)) / denom)
                sv = sv - sv.mean()
                gross = float(np.abs(sv).sum())
                if gross > 1e-12:
                    sv = sv * (target_gross / gross)
                    peak = float(np.abs(sv).max())
                    if peak > max_w:
                        sv = sv * (max_w / peak)
                    current[valid] = sv
            previous = current
        output[i] = previous

    w = pd.DataFrame(output, index=close.index, columns=close.columns)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    max_abs = w.abs().max(axis=1)
    cap_scale = (max_w / max_abs.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0)
    w = w.mul(cap_scale, axis=0)
    gross = w.abs().sum(axis=1)
    gross_scale = (1.0 / gross.replace(0.0, np.nan)).clip(upper=1.0).fillna(1.0)
    w = w.mul(gross_scale, axis=0)
    return w
