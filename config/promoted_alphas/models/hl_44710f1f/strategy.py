import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    cfg = config if isinstance(config, dict) else {}
    basis_fast_h = int(cfg.get("basis_fast_h", 12))
    basis_slow_h = int(cfg.get("basis_slow_h", 72))
    price_rev_h = int(cfg.get("price_rev_h", 24))
    trend_h = int(cfg.get("trend_h", 120))
    basis_weight = float(cfg.get("basis_weight", 0.55))
    trend_weight = float(cfg.get("trend_weight", 0.35))
    smooth_span = int(cfg.get("smooth_span", 18))
    max_w = float(cfg.get("max_coin_weight", 0.11))

    close = view.hl_close
    premium = view.hl_premium.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # 1. Causal returns and BTC beta residualization
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    mkt_ret = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    mkt_var = mkt_ret.rolling(72, min_periods=24).var().clip(lower=1e-6)

    ret_mean = ret.rolling(72, min_periods=24).mean()
    mkt_mean = mkt_ret.rolling(72, min_periods=24).mean()
    cov = ret.mul(mkt_ret, axis=0).rolling(72, min_periods=24).mean().sub(
        ret_mean.mul(mkt_mean, axis=0)
    )
    beta = cov.div(mkt_var, axis=0).fillna(1.0).clip(-3.0, 3.0)
    res_ret = ret.sub(beta.mul(mkt_ret, axis=0))
    res_vol = res_ret.rolling(72, min_periods=24).std().clip(lower=1e-4)

    # 2. Basis stretch (Perp-vs-Oracle Disparity Reversal)
    basis_fast = premium.rolling(basis_fast_h, min_periods=4).mean()
    basis_slow = premium.rolling(basis_slow_h, min_periods=24).mean()
    basis_std = premium.rolling(basis_slow_h, min_periods=24).std().clip(lower=1e-5)
    basis_stretch = (basis_fast - basis_slow).div(basis_std, axis=0).fillna(0.0)
    basis_rev = -basis_stretch

    # 3. Residual Price Reversal blended with medium-term trend filter
    price_stretch = res_ret.rolling(price_rev_h, min_periods=12).sum().div(
        res_vol.mul(np.sqrt(price_rev_h)), axis=0
    ).fillna(0.0)
    trend_signal = res_ret.rolling(trend_h, min_periods=36).sum().div(
        res_vol.mul(np.sqrt(trend_h)), axis=0
    ).fillna(0.0)
    price_combo = -price_stretch + trend_weight * trend_signal

    # 4. Cross-sectional standardization
    def cs_z(df):
        mu = df.mean(axis=1)
        sigma = df.std(axis=1).clip(lower=1e-5)
        return df.sub(mu, axis=0).div(sigma, axis=0).fillna(0.0)

    sig_basis = cs_z(basis_rev)
    sig_price = cs_z(price_combo)
    raw_signal = basis_weight * sig_basis + (1.0 - basis_weight) * sig_price

    # 5. Dual orthogonalization (Dollar-neutral AND BTC-beta neutral)
    beta_demean = beta.sub(beta.mean(axis=1), axis=0)
    beta_ss = (beta_demean ** 2).sum(axis=1).clip(lower=1e-6)
    s1 = raw_signal.sub(raw_signal.mean(axis=1), axis=0)
    b = (s1 * beta_demean).sum(axis=1).div(beta_ss)
    s2 = s1.sub(beta_demean.mul(b, axis=0))

    # 6. Temporal smoothing to compress turnover under 5bp/10bp stress
    w = s2.ewm(span=smooth_span, min_periods=1).mean()

    # 7. Exact projection: dollar neutrality, target gross 0.85, single-coin cap
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    eff_cap = min(float(max_w), 0.12)
    w = w.clip(-eff_cap, eff_cap)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(eff_cap / w.abs().max(axis=1).clip(lower=eff_cap), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w
