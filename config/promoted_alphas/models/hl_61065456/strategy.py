import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    high = view.hl_high
    low = view.hl_low
    rate = view.hl_rate_h
    notional = view.hl_notional
    trades = view.hl_trades
    premium = view.hl_premium

    max_w = float(config.get("max_single_weight", 0.12))
    trend_h = int(config.get("trend_horizon", 96))
    pullback_h = int(config.get("pullback_horizon", 24))
    prem_h = int(config.get("prem_horizon", 48))
    carry_h = int(config.get("carry_horizon", 72))
    ema_hl = int(config.get("ema_halflife", 24))

    # 1. 1h returns and BTC benchmark proxy
    ret = close.pct_change().fillna(0.0)
    if "BTC" in ret.columns:
        btc_ret = ret["BTC"]
    else:
        btc_ret = ret.mean(axis=1)

    # 2. Rolling BTC beta estimation for residual isolation
    cov = ret.rolling(120, min_periods=48).cov(btc_ret)
    var = btc_ret.rolling(120, min_periods=48).var().clip(lower=1e-8)
    beta = cov.div(var, axis=0).clip(-0.5, 2.5).fillna(1.0)

    # Residual return: ret_i - beta_i * ret_btc
    res_ret = ret.sub(beta.mul(btc_ret, axis=0), axis=0)

    # 3. Medium-horizon residual trend vs short-horizon residual pullback
    trend_res = res_ret.rolling(trend_h, min_periods=trend_h // 2).sum()
    short_res = res_ret.rolling(pullback_h, min_periods=pullback_h // 2).sum()
    pullback_score = trend_res.sub(trend_res.mean(axis=1), axis=0) - 0.70 * short_res.sub(short_res.mean(axis=1), axis=0)

    # 4. Premium mean-reversion (unclamped perp-vs-oracle basis elastic stretch)
    prem_mean = premium.rolling(prem_h, min_periods=prem_h // 2).mean()
    prem_std = premium.rolling(prem_h, min_periods=prem_h // 2).std().clip(lower=1e-6)
    prem_z = (premium - prem_mean).div(prem_std, axis=0)
    basis_reversion = -prem_z

    # 5. Whale trade size accumulation (institutional absorption during dips)
    avg_trade_size = notional.div(trades.clip(lower=1.0), axis=0)
    trade_mean = avg_trade_size.rolling(72, min_periods=24).mean()
    trade_std = avg_trade_size.rolling(72, min_periods=24).std().clip(lower=1e-6)
    whale_z = (avg_trade_size - trade_mean).div(trade_std, axis=0)

    hl_range = (high - low).clip(lower=1e-6)
    clv = (2.0 * (close - low).div(hl_range, axis=0) - 1.0)
    whale_flow = (whale_z * clv).rolling(24, min_periods=12).mean()

    # 6. Slow funding carry anchor
    carry = -rate.rolling(carry_h, min_periods=carry_h // 2).mean()

    # 7. Cross-sectional z-score combination
    def xs_zscore(df):
        demeaned = df.sub(df.mean(axis=1), axis=0)
        return demeaned.div(demeaned.std(axis=1).clip(lower=1e-6), axis=0).fillna(0.0)

    s_pullback = xs_zscore(pullback_score)
    s_basis = xs_zscore(basis_reversion)
    s_whale = xs_zscore(whale_flow)
    s_carry = xs_zscore(carry)

    combined_signal = 0.40 * s_pullback + 0.25 * s_basis + 0.20 * s_whale + 0.15 * s_carry

    # 8. Inverse-volatility scaling
    vol = ret.rolling(72, min_periods=24).std().clip(lower=1e-4)
    w_raw = combined_signal.div(vol, axis=0)
    w_raw = w_raw.sub(w_raw.mean(axis=1), axis=0)

    # 9. Explicit BTC beta projection neutralization
    beta_dm = beta.sub(beta.mean(axis=1), axis=0)
    beta_denom = (beta_dm ** 2).sum(axis=1).clip(lower=1e-6)
    proj = (w_raw * beta_dm).sum(axis=1).div(beta_denom, axis=0)
    w_neut = w_raw.sub(beta_dm.mul(proj, axis=0), axis=0)
    w_neut = w_neut.sub(w_neut.mean(axis=1), axis=0)

    # 10. Low-turnover smoothing
    smoothed_w = w_neut.ewm(halflife=ema_hl, min_periods=1).mean()

    # 11. Strict neutrality, gross target (0.85), and single-coin cap projection
    w = smoothed_w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)

    cap = min(float(max_w), 0.12)
    w = w.clip(-cap, cap)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)

    return w
