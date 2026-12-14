import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    k_rebal = int(config.get("rebal_hours", 8))
    rev_window = int(config.get("rev_window", 48))
    trend_window = int(config.get("trend_window", 240))
    vol_window = int(config.get("vol_window", 72))
    trend_weight = float(config.get("trend_weight", 1.0))
    rev_weight = float(config.get("rev_weight", 1.25))
    max_single_w = float(config.get("max_single_w", 0.12))

    # Strictly causal 1h log returns
    ret_1h = np.log(close / close.shift(1).clip(lower=1e-8)).fillna(0.0)

    # Dynamic BTC benchmark anchor (safe for unseen OOU universe)
    btc_ret = (ret_1h["BTC"] if "BTC" in ret_1h.columns else ret_1h.mean(axis=1)).fillna(0.0)

    # Rolling 72h beta estimation against BTC
    btc_mean = btc_ret.rolling(vol_window, min_periods=24).mean()
    btc_var = btc_ret.rolling(vol_window, min_periods=24).var().clip(lower=1e-8)

    coin_mean = ret_1h.rolling(vol_window, min_periods=24).mean()
    cov_coin_btc = (
        ret_1h.mul(btc_ret, axis=0)
        .rolling(vol_window, min_periods=24)
        .mean()
        .sub(coin_mean.mul(btc_mean, axis=0), axis=0)
    )
    beta = cov_coin_btc.div(btc_var, axis=0).clip(lower=-0.5, upper=2.5).fillna(1.0)

    # Residual 1h return
    res_ret_1h = ret_1h.sub(beta.mul(btc_ret, axis=0), axis=0).fillna(0.0)

    # Rolling residual volatility to prevent high-beta coin dominance (LOCO gate)
    res_vol = res_ret_1h.rolling(vol_window, min_periods=24).std().clip(lower=1e-5)

    # Short-term residual reversal (48h pullback) and medium-term residual trend (240h momentum)
    res_ret_rev = res_ret_1h.rolling(rev_window, min_periods=12).sum()
    z_rev = res_ret_rev.div(res_vol * np.sqrt(rev_window), axis=0)

    res_ret_trend = res_ret_1h.rolling(trend_window, min_periods=48).sum()
    z_trend = res_ret_trend.div(res_vol * np.sqrt(trend_window), axis=0)

    # Cross-sectional standardization per hour
    z_rev_xs = z_rev.sub(z_rev.mean(axis=1), axis=0).div(z_rev.std(axis=1).clip(lower=1e-5), axis=0)
    z_trend_xs = z_trend.sub(z_trend.mean(axis=1), axis=0).div(z_trend.std(axis=1).clip(lower=1e-5), axis=0)

    # Buy dips in uptrends, short bounces in downtrends
    raw_sig = (trend_weight * z_trend_xs).sub(rev_weight * z_rev_xs, axis=0)
    raw_sig = raw_sig.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Periodic 8h funding-synchronized rebalance grid to suppress turnover
    if k_rebal > 1:
        mask = pd.Series(np.arange(len(raw_sig)) % k_rebal == 0, index=raw_sig.index)
        w = raw_sig.where(mask, axis=0).ffill().fillna(0.0)
    else:
        w = raw_sig

    # Neutrality, target gross, and single-coin cap projection
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)

    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)

    cap = min(float(max_single_w), 0.12)
    w = w.clip(-cap, cap)
    w = w.sub(w.mean(axis=1), axis=0)

    max_val = w.abs().max(axis=1).clip(lower=cap)
    w = w.mul(cap / max_val, axis=0)

    total_gross = w.abs().sum(axis=1).clip(lower=1.0)
    w = w.mul(1.0 / total_gross, axis=0)

    return w
