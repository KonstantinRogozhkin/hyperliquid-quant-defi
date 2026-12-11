import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close
    high = view.hl_high
    low = view.hl_low
    notional = view.hl_notional
    trades = view.hl_trades

    short_horizon = int(config.get("short_horizon", 24))
    long_horizon = int(config.get("long_horizon", 120))
    smooth_span = int(config.get("smooth_span", 24))
    max_w = float(config.get("max_single_coin_weight", 0.12))

    # 1. 1h returns and benchmark anchor (BTC or cross-sectional average)
    ret_1h = close.pct_change().fillna(0.0)
    if "BTC" in ret_1h.columns:
        btc_ret_1h = ret_1h["BTC"]
    else:
        btc_ret_1h = ret_1h.mean(axis=1)

    # 2. Rolling causal beta estimation against BTC (120h window)
    cov_120 = ret_1h.mul(btc_ret_1h, axis=0).rolling(120, min_periods=48).mean() - ret_1h.rolling(120, min_periods=48).mean().mul(btc_ret_1h.rolling(120, min_periods=48).mean(), axis=0)
    var_btc_120 = btc_ret_1h.pow(2).rolling(120, min_periods=48).mean() - btc_ret_1h.rolling(120, min_periods=48).mean().pow(2)
    beta = cov_120.div(var_btc_120.clip(lower=1e-8), axis=0).clip(lower=0.0, upper=3.0).fillna(1.0)

    # 3. Residual short-term and medium-term returns
    ret_short = close.pct_change(short_horizon).fillna(0.0)
    ret_long = close.pct_change(long_horizon).fillna(0.0)
    btc_ret_short = ret_short["BTC"] if "BTC" in ret_short.columns else ret_short.mean(axis=1)
    btc_ret_long = ret_long["BTC"] if "BTC" in ret_long.columns else ret_long.mean(axis=1)

    res_short = ret_short - beta.mul(btc_ret_short, axis=0)
    res_long = ret_long - beta.mul(btc_ret_long, axis=0)

    # 4. Microstructure flow: whale vs retail average trade size
    avg_trade_size = notional / trades.clip(lower=1.0)
    log_trade_size = np.log(avg_trade_size.clip(lower=1.0))
    ts_mean = log_trade_size.rolling(72, min_periods=24).mean()
    ts_std = log_trade_size.rolling(72, min_periods=24).std().clip(lower=1e-6)
    ts_z = ((log_trade_size - ts_mean) / ts_std).clip(lower=-2.5, upper=2.5).fillna(0.0)
    retail_multiplier = np.exp(-0.35 * ts_z)

    # 5. Range exhaustion: 24h close location value (CLV)
    rolling_min = low.rolling(short_horizon, min_periods=12).min()
    rolling_max = high.rolling(short_horizon, min_periods=12).max()
    clv = ((close - rolling_min) / (rolling_max - rolling_min).clip(lower=1e-6)).fillna(0.5)
    exhaustion_reversal = -res_short * (1.0 + 0.5 * (0.5 - clv))

    # Combine short reversal (retail-amplified) with medium residual trend continuation
    alpha = exhaustion_reversal.mul(retail_multiplier) + 0.20 * res_long

    # 6. Parkinson volatility normalization
    log_hl = np.log(high.clip(lower=1e-6) / low.clip(lower=1e-6))
    parkinson_var = (log_hl ** 2) / (4.0 * np.log(2.0))
    rolling_vol = np.sqrt(parkinson_var.rolling(72, min_periods=24).mean()).clip(lower=1e-4)
    norm_alpha = alpha / rolling_vol

    # 7. Cross-sectional demeaning and standardisation
    cs_rank = norm_alpha.sub(norm_alpha.mean(axis=1), axis=0)
    cs_std = cs_rank.std(axis=1).clip(lower=1e-6)
    signal = cs_rank.div(cs_std, axis=0)

    # 8. Low-turnover smoothing
    w = signal.ewm(span=smooth_span, min_periods=12).mean()

    # 9. Portfolio neutrality, gross target and risk bounds
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    cap = min(float(max_w), 0.12)
    w = w.clip(-cap, cap)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(cap / w.abs().max(axis=1).clip(lower=cap), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)

    return w
