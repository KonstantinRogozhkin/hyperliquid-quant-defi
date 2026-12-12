import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    max_w = float(config.get("max_single_coin_weight", 0.12))
    fast_h = int(config.get("fast_h", 36))
    slow_h = int(config.get("slow_h", 168))
    funding_h = int(config.get("funding_h", 72))
    vol_h = int(config.get("vol_h", 48))
    smooth_hl = float(config.get("smooth_halflife", 24.0))
    w_fast = float(config.get("w_fast", 1.0))
    w_slow = float(config.get("w_slow", 0.40))
    w_rate = float(config.get("w_rate", 0.35))

    close = view.hl_close
    log_c = np.log(close.clip(lower=1e-8))

    # 1. Multi-horizon returns
    ret_fast = log_c - log_c.shift(fast_h)
    ret_slow = log_c - log_c.shift(slow_h)

    # Dynamic BTC benchmark anchor
    btc_fast = ret_fast["BTC"] if "BTC" in ret_fast.columns else ret_fast.mean(axis=1)
    btc_slow = ret_slow["BTC"] if "BTC" in ret_slow.columns else ret_slow.mean(axis=1)

    # 2. Causal rolling BTC-beta estimation
    cov_win = 96
    min_p = 24
    m_btc = btc_fast.rolling(cov_win, min_periods=min_p).mean()
    var_btc = ((btc_fast - m_btc) ** 2).rolling(cov_win, min_periods=min_p).mean().clip(lower=1e-8)
    m_fast = ret_fast.rolling(cov_win, min_periods=min_p).mean()
    cov_btc = ((ret_fast.sub(m_fast, axis=0)).mul(btc_fast - m_btc, axis=0)).rolling(cov_win, min_periods=min_p).mean()
    beta = cov_btc.div(var_btc, axis=0).clip(lower=0.2, upper=2.5).fillna(1.0)

    # Residual returns (isolated idiosyncratic price motion)
    res_fast = ret_fast.sub(beta.mul(btc_fast, axis=0), axis=0)
    res_slow = ret_slow.sub(beta.mul(btc_slow, axis=0), axis=0)

    # Cross-sectional standardized signals
    z_fast = res_fast.sub(res_fast.mean(axis=1), axis=0).div(res_fast.std(axis=1).clip(lower=1e-6), axis=0)
    z_slow = res_slow.sub(res_slow.mean(axis=1), axis=0).div(res_slow.std(axis=1).clip(lower=1e-6), axis=0)

    # 3. Funding rate crowding z-score (short overheated retail leverage)
    rate_m = view.hl_rate_h.rolling(funding_h, min_periods=min_p).mean()
    rate_s = view.hl_rate_h.rolling(funding_h, min_periods=min_p).std().clip(lower=1e-6)
    rate_z = (view.hl_rate_h - rate_m) / rate_s
    rate_z_xs = rate_z.sub(rate_z.mean(axis=1), axis=0)

    # 4. Parkinson range volatility for risk parity scaling
    log_hl = np.log((view.hl_high / view.hl_low.clip(lower=1e-8)).clip(lower=1.0))
    park_var = (log_hl ** 2) / (4.0 * np.log(2.0))
    park_vol = np.sqrt(park_var.rolling(vol_h, min_periods=12).mean()).clip(lower=1e-4)

    # 5. Composite signal: Buy oversold pullbacks in structural uptrends, fade funding spikes
    raw_sig = (-w_fast * z_fast) + (w_slow * z_slow) - (w_rate * rate_z_xs)
    scaled_sig = raw_sig.div(park_vol, axis=0)

    # Cross-sectional demean and EMA smoothing to survive 5.0 bps costs
    w = scaled_sig.sub(scaled_sig.mean(axis=1), axis=0)
    w = w.ewm(halflife=smooth_hl, min_periods=int(smooth_hl / 2)).mean()

    # 6. Strict neutrality and bounded gross projection
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)

    cap = min(float(max_w), 0.12)
    w = w.clip(-cap, cap)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)

    return w
