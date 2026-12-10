import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"


def generate_weights(view, config):
    close = view.hl_close.astype(float)
    rates = view.hl_rate_h.reindex_like(close).astype(float)
    volume = view.hl_notional.reindex_like(close).astype(float)
    fast = int(config.get("funding_fast", 12))
    slow = int(config.get("funding_slow", 120))
    scale_window = int(config.get("scale_window", 168))
    beta_window = int(config.get("beta_window", 240))
    price_window = int(config.get("price_window", 48))
    volume_window = int(config.get("volume_window", 168))
    signal_hl = float(config.get("signal_halflife", 36))
    weight_hl = float(config.get("weight_halflife", 24))
    rebal_h = max(1, int(config.get("rebalance_hours", 24)))
    gross = min(1.0, max(0.0, float(config.get("target_gross", 0.8))))
    max_w = min(0.25, max(0.001, float(config.get("max_single_coin_weight", 0.25))))

    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    market = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)
    market_var = market.rolling(beta_window, min_periods=72).var().clip(lower=1e-10)
    beta = ret.rolling(beta_window, min_periods=72).cov(market).div(market_var, axis=0)
    beta = beta.clip(-2.0, 4.0).fillna(1.0)
    residual = ret.sub(beta.mul(market, axis=0))
    residual_vol = residual.rolling(scale_window, min_periods=72).std().clip(lower=0.001)
    displacement = residual.rolling(price_window, min_periods=price_window).sum()
    displacement = displacement.div(residual_vol * np.sqrt(price_window)).clip(-4.0, 4.0)

    funding_fast = rates.ewm(halflife=fast, min_periods=24, adjust=False).mean()
    funding_slow = rates.ewm(halflife=slow, min_periods=72, adjust=False).mean()
    funding_scale = rates.rolling(scale_window, min_periods=72).std().clip(lower=1e-6)
    shock = ((funding_fast - funding_slow) / funding_scale).clip(-4.0, 4.0)
    shock_change = shock - shock.shift(12)
    exhaustion = (-np.sign(shock) * shock_change).clip(lower=0.0, upper=2.0)
    alignment = (shock * displacement).clip(lower=0.0, upper=4.0)

    recent_volume = volume.rolling(12, min_periods=12).mean()
    normal_volume = volume.rolling(volume_window, min_periods=72).mean().clip(lower=1.0)
    volume_burst = (recent_volume / normal_volume - 1.0).clip(lower=0.0, upper=3.0)
    eligible = close.notna() & rates.notna() & (normal_volume > 1.0) & residual_vol.notna()
    raw = -np.tanh(displacement) * np.tanh(alignment) * np.tanh(exhaustion) * np.tanh(volume_burst)
    raw = raw.div(residual_vol).where(eligible, 0.0)
    signal = raw.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    signal = signal.ewm(halflife=signal_hl, adjust=False).mean()

    n_rows, n_cols = close.shape
    values = np.zeros((n_rows, n_cols), dtype=float)
    signal_array = signal.to_numpy()
    beta_array = beta.to_numpy()
    eligible_array = eligible.to_numpy()
    held = np.zeros(n_cols, dtype=float)
    previous = np.zeros(n_cols, dtype=float)
    alpha = 1.0 - np.exp(np.log(0.5) / weight_hl)

    for t in range(n_rows):
        valid = eligible_array[t]
        if t % rebal_h == 0:
            held = np.zeros(n_cols, dtype=float)
            if np.sum(valid) >= 5:
                s = signal_array[t, valid].copy()
                b = beta_array[t, valid].copy()
                s = s - np.mean(s)
                b = b - np.mean(b)
                bnorm = np.dot(b, b)
                if bnorm > 1e-10:
                    s = s - b * (np.dot(s, b) / bnorm)
                magnitude = np.sum(np.abs(s))
                if magnitude > 1e-8:
                    s = s * (gross / magnitude)
                    s = s * min(1.0, max_w / max(np.max(np.abs(s)), 1e-12))
                    held[valid] = s

        current = (1.0 - alpha) * previous + alpha * held
        current[~valid] = 0.0
        if np.sum(valid) >= 5:
            x = current[valid].copy()
            b = beta_array[t, valid].copy()
            x = x - np.mean(x)
            b = b - np.mean(b)
            bnorm = np.dot(b, b)
            if bnorm > 1e-10:
                x = x - b * (np.dot(x, b) / bnorm)
            x = x * min(1.0, max_w / max(np.max(np.abs(x)), 1e-12))
            x = x * min(1.0, gross / max(np.sum(np.abs(x)), 1e-12))
            current[valid] = x
        else:
            current[:] = 0.0
        values[t] = current
        previous = current.copy()

    w = pd.DataFrame(values, index=close.index, columns=close.columns)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w
