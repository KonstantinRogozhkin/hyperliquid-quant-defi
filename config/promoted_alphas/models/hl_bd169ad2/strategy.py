import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close.astype(float)
    notional = view.hl_notional.astype(float).clip(lower=1.0)
    trades = view.hl_trades.astype(float).clip(lower=1.0)

    activity_window = int(config.get("activity_window", 72))
    shock_window = int(config.get("shock_window", 24))
    reversal_window = int(config.get("reversal_window", 6))
    vol_window = int(config.get("vol_window", 72))
    min_activity_shock = float(config.get("min_activity_shock", 1.0))
    max_w = min(float(config.get("max_single_coin_weight", 0.12)), 0.12)

    # Trades per dollar relative to the coin's causal rolling baseline.
    trade_intensity = trades / notional
    activity_base = trade_intensity.rolling(activity_window, min_periods=activity_window // 2).median()
    activity_shock = np.log((trade_intensity / activity_base.clip(lower=1e-12)).clip(lower=1e-6))
    shock_ref = activity_shock.rolling(shock_window, min_periods=shock_window // 2).median()
    shock_scale = activity_shock.rolling(activity_window, min_periods=activity_window // 2).std().clip(lower=1e-6)
    elevated = ((activity_shock - shock_ref) / shock_scale).clip(lower=0.0)
    elevated = elevated.where(elevated >= min_activity_shock, 0.0)

    # Contrarian return forecast following an elevated activity shock.
    ret = close.pct_change(reversal_window)
    common = ret.mean(axis=1)
    idio_ret = ret.sub(common, axis=0)
    vol = close.pct_change().rolling(vol_window, min_periods=vol_window // 2).std().clip(lower=1e-6)
    score = -idio_ret.div(vol, axis=0) * elevated
    score = score.ewm(span=12, min_periods=6, adjust=False).mean()
    w = score.div(score.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)

    # Preserve zero rows; project active portfolios to neutral capped gross.
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w.reindex(index=close.index, columns=close.columns).fillna(0.0)

_hln_daily_target = generate_weights

def generate_weights(view, config):
    import numpy as np
    target = _hln_daily_target(view, config)
    if not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError("non_finite_target")
    active = target.abs().sum(axis=1).gt(0.0)
    return target.rolling(24, min_periods=1).mean().where(active, other=0.0, axis=0)
