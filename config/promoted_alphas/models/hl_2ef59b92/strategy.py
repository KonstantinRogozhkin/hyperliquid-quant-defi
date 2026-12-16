import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    high = view.hl_high
    low = view.hl_low
    notional = view.hl_notional
    
    # Параметры из конфига
    window = int(config.get("window", 72))
    wick_span = int(config.get("wick_span", 24))
    rebal_freq = int(config.get("rebal_freq", 6))
    max_w = float(config.get("max_single_coin_weight", 0.10))
    
    # 1. Causal VWAP proxy: rolling sum(notional * close) / sum(notional)
    # Поскольку view уже сдвинут на 1 бар в прошлое,берем rolling по доступным данным
    # Но для безопасности используем notional * close / (notional.rolling(window).mean() * close.rolling(window).mean() ...)
    # Упрощенно и надежно через pandas rolling:
    pv = (notional * close).rolling(window, min_periods=window//2).sum()
    tot_notional = notional.rolling(window, min_periods=window//2).sum().clip(lower=1e-8)
    vwap = pv.div(tot_notional, axis=0)
    
    # Отношение цены к VWAP (мера отклонения)
    dev = close.div(vwap, axis=0) - 1.0
    
    # 2. Wick pressure: (high - max(open, close)) - (min(open, close) - low) / (high - low + eps)
    # Используем hl_open из view
    open_ = view.hl_open
    body_max = np.maximum(open_, close)
    body_min = np.minimum(open_, close)
    rng = (high - low).clip(lower=1e-8)
    upper_wick = high - body_max
    lower_wick = body_min - low
    wick_pressure = (lower_wick - upper_wick).div(rng, axis=0)
    wick_pressure_smooth = wick_pressure.ewm(span=wick_span, min_periods=wick_span//2).mean()
    
    # Комбинированный сигнал возврата к среднему (contrarian к dev, подтвержденный wicks)
    raw_signal = -dev - 0.5 * wick_pressure_smooth
    
    # 3. Инверсная волатильность (Parkinson / Range volatility)
    hl_range = (np.log(high.clip(lower=1e-8) / low.clip(lower=1e-8))).rolling(24, min_periods=12).mean()
    inv_vol = 1.0 / hl_range.clip(lower=1e-4)
    
    # Взвешивание
    w = raw_signal.mul(inv_vol, axis=0)
    
    # Периодическая ребалансировка для снижения оборота
    if rebal_freq > 1:
        mask = pd.Series(np.arange(len(w)) % rebal_freq == 0, index=w.index)
        w = w.where(mask, axis=0).ffill().fillna(0.0)
    else:
        w = w.fillna(0.0)
    
    # Нейтрализация по BTC бете / поперечная нормализация
    # Гарантируем нулевую сумму и целевой вал
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    
    max_w = min(max_w, 0.12)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    
    return w.fillna(0.0)

_hln_daily_target = generate_weights

def generate_weights(view, config):
    import numpy as np
    target = _hln_daily_target(view, config)
    if not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError("non_finite_target")
    active = target.abs().sum(axis=1).gt(0.0)
    return target.rolling(24, min_periods=1).mean().where(active, other=0.0, axis=0)
