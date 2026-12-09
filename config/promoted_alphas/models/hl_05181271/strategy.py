import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    rate = view.hl_rate_h
    notional = view.hl_notional
    
    # Параметры из config
    reversal_window = int(config.get("reversal_window", 48))
    carry_window = int(config.get("carry_window", 72))
    ema_span = int(config.get(
        "ema_span", 24))
    max_w = float(config.get("max_single_coin_weight", 0.25))
    
    # 1. Сигнал реверса доходности (среднесрочный)
    ret = close.pct_change(reversal_window)
    rev_signal = -ret
    
    # 2. Сигнал фандинг-кэрри (отрицательный накопленный фандинг)
    carry_signal = -rate.rolling(window=carry_window, min_periods=12).mean()
    
    # Объединение сигналов
    raw_signal = rev_signal.fillna(0.0) + 1.5 * carry_signal.fillna(0.0)
    
    # Кросс-секционная стандартизация (демирование)
    signal_mean = raw_signal.mean(axis=1)
    cs_signal = raw_signal.sub(signal_mean, axis=0)
    
    # Нормирование по масштабному коэффициенту волатильности / отклонения
    abs_sum = cs_signal.abs().sum(axis=1).replace(0.0, 1.0)
    weights = cs_signal.div(abs_sum, axis=0)
    
    # Сглаживание весов во времени через EMA
    weights = weights.ewm(span=ema_span, adjust=False).mean()
    
    # Бета-нейтрализация относительно BTC (если присутствует)
    if "BTC" in weights.columns:
        btc_w = weights["BTC"]
        weights = weights.sub(btc_w, axis=0)
        weights["BTC"] = 0.0
    
    # Проекция на нейтральность и ограничения согласно контракту
    weights = weights.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # 1. Нулевое среднее
    weights = weights.sub(weights.mean(axis=1), axis=0)
    
    # 2. Ограничение pojedynchego веса
    weights = weights.clip(-max_w, max_w)
    
    # 3. Повторное нулевое среднее
    weights = weights.sub(weights.mean(axis=1), axis=0)
    
    # 4. Масштабирование при превышении max_w
    max_abs = weights.abs().max(axis=1)
    mask_max = max_abs > max_w
    if mask_max.any():
        scale_max = max_w / max_abs
        scale_max = np.where(mask_max, scale_max, 1.0)
        weights = weights.multiply(scale_max, axis=0)
        
    # 5. Масштабирование gross leverage до <= 1.0
    gross = weights.abs().sum(axis=1)
    mask_gross = gross > 1.0
    if mask_gross.any():
        scale_gross = 1.0 / gross
        scale_gross = np.where(mask_gross, scale_gross, 1.0)
        weights = weights.multiply(scale_gross, axis=0);
        
    return weights
