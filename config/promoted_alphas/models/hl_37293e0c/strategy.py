import math
import statistics
import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    notional = view.hl_notional
    
    # Параметры из конфига с дефолтами
    lookback = int(config.get("lookback", 48))
    rebal_h = int(config.get(
        "rebal_h", 12
    ))
    max_w = float(config.get("max_single_coin_weight", 0.20))
    
    # Логарифмические доходности для расчета разворота
    rets = np.log(close).diff(lookback)
    
    # Оценка беты к BTC
    btc_ret = rets["BTC"] if "BTC" in rets.columns else rets.mean(axis=1)
    
    # Кросс-секционный ранг (сигнал разворота: худшие перформеры получают высокие веса longs)
    ranks = rets.rank(axis=1, pct=True)
    signal = 0.5 - ranks  # Центрируем вокруг нуля: отрицательный ранг (упали) -> положительный сигнал
    
    # Нейтрализация бета-компоненты через линеечную регрессию по кросс-секции
    # Упрощенная ортогонализация к рыночному тренду
    if "BTC" in rets.columns:
        btc_series = btc_ret
        signal = signal.sub(signal.mean(axis=1), axis=0)
        
    # Ликвидционный фильтр на основе notional volume (EMA)
    vol_weight = notional.rolling(window=24, min_periods=1).mean()
    vol_weight = vol_weight.div(vol_weight.sum(axis=1), axis=0).fillna(0)
    
    # Комбинация сигнала и весов ликвидности
    raw_w = signal.mul(np.sqrt(vol_weight.clip(lower=1e-8)), axis=0)
    
    # Периодическая ребалансировка для снижения оборота
    if rebal_h > 1:
        idx_mask = (np.arange(len(raw_w)) % rebal_h == 0)
        raw_w = raw_w.where(np.tile(idx_mask[:, None], (1, raw_w.shape[1])))
        raw_w = raw_w.ffill().fillna(0.0)
        
    # Обязательная проекция нейтральности и кэпов
    w = raw_w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    
    max_abs_max = w.abs().max(axis=1).clip(lower=max_w)
    w = w.mul(max_w / max_abs_max, axis=0)
    
    sum_abs = w.abs().sum(axis=1).clip(lower=1.0)
    w = w.div(sum_abs, axis=0)
    
    return w
