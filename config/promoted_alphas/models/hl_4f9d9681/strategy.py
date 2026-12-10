import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    rate = view.hl_rate_h
    notional = view.hl_notional
    
    # 1. Срока данных и проверка структуры
    if close is None or close.empty:
        return pd.DataFrame(0.0, index=close.index, columns=close.columns)
    
    # 2. Расчет волатильности диапазона (Parkinson-proxy через hl_high / hl_low если доступны, иначе rolling std логарифмов доходности)
    # Поскольку в view доступны hl_close, hl_rate_h, hl_notional, используем их и роллинговые метрики доходности
    ret = close.pct_change(fill_method=None)
    vol_24 = ret.rolling(24, min_periods=6).std().fillna(0.001)
    vol_168 = ret.rolling(168, min_periods=24).std().fillna(0.001)
    
    # Адаптивный коэффициент режима волатильности (сжатие vs расширение)
    vol_ratio = vol_24.div(vol_168.clip(lower=1e-6)).clip(0.1, 5.0)
    regime_gate = 1.0 / (1.0 + vol_ratio) # В периоды высокой волатильности снижаем вес моментума, в периоды сжатия усиливаем реверсию
    
    # 3. Сигнал кросс-секционной реверсии на 24ч окне с адаптивным гейтом
    mom_24 = close.div(close.shift(24), fill_value=1.0) - 1.0
    rev_signal = mom_24.mul(-1.0) # реверсия
    
    # 4. Медленный компонент фондирования (-rate_h сглаженный за 168 часов)
    funding_slow = rate.rolling(168, min_periods=24).mean().fillna(0.0)
    funding_signal = funding_slow.mul(-1.0) # длинные позиции там, где фондирование отрицательное (платим шортам / получаем)
    
    # 5. Комбинированный сырой сигнал
    raw = rev_signal.mul(regime_gate, axis=0).add(funding_signal.mul(2.0), fill_value=0.0)
    
    # 6. Кросс-секционная нормализация (z-score по строкам) с ограничением выбросов
    mean_val = raw.mean(axis=1)
    std_val = raw.std(axis=1).clip(lower=1e-8)
    z = raw.sub(mean_val, axis=0).div(std_val, axis=0)
    
    # 7. Обратное взвешивание по волатильности для стабилизации LOCO
    inv_vol = 1.0 / vol_24.clip(lower=1e-4)
    w = z.mul(inv_vol, axis=0)
    
    # 8. Сглаживание EWMA для снижения оборачиваемости (halflife = 12 часов)
    w = w.ewm(halflife=12, min_periods=1).mean()
    
    # 9. Нейтрализация BTC-беты (если BTC есть в колонках)
    if "BTC" in w.columns:
        btc_w = w["BTC"]
        w = w.sub(btc_w, axis=0)
        w["BTC"] = 0.0
        
    # 10. Строгая проекция нейтральности и левереджа согласно контракту
    max_w = float(config.get("max_single_coin_weight", 0.10))
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    
    max_abs_max = w.abs().max(axis=1).clip(lower=max_w)
    w = w.mul(max_w / max_abs_max, axis=0)
    
    sum_abs = w.abs().sum(axis=1).clip(lower=1.0)
    w = w.mul(1.0 / sum_abs, axis=0)
    
    return w
