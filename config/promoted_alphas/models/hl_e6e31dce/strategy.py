import math
import numpy as np
import pandas as pd

STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    close = view.hl_close
    rate = view.hl_rate_h
    notional = view.hl_notional
    
    # Параметры из config
    rev_span_fast = int(config.get("rev_span_fast", 48))
    rev_span_slow = int(config.get("rev_span_slow", 144))
    carry_span = int(config.get("carry_span", 168))
    ema_halflife = int(config.get("ema_halflife", 72))
    max_w = float(config.get("max_single_coin_weight", 0.25))
    
    # Расчет логики реверсала (доходности за 48ч и 144ч)
    ret_fast = close.pct_change(rev_span_fast)
    ret_slow = close.pct_change(rev_span_slow)
    
    # Кросс-секционный реверсал: продаем лидеров, покупаем аутсайдеров
    rev_signal = -(ret_fast.rank(axis=1, pct=True) - 0.5) * 0.6 - (ret_slow.rank(axis=1, pct=True) - 0.5) * 0.4
    
    # Фандинг-керри: отрицательный rate означает, что шорты платят лонгам или наоборот
    # Положительный rate_h означает, что лонги платят шортам -> выгодно шортить (отрицательный вес при высоком rate)
    mean_rate = rate.rolling(carry_span, min_periods=24).mean()
    carry_signal = -mean_rate.rank(axis=1, pct=True) + 0.5
    
    # Комбинированный сигнал
    raw_signal = rev_signal + 0.5 * carry_signal
    
    # Нейтрализация по BTC (бета-нейтрализация)
    if "BTC" in close.columns:
        btc_ret = close["BTC"].pct_change(24)
        for col in close.columns:
            if col != "BTC":
                cov = raw_signal[col].rolling(168, min_periods=24).cov(btc_ret)
                var = btc_ret.rolling(168, min_periods=24).var()
                beta = cov / (var + 1e-8)
                beta = beta.fillna(0.0).clip(-2.0, 2.0)
                raw_signal[col] = raw_signal[col] - beta * raw_signal["BTC"].fillna(0)
                
    # Нулевое среднее по кросс-секции до сглаживания
    raw_signal = raw_signal.sub(raw_signal.mean(axis=1), axis=0)
    
    # Строгое EMA сглаживание по времени для подавления turnover
    alpha = 1.0 - math.exp(-math.log(2) / ema_halflife)
    w = raw_signal.ewm(alpha=alpha, adjust=False).mean()
    
    # Базовая проекция нейтральности и лимитов
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    
    max_abs = w.abs().max(axis=1)
    mask_max = max_abs > max_w
    if mask_max.any():
        w.loc[mask_max] = w.loc[mask_max].mul(max_w / max_abs[mask_max], axis=0)
        
    gross = w.abs().sum(axis=1)
    mask_gross = gross > 1.0
    if mask_gross.any():
        w.loc[mask_gross] = w.loc[mask_gross].mul(1.0 / gross[mask_gross], axis=0)
        
    w = w.sub(w.mean(axis=1), axis=0)
    return w
