STRATEGY_MODE = "hl_single_venue"

import numpy as np
import pandas as pd

def generate_weights(view, config):
    close = view.hl_close
    notional = view.hl_notional
    
    # 1. Вычисление лог-доходностей и беты к BTC (или рыночному среднему)
    rets = np.log(close).diff()
    btc_ret = rets["BTC"] if "BTC" in rets.columns else rets.mean(axis=1)
    
    # Роллинг ковариации и дисперсии для очистки от беты (казуально через shift(1))
    # Т.к. view уже сдвинут на 1 час, используем ретроспективные окна
    cov = rets.mul(btc_ret, axis=0).rolling(72, min_periods=24).mean()
    var = btc_ret.rolling(72, min_periods=24).var().replace(0, 1e-8)
    beta = cov.div(var, axis=0).fillna(0.0)
    
    # Идиосинкратическая доходность
    idio_ret = rets.sub(beta.mul(btc_ret, axis=0), axis=0)
    
    # 2. Среднесрочный кумулятивный идиосинкратический импульс (24ч - 168ч)
    mom = idio_ret.rolling(72, min_periods=24).sum()
    
    # 3. Волатильность и ликвидность для взвешивания
    vol = rets.rolling(72, min_periods=24).std().replace(0, 1e-8)
    liq_weight = notional.rolling(24, min_periods=12).mean()
    liq_weight = liq_weight.div(liq_weight.sum(axis=1).replace(0, 1e-8), axis=0)
    
    # Сигнал: обратный импульс (реверсия) или продолжение? Возьмем slow momentum с усреднением по ликвидности и волатильности
    raw_signal = mom.div(vol, axis=0).mul(liq_weight)
    raw_signal = raw_signal.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    # 4. Сглаживание экспоненциальным скользящим средним (halflife=24ч) для минимизации оборота
    w = raw_signal.ewm(halflife=24, min_periods=1).mean()
    
    # 5. Нейтрализация и масштабирование по правилам песочницы
    max_w = 0.25
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0).clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    
    max_abs = w.abs().max(axis=1).clip(lower=max_w)
    w = w.mul(max_w / max_abs, axis=0)
    
    sum_abs = w.abs().sum(axis=1).clip(lower=1.0)
    w = w.mul(1.0 / sum_abs, axis=0)
    
    return w
