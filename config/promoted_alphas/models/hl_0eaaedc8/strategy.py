STRATEGY_MODE = "hl_single_venue"

def generate_weights(view, config):
    import numpy as np
    import pandas as pd

    close = view.hl_close
    logp = np.log(close.where(close > 0.0))
    ret = logp.diff()
    btc = ret["BTC"] if "BTC" in ret.columns else ret.mean(axis=1)

    # Один механизм: кросс-секционный отбор по устойчивости реализации
    # дневного ценового диапазона относительно абсолютного закрытие-к-закрытию
    # движения. Высокая доля внутридневного диапазона при малом net move
    # трактуется как поглощение движения и предсказывает продолжение в его
    # направлении после временного отката.
    high = view.hl_high.where(view.hl_high > 0.0)
    low = view.hl_low.where(view.hl_low > 0.0)
    open_ = view.hl_open.where(view.hl_open > 0.0)
    close_safe = close.where(close > 0.0)
    candle_range = np.log(high / low).replace([np.inf, -np.inf], np.nan)
    body = np.log(close_safe / open_).replace([np.inf, -np.inf], np.nan)

    range_mean = candle_range.rolling(24, min_periods=12).mean()
    body_mean = body.rolling(24, min_periods=12).mean()
    efficiency = body_mean.abs().div(range_mean.clip(lower=1e-8))
    # Низкая реализация диапазона означает больше поглощения; направление
    # берётся из прошлого среднего тела свечи.
    raw = -np.sign(body_mean) * (1.0 - efficiency.clip(0.0, 1.0))

    # Убираем общий рынок и текущую BTC-бету, оценённую только по прошлым часам.
    cov = ret.rolling(168, min_periods=48).cov(btc)
    var = btc.rolling(168, min_periods=48).var().clip(lower=1e-8)
    beta = cov.div(var, axis=0).replace([np.inf, -np.inf], np.nan)
    resid = ret.sub(beta.mul(btc, axis=0), axis=0)
    resid.mean(axis=1)
    signal = raw.sub(raw.mean(axis=1), axis=0)
    signal = signal.sub(signal.mean(axis=1), axis=0)

    # Сохраняем медленный темп удержания; сглаживание применяется до
    # финальной проекции ограничений.
    signal = signal.ewm(span=24, min_periods=12, adjust=False).mean()
    signal = signal.sub(signal.mean(axis=1), axis=0)
    scale = signal.abs().mean(axis=1).replace(0.0, np.nan)
    w = signal.div(scale, axis=0)

    # Периодическое обновление раз в 12 часов ограничивает ожидаемый оборот.
    mask = pd.Series(np.arange(len(w)) % 12 == 0, index=w.index)
    w = w.where(mask, axis=0).ffill().fillna(0.0)
    max_w = 0.12
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    w = w.sub(w.mean(axis=1), axis=0)
    gross = w.abs().sum(axis=1)
    w = w.mul(0.85 / gross.where(gross > 1e-9, np.nan), axis=0).fillna(0.0)
    max_w = min(float(max_w), 0.12)
    w = w.clip(-max_w, max_w)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.mul(max_w / w.abs().max(axis=1).clip(lower=max_w), axis=0)
    w = w.mul(1.0 / w.abs().sum(axis=1).clip(lower=1.0), axis=0)
    return w.reindex(index=close.index, columns=close.columns).fillna(0.0)
