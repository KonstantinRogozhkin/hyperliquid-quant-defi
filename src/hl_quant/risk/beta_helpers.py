"""Pure causal beta estimation helpers (no I/O, no wall clock)."""

from __future__ import annotations

import math


def estimate_coin_btc_beta(
    coin_series: list[tuple[int, float]] | None,
    btc_series: list[tuple[int, float]] | None,
    *,
    max_ts_ms: int | None = None,
    default_beta: float = 1.0,
) -> float:
    """Estimate strictly causal rolling 1m return beta of ``coin`` onto ``BTC`` (clamped to ``[0.0, 2.5]``)."""
    if max_ts_ms is not None:
        cutoff = int(max_ts_ms)
        coin_series = [pt for pt in (coin_series or []) if pt[0] <= cutoff]
        btc_series = [pt for pt in (btc_series or []) if pt[0] <= cutoff]
    if not coin_series or not btc_series or len(coin_series) < 6 or len(btc_series) < 6:
        return float(default_beta)
    btc_map = {t: px for t, px in btc_series if px > 0}
    c_rets: list[float] = []
    b_rets: list[float] = []
    for k in range(1, len(coin_series)):
        t_prev, c0 = coin_series[k - 1]
        t_cur, c1 = coin_series[k]
        b0, b1 = btc_map.get(t_prev), btc_map.get(t_cur)
        if b0 and b1 and c0 > 0 and c1 > 0 and 0 < (t_cur - t_prev) <= 120_000:
            c_rets.append((c1 - c0) / c0)
            b_rets.append((b1 - b0) / b0)
    if len(b_rets) < 5:
        return float(default_beta)
    b_mean, c_mean = sum(b_rets) / len(b_rets), sum(c_rets) / len(c_rets)
    var_b = sum((x - b_mean) ** 2 for x in b_rets)
    if var_b <= 1e-14:
        return float(default_beta)
    cov_cb = sum((c - c_mean) * (b - b_mean) for c, b in zip(c_rets, b_rets, strict=False))
    beta = cov_cb / var_b
    return max(0.0, min(2.5, beta)) if math.isfinite(beta) else float(default_beta)
