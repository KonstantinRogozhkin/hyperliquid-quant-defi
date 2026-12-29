"""Independent forward diagnostic for NFRC versus the standalone linear-EMA blend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.autopilot.portfolios.excess import MAX_TICK_GAP_MS
from hl_quant.autopilot.risk_budget import DAY_MS
from hl_quant.common.v6_books import NFRC, VR
from hl_quant.hl_gate_counterfactual import _stationary_bootstrap_cluster_indices


def nfrc_evidence(root: Path, now: int) -> dict[str, Any]:
    """Use the last 90 contiguous complete UTC days of matched ticks and intraday drawdown."""
    series = []
    for folder in (NFRC, Path(f"xs_rebalance_shadow__{VR}__linear_ema")):
        path = root / folder / "ticks.parquet"
        if not path.is_file():
            return {"days": 0, "eligible": False}
        df = pd.read_parquet(path)
        ts = next(c for c in ("tick_ms", "ts_ms", "tick_hour_ms") if c in df)
        if "config_hash" in df:
            df = df.sort_values(ts)
            epochs = df.config_hash.ne(df.config_hash.shift()).cumsum()
            df = df.loc[epochs.eq(epochs.max())]
        s = df.drop_duplicates(ts, keep="last").set_index(ts).equity_usd.sort_index()
        series.append(s[(s.index < now // DAY_MS * DAY_MS) & (s > 0) & np.isfinite(s)])
    both = pd.concat(series, axis=1, join="inner").sort_index()
    both.columns = ["nfrc", "blend"]
    if both.empty or now // DAY_MS * DAY_MS - both.index[-1] > MAX_TICK_GAP_MS:
        return {"days": 0, "eligible": False}
    gap = np.flatnonzero(np.diff(both.index) > MAX_TICK_GAP_MS)
    if len(gap):
        both = both.iloc[gap[-1] + 1 :]
    closes = both.groupby(both.index // DAY_MS).tail(1).tail(91)
    result = {"days": len(closes) - 1, "eligible": False}
    if len(closes) < 91:
        return result
    daily = closes.pct_change().dropna()
    r = daily.nfrc.to_numpy()
    indices = _stationary_bootstrap_cluster_indices(90, n_bootstrap=2000, rng=np.random.default_rng(6027))
    samples = r[indices]
    sd = samples.std(axis=1, ddof=1)
    if np.any(sd <= 0):
        return result
    low = float(np.quantile(samples.mean(axis=1) / sd * np.sqrt(365), 0.025))
    track = series[0].loc[closes.index[0] : closes.index[-1]]
    dd = float(100 * (1 - track / track.cummax()).max())
    delta = float(100 * ((1 + daily.nfrc).prod() - (1 + daily.blend).prod()))
    return {
        **result,
        "sharpe_lower": low,
        "max_dd_pct": dd,
        "gain_vs_blend_pp": delta,
        "eligible": low > 0 and dd < 12 and delta > 0,
    }
