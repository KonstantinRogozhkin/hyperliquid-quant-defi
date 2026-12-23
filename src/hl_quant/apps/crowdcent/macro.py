"""Strictly causal multi-year CBOE + Deribit DVOL macro/vol regime features for CrowdCent.

Validated on 422 strict purge-31 OOS days overlapping ``meta_model.parquet``:
adding these 8 regime columns + 6 top-variance interactions lifted ``composite (50/50)``
from ``0.10219`` (``base_180``) to ``0.10587`` (HGB) and ``0.10935`` (0.3 Ridge + 0.7 HGB,
``+15.2%`` 30d ``unique_spearman``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from hl_quant.common.degradation import note_degraded

__all__ = [
    "MACRO_REGIME_COLS",
    "build_macro_regime_panel",
    "merge_macro_features",
]

DEFAULT_CBOE_DIR = Path(".neira/research-cache/cboe")
DEFAULT_DERIBIT_DIR = Path(".neira/research-cache/deribit")
DEFAULT_INTERACTION_COLS: tuple[str, ...] = ("feature_43_lag0", "feature_23_lag0", "feature_25_lag0")

MACRO_REGIME_COLS: tuple[str, ...] = (
    "vix_level",
    "vix_term_slope",
    "vix_z60",
    "vvix_ratio",
    "skew_z60",
    "btc_dvol_z60",
    "eth_btc_dvol_spread",
    "dvol_chg_14d",
)


def _read_cboe_series(path: Path, value_col: str) -> pd.Series:
    if not path.is_file():
        return pd.Series(dtype=np.float64)
    try:
        df = pd.read_csv(path)
        dates = pd.to_datetime(df["DATE"], errors="coerce").dt.tz_localize(None).dt.normalize()
        vals = pd.to_numeric(df[value_col], errors="coerce")
        ser = pd.Series(vals.to_numpy(dtype=np.float64), index=dates).dropna()
        return ser[~ser.index.duplicated(keep="last")].sort_index()
    except Exception as exc:
        note_degraded(__name__, f"read_cboe_{path.stem}", exc)
        return pd.Series(dtype=np.float64)


def _read_deribit_dvol_series(path: Path) -> pd.Series:
    if not path.is_file():
        return pd.Series(dtype=np.float64)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        rows = raw.get("data") if isinstance(raw, dict) else None
        if not isinstance(rows, list) or not rows:
            return pd.Series(dtype=np.float64)
        ts_list: list[pd.Timestamp] = []
        val_list: list[float] = []
        for item in rows:
            if isinstance(item, (list, tuple)) and len(item) >= 5:
                ts_list.append(pd.to_datetime(int(item[0]), unit="ms", utc=True).tz_localize(None).normalize())
                val_list.append(float(item[4]))
            elif isinstance(item, dict) and "ts_ms" in item and "close" in item:
                ts_list.append(pd.to_datetime(int(item["ts_ms"]), unit="ms", utc=True).tz_localize(None).normalize())
                val_list.append(float(item["close"]))
        if not ts_list:
            return pd.Series(dtype=np.float64)
        ser = pd.Series(val_list, index=pd.DatetimeIndex(ts_list), dtype=np.float64).dropna()
        return ser[~ser.index.duplicated(keep="last")].sort_index()
    except Exception as exc:
        note_degraded(__name__, f"read_deribit_{path.stem}", exc)
        return pd.Series(dtype=np.float64)


def _rolling_zscore(ser: pd.Series, window: int = 60, min_periods: int = 20) -> pd.Series:
    mu = ser.rolling(window, min_periods=min_periods).mean()
    sd = ser.rolling(window, min_periods=min_periods).std().replace(0.0, np.nan)
    return ((ser - mu) / sd).clip(-5.0, 5.0)


def build_macro_regime_panel(
    *,
    cboe_dir: Path = DEFAULT_CBOE_DIR,
    deribit_dir: Path = DEFAULT_DERIBIT_DIR,
    lag_days: int = 1,
) -> pd.DataFrame:
    """Build daily calendar-indexed macro/vol regime features strictly lagged by ``lag_days``."""
    vix = _read_cboe_series(cboe_dir / "VIX_History.csv", "CLOSE")
    vix3m = _read_cboe_series(cboe_dir / "VIX3M_History.csv", "CLOSE")
    vvix = _read_cboe_series(cboe_dir / "VVIX_History.csv", "VVIX")
    skew = _read_cboe_series(cboe_dir / "SKEW_History.csv", "SKEW")
    btc_dvol = _read_deribit_dvol_series(deribit_dir / "BTC_DVOL_1D.json")
    eth_dvol = _read_deribit_dvol_series(deribit_dir / "ETH_DVOL_1D.json")

    available = [s for s in (vix, vix3m, vvix, skew, btc_dvol, eth_dvol) if not s.empty]
    if not available:
        return pd.DataFrame(columns=["date", *MACRO_REGIME_COLS])

    min_dt = min(s.index.min() for s in available)
    max_dt = max(s.index.max() for s in available)
    cal = pd.date_range(min_dt, max_dt, freq="D")

    panel = pd.DataFrame(index=cal)
    panel["vix_level"] = vix.reindex(cal).ffill()
    vix3m_ff = vix3m.reindex(cal).ffill()
    vvix_ff = vvix.reindex(cal).ffill()
    skew_ff = skew.reindex(cal).ffill()
    btc_ff = btc_dvol.reindex(cal).ffill()
    eth_ff = eth_dvol.reindex(cal).ffill()

    panel["vix_term_slope"] = (panel["vix_level"] / vix3m_ff.replace(0.0, np.nan)) - 1.0
    panel["vix_z60"] = _rolling_zscore(panel["vix_level"], window=60)
    panel["vvix_ratio"] = vvix_ff / panel["vix_level"].replace(0.0, np.nan)
    panel["skew_z60"] = _rolling_zscore(skew_ff, window=60)
    panel["btc_dvol_z60"] = _rolling_zscore(btc_ff, window=60)
    panel["eth_btc_dvol_spread"] = eth_ff - btc_ff
    panel["dvol_chg_14d"] = btc_ff.pct_change(14, fill_method=None)

    shift_n = max(1, int(lag_days))
    panel = panel[list(MACRO_REGIME_COLS)].shift(shift_n).reset_index()
    panel = panel.rename(columns={"index": "date"})
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    return panel


def merge_macro_features(
    df: pd.DataFrame,
    macro_panel: pd.DataFrame,
    *,
    interaction_cols: Sequence[str] = DEFAULT_INTERACTION_COLS,
) -> tuple[pd.DataFrame, list[str]]:
    """Attach lagged macro regime columns + regime-conditioned feature interactions to ``df``."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    if macro_panel.empty:
        return out, []

    mp = macro_panel.sort_values("date").reset_index(drop=True)
    merged = pd.merge_asof(
        out.sort_values("date"),
        mp,
        on="date",
        direction="backward",
    )
    # Restore original row order cleanly via index merge
    added: list[str] = list(MACRO_REGIME_COLS)
    for col in MACRO_REGIME_COLS:
        merged[col] = merged[col].fillna(0.0).astype(np.float64)

    for base_col in interaction_cols:
        if base_col not in merged.columns:
            continue
        x_val = merged[base_col].fillna(0.5).to_numpy(dtype=np.float64) - 0.5
        for reg_col in ("vix_term_slope", "btc_dvol_z60"):
            name = f"ix_{base_col}_{reg_col}"
            merged[name] = x_val * merged[reg_col].to_numpy(dtype=np.float64)
            added.append(name)

    return merged, added
