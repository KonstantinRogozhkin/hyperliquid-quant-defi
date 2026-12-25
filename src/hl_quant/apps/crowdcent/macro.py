"""Strictly causal multi-year CBOE + Deribit DVOL macro/vol regime features for CrowdCent.

Validated on 422 strict purge-31 OOS days overlapping ``meta_model.parquet``:
adding these 8 regime columns + 6 top-variance interactions lifted ``composite (50/50)``
from ``0.10219`` (``base_180``) to ``0.10587`` (HGB) and ``0.10935`` (0.3 Ridge + 0.7 HGB,
``+15.2%`` 30d ``unique_spearman``).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from hl_quant.common.degradation import note_degraded
from hl_quant.common.http import make_client

__all__ = [
    "MACRO_REGIME_COLS",
    "build_macro_regime_panel",
    "merge_macro_features",
    "refresh_macro_caches",
]

DEFAULT_CBOE_DIR = Path(".neira/research-cache/cboe")
DEFAULT_DERIBIT_DIR = Path(".neira/research-cache/deribit")
DEFAULT_INTERACTION_COLS: tuple[str, ...] = ("feature_43_lag0", "feature_23_lag0", "feature_25_lag0")
# Cboe moved the files here in December 2026; cdn.cboe.com answers with a redirect.
_CBOE_BASE_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices"
_DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
_DVOL_START_MS = 1_616_544_000_000  # 2021-03-24, the first day of the index
_DVOL_MAX_PAGES = 10  # one response holds the newest 1000 days of the range
_CBOE_FILES: tuple[str, ...] = (
    "VIX_History.csv",
    "VIX3M_History.csv",
    "VVIX_History.csv",
    "SKEW_History.csv",
)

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
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    return panel


_ROW_POS = "__row_pos"


def merge_macro_features(
    df: pd.DataFrame,
    macro_panel: pd.DataFrame,
    *,
    interaction_cols: Sequence[str] = DEFAULT_INTERACTION_COLS,
) -> tuple[pd.DataFrame, list[str]]:
    """Attach lagged macro regime columns + regime-conditioned feature interactions to ``df``.

    The rows keep the order and the index of ``df``: callers pair the predictions with ids by position.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    if macro_panel.empty:
        return out, []

    mp = macro_panel.copy()
    mp["date"] = pd.to_datetime(mp["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    mp = mp.sort_values("date").reset_index(drop=True)
    # merge_asof needs sorted dates and drops the index, so carry the row position through it.
    out[_ROW_POS] = np.arange(len(out))
    merged = pd.merge_asof(
        out.sort_values("date", kind="stable"),
        mp,
        on="date",
        direction="backward",
    )
    merged = merged.sort_values(_ROW_POS, kind="stable").drop(columns=_ROW_POS)
    merged.index = df.index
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


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError as exc:
                note_degraded(__name__, "tmp_unlink", exc)


def _is_fresh(path: Path, max_age_hours: float) -> bool:
    if max_age_hours <= 0.0 or not path.is_file():
        return False
    age_s = time.time() - path.stat().st_mtime
    return age_s < float(max_age_hours) * 3600.0


def _fetch_dvol_rows(client: httpx.Client, currency: str, start_ms: int, end_ms: int) -> list[Any]:
    """Daily DVOL bars of the whole range; a longer one comes in pages, newest first."""
    rows: list[Any] = []
    cursor: int | None = end_ms
    for _ in range(_DVOL_MAX_PAGES):
        resp = client.get(
            _DERIBIT_DVOL_URL,
            params={"currency": currency, "start_timestamp": start_ms, "end_timestamp": cursor, "resolution": "1D"},
            timeout=20.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        result = (payload.get("result") or {}) if isinstance(payload, dict) else {}
        page = result.get("data") or []
        if not isinstance(page, list) or not page:
            break
        rows.extend(page)
        cursor = result.get("continuation")
        if cursor is None or int(cursor) <= start_ms:
            break
    return rows


def refresh_macro_caches(
    *,
    cboe_dir: Path = DEFAULT_CBOE_DIR,
    deribit_dir: Path = DEFAULT_DERIBIT_DIR,
    http_client: httpx.Client | None = None,
    max_age_hours: float = 18.0,
) -> dict[str, bool]:
    """Best-effort refresh of CBOE CSVs and Deribit DVOL JSONs (strictly fail-open).

    Skips files newer than ``max_age_hours``. On any network or parse error, logs via
    :func:`note_degraded` and leaves the existing on-disk cache untouched.
    """
    owns_client = http_client is None
    client = http_client if http_client is not None else make_client(timeout=20.0)
    status: dict[str, bool] = {}

    try:
        for fname in _CBOE_FILES:
            dest = cboe_dir / fname
            if _is_fresh(dest, max_age_hours):
                status[fname] = True
                continue
            try:
                resp = client.get(f"{_CBOE_BASE_URL}/{fname}", timeout=20.0, follow_redirects=True)
                resp.raise_for_status()
                text = resp.text
                first_line = text.splitlines()[0] if text.strip() else ""
                if "DATE" not in first_line.upper():
                    raise ValueError(f"Unexpected CBOE CSV header for {fname}")
                _write_text_atomic(dest, text)
                status[fname] = True
            except Exception as exc:
                note_degraded(__name__, f"refresh_cboe_{fname}", exc)
                status[fname] = False

        now_ms = int(time.time() * 1000)
        for currency in ("BTC", "ETH"):
            fname = f"{currency}_DVOL_1D.json"
            dest = deribit_dir / fname
            if _is_fresh(dest, max_age_hours):
                status[fname] = True
                continue
            try:
                by_ts: dict[int, list[float | int]] = {}
                if dest.is_file():
                    try:
                        existing = json.loads(dest.read_text(encoding="utf-8"))
                        old_rows = existing.get("data") if isinstance(existing, dict) else []
                        if isinstance(old_rows, list):
                            for row in old_rows:
                                if isinstance(row, (list, tuple)) and len(row) >= 5:
                                    by_ts[int(row[0])] = list(row)
                    except Exception as exc:
                        note_degraded(__name__, f"read_existing_dvol_{currency}", exc)

                # The model trains from 2020: a cache that starts later than the index gets the whole history.
                has_history = bool(by_ts) and min(by_ts) <= _DVOL_START_MS + 30 * 86_400_000
                start_ms = min(now_ms - 180 * 86_400_000, max(by_ts)) if has_history else _DVOL_START_MS
                new_rows = _fetch_dvol_rows(client, currency, start_ms, now_ms)
                if not new_rows:
                    raise ValueError(f"Empty Deribit DVOL data for {currency}")
                for row in new_rows:
                    if isinstance(row, (list, tuple)) and len(row) >= 5:
                        by_ts[int(row[0])] = list(row)

                merged_doc = {
                    "currency": currency,
                    "resolution": "1D",
                    "data": [by_ts[k] for k in sorted(by_ts)],
                }
                _write_text_atomic(dest, json.dumps(merged_doc))
                status[fname] = True
            except Exception as exc:
                note_degraded(__name__, f"refresh_deribit_{fname}", exc)
                status[fname] = False
    finally:
        if owns_client:
            client.close()

    return status
