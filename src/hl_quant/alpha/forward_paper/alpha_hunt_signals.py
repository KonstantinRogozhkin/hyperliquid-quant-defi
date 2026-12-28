"""Strictly causal pure-NumPy/Pandas signal adapters for the 4 Alpha Hunt v1 forward-paper tracks.

Delegates to the shared kernels in :mod:`hl_quant.alpha.multi_class_signals` with strict
closed-bar / ``day < as_of_day`` / ``date < as_of_day`` cutoffs and zero ML dependencies.

Return contract matches ``goal100_signals.py`` and ``super_alpha_signals.py``:
- ``None``: required feed/history missing -> skip rebalance.
- ``{}``: valid explicit flat target.
- ``dict[str, float]``: dollar-neutral target weights keyed by ``<COIN>`` or ``xyz:<TICKER>``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from hl_quant.alpha.forward_paper.alpha_hunt_catalog import load_alpha_hunt_catalog
from hl_quant.alpha.forward_paper.goal100_catalog import Goal100Spec
from hl_quant.alpha.forward_paper.goal100_signals import _to_utc_ts
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.alpha.multi_class_signals import (
    CRYPTO_EQUITY_PROXIES,
    compute_c2_inst_vs_upbit_scores,
    compute_c3_btc_resid_mr_scores,
    compute_d2_uw_callimb_fade_position,
    compute_e2_hip3_opt_cp_scores,
    compute_regime_short_scale,
    compute_short_only_weak_alts_weights,
    normalize_dollar_neutral_weights,
)


def _weights_dict(series: pd.Series, *, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in series.items():
        fv = float(v)
        if np.isfinite(fv) and abs(fv) > 1e-8:
            out[f"{prefix}{k}"] = round(fv, 6)
    return out


def _ah1_btc_resid_mr(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_ts: pd.Timestamp) -> dict[str, float] | None:
    df = snapshot.hl_perp_4h
    if df is None or df.empty or not {"bar_utc", "coin", "close"}.issubset(df.columns):
        return None
    sub = df.copy()
    sub["bar_utc"] = pd.to_datetime(sub["bar_utc"], utc=True)
    sub = sub[sub["bar_utc"] < cutoff_ts.floor("4h")]  # closed bars only: the tick runs 50 minutes into the current one
    if sub.empty:
        return None
    close = sub.pivot_table(index="bar_utc", columns="coin", values="close", aggfunc="last").sort_index()
    if "BTC" not in close.columns or len(close) < 24 or close.shape[1] < 4:
        return None
    if "quote_vol" in sub.columns:
        qvol = sub.pivot_table(index="bar_utc", columns="coin", values="quote_vol", aggfunc="sum").reindex_like(close).fillna(0.0)
    elif "volume" in sub.columns:
        qvol = sub.pivot_table(index="bar_utc", columns="coin", values="volume", aggfunc="sum").reindex_like(close).fillna(0.0) * close
    else:
        return None

    p = spec.params
    scores = compute_c3_btc_resid_mr_scores(
        close,
        qvol,
        beta_window_hours=int(p.get("beta_window_bars", 18)),
        rev_window_hours=int(p.get("rev_window_bars", 6)),
        min_daily_vol_usd=float(p.get("min_daily_vol_usd", 1_000_000.0)),
        week_bars=42,
    )
    if scores.empty:
        return None
    w = normalize_dollar_neutral_weights(
        scores.iloc[-1],
        top_k=int(p.get("top_k", 12)),
        max_weight=float(p.get("max_weight", 0.10)),
        target_gross=1.0,
    )
    return _weights_dict(w)


def _ah1_inst_vs_upbit(spec: Goal100Spec, snapshot: MarketSnapshot, cutoff_day: pd.Timestamp) -> dict[str, float] | None:
    df = snapshot.venue_daily
    if df is None or df.empty or not {"day", "venue", "coin", "quote_vol"}.issubset(df.columns):
        return None
    sub = df[["day", "venue", "coin", "quote_vol"]].copy()
    sub["day"] = pd.to_datetime(sub["day"], utc=True).dt.floor("D")
    sub = sub[sub["day"] < cutoff_day]
    if sub.empty:
        return None
    sub["venue"] = sub["venue"].astype(str).str.lower()
    # An exchange without the last closed day would count as zero volume and turn the signs of a third of the book.
    last_day = sub[sub["day"] == cutoff_day - pd.Timedelta(days=1)]
    if not {"coinbase", "kraken", "upbit"} <= set(last_day["venue"]):
        return None
    cb = sub[sub["venue"] == "coinbase"].pivot_table(index="day", columns="coin", values="quote_vol", aggfunc="sum").sort_index()
    kr = sub[sub["venue"] == "kraken"].pivot_table(index="day", columns="coin", values="quote_vol", aggfunc="sum").sort_index()
    up = sub[sub["venue"] == "upbit"].pivot_table(index="day", columns="coin", values="quote_vol", aggfunc="sum").sort_index()
    all_idx = cb.index.union(kr.index).union(up.index)
    all_cols = sorted(set(cb.columns) | set(kr.columns) | set(up.columns))
    if len(all_idx) < 15 or len(all_cols) < 4:
        return None

    p = spec.params
    scores = compute_c2_inst_vs_upbit_scores(
        cb.reindex(index=all_idx, columns=all_cols).fillna(0.0),
        kr.reindex(index=all_idx, columns=all_cols).fillna(0.0),
        up.reindex(index=all_idx, columns=all_cols).fillna(0.0),
        z_window_days=int(p.get("z_window_days", 30)),
    )
    if scores.empty:
        return None
    w = normalize_dollar_neutral_weights(
        scores.iloc[-1],
        max_weight=float(p.get("max_weight", 0.15)),
        target_gross=1.0,
    )
    return _weights_dict(w)


def _ah1_uw_callimb_fade(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    uw_tables: Mapping[str, pd.DataFrame],
    cutoff_day: pd.Timestamp,
) -> dict[str, float] | None:
    ov = uw_tables.get("options_volume")
    if ov is None or ov.empty or not {"date", "ticker", "call_volume", "put_volume"}.issubset(ov.columns):
        return None
    sub = ov[["date", "ticker", "call_volume", "put_volume"]].copy()
    sub["dt"] = pd.to_datetime(sub["date"], utc=True).dt.floor("D")
    sub = sub[(sub["dt"] < cutoff_day) & (sub["ticker"].isin(CRYPTO_EQUITY_PROXIES))]
    if sub.empty:
        return None
    agg = sub.groupby("dt", sort=True)[["call_volume", "put_volume"]].sum()
    if len(agg) < 15:
        return None

    p = spec.params
    pos_s = compute_d2_uw_callimb_fade_position(
        agg["call_volume"],
        agg["put_volume"],
        z_window_days=int(p.get("z_window_days", 30)),
        target_gross=float(p.get("target_gross", 0.50)),
        scale_slope=float(p.get("scale_slope", 0.70)),
        rebalance_days=1,  # the tracker keeps the 48h step
        lag_days=0,  # ``agg`` ends on the last closed day
    )
    pos = float(pos_s.iloc[-1])
    if not np.isfinite(pos) or abs(pos) < 1e-6:
        return {}

    universes, _ = load_alpha_hunt_catalog()
    avail_marks = {**snapshot.hl_all_marks, **snapshot.marks}
    if "BTC" not in avail_marks:
        return None
    alts = [c for c in universes.get("alts_vs_btc", ()) if c in avail_marks]
    if not alts:
        return None
    out: dict[str, float] = {"BTC": round(-pos, 6)}
    per_alt = pos / len(alts)
    for c in alts:
        out[c] = round(per_alt, 6)
    return out


def _ah1_hip3_opt_cp(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    uw_tables: Mapping[str, pd.DataFrame],
    cutoff_day: pd.Timestamp,
) -> dict[str, float] | None:
    ov = uw_tables.get("options_volume")
    if ov is None or ov.empty or not {"date", "ticker", "call_volume", "put_volume"}.issubset(ov.columns):
        return None
    hip3_tickers = {k[4:] for k in snapshot.hip3_marks if k.startswith("xyz:")}
    if len(hip3_tickers) < 4:
        return None
    sub = ov[["date", "ticker", "call_volume", "put_volume"]].copy()
    sub["dt"] = pd.to_datetime(sub["date"], utc=True).dt.floor("D")
    sub = sub[(sub["dt"] < cutoff_day) & (sub["ticker"].isin(hip3_tickers))]
    if sub.empty:
        return None
    cv = sub.pivot_table(index="dt", columns="ticker", values="call_volume", aggfunc="sum").sort_index()
    pv = sub.pivot_table(index="dt", columns="ticker", values="put_volume", aggfunc="sum").reindex_like(cv)
    if len(cv) < 15 or cv.shape[1] < 4:
        return None

    p = spec.params
    scores = compute_e2_hip3_opt_cp_scores(cv, pv, z_window_days=int(p.get("z_window_days", 30)))
    if scores.empty:
        return None
    w = normalize_dollar_neutral_weights(
        scores.iloc[-1],
        top_k=int(p.get("top_k", 10)),
        max_weight=float(p.get("max_weight", 0.12)),
        target_gross=1.0,
    )
    return _weights_dict(w, prefix="xyz:")


def _build_hl_4h_and_funding(
    snapshot: MarketSnapshot,
    cutoff_ts: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series] | None:
    df = snapshot.hl_perp_4h
    if df is None or df.empty or not {"bar_utc", "coin", "close"}.issubset(df.columns):
        return None
    sub = df.copy()
    sub["bar_utc"] = pd.to_datetime(sub["bar_utc"], utc=True)
    sub = sub[sub["bar_utc"] < cutoff_ts.floor("4h")]
    if sub.empty:
        return None
    close = sub.pivot_table(index="bar_utc", columns="coin", values="close", aggfunc="last").sort_index()
    if "BTC" not in close.columns or len(close) < 43 or close.shape[1] < 4:
        return None
    expected_last_bar = cutoff_ts.floor("4h") - pd.Timedelta(hours=4)
    if pd.Timestamp(close.index[-1]) < expected_last_bar:
        return None
    if "quote_vol" in sub.columns:
        qvol = sub.pivot_table(index="bar_utc", columns="coin", values="quote_vol", aggfunc="sum").reindex_like(close).fillna(0.0)
    elif "volume" in sub.columns:
        qvol = sub.pivot_table(index="bar_utc", columns="coin", values="volume", aggfunc="sum").reindex_like(close).fillna(0.0) * close
    else:
        return None
    f_map = {**snapshot.hl_all_funding_hourly, **snapshot.funding_hourly}
    fund_s = pd.Series(f_map, dtype="float64")
    return close, qvol, fund_s


def _ah1_short_only_weak_alts(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    regime_df: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
    cutoff_day: pd.Timestamp,
) -> dict[str, float] | None:
    loaded = _build_hl_4h_and_funding(snapshot, cutoff_ts)
    if loaded is None:
        return None
    close, qvol, fund_s = loaded
    p = spec.params
    gross = compute_regime_short_scale(
        regime_df,
        cutoff_day,
        base_gross=float(p.get("base_gross", 0.80)),
        min_gross=float(p.get("min_gross", 0.50)),
        max_gross=float(p.get("max_gross", 1.00)),
    )
    w = compute_short_only_weak_alts_weights(
        close,
        qvol,
        fund_s,
        min_daily_vol_usd=float(p.get("min_daily_vol_usd", 1_000_000.0)),
        min_funding_hourly=float(p.get("min_funding_hourly", -3e-5)),
        max_24h_pump=float(p.get("max_24h_pump", 0.20)),
        max_vol_quantile=float(p.get("max_vol_quantile", 0.90)),
        top_k=int(p.get("top_k", 15)),
        min_k=int(p.get("min_k", 5)),
        max_weight=float(p.get("max_weight", 0.08)),
        target_gross_short=gross,
    )
    if w.empty:
        return {}
    return _weights_dict(w)


def _ah1_nmr_portable_alpha_hedge(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    cutoff_ts: pd.Timestamp,
) -> dict[str, float] | None:
    nmr_px = float(snapshot.bybit_marks.get("bybit:NMR", 0.0) or 0.0)
    if nmr_px <= 0.0:
        return None
    loaded = _build_hl_4h_and_funding(snapshot, cutoff_ts)
    if loaded is None:
        return None
    close, qvol, fund_s = loaded
    p = spec.params
    bybit_w = float(p.get("bybit_nmr_weight", 0.60))
    hl_w = float(p.get("hl_short_weight", 0.40))
    w_hl = compute_short_only_weak_alts_weights(
        close,
        qvol,
        fund_s,
        min_daily_vol_usd=float(p.get("min_daily_vol_usd", 1_000_000.0)),
        min_funding_hourly=float(p.get("min_funding_hourly", -3e-5)),
        max_24h_pump=float(p.get("max_24h_pump", 0.20)),
        max_vol_quantile=float(p.get("max_vol_quantile", 0.90)),
        top_k=int(p.get("top_k", 15)),
        min_k=int(p.get("min_k", 3)),
        max_weight=float(p.get("max_weight", 0.06)),
        target_gross_short=hl_w,
    )
    out: dict[str, float] = {"bybit:NMR": round(-abs(bybit_w), 6)}
    if not w_hl.empty:
        out.update(_weights_dict(w_hl))
    return out


def compute_alpha_hunt_target_weights(
    spec: Goal100Spec,
    snapshot: MarketSnapshot,
    regime_df: pd.DataFrame,
    uw_tables: Mapping[str, pd.DataFrame],
    *,
    as_of_utc: pd.Timestamp | Any,
) -> dict[str, float] | None:
    """Dispatch an Alpha Hunt v1 forward-paper strategy spec to its strictly causal signal adapter."""
    cutoff_ts = _to_utc_ts(as_of_utc)
    cutoff_day = cutoff_ts.floor("D")
    k = spec.kernel
    if k == "ah1_btc_resid_mr":
        return _ah1_btc_resid_mr(spec, snapshot, cutoff_ts)
    if k == "ah1_inst_vs_upbit":
        return _ah1_inst_vs_upbit(spec, snapshot, cutoff_day)
    if k == "ah1_uw_callimb_fade":
        return _ah1_uw_callimb_fade(spec, snapshot, uw_tables, cutoff_day)
    if k == "ah1_hip3_opt_cp":
        return _ah1_hip3_opt_cp(spec, snapshot, uw_tables, cutoff_day)
    if k == "ah1_short_only_weak_alts":
        return _ah1_short_only_weak_alts(spec, snapshot, regime_df, cutoff_ts, cutoff_day)
    if k == "ah1_nmr_portable_alpha_hedge":
        return _ah1_nmr_portable_alpha_hedge(spec, snapshot, cutoff_ts)
    return None
