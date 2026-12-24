"""Causal multi-week/multi-month empirical study of Hyperliquid hourly ``:00`` funding settlements.

100% read-only research over public Hyperliquid Mainnet ``fundingHistory`` (paginated) and
``candleSnapshot`` bars:
* ``5m`` interval: ~5,000 bars = **17.4 days** (~416 hourly settlements per coin).
* ``15m`` interval: ~5,000 bars = **52.1 days** (~1,250 hourly settlements per coin) across 100+ coins
  (~100,000+ settlement events), specifically designed to test whether ``APR >= +25%`` holds out-of-sample
  across regimes and without single-coin outliers (**Ex-Top1-Coin audit**).

Zero lookahead:
* Signal for settlement hour ``T0`` uses strictly the *prior* settled funding rate ``f(T0 - 1h)``
  (already public 1 hour before ``T0``) plus optional pre-settlement return observed *before* ``T0``
  (strictly restricted to post-``:00`` strategies).
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
from hl_quant.common.env import data_dir as env_data_dir, env_str
from hl_quant.common.num import strict_float

HYPERCORE_INFO_URL = "https://api.hyperliquid.xyz/info"
HOUR_MS = 3_600_000
FIVE_MIN_MS = 300_000
FIFTEEN_MIN_MS = 900_000
DEFAULT_CHECKPOINT_TTL_HOURS = 12.0
DEFAULT_FUNDING_CACHE_FRESH_TTL_MS = 10 * 60 * 1000
_SHARED_FUNDING_CACHE_RETENTION_DAYS = 40  # as ``apps.xsec.market.HISTORY_CACHE_HOURS``


@dataclass(frozen=True, slots=True)
class StrategyBucketStats:
    strategy: str
    bucket: str
    split: str  # "dev" or "holdout"
    events: int
    mean_gross_bps: float
    std_bps: float
    t_stat: float
    win_rate_pct: float
    net_maker_bps: float  # mean_gross_bps - maker_rt_bps (default 3.0 = 2x 1.5 bps maker)
    net_taker_bps: float  # mean_gross_bps - 9.0 (2x 4.5 bps taker)
    sharpe_event: float  # per-event mean / std (net maker)
    top1_coin: str = ""
    ex_top1_gross_bps: float = 0.0
    ex_top1_t_stat: float = 0.0
    # Settlements at the same :00 timestamp across correlated coins are not independent draws:
    # t-stat on per-timestamp cross-sectional means (cluster-robust by settlement hour).
    t_stat_clustered: float = 0.0
    net_t_stat: float = 0.0
    net_t_stat_clustered: float = 0.0
    clusters: int = 0
    maker_rt_bps: float = 3.0
    # Net after a stressed passive-execution cost (live alt fills measured ~5 bps one-way).
    net_maker_stress_bps: float = 0.0
    stress_rt_bps: float = 10.0
    fdr_pass: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _f(v: object, default: float = 0.0) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _index_funding_by_hour(funding_history: list[dict[str, Any]]) -> dict[int, float]:
    fund_by_hour: dict[int, float] = {}
    for item in funding_history:
        t = int(item.get("time", 0))
        rate = _f(item.get("fundingRate"))
        if t > 0:
            h_ts = int(round(t / HOUR_MS) * HOUR_MS)
            fund_by_hour[h_ts] = rate
    return fund_by_hour


def build_coin_settlement_events(
    coin: str,
    candles_5m: list[dict[str, Any]],
    funding_history: list[dict[str, Any]],
    *,
    day_vol_usd: float = 0.0,
    oi_usd: float = 0.0,
    now_ms: int | None = None,
) -> pd.DataFrame:
    """Align 5-minute OHLC bars with causal prior-hour funding ``f(T0 - 1h)`` and settled ``f(T0)``."""
    if not candles_5m or not funding_history:
        return pd.DataFrame()

    bars: dict[int, tuple[float, float]] = {}
    ntl_by_ts: list[tuple[int, float]] = []
    for c in candles_5m:
        close_ms = int(_f(c.get("T"), 0))
        if now_ms is not None and close_ms > int(now_ms):
            continue
        t = int(c.get("t", 0))
        o, cl = _f(c.get("o")), _f(c.get("c"))
        if t > 0 and o > 0 and cl > 0:
            bars[t] = (o, cl)
            v = _f(c.get("v"))
            if v > 0:
                ntl_by_ts.append((t, v * cl))

    ntl_by_ts.sort(key=lambda x: x[0])
    vol_ts = np.array([x[0] for x in ntl_by_ts], dtype=np.int64) if ntl_by_ts else np.empty(0, dtype=np.int64)
    vol_cs = np.concatenate([[0.0], np.cumsum([x[1] for x in ntl_by_ts])]) if ntl_by_ts else np.zeros(1)

    fund_by_hour = _index_funding_by_hour(funding_history)
    rows: list[dict[str, Any]] = []
    for t0 in sorted(bars.keys()):
        if t0 % HOUR_MS != 0:
            continue
        prev_rate = fund_by_hour.get(t0 - HOUR_MS)
        curr_rate = fund_by_hour.get(t0)
        if prev_rate is None or abs(prev_rate) < 1e-9 or curr_rate is None:
            continue

        b_m15 = bars.get(t0 - 3 * FIVE_MIN_MS)
        b_m5 = bars.get(t0 - FIVE_MIN_MS)
        b_0 = bars.get(t0)
        b_p10 = bars.get(t0 + 2 * FIVE_MIN_MS)
        if not (b_m15 and b_m5 and b_0 and b_p10):
            continue

        p_m15, p_m5, p_0, p_p5, p_p15 = b_m15[0], b_m5[0], b_0[0], b_0[1], b_p10[1]
        if not all(math.isfinite(px) and px > 0 for px in (p_m15, p_m5, p_0, p_p5, p_p15)):
            continue
        recv_sgn = -1.0 if prev_rate > 0 else 1.0
        fade_sgn = -recv_sgn

        pre_5m_recv = recv_sgn * (p_0 - p_m5) / p_m5 * 1e4
        pre_15m_recv = recv_sgn * (p_0 - p_m15) / p_m15 * 1e4
        post_5m_fade = fade_sgn * (p_p5 - p_0) / p_0 * 1e4
        post_15m_fade = fade_sgn * (p_p15 - p_0) / p_0 * 1e4

        actual_fund_bps = curr_rate * 1e4
        payout_bps = (-recv_sgn) * actual_fund_bps
        naive_harvest_5m = recv_sgn * (p_p5 - p_m5) / p_m5 * 1e4 + payout_bps

        # Causally reject only pre-entry broken-feed >90% corrupt glitches; never filter on post-entry future returns.
        if max(abs(pre_5m_recv), abs(pre_15m_recv)) > 9000.0:
            continue

        causal_vol = day_vol_usd
        if len(vol_ts) > 0:
            hi = int(np.searchsorted(vol_ts, t0, side="left"))
            lo = int(np.searchsorted(vol_ts, t0 - 24 * HOUR_MS, side="left"))
            if hi > lo:
                causal_vol = float(vol_cs[hi] - vol_cs[lo])

        rows.append(
            {
                "coin": coin,
                "t0_ms": t0,
                "prev_funding_bps": prev_rate * 1e4,
                "prev_apr_pct": prev_rate * 24.0 * 365.0 * 100.0,
                "curr_funding_bps": actual_fund_bps,
                "day_vol_usd": causal_vol,
                "oi_usd": oi_usd,
                "pre_crowding_5m": pre_5m_recv,
                "pre_crowding_15m": pre_15m_recv,
                "post_unwind_fade_5m": post_5m_fade,
                "post_unwind_fade_15m": post_15m_fade,
                "naive_harvest_5m": naive_harvest_5m,
            }
        )
    return pd.DataFrame(rows)


def build_coin_settlement_events_15m(
    coin: str,
    candles_15m: list[dict[str, Any]],
    funding_history: list[dict[str, Any]],
    *,
    day_vol_usd: float = 0.0,
    oi_usd: float = 0.0,
    now_ms: int | None = None,
) -> pd.DataFrame:
    """Align 15-minute OHLC bars (~52.1 days) with causal prior-hour funding ``f(T0 - 1h)``."""
    if not candles_15m or not funding_history:
        return pd.DataFrame()

    bars: dict[int, tuple[float, float]] = {}
    ntl_by_ts: list[tuple[int, float]] = []
    for c in candles_15m:
        close_ms = int(_f(c.get("T"), 0))
        if now_ms is not None and close_ms > int(now_ms):
            continue
        t = int(c.get("t", 0))
        o, cl = _f(c.get("o")), _f(c.get("c"))
        if t > 0 and o > 0 and cl > 0:
            bars[t] = (o, cl)
            v = _f(c.get("v"))
            if v > 0:
                ntl_by_ts.append((t, v * cl))

    ntl_by_ts.sort(key=lambda x: x[0])
    vol_ts = np.array([x[0] for x in ntl_by_ts], dtype=np.int64) if ntl_by_ts else np.empty(0, dtype=np.int64)
    vol_cs = np.concatenate([[0.0], np.cumsum([x[1] for x in ntl_by_ts])]) if ntl_by_ts else np.zeros(1)

    fund_by_hour = _index_funding_by_hour(funding_history)
    rows: list[dict[str, Any]] = []
    for t0 in sorted(bars.keys()):
        if t0 % HOUR_MS != 0:
            continue
        prev_rate = fund_by_hour.get(t0 - HOUR_MS)
        curr_rate = fund_by_hour.get(t0)
        if prev_rate is None or abs(prev_rate) < 1e-9 or curr_rate is None:
            continue

        b_m15 = bars.get(t0 - FIFTEEN_MIN_MS)
        b_0 = bars.get(t0)  # [T0, T0+15m)
        b_p15 = bars.get(t0 + FIFTEEN_MIN_MS)  # [T0+15m, T0+30m)
        if not (b_m15 and b_0 and b_p15):
            continue

        p_m15, p_0, p_p15, p_p30 = b_m15[0], b_0[0], b_0[1], b_p15[1]
        if not all(math.isfinite(px) and px > 0 for px in (p_m15, p_0, p_p15, p_p30)):
            continue
        recv_sgn = -1.0 if prev_rate > 0 else 1.0
        fade_sgn = -recv_sgn

        pre_15m_recv = recv_sgn * (p_0 - p_m15) / p_m15 * 1e4
        post_15m_fade = fade_sgn * (p_p15 - p_0) / p_0 * 1e4
        post_30m_fade = fade_sgn * (p_p30 - p_0) / p_0 * 1e4

        actual_fund_bps = curr_rate * 1e4
        payout_bps = (-recv_sgn) * actual_fund_bps
        naive_harvest_15m = recv_sgn * (p_p15 - p_m15) / p_m15 * 1e4 + payout_bps

        # Causally reject only pre-entry broken-feed >90% corrupt glitches; never filter on post-entry future returns.
        if abs(pre_15m_recv) > 9000.0:
            continue

        causal_vol = day_vol_usd
        if len(vol_ts) > 0:
            hi = int(np.searchsorted(vol_ts, t0, side="left"))
            lo = int(np.searchsorted(vol_ts, t0 - 24 * HOUR_MS, side="left"))
            if hi > lo:
                causal_vol = float(vol_cs[hi] - vol_cs[lo])

        rows.append(
            {
                "coin": coin,
                "t0_ms": t0,
                "prev_funding_bps": prev_rate * 1e4,
                "prev_apr_pct": prev_rate * 24.0 * 365.0 * 100.0,
                "curr_funding_bps": actual_fund_bps,
                "day_vol_usd": causal_vol,
                "oi_usd": oi_usd,
                "pre_crowding_15m": pre_15m_recv,
                "post_unwind_fade_15m": post_15m_fade,
                "post_unwind_fade_30m": post_30m_fade,
                "naive_harvest_15m": naive_harvest_15m,
            }
        )
    return pd.DataFrame(rows)


def one_sided_p_value(t_stat: float, df: float | None = None) -> float:
    """One-sided p-value for ``H1: mean > 0``: Student-t with ``df`` degrees of freedom when given
    (small samples / few clusters), normal approximation otherwise. NaN/inf-safe."""
    if not math.isfinite(t_stat):
        return 1.0 if t_stat != math.inf else 0.0
    if df is not None and math.isfinite(df) and df >= 1:
        try:
            from scipy.stats import t as student_t  # scipy ships with scikit-learn

            return float(student_t.sf(t_stat, df))
        except ImportError:  # pragma: no cover - fall back to the normal tail
            pass
    return 0.5 * math.erfc(t_stat / math.sqrt(2.0))


def _opt_finite_float(v: object) -> float | None:
    if v is None or bool(pd.isna(v)):
        return None
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def conservative_holdout_p_value(row: Any) -> float:
    """Larger of the naive (df = events - 1) and clustered (df = clusters - 1) Student-t p-values.

    Tests H0: net_maker_mean <= 0 via ``net_t_stat`` / ``net_t_stat_clustered`` when present,
    falling back to ``t_stat`` / ``t_stat_clustered`` only for legacy rows where the net key is absent.
    """
    if "net_t_stat" in row:
        t_naive_opt = _opt_finite_float(row.get("net_t_stat"))
        t_naive = t_naive_opt if t_naive_opt is not None else -math.inf
    else:
        t_naive_opt = _opt_finite_float(row.get("t_stat"))
        t_naive = t_naive_opt if t_naive_opt is not None else -math.inf

    if "net_t_stat_clustered" in row:
        t_cl_opt = _opt_finite_float(row.get("net_t_stat_clustered"))
        t_cl = t_cl_opt if t_cl_opt is not None else -math.inf
    elif "t_stat_clustered" in row:
        t_cl_opt = _opt_finite_float(row.get("t_stat_clustered"))
        t_cl = t_cl_opt if t_cl_opt is not None else -math.inf
    else:
        t_cl = t_naive

    events = _f(row.get("events"), 0.0)
    clusters = _f(row.get("clusters"), 0.0)
    if "clusters" in row and row.get("clusters") is not None and not pd.isna(row.get("clusters")) and clusters < 2:
        t_cl = -math.inf
    p_naive = one_sided_p_value(t_naive, events - 1 if events >= 2 else None)
    p_cl = one_sided_p_value(
        t_cl,
        clusters - 1 if clusters >= 2 else (events - 1 if events >= 2 else None),
    )
    return max(p_naive, p_cl)


def benjamini_hochberg(p_values: list[float], q: float = 0.10) -> list[bool]:
    """Benjamini–Hochberg FDR control: which of ``p_values`` are discoveries at level ``q``."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    k_max = 0
    for rank, i in enumerate(order, start=1):
        if p_values[i] <= rank / m * q:
            k_max = rank
    passed = [False] * m
    for rank, i in enumerate(order, start=1):
        if rank <= k_max:
            passed[i] = True
    return passed


SETTLEMENT_FDR_Q = 0.10


def _clustered_t_stat(sub: pd.DataFrame, strat: str, *, cost_bps: float = 0.0) -> tuple[float, int]:
    """Cluster-robust t-stat of pooled ``mean - cost_bps`` clustered by settlement timestamp ``t0_ms``."""
    if "t0_ms" not in sub.columns or sub.empty:
        return 0.0, 0
    valid = sub[["t0_ms", strat]].dropna()
    if valid.empty:
        return 0.0, 0
    n_obs = len(valid)
    pooled_mean = float(valid[strat].mean())
    resid_sums = valid.assign(_r=valid[strat].astype(np.float64) - pooled_mean).groupby("t0_ms")["_r"].sum().to_numpy(dtype=np.float64)
    g_clusters = len(resid_sums)
    if g_clusters < 2 or n_obs < 2:
        return 0.0, g_clusters
    var_mean = (g_clusters / (g_clusters - 1.0)) * float(np.sum(resid_sums * resid_sums)) / float(n_obs * n_obs)
    se_mean = math.sqrt(max(0.0, var_mean))
    return ((float(pooled_mean - cost_bps) / se_mean) if se_mean > 1e-9 else 0.0), g_clusters


MIN_COLLECTION_RATIO = 0.8


def evaluate_settlement_strategies(
    events_df: pd.DataFrame,
    *,
    dev_fraction: float = 0.65,
    maker_rt_bps: float = 3.0,
    taker_rt_bps: float = 9.0,
    stress_rt_bps: float = 10.0,
) -> pd.DataFrame:
    """Evaluate event strategies across Dev / Holdout splits, funding buckets, and Ex-Top1-Coin."""
    if events_df.empty:
        return pd.DataFrame()
    df = events_df.sort_values("t0_ms").reset_index(drop=True)
    unique_hours = np.sort(df["t0_ms"].unique())
    if len(unique_hours) < 10:
        cutoff_ms = int(unique_hours[len(unique_hours) // 2])
    else:
        cutoff_ms = int(unique_hours[int(len(unique_hours) * dev_fraction)])

    df = df.assign(split=np.where(df["t0_ms"] < cutoff_ms, "dev", "holdout"))

    is_5m = "post_unwind_fade_5m" in df.columns
    if is_5m:
        all_strats: tuple[str, ...] = (
            "pre_crowding_5m",
            "pre_crowding_15m",
            "post_unwind_fade_5m",
            "post_unwind_fade_15m",
            "naive_harvest_5m",
        )
        post_only_strats: tuple[str, ...] = ("post_unwind_fade_5m", "post_unwind_fade_15m")
        pre_col = "pre_crowding_5m"
        pre_label = "APR<=-50% + pre5m>0"
    else:
        all_strats = (
            "pre_crowding_15m",
            "post_unwind_fade_15m",
            "post_unwind_fade_30m",
            "naive_harvest_15m",
        )
        post_only_strats = ("post_unwind_fade_15m", "post_unwind_fade_30m")
        pre_col = "pre_crowding_15m"
        pre_label = "APR<=-50% + pre15m>0"

    buckets: list[tuple[str, pd.Series, tuple[str, ...]]] = [
        ("|APR|>=25% (all)", df["prev_apr_pct"].abs() >= 25.0, all_strats),
        ("|APR|>=50% (all)", df["prev_apr_pct"].abs() >= 50.0, all_strats),
        ("APR<=-25% (neg)", df["prev_apr_pct"] <= -25.0, all_strats),
        ("APR>=+25% (pos)", df["prev_apr_pct"] >= 25.0, all_strats),
        ("APR>=+50% (pos)", df["prev_apr_pct"] >= 50.0, all_strats),
        (pre_label, (df["prev_apr_pct"] <= -50.0) & (df[pre_col] > 0.0), post_only_strats),
    ]

    out_rows: list[dict[str, Any]] = []
    for b_name, mask, allowed_strats in buckets:
        sub_b = df[mask]
        if sub_b.empty:
            continue
        for split in ("dev", "holdout"):
            sub = sub_b[sub_b["split"] == split]
            if len(sub) < 5:
                continue
            for strat in allowed_strats:
                vals = sub[strat].to_numpy(dtype=np.float64)
                n = len(vals)
                mu = float(np.mean(vals))
                sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
                t_stat = (mu / (sd / math.sqrt(n))) if sd > 1e-9 else 0.0
                net_m = mu - maker_rt_bps
                net_t = mu - taker_rt_bps
                net_t_stat = (net_m / (sd / math.sqrt(n))) if sd > 1e-9 else 0.0
                win_pct = float(np.mean(vals > 0.0) * 100.0)
                sh_ev = (net_m / sd) if sd > 1e-9 else 0.0
                t_cl, n_cl = _clustered_t_stat(sub, strat, cost_bps=0.0)
                net_t_cl, _ = _clustered_t_stat(sub, strat, cost_bps=maker_rt_bps)

                # Ex-Top1-Coin robustness audit (drops largest positive contributor to test gain concentration)
                top1_coin = ""
                ex_mu = mu
                ex_t = t_stat
                if "coin" in sub.columns and sub["coin"].nunique() >= 2:
                    coin_contrib = sub.groupby("coin")[strat].sum()
                    top1_coin = str(coin_contrib.idxmax())
                    ex_vals = sub[sub["coin"] != top1_coin][strat].to_numpy(dtype=np.float64)
                    if len(ex_vals) >= 2:
                        ex_mu = float(np.mean(ex_vals))
                        ex_sd = float(np.std(ex_vals, ddof=1))
                        ex_t = (ex_mu / (ex_sd / math.sqrt(len(ex_vals)))) if ex_sd > 1e-9 else 0.0
                    elif len(ex_vals) == 1:
                        ex_mu = float(ex_vals[0])
                        ex_t = 0.0

                out_rows.append(
                    StrategyBucketStats(
                        strategy=strat,
                        bucket=b_name,
                        split=split,
                        events=n,
                        mean_gross_bps=round(mu, 3),
                        std_bps=round(sd, 3),
                        t_stat=round(t_stat, 2),
                        win_rate_pct=round(win_pct, 1),
                        net_maker_bps=round(net_m, 3),
                        net_taker_bps=round(net_t, 3),
                        sharpe_event=round(sh_ev, 3),
                        top1_coin=top1_coin,
                        ex_top1_gross_bps=round(ex_mu, 3),
                        ex_top1_t_stat=round(ex_t, 2),
                        t_stat_clustered=round(t_cl, 2),
                        net_t_stat=round(net_t_stat, 2),
                        net_t_stat_clustered=round(net_t_cl, 2),
                        clusters=n_cl,
                        maker_rt_bps=float(maker_rt_bps),
                        net_maker_stress_bps=round(mu - stress_rt_bps, 3),
                        stress_rt_bps=float(stress_rt_bps),
                    ).to_dict()
                )
    holdout_idxs = [i for i, r in enumerate(out_rows) if r["split"] == "holdout"]
    if holdout_idxs:
        bh_flags = benjamini_hochberg(
            [conservative_holdout_p_value(out_rows[i]) for i in holdout_idxs],
            SETTLEMENT_FDR_Q,
        )
        for idx, passed in zip(holdout_idxs, bh_flags, strict=False):
            out_rows[idx]["fdr_pass"] = bool(passed)
    return pd.DataFrame(out_rows)


# --------------------------------------------------------------------------- Checkpointing & Shared Funding Cache


def _safe_cache_coin_name(coin: str) -> str:
    return "".join(ch for ch in str(coin) if ch.isalnum() or ch in ("_", "-")) or "coin"


def _int_safe(v: object, default: int = 0) -> int:
    try:
        return int(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _study_window_bucket(bar_interval: str, lookback_days: int, now_ms: int, ttl_hours: float) -> str:
    ttl_ms = max(HOUR_MS, int(max(1.0, float(ttl_hours)) * HOUR_MS))
    bucket_idx = int(max(0, int(now_ms)) // ttl_ms)
    return f"{bar_interval}:{int(lookback_days)}d:{bucket_idx}"


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON via a PID+TID-scoped temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        tmp.replace(target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _resolve_default_output_dir(output_dir: Path | str | None) -> Path | None:
    """Resolve optional checkpoint directory without affecting isolated library/test calls."""
    if output_dir is not None:
        return Path(output_dir)
    if env_dir := env_str("HL_SETTLEMENT_CHECKPOINT_DIR"):
        return Path(env_dir)
    if sys.argv and Path(sys.argv[0]).name == "run_hl_funding_settlement_study.py":
        argv = sys.argv[1:]
        for idx, arg in enumerate(argv):
            if arg == "--output-dir" and idx + 1 < len(argv) and argv[idx + 1].strip():
                return Path(argv[idx + 1].strip())
            if arg.startswith("--output-dir="):
                val = arg.split("=", 1)[1].strip()
                if val:
                    return Path(val)
        if hl_data := env_data_dir():
            return Path(hl_data) / "paper" / "hl_funding_settlement_study"
    return None


def _is_entry_fresh(entry: Any, *, now_ms: int, ttl_ms: int) -> bool:
    if not isinstance(entry, dict):
        return False
    saved_at = _int_safe(entry.get("saved_at_ms"), -1)
    if saved_at <= 0 or saved_at > now_ms:
        return False
    if (now_ms - saved_at) > ttl_ms:
        return False
    events = entry.get("events")
    return isinstance(events, list) and len(events) > 0


def _load_settlement_checkpoint(
    checkpoint_path: Path,
    *,
    now_ms: int,
    ttl_ms: int,
) -> dict[str, dict[str, Any]]:
    """Load non-expired checkpoint entries keyed by ``<study_window_bucket>|<coin>``."""
    if not checkpoint_path.is_file():
        return {}
    try:
        raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    raw_entries = raw.get("entries")
    if not isinstance(raw_entries, dict):
        return {}
    fresh: dict[str, dict[str, Any]] = {}
    for key, entry in raw_entries.items():
        if isinstance(key, str) and _is_entry_fresh(entry, now_ms=now_ms, ttl_ms=ttl_ms):
            fresh[key] = entry
    return fresh


def _lookup_checkpoint_events(
    entries: dict[str, dict[str, Any]],
    *,
    study_window_bucket: str,
    bar_interval: str,
    lookback_days: int,
    coin: str,
    now_ms: int,
    ttl_ms: int,
) -> list[dict[str, Any]] | None:
    exact_key = f"{study_window_bucket}|{coin}"
    exact = entries.get(exact_key)
    if _is_entry_fresh(exact, now_ms=now_ms, ttl_ms=ttl_ms):
        assert isinstance(exact, dict)
        return list(exact["events"])
    # Also resume cleanly if a crash crossed an arbitrary epoch-bucket boundary within TTL.
    best_saved = -1
    best_events: list[dict[str, Any]] | None = None
    for entry in entries.values():
        if not _is_entry_fresh(entry, now_ms=now_ms, ttl_ms=ttl_ms):
            continue
        if (
            str(entry.get("coin") or "") == coin
            and str(entry.get("bar_interval") or "") == bar_interval
            and _int_safe(entry.get("lookback_days"), -1) == int(lookback_days)
        ):
            saved = _int_safe(entry.get("saved_at_ms"), -1)
            if saved > best_saved:
                best_saved = saved
                best_events = list(entry["events"])
    return best_events


def prune_stale_checkpoints(
    checkpoint_path: Path | str,
    *,
    now_ms: int | None = None,
    ttl_hours: float = DEFAULT_CHECKPOINT_TTL_HOURS,
    keep_bucket: str | None = None,
) -> int:
    """Remove expired (or superseded) entries from ``checkpoint.json``; unlink file if empty.

    Returns the number of stale entries removed.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        return 0
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    ttl_ms = max(HOUR_MS, int(max(1.0, float(ttl_hours)) * HOUR_MS))
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        return 0
    if not isinstance(raw, dict) or not isinstance(raw.get("entries"), dict):
        return 0

    raw_entries: dict[str, Any] = raw["entries"]
    kept: dict[str, dict[str, Any]] = {}
    removed = 0
    for key, entry in raw_entries.items():
        if not isinstance(key, str) or not _is_entry_fresh(entry, now_ms=ts_ms, ttl_ms=ttl_ms):
            removed += 1
            continue
        if keep_bucket is not None and str(entry.get("study_window_bucket") or "") != keep_bucket:
            removed += 1
            continue
        kept[key] = entry

    if not kept:
        try:
            path.unlink()
        except OSError:
            pass
        return removed

    if removed > 0:
        updated = {
            "version": 1,
            "study_window_bucket": keep_bucket or raw.get("study_window_bucket", ""),
            "updated_at_ms": ts_ms,
            "entries": kept,
        }
        _atomic_write_json(path, updated)
    return removed


def _load_shared_funding_cache(
    cache_dir: Path,
    coin: str,
    *,
    keep_min_ms: int,
) -> tuple[dict[int, dict[str, Any]], int, int]:
    """Read shared ``xsec_funding_cache/<coin>.json`` (compatible with ``hl_xsec_alpha_paper``)."""
    cache_path = cache_dir / f"{_safe_cache_coin_name(coin)}.json"
    if not cache_path.is_file():
        return {}, 0, 0
    by_ts: dict[int, dict[str, Any]] = {}
    fetched_start_ms = 0
    fetched_end_ms = 0
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            rows = raw.get("rows")
            fetched_start_ms = _int_safe(raw.get("fetched_start_ms"), 0)
            fetched_end_ms = _int_safe(raw.get("fetched_end_ms"), 0)
        elif isinstance(raw, list):
            rows = raw
        else:
            rows = None
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    ts = _int_safe(row.get("time"), 0)
                    if ts >= keep_min_ms and ts > 0:
                        by_ts[ts] = row
    except Exception:
        return {}, 0, 0
    return by_ts, fetched_start_ms, fetched_end_ms


def _save_shared_funding_cache(
    cache_dir: Path,
    coin: str,
    *,
    by_ts: dict[int, dict[str, Any]],
    fetched_start_ms: int,
    fetched_end_ms: int,
    now_ms: int,
) -> None:
    """Write back 40d funding history window to shared ``xsec_funding_cache/<coin>.json``."""
    retention_floor = max(0, int(now_ms) - _SHARED_FUNDING_CACHE_RETENTION_DAYS * 24 * HOUR_MS)
    rows = [by_ts[t] for t in sorted(by_ts.keys()) if t >= retention_floor]
    if not rows:
        return
    cache_path = cache_dir / f"{_safe_cache_coin_name(coin)}.json"
    payload = {
        "fetched_start_ms": int(max(retention_floor, fetched_start_ms)),
        "fetched_end_ms": int(fetched_end_ms),
        "rows": rows,
    }
    try:
        _atomic_write_json(cache_path, payload)
    except Exception:
        pass


# --------------------------------------------------------------------------- Live Mainnet Collector


async def fetch_settlement_dataset(
    *,
    bar_interval: str = "5m",
    max_coins: int = 45,
    min_oi_usd: float = 2_000_000.0,
    min_vol_usd: float = 500_000.0,
    lookback_days: int | None = None,
    info_url: str = HYPERCORE_INFO_URL,
    weight_budget_per_min: float = 900.0,
    output_dir: Path | str | None = None,
    checkpoint_ttl_hours: float = DEFAULT_CHECKPOINT_TTL_HOURS,
    funding_cache_dir: Path | str | None = None,
    funding_cache_fresh_ttl_ms: int = DEFAULT_FUNDING_CACHE_FRESH_TTL_MS,
    now_ms: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Concurrently collect 5m (~17.4d) or 15m (~52.1d) candles + paginated ``fundingHistory``.

    When ``output_dir`` is provided (or resolved via ``HL_SETTLEMENT_CHECKPOINT_DIR`` / CLI
    ``--output-dir``), persists completed per-coin settlement events atomically to
    ``<output_dir>/checkpoint.json`` keyed by ``(study_window_bucket, coin)`` with a 12h TTL
    so mid-study worker restarts resume seamlessly with zero redundant HTTP calls for completed
    coins, and reuses the shared ``xsec_funding_cache`` to avoid redundant ``fundingHistory`` weight.
    """
    iv = bar_interval if bar_interval in ("5m", "15m") else "5m"
    days = lookback_days if lookback_days is not None else (55 if iv == "15m" else 18)
    ts_now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    start_ms = ts_now_ms - days * 24 * HOUR_MS

    eff_output_dir = _resolve_default_output_dir(output_dir)
    ckpt_path = (eff_output_dir / "checkpoint.json") if eff_output_dir is not None else None
    ttl_ms = max(HOUR_MS, int(max(1.0, float(checkpoint_ttl_hours)) * HOUR_MS))
    window_bucket = _study_window_bucket(iv, days, ts_now_ms, checkpoint_ttl_hours)

    eff_funding_cache_dir: Path | None = (
        Path(funding_cache_dir)
        if funding_cache_dir is not None
        else ((eff_output_dir.parent / "xsec_funding_cache") if eff_output_dir is not None else None)
    )

    ckpt_entries: dict[str, dict[str, Any]] = (
        _load_settlement_checkpoint(ckpt_path, now_ms=ts_now_ms, ttl_ms=ttl_ms)
        if ckpt_path is not None
        else {}
    )
    ckpt_lock = asyncio.Lock()
    resumed_from_checkpoint = 0
    funding_cache_hits = 0

    async with httpx.AsyncClient(timeout=25.0) as client:
        r = await client.post(info_url, json={"type": "metaAndAssetCtxs"})
        r.raise_for_status()
        p_meta, p_ctxs = r.json()
        candidates: list[dict[str, Any]] = []
        for u, ctx in zip(p_meta.get("universe") or [], p_ctxs or [], strict=False):
            if u.get("isDelisted"):
                continue
            coin = str(u.get("name") or "").strip()
            mark = _f(ctx.get("markPx"))
            oi = _f(ctx.get("openInterest")) * mark
            vol = _f(ctx.get("dayNtlVlm"))
            fund = _f(ctx.get("funding"))
            if coin and mark > 0 and oi >= min_oi_usd and vol >= min_vol_usd:
                candidates.append({"coin": coin, "oi_usd": oi, "vol_usd": vol, "abs_fund": abs(fund)})

        # Rank strictly by liquidity (OI, then 24h volume) — never pre-select by current
        # end-of-window funding magnitude, which introduces lookahead selection bias.
        selected = sorted(candidates, key=lambda x: (-x["oi_usd"], -x["vol_usd"], x["coin"]))[:max_coins]

        # Hyperliquid info rate limit is ~1,200 weight/min per IP: candleSnapshot / fundingHistory
        # cost 20 each PLUS +1 per 60 candles / +1 per 20 funding rows returned (a 5,000-bar
        # snapshot is ~103 weight). Pace on a shared weight budget (headroom left for the other
        # worker jobs on the same IP) so the whole universe collects without HTTP 429.
        sem = asyncio.Semaphore(2)
        rate_lock = asyncio.Lock()
        next_allowed_at = 0.0
        weight_per_s = max(1.0, float(weight_budget_per_min) / 60.0)
        base_weight = 20.0

        async def _charge(weight: float) -> float:
            """Reserve ``weight`` on the shared budget; return seconds to wait before sending."""
            nonlocal next_allowed_at
            async with rate_lock:
                now_mono = time.monotonic()
                start = max(now_mono, next_allowed_at)
                next_allowed_at = start + weight / weight_per_s
                return max(0.0, start - now_mono)

        async def _wait_pacing_slot() -> None:
            wait_s = await _charge(base_weight)
            if wait_s > 0:
                await asyncio.sleep(wait_s)

        async def _push_cooldown(delay_s: float) -> None:
            nonlocal next_allowed_at
            async with rate_lock:
                next_allowed_at = max(next_allowed_at, time.monotonic() + delay_s)

        async def _post_with_retry(payload: dict[str, Any], *, max_attempts: int = 6, items_per_weight: int = 20) -> Any:
            for attempt in range(max_attempts):
                await _wait_pacing_slot()
                try:
                    r_p = await client.post(info_url, json=payload)
                except httpx.HTTPError:
                    delay = min(15.0, 1.5 * (2**attempt))
                    await _push_cooldown(delay)
                    await asyncio.sleep(delay)
                    continue
                if r_p.status_code == 200:
                    body = r_p.json() or []
                    if isinstance(body, list) and items_per_weight > 0:
                        extra = len(body) // items_per_weight
                        if extra > 0:
                            await _charge(float(extra))
                    return body
                if r_p.status_code in (429, 500, 502, 503, 504):
                    retry_after = _f(r_p.headers.get("Retry-After"), 0.0)
                    delay = max(retry_after, min(20.0, 1.5 * (2**attempt)))
                    await _push_cooldown(delay)
                    await asyncio.sleep(delay)
                    continue
                return None
            return None

        async def _fetch_funding_range(coin: str, range_start: int, range_end: int) -> list[dict[str, Any]] | None:
            all_rows: list[dict[str, Any]] = []
            cursor = int(range_start)
            end_i = int(range_end)
            for _ in range(5):  # up to 2,500 hours (~104 days)
                if cursor >= end_i:
                    break
                page = await _post_with_retry(
                    {"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": end_i}
                )
                if page is None:
                    return None
                if not page:
                    break
                all_rows.extend(page)
                if len(page) < 480:
                    break
                last_t = int(page[-1].get("time", 0))
                if last_t <= cursor:
                    break
                cursor = last_t + 1
            return all_rows

        async def _fetch_paginated_funding(coin: str, c_start: int) -> list[dict[str, Any]] | None:
            nonlocal funding_cache_hits
            if eff_funding_cache_dir is None:
                return await _fetch_funding_range(coin, c_start, ts_now_ms)

            cached_by_ts, prev_start_ms, prev_end_ms = _load_shared_funding_cache(
                eff_funding_cache_dir,
                coin,
                keep_min_ms=0,
            )
            if cached_by_ts:
                min_cached = min(cached_by_ts.keys())
                max_cached = max(cached_by_ts.keys())
                covers_start = (
                    min_cached <= c_start + 6 * HOUR_MS
                    or (prev_start_ms > 0 and prev_start_ms <= c_start)
                )
                fresh_ref = max(max_cached, prev_end_ms)
                covers_end = (
                    int(funding_cache_fresh_ttl_ms) > 0
                    and fresh_ref >= ts_now_ms - int(funding_cache_fresh_ttl_ms)
                )
                if covers_start and covers_end:
                    funding_cache_hits += 1
                    return [cached_by_ts[t] for t in sorted(cached_by_ts.keys()) if c_start <= t <= ts_now_ms]

                # Partial reuse: fetch only missing older prefix and/or stale tail.
                fetched_any = False
                if not covers_start and min_cached > c_start:
                    prefix_rows = await _fetch_funding_range(coin, c_start, min_cached - 1)
                    if prefix_rows is None:
                        return None
                    fetched_any = True
                    for row in prefix_rows:
                        if isinstance(row, dict):
                            ts_r = _int_safe(row.get("time"), 0)
                            if ts_r > 0:
                                cached_by_ts[ts_r] = row
                if not covers_end:
                    tail_start = max(c_start, max_cached - 2 * HOUR_MS)
                    tail_rows = await _fetch_funding_range(coin, tail_start, ts_now_ms)
                    if tail_rows is None:
                        return None
                    fetched_any = True
                    for row in tail_rows:
                        if isinstance(row, dict):
                            ts_r = _int_safe(row.get("time"), 0)
                            if ts_r > 0:
                                cached_by_ts[ts_r] = row
                if fetched_any and cached_by_ts:
                    _save_shared_funding_cache(
                        eff_funding_cache_dir,
                        coin,
                        by_ts=cached_by_ts,
                        fetched_start_ms=min(prev_start_ms, c_start) if prev_start_ms > 0 else c_start,
                        fetched_end_ms=max(prev_end_ms, ts_now_ms),
                        now_ms=ts_now_ms,
                    )
                return [cached_by_ts[t] for t in sorted(cached_by_ts.keys()) if c_start <= t <= ts_now_ms]

            # Cold miss: full paginated fetch, then warm shared cache for downstream XS sleeves.
            rows = await _fetch_funding_range(coin, c_start, ts_now_ms)
            if rows is None:
                return None
            if rows:
                by_ts = {
                    _int_safe(row.get("time"), 0): row
                    for row in rows
                    if isinstance(row, dict) and _int_safe(row.get("time"), 0) > 0
                }
                if by_ts:
                    _save_shared_funding_cache(
                        eff_funding_cache_dir,
                        coin,
                        by_ts=by_ts,
                        fetched_start_ms=c_start,
                        fetched_end_ms=ts_now_ms,
                        now_ms=ts_now_ms,
                    )
            return rows

        async def _persist_coin_checkpoint(coin: str, coin_df: pd.DataFrame) -> None:
            if ckpt_path is None or coin_df.empty:
                return
            records = coin_df.to_dict(orient="records")
            entry_key = f"{window_bucket}|{coin}"
            async with ckpt_lock:
                ckpt_entries[entry_key] = {
                    "study_window_bucket": window_bucket,
                    "bar_interval": iv,
                    "lookback_days": int(days),
                    "coin": coin,
                    "saved_at_ms": ts_now_ms,
                    "events": records,
                }
                _atomic_write_json(
                    ckpt_path,
                    {
                        "version": 1,
                        "study_window_bucket": window_bucket,
                        "bar_interval": iv,
                        "lookback_days": int(days),
                        "updated_at_ms": ts_now_ms,
                        "entries": ckpt_entries,
                    },
                )

        async def _collect_one(item: dict[str, Any]) -> tuple[str, pd.DataFrame]:
            nonlocal resumed_from_checkpoint
            coin = item["coin"]
            if ckpt_path is not None:
                cached_events = _lookup_checkpoint_events(
                    ckpt_entries,
                    study_window_bucket=window_bucket,
                    bar_interval=iv,
                    lookback_days=days,
                    coin=coin,
                    now_ms=ts_now_ms,
                    ttl_ms=ttl_ms,
                )
                if cached_events:
                    resumed_from_checkpoint += 1
                    return coin, pd.DataFrame(cached_events)

            async with sem:
                try:
                    candles = await _post_with_retry(
                        {
                            "type": "candleSnapshot",
                            "req": {"coin": coin, "interval": iv, "startTime": start_ms, "endTime": ts_now_ms},
                        },
                        items_per_weight=60,
                    )
                    if not candles:
                        return coin, pd.DataFrame()
                    c_start = int(candles[0]["t"]) - 2 * HOUR_MS
                    f_hist = await _fetch_paginated_funding(coin, c_start)
                    if not f_hist:
                        return coin, pd.DataFrame()
                    if iv == "15m":
                        coin_df = build_coin_settlement_events_15m(
                            coin, candles, f_hist, day_vol_usd=item["vol_usd"], oi_usd=item["oi_usd"], now_ms=ts_now_ms
                        )
                    else:
                        coin_df = build_coin_settlement_events(
                            coin, candles, f_hist, day_vol_usd=item["vol_usd"], oi_usd=item["oi_usd"], now_ms=ts_now_ms
                        )
                    if not coin_df.empty:
                        await _persist_coin_checkpoint(coin, coin_df)
                    return coin, coin_df
                except Exception:
                    return coin, pd.DataFrame()

        results = await asyncio.gather(*[_collect_one(it) for it in selected])
        valid = [df for _coin, df in results if not df.empty]
        coins_failed = [coin for coin, df in results if df.empty]
        combined = pd.concat(valid, ignore_index=True) if valid else pd.DataFrame()

    span_days = (
        round((int(combined["t0_ms"].max()) - int(combined["t0_ms"].min())) / (24 * HOUR_MS), 2)
        if not combined.empty
        else 0.0
    )
    meta = {
        "observed_at_ms": ts_now_ms,
        "bar_interval": iv,
        "coins_requested": len(selected),
        "coins_collected": int(combined["coin"].nunique()) if not combined.empty else 0,
        "coins_failed": coins_failed,
        "coins_resumed_from_checkpoint": resumed_from_checkpoint,
        "funding_cache_hits": funding_cache_hits,
        "total_settlement_events": int(len(combined)),
        "span_days": span_days,
    }
    collected = int(meta["coins_collected"])
    ratio = (collected / len(selected)) if selected else 0.0
    meta["collection_ratio"] = round(ratio, 4)
    # A run that silently lost most of its universe (HTTP 429 etc.) must not publish as healthy.
    meta["degraded"] = bool(ratio < MIN_COLLECTION_RATIO)

    if ckpt_path is not None and not meta["degraded"]:
        prune_stale_checkpoints(
            ckpt_path,
            now_ms=ts_now_ms,
            ttl_hours=checkpoint_ttl_hours,
            keep_bucket=window_bucket,
        )
    return combined, meta


async def fetch_17d_settlement_dataset(
    *,
    max_coins: int = 45,
    min_oi_usd: float = 2_000_000.0,
    min_vol_usd: float = 500_000.0,
    lookback_days: int = 18,
    info_url: str = HYPERCORE_INFO_URL,
    output_dir: Path | str | None = None,
    checkpoint_ttl_hours: float = DEFAULT_CHECKPOINT_TTL_HOURS,
    funding_cache_dir: Path | str | None = None,
    now_ms: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Backward-compatible wrapper for 17-day 5m collection."""
    return await fetch_settlement_dataset(
        bar_interval="5m",
        max_coins=max_coins,
        min_oi_usd=min_oi_usd,
        min_vol_usd=min_vol_usd,
        lookback_days=lookback_days,
        info_url=info_url,
        output_dir=output_dir,
        checkpoint_ttl_hours=checkpoint_ttl_hours,
        funding_cache_dir=funding_cache_dir,
        now_ms=now_ms,
    )


# --------------------------------------------------------------------------- Reporting


def _is_go_maker(d: Any, h: Any, *, maker_rt: float, fdr_ok: bool) -> bool:
    if d is None:
        return False
    ex_g = float(h.get("ex_top1_gross_bps", h["mean_gross_bps"]))
    if "net_t_stat" in h:
        h_net_t_opt = _opt_finite_float(h.get("net_t_stat"))
        h_net_t = h_net_t_opt if h_net_t_opt is not None else -math.inf
    else:
        h_net_t_opt = _opt_finite_float(h.get("t_stat"))
        h_net_t = h_net_t_opt if h_net_t_opt is not None else -math.inf
    if "net_t_stat_clustered" in h:
        h_cl_opt = _opt_finite_float(h.get("net_t_stat_clustered"))
        h_net_t_cl = h_cl_opt if h_cl_opt is not None else -math.inf
    elif "t_stat_clustered" in h:
        h_cl_opt = _opt_finite_float(h.get("t_stat_clustered"))
        h_net_t_cl = h_cl_opt if h_cl_opt is not None else -math.inf
    else:
        h_net_t_cl = h_net_t
    if "clusters" in h and h.get("clusters") is not None and not pd.isna(h.get("clusters")) and _f(h.get("clusters")) < 2:
        h_net_t_cl = -math.inf
    return bool(
        (float(d["net_maker_bps"]) > 0.0)
        and (float(h["net_maker_bps"]) > 0.0)
        and (min(h_net_t, h_net_t_cl) >= 2.0)
        and ((ex_g - maker_rt) > 0.0)
        and fdr_ok
    )


def format_settlement_study_markdown(stats_df: pd.DataFrame, meta: dict[str, Any]) -> str:
    maker_rt = (
        float(stats_df["maker_rt_bps"].iloc[0]) if (not stats_df.empty and "maker_rt_bps" in stats_df.columns) else 3.0
    )
    stress_rt = (
        float(stats_df["stress_rt_bps"].iloc[0]) if (not stats_df.empty and "stress_rt_bps" in stats_df.columns) else 10.0
    )
    ts = datetime.fromtimestamp(meta["observed_at_ms"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    iv = meta.get("bar_interval", "5m")
    span = meta.get("span_days", 0)
    lines = [
        f"# Каузальное {span:.0f}-дневное исследование часовых расчётов фандинга `:00` на Hyperliquid ({ts})",
        "",
        f"- **Выборка:** `{meta['coins_collected']}` монет, **{meta['total_settlement_events']:,}** часовых расчётов `:00` за **{span} дней** (свечи `{iv}` + полный пагинированный `fundingHistory`).",
        "- **Строгая каузальность:** сигнал для часа `T0` использует **только** прошлую ставку `f(T0 - 1h)`; разделение по времени: **Dev (первые 65%)** vs **Holdout (последние 35%)** + аудит **Ex-Top1-Coin**.",
        f"- **Комиссии:** Maker round-trip `{maker_rt:.1f} б.п.`, Taker round-trip `9.0 б.п.` (`2 × 4.5`); стресс-сценарий исполнения `{stress_rt:.1f} б.п.` RT. "
        "Вердикт требует `t >= 2` и по наивному, и по кластеризованному (по часу `:00`) t-stat.",
        "",
    ]
    if meta.get("degraded"):
        lines.insert(
            3,
            f"- ⚠️ **DEGRADED:** собрано `{meta.get('coins_collected')}` из `{meta.get('coins_requested')}` монет "
            f"(`{float(meta.get('collection_ratio', 0.0)) * 100:.0f}%`); выводы ниже не репрезентативны.",
        )
    if stats_df.empty:
        lines.append("Недостаточно экстремальных событий фандинга в выбранном окне.")
        return "\n".join(lines) + "\n"

    dev = stats_df[stats_df["split"] == "dev"].set_index(["bucket", "strategy"])
    hld = stats_df[stats_df["split"] == "holdout"].set_index(["bucket", "strategy"])
    common_idx = [k for k in dev.index if k in hld.index]

    lines += [
        "## Сводка Dev (65%) vs Holdout (35%) + Ex-Top1-Coin",
        "",
        "| Бакет | Стратегия | Dev N | Dev Gross (t) | Holdout N | Holdout Gross (t) | Holdout Net Maker | Ex-Top1 Gross (t) | Вердикт |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    winners: list[tuple[str, str, float, float, int, float]] = []
    # ~44 bucket x strategy cells are tested at once: control the false-discovery rate across
    # them (Benjamini–Hochberg on the conservative holdout t = min(t, clustered t)) so a lone
    # t ~ 2-4 on a small N cannot pass as an edge by multiple-comparison luck.
    if "fdr_pass" in hld.columns and hld["fdr_pass"].notna().all():
        fdr_pass = {k: bool(hld.loc[k, "fdr_pass"]) for k in common_idx}
    else:
        fdr_pass = dict(
            zip(
                common_idx,
                benjamini_hochberg([conservative_holdout_p_value(hld.loc[k]) for k in common_idx], SETTLEMENT_FDR_Q),
                strict=True,
            )
        )
    for b_name, strat in common_idx:
        d = dev.loc[(b_name, strat)]
        h = hld.loc[(b_name, strat)]
        ex_g = float(h.get("ex_top1_gross_bps", h["mean_gross_bps"]))
        ex_t = float(h.get("ex_top1_t_stat", h["t_stat"]))
        top_c = str(h.get("top1_coin", ""))
        h_net_t = float(h["net_t_stat"] if h.get("net_t_stat") is not None else h["t_stat"])
        go = _is_go_maker(d, h, maker_rt=maker_rt, fdr_ok=fdr_pass.get((b_name, strat), False))
        verdict = (
            "🟢 **GO (Maker)**"
            if go
            else ("🟡 Gross/Overlay" if float(d["mean_gross_bps"]) > 1.0 and float(h["mean_gross_bps"]) > 1.0 and float(h["t_stat"]) >= 2.0 else "🔴 NO-GO")
        )
        if go:
            winners.append((b_name, strat, float(h["net_maker_bps"]), h_net_t, int(h["events"]), ex_g - maker_rt))
        ex_txt = f"{ex_g:+.2f} ({ex_t:+.1f}) ex-{top_c}" if top_c else f"{ex_g:+.2f}"
        lines.append(
            f"| `{b_name}` | `{strat}` | {int(d['events'])} | {d['mean_gross_bps']:+.2f} ({d['t_stat']:+.1f}) | "
            f"{int(h['events'])} | {h['mean_gross_bps']:+.2f} ({h['t_stat']:+.1f}) | **{h['net_maker_bps']:+.2f} б.п.** | {ex_txt} | {verdict} |"
        )

    lines.append("")
    lines.append(
        f"_GO также требует прохождения FDR-контроля Benjamini–Hochberg (q = {SETTLEMENT_FDR_Q:.2f}) "
        f"по {len(common_idx)} одновременным тестам Holdout._"
    )
    lines.append("")
    lines.append("## Честный вывод исследования")
    lines.append("")
    if winners:
        winners.sort(key=lambda x: -x[2])
        top = winners[0]
        lines.append(
            f"- ✅ **Подтверждён устойчивый OOS + Ex-Top1-Coin эффект:** `{top[1]}` в бакете `{top[0]}` дал на Holdout "
            f"**`{top[2]:+.2f} б.п.` чистыми (Maker)** (`t = {top[3]:+.2f}`, `N = {top[4]}`, Ex-Top1 Net `{top[5]:+.2f} б.п.`)."
        )
    else:
        gross_winners = [
            (b, s, strict_float(hld.loc[(b, s), "mean_gross_bps"]), strict_float(hld.loc[(b, s), "t_stat"]), int(strict_float(hld.loc[(b, s), "events"])))
            for b, s in common_idx
            if strict_float(dev.loc[(b, s), "mean_gross_bps"]) > 1.0
            and strict_float(dev.loc[(b, s), "t_stat"]) >= 2.0
            and strict_float(hld.loc[(b, s), "mean_gross_bps"]) > 1.0
            and strict_float(hld.loc[(b, s), "t_stat"]) >= 2.0
        ]
        if gross_winners:
            gw = sorted(gross_winners, key=lambda x: -x[2])[0]
            lines.append(
                f"- 🟡 **Подтверждён статистически значимый Gross-эффект (execution/MM overlay, но не standalone Tier-0):** "
                f"`{gw[1]}` в бакете `{gw[0]}` положителен на Dev и Holdout (`{gw[2]:+.2f} б.п.` gross, `t = {gw[3]:+.2f}`, `N = {gw[4]}`), "
                "но комиссия Tier-0 Maker (`3.0 б.п.` RT) съедает чистый остаток. Применение: бесплатный **Execution/MM Overlay**."
            )
        else:
            lines.append(
                "- ⚠️ **Честная фальсификация:** ни одна стратегия не прошла одновременно Dev + Holdout + Ex-Top1-Coin после комиссий `3.0 б.п.` (`t >= 2.0`). "
                "В standalone-продакшн **НЕ** допускается."
            )
    return "\n".join(lines) + "\n"


def format_settlement_study_telegram_rich_html(stats_df: pd.DataFrame, meta: dict[str, Any]) -> str:
    maker_rt = (
        float(stats_df["maker_rt_bps"].iloc[0]) if (not stats_df.empty and "maker_rt_bps" in stats_df.columns) else 3.0
    )
    dev = stats_df[stats_df["split"] == "dev"].set_index(["bucket", "strategy"]) if not stats_df.empty else pd.DataFrame()
    hld = stats_df[stats_df["split"] == "holdout"].set_index(["bucket", "strategy"]) if not stats_df.empty else pd.DataFrame()
    rows = [
        '<tr><th align="left">Бакет / Стратегия</th><th align="right">Dev Gross</th><th align="right">Holdout Gross (t)</th><th align="right">Net Maker</th></tr>'
    ]
    if not hld.empty:
        common_idx = [k for k in dev.index if k in hld.index] if not dev.empty else list(hld.index)
        if "fdr_pass" in hld.columns and hld["fdr_pass"].notna().all():
            fdr_ok = {k: bool(hld.loc[k, "fdr_pass"]) for k in hld.index}
        else:
            fdr_ok = dict(
                zip(
                    common_idx,
                    benjamini_hochberg([conservative_holdout_p_value(hld.loc[k]) for k in common_idx], SETTLEMENT_FDR_Q),
                    strict=True,
                )
            )
        top_h = hld.sort_values("mean_gross_bps", ascending=False).head(6)
        for bucket, h in top_h.iterrows():
            if not isinstance(bucket, tuple) or len(bucket) != 2:
                raise ValueError("Expected a bucket and strategy multi-index")
            b_name, strat = bucket
            d_row = dev.loc[(b_name, strat)] if (not dev.empty and (b_name, strat) in dev.index) else None
            d_g = f"{d_row['mean_gross_bps']:+.2f}" if d_row is not None else "—"
            is_go = _is_go_maker(d_row, h, maker_rt=maker_rt, fdr_ok=fdr_ok.get((b_name, strat), False))
            dot = "🟢" if is_go else "⚪"
            rows.append(
                "<tr>"
                f'<td align="left"><b>{html.escape(str(strat))}</b> ({html.escape(str(b_name))})</td>'
                f'<td align="right">{d_g} б.п.</td>'
                f'<td align="right">{h["mean_gross_bps"]:+.2f} ({h["t_stat"]:+.1f})</td>'
                f'<td align="right">{dot} {h["net_maker_bps"]:+.2f} б.п.</td>'
                "</tr>"
            )
    iv = meta.get("bar_interval", "5m")
    deg_note = (
        f"<p>⚠️ <b>DEGRADED ({meta.get('coins_collected')}/{meta.get('coins_requested')} монет):</b> "
        "неполный сбор из-за лимитов API; предыдущий stats.parquet сохранён.</p>"
        if meta.get("degraded")
        else ""
    )
    return (
        f"<h1>🔬 OOS-аудит фандинга :00 ({meta['span_days']:.0f}д · {html.escape(str(iv))}, Hyperliquid)</h1>"
        f"{deg_note}"
        f"<p><b>Выборка:</b> {meta['coins_collected']} монет · <b>{meta['total_settlement_events']:,}</b> расчётов (Dev 65% vs Holdout 35%, Ex-Top1-Coin).</p>"
        f'<table bordered striped>{"".join(rows)}</table>'
        f"<footer>Hyperliquid Mainnet {html.escape(str(iv))} candles + paginated fundingHistory</footer>"
    )
