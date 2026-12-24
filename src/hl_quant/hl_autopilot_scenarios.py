"""Monte Carlo what-if runs of the Autopilot allocator on simulated futures (research only, no execution).

Waiting hours for the next 4-hourly tick to see what the allocator does is slow. This module freezes
the current inputs once (the same files the virtual portfolios freeze), then runs the *real*
``run_autopilot_tick`` (rebalance deadbands, payback, caps, derisk, fees) in isolated copies of the
fund over many simulated futures:

* sleeve returns: a joint stationary block bootstrap of the sleeves' step buckets on one calendar grid, so
  sleeves that lost together in the past lose together in a path;
* carry quotes (``apr_pct``) and the Tier-0 rate: the current quote plus a mean-reverting deviation;
* CTA prices: a joint block bootstrap of the daily closes in ``hl_benchmarks/daily_closes.json``,
  starting from the fund's accepted CTA marks;
* stress scenarios: funding reversal, crypto crash, carry decay and a Tier-0 rate cut on top.

It answers "how does the allocator behave" (when it rebalances, where capital goes, what it costs,
how often the fund beats Tier-0), not "where will prices go": child strategies are not re-simulated,
their returns are resampled from their short live history, so the tails come from the stress set.
Path i has one seed in every scenario and for every config: a stress reshapes the bootstrap's own
future from its start, and baseline-vs-candidate deltas are paired.

The live data root and the live fund state are never written: every path runs in its own temporary
directory and the frozen inputs are checked for changes after the run.
"""

from __future__ import annotations

import math
import multiprocessing
import os
import shutil
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from hl_quant.autopilot.config import _XSEC_ALPHA_SLEEVES, AutopilotConfig
from hl_quant.autopilot.reserve_guard import QUOTE_FILE
from hl_quant.autopilot.risk_budget import XS, PaperRiskPolicy
from hl_quant.autopilot.sleeve_metrics import _read_sleeve_tick_track, sleeve_ticks_paths
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.autopilot.tick_inputs import _cta_universe_coins, _read_tick_sleeves
from hl_quant.autopilot.trial_inputs import _inventory, freeze_inputs
from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic
from hl_quant.common.state_io import exclusive_directory
from hl_quant.common.num import as_float, as_int
from hl_quant.domain.strategy_registry import carry_stress_ids
from hl_quant.portfolio.coin_risk import COIN_CLOSES, stored_closes
from hl_quant.storage.fund_ledger import _FILES as FUND_FILES
from hl_quant.storage.tick_commit import recover_tick
from hl_quant.common.portfolio_store import portfolio_store

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
HOURS_PER_YEAR = 8760.0
# risk_watch.json carries a loss budget the minute watch latched after the last accepted tick.
STATE_FILES = ("state.json", "ticks.parquet", "rebalances.parquet", "netting_snapshot.json", "risk_watch.json")
PENDING_TICK = ".pending-tick"
# Accrue by rate or by marks, never by a resampled equity track.
NON_TRACK_SLEEVES = frozenset(
    {"tier0_lending_reserve", "hlp_savings_reserve", "hyperevm_yield_stack", "crisis_cta", "uninvested_cash"}
)
CARRY_SLEEVES = frozenset(carry_stress_ids())
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


@dataclass(frozen=True)
class StressScenario:
    """A deterministic shock laid over the bootstrapped paths.

    Keys of the per-sleeve maps are a sleeve id, ``"carry"`` (spot/perp, cross-DEX, CEXxDEX, HIP-3,
    Boros), ``"xs"`` (cross-sectional sleeves) or ``"*"`` (every resampled sleeve).
    """

    name: str
    description: str
    start_day: float = 0.0
    duration_days: float = math.inf
    return_shift_apr_pp: dict[str, float] = field(default_factory=dict)
    quote_mult: dict[str, float] = field(default_factory=dict)
    return_vol_mult: dict[str, float] = field(default_factory=dict)
    tier0_apr_mult: float = 1.0
    price_shock_pct: float = 0.0

    def active(self, day: float) -> bool:
        return self.start_day <= day < self.start_day + self.duration_days


DEFAULT_STRESSES: tuple[StressScenario, ...] = (
    StressScenario(
        name="funding_reversal",
        description="Фандинг разворачивается на 5 дней: котировки carry ×−0.3, carry −12 п.п. APR, xs −20 п.п. APR",
        start_day=1.0,
        duration_days=5.0,
        return_shift_apr_pp={"carry": -12.0, "xs": -20.0},
        quote_mult={"carry": -0.3},
    ),
    StressScenario(
        name="crypto_crash",
        description="Крипта −20% на 2-й день, 3 дня волатильность xs ×3 и xs −30 п.п. APR",
        start_day=2.0,
        duration_days=3.0,
        return_shift_apr_pp={"xs": -30.0},
        return_vol_mult={"xs": 3.0, "carry": 2.0},
        price_shock_pct=-20.0,
    ),
    StressScenario(
        name="carry_decay",
        description="Carry выдыхается на весь горизонт: котировки ×0.3, carry −4 п.п. APR",
        return_shift_apr_pp={"carry": -4.0},
        quote_mult={"carry": 0.3},
    ),
    StressScenario(
        name="tier0_rate_cut",
        description="Ставка Tier-0 падает вдвое со 2-го дня",
        start_day=1.0,
        tier0_apr_mult=0.5,
    ),
)


@dataclass(frozen=True)
class SimSettings:
    paths: int = 100
    horizon_days: float = 14.0
    step_hours: float = 4.0
    seed: int = 7
    stress_paths: int = 20
    # Mean block length of the stationary bootstrap, in days of sleeve returns / daily closes.
    block_days: float = 2.0
    # Daily volatility of a quote around its level, as a share of max(|quote|, 2%), and OU pull per day.
    quote_vol_frac_daily: float = 0.10
    tier0_vol_frac_daily: float = 0.03
    quote_mean_reversion_daily: float = 0.15
    workers: int = 0
    capture_ms: int | None = None

    @property
    def steps(self) -> int:
        return max(1, int(round(self.horizon_days * 24.0 / self.step_hours)))


@dataclass(frozen=True)
class SimBase:
    """Frozen inputs shared read-only by every path."""

    data_root: Path
    state_dir: Path
    sleeves: dict[str, dict[str, Any]]
    price_history: dict[str, list[float]]
    price_dates: list[str]
    start_ms: int
    start_net_equity_usd: float
    # The fund's accepted CTA marks at the base tick: price paths start here, not at the last daily close.
    start_marks: dict[str, float] = field(default_factory=dict)
    # When the frozen reserve quotes were captured: their ages are kept relative to this instant.
    quote_anchor_ms: int = 0


# --- config helpers --------------------------------------------------------------------------------------------


def config_from_dict(raw: dict[str, Any]) -> AutopilotConfig:
    """Rebuild an ``AutopilotConfig`` from ``to_dict()`` / JSON output (lists back to tuples)."""
    kwargs: dict[str, Any] = {}
    for f in fields(AutopilotConfig):
        if f.name not in raw:
            continue
        val = raw[f.name]
        if "tuple" in str(f.type) and isinstance(val, list):
            val = tuple(val)
        kwargs[f.name] = val
    return AutopilotConfig(**kwargs)


def apply_overrides(cfg: AutopilotConfig, overrides: list[str]) -> AutopilotConfig:
    """``["field=value", ...]`` -> a copy of ``cfg``; values parse by the field's declared type."""
    by_name = {f.name: f for f in fields(AutopilotConfig)}
    changes: dict[str, Any] = {}
    for item in overrides:
        key, sep, text = item.partition("=")
        key = key.strip().replace("-", "_")
        if not sep or key not in by_name:
            raise ValueError(f"unknown AutopilotConfig override: {item!r}")
        kind = str(by_name[key].type)
        text = text.strip()
        if kind == "bool":
            if text.lower() not in {"1", "0", "true", "false", "yes", "no", "on", "off"}:
                raise ValueError(f"{key} expects a bool, got {text!r}")
            changes[key] = text.lower() in {"1", "true", "yes", "on"}
        elif kind == "int":
            changes[key] = int(text)
        elif kind == "float":
            changes[key] = float(text)
            if not math.isfinite(changes[key]):
                raise ValueError(f"{key} expects a finite number")
        elif "tuple" in kind:
            parts = [p.strip() for p in text.split(",") if p.strip()]
            changes[key] = tuple(int(p) for p in parts) if "int" in kind else tuple(parts)
        else:
            changes[key] = text
    return replace(cfg, **changes)


# --- base snapshot ---------------------------------------------------------------------------------------------


def _price_history(frozen: Path, coins: tuple[str, ...]) -> tuple[dict[str, list[float]], list[str]]:
    doc = read_json_safe(frozen / "hl_benchmarks" / "daily_closes.json") or {}
    bench = dict_or_empty(doc.get("benchmarks"))
    by_coin: dict[str, dict[str, float]] = {}
    for coin in coins:
        pts = bench.get(coin)
        if not isinstance(pts, list):
            continue
        series = {
            str(p["date"]): float(p["close"])
            for p in pts
            if isinstance(p, dict) and p.get("date") and as_float(p.get("close")) > 0
        }
        if len(series) >= 3:
            by_coin[coin] = series
    dates = sorted({d for s in by_coin.values() for d in s})
    # Retain gaps so neither endpoint of a sampled return can be a fabricated close.
    history = {coin: [series.get(d, math.nan) for d in dates] for coin, series in by_coin.items()}
    return history, dates


def _held_cta_symbols(base: SimBase) -> set[str]:
    """Match the tick's quantity-first valuation, including legacy weight-only positions."""
    state = read_json_safe(base.state_dir / "state.json") or {}
    cta = dict_or_empty(state.get("cta_state"))
    holdings = {**dict_or_empty(cta.get("weights")), **dict_or_empty(cta.get("positions_qty"))}
    return {str(c) for c, amount in holdings.items() if abs(as_float(amount)) > 0}


def _check_price_coverage(
    base: SimBase, baseline_coins: tuple[str, ...], coins: tuple[str, ...], held: set[str]
) -> list[str]:
    """Refuse a run whose futures would silently drop a CTA symbol; return the tolerated gaps.

    A symbol without cached daily closes gets neither signals nor simulated prices. That is refused
    for a symbol only a candidate trades (the comparison would test another portfolio) and for one the
    fund holds (its P&L would freeze at the last mark). The baseline's own symbols that the live
    collector could not fetch are tolerated: the live tick sees no closes for them either.
    """
    missing = sorted(set(coins) - set(base.price_history))
    if not missing:
        return []
    blocking = [c for c in missing if c not in baseline_coins or c in held]
    if blocking:
        raise ValueError(
            "No cached daily closes (>= 3 days in hl_benchmarks/daily_closes.json) for CTA symbols "
            f"{', '.join(blocking)}: run a live Autopilot tick with that CTA universe to fetch them, or drop them"
        )
    return missing


def _snapshot(data_root: Path, frozen: Path, state_dir: Path, attempts: int = 5) -> None:
    """Copy the fund checkpoint and its inputs as one consistent snapshot.

    The checkpoint is copied under the per-fund writer lock (no half-published tick), and the whole
    copy is retried if any live input changed meanwhile: a child update plus an allocator tick in
    between would leave the fund's accepted sleeve baselines ahead of the frozen child ledgers.
    """
    fund_dir = portfolio_store(data_root).root
    if not fund_dir.is_dir():
        raise ValueError(f"No Autopilot fund directory at {fund_dir}")
    for _ in range(attempts):
        for target in (frozen, state_dir):
            shutil.rmtree(target, ignore_errors=True)
            target.mkdir(parents=True)
        before = _inventory(data_root)
        pending = fund_dir / PENDING_TICK
        with exclusive_directory(fund_dir):
            for name in STATE_FILES:
                if (fund_dir / name).is_file():
                    shutil.copy2(fund_dir / name, state_dir / name)
            # An interrupted publication leaves its decided commit here; the next live tick would
            # finish it before reading anything, so the copy carries it along too.
            if pending.is_symlink() or (pending.exists() and not pending.is_dir()):
                raise ValueError(f"Unexpected {PENDING_TICK} entry in {fund_dir}")
            if pending.is_dir():
                shutil.copytree(pending, state_dir / PENDING_TICK)
        # Recover in the private copy only: the live fund stays untouched.
        recover_tick(state_dir, FUND_FILES)
        try:
            # The frozen-inputs inventory (trial_inputs): child ledgers, benchmarks, the circuit breaker and reserve quotes.
            freeze_inputs(data_root, frozen, {})
        except RuntimeError:
            continue
        if _inventory(data_root) == before:
            return
    raise RuntimeError("Live inputs kept changing while taking the scenario snapshot; retry later")


def config_sleeves(frozen: Path, state_dir: Path, cfg: AutopilotConfig) -> dict[str, dict[str, Any]]:
    """Starting sleeve records as ``cfg`` reads them (readiness overlay, default reserve rates).

    The simulated futures are shared by every compared config; only this metadata is per config.
    """
    sleeves = _read_tick_sleeves(frozen, cfg)
    # XS baskets are marked to market inside the tick; start them at the fund's accepted (marked)
    # valuation so the first simulated tick does not reverse that mark.
    state = read_json_safe(state_dir / "state.json") or {}
    accepted = dict_or_empty(state.get("last_sleeve_equities"))
    for name in XS:
        if isinstance(sleeves.get(name), dict) and as_float(accepted.get(name)) > 0:
            sleeves[name]["equity_usd"] = as_float(accepted[name])
    return sleeves


def cta_coins(frozen: Path, cfg: AutopilotConfig) -> tuple[str, ...]:
    """The CTA symbols the live tick collects daily closes for (universe plus resolved HIP-3 equities)."""
    return tuple(_cta_universe_coins(frozen, cfg))


def prepare_base(
    data_root: Path,
    work: Path,
    cfg: AutopilotConfig,
    *,
    capture_ms: int | None = None,
    coins: tuple[str, ...] | None = None,
) -> SimBase:
    """Freeze the live inputs and fund state into ``work`` (the live directories are only read).

    ``capture_ms`` is the snapshot instant (wall clock by default): reserve quote ages are kept relative to it.
    ``coins`` are the symbols to simulate prices for (default: ``cfg``'s CTA universe); pass the union of
    every compared config's universe so all of them share the same futures.
    """
    frozen = work / "inputs"
    state_dir = work / "state"
    _snapshot(data_root, frozen, state_dir)
    captured = int(time.time() * 1000) if capture_ms is None else int(capture_ms)
    state = read_json_safe(state_dir / "state.json") or {}
    start_ms = as_int(state.get("last_tick_ms"), 0)
    if start_ms <= 0:
        raise ValueError("Autopilot state has no last_tick_ms: run at least one live tick first")
    history, dates = _price_history(frozen, coins if coins is not None else cta_coins(frozen, cfg))
    sleeves = config_sleeves(frozen, state_dir, cfg)
    cta = dict_or_empty(state.get("cta_state"))
    marks = {str(c): as_float(v) for c, v in dict_or_empty(cta.get("last_closes")).items() if as_float(v) > 0}
    return SimBase(
        data_root=frozen,
        state_dir=state_dir,
        sleeves=sleeves,
        price_history=history,
        price_dates=dates,
        start_ms=start_ms,
        start_net_equity_usd=as_float(state.get("net_equity_usd"), cfg.starting_capital_usd),
        start_marks=marks,
        quote_anchor_ms=_quote_anchor_ms(frozen, start_ms, captured),
    )


# --- generators ------------------------------------------------------------------------------------------------


def step_buckets(rets: list[float], dts: list[float] | None, step_hours: float) -> list[float]:
    """Compound per-tick returns into ``step_hours`` buckets anchored at the latest tick (oldest partial dropped).

    A bucket that spans more than ``step_hours`` (an observation longer than the step, or one that
    overshoots the boundary) is rescaled to exactly ``step_hours`` at the same compound rate.
    """
    out: list[float] = []
    growth, acc = 1.0, 0.0
    n = len(rets)
    for i in range(n - 1, -1, -1):
        dt = max(0.05, as_float(dts[i], 1.0)) if dts is not None else 4.0
        growth *= 1.0 + max(float(rets[i]), -0.999999)
        acc += dt
        if acc >= step_hours - 1e-9:
            out.append(growth ** (step_hours / acc) - 1.0)
            growth, acc = 1.0, 0.0
    out.reverse()
    return out


def _track(info: dict[str, Any]) -> tuple[list[float], list[float] | None]:
    for rk, dk in (("full_returns", "full_returns_dt_hours"), ("returns", "returns_dt_hours")):
        raw = info.get(rk)
        if isinstance(raw, list) and len(raw) >= 2:
            rets = [float(r) for r in raw if isinstance(r, (int, float)) and math.isfinite(float(r))]
            dts_raw = info.get(dk)
            dts = [float(d) for d in dts_raw] if isinstance(dts_raw, list) and len(dts_raw) == len(rets) else None
            return rets, dts
    return [], None


def time_buckets(
    rets: list[float], ends_ms: list[float], first_dt_hours: float, anchor_ms: float, step_hours: float
) -> dict[int, float]:
    """Returns per wall-clock bucket ``m`` covering ``(anchor - (m+1)·step, anchor - m·step]``.

    Each return interval (previous tick to its closing tick) spreads its log-return over the buckets
    it overlaps in proportion to time, so tracks of sleeves that tick at different instants land on
    the same calendar grid. A bucket needs half a step of coverage; its rate is scaled to one step.
    """
    step_ms = step_hours * 3_600_000.0
    log_sum: dict[int, float] = {}
    cover: dict[int, float] = {}
    prev = ends_ms[0] - max(0.05, first_dt_hours) * 3_600_000.0 if ends_ms else 0.0
    for r, end in zip(rets, ends_ms, strict=True):
        begin, prev = prev, end
        if end <= begin:
            continue
        rate = math.log1p(max(float(r), -0.999999)) / (end - begin)
        m_hi = math.floor((anchor_ms - end) / step_ms)
        m_lo = math.floor((anchor_ms - begin) / step_ms)
        for m in range(max(0, m_hi), m_lo + 1):
            lo, hi = anchor_ms - (m + 1) * step_ms, anchor_ms - m * step_ms
            overlap = min(end, hi) - max(begin, lo)
            if overlap > 0:
                log_sum[m] = log_sum.get(m, 0.0) + rate * overlap
                cover[m] = cover.get(m, 0.0) + overlap
    return {m: math.expm1(log_sum[m] / c * step_ms) for m, c in cover.items() if c >= 0.5 * step_ms}


_TICK_TRACKS: dict[tuple[str, int, int], tuple[list[float], list[float], list[float]]] = {}


def _frozen_tick_track(path: Path) -> tuple[list[float], list[float], list[float]]:
    """``_read_sleeve_tick_track`` of a frozen ticks file, read once per process (every path reuses it)."""
    try:
        st = path.stat()
    except OSError:
        return [], [], []
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _TICK_TRACKS:
        _TICK_TRACKS[key] = _read_sleeve_tick_track(path, slice_epoch=False)
    return _TICK_TRACKS[key]


def _timed_track(base: SimBase, name: str, rets: list[float]) -> tuple[list[float], float] | None:
    """The tick timestamps closing ``rets`` (the record's track is a suffix of its frozen ticks file)."""
    path = sleeve_ticks_paths(base.data_root).get(name)
    if path is None or not rets:
        return None
    file_rets, file_dts, ends = _frozen_tick_track(path)
    n = len(rets)
    if len(ends) < n or len(file_rets) != len(ends) or not np.allclose(file_rets[-n:], rets, rtol=1e-9, atol=1e-12):
        return None
    return ends[-n:], file_dts[-n]


def sleeve_tracks(base: SimBase, step_h: float) -> tuple[dict[str, np.ndarray], list[str]]:
    """Step-bucket tracks on one shared calendar grid (oldest first, NaN where a sleeve has no data),
    and the funded sleeves with too little history (< 3 buckets).

    Tracks with tick timestamps are bucketed by wall-clock time, so a joint draw pairs returns of the
    same period; a track without them is assumed to end at the latest observation. Sleeves with too
    little history are not frozen: they earn their simulated quote (``apr_pct``) plus any stress shift.
    """
    timed: dict[str, tuple[list[float], list[float], float]] = {}
    untimed: dict[str, list[float]] = {}
    short: list[str] = []
    for name in sorted(base.sleeves):
        info = base.sleeves[name]
        if name in NON_TRACK_SLEEVES or not isinstance(info, dict) or as_float(info.get("equity_usd")) <= 0:
            continue
        rets, dts = _track(info)
        stamped = _timed_track(base, name, rets)
        if stamped is not None:
            timed[name] = (rets, *stamped)
        else:
            untimed[name] = step_buckets(rets, dts, step_h)
    anchor = max((ends[-1] for _r, ends, _d in timed.values()), default=0.0)
    by_bucket: dict[str, dict[int, float]] = {
        name: time_buckets(rets, ends, first_dt, anchor, step_h) for name, (rets, ends, first_dt) in timed.items()
    }
    by_bucket |= {name: {len(b) - 1 - i: v for i, v in enumerate(b)} for name, b in untimed.items()}
    tracks: dict[str, np.ndarray] = {}
    for name in sorted(by_bucket):
        if len(by_bucket[name]) < 3:
            short.append(name)
    width = max((max(b) + 1 for name, b in by_bucket.items() if name not in short), default=0)
    for name, buckets in sorted(by_bucket.items()):
        if name in short:
            continue
        row = np.full(width, np.nan)
        for m, v in buckets.items():
            row[width - 1 - m] = v
        tracks[name] = row
    return tracks, short


def stationary_bootstrap(n_obs: int, length: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices into ``range(n_obs)``."""
    p_new = 1.0 / max(1.0, mean_block)
    idx = np.empty(length, dtype=np.int64)
    cur = int(rng.integers(n_obs))
    for t in range(length):
        if t > 0:
            cur = int(rng.integers(n_obs)) if rng.random() < p_new else (cur + 1) % n_obs
        idx[t] = cur
    return idx


def _group_value(table: dict[str, float], sleeve: str, default: float) -> float:
    if sleeve in table:
        return table[sleeve]
    if sleeve in CARRY_SLEEVES and "carry" in table:
        return table["carry"]
    if sleeve in _XSEC_ALPHA_SLEEVES and "xs" in table:
        return table["xs"]
    return table.get("*", default)


@dataclass
class _PathWorld:
    """One simulated future: sleeve returns, quotes, Tier-0 rate and CTA prices for every step."""

    sleeve_returns: dict[str, np.ndarray]
    quotes: dict[str, np.ndarray]
    tier0_apr: np.ndarray
    price_paths: dict[str, np.ndarray]  # per-step marks
    day_closes: dict[str, list[float]]  # simulated close of each UTC day, the start's partial day first
    completed_days: list[int] = field(default_factory=list)  # UTC days completed before each step


def build_world(
    base: SimBase,
    settings: SimSettings,
    stress: StressScenario | None,
    seed: int,
) -> _PathWorld:
    rng = np.random.default_rng(seed)
    steps, step_h = settings.steps, settings.step_hours
    step_d = step_h / 24.0
    days = [(k + 1) * step_d for k in range(steps)]

    # Sleeve returns: joint stationary bootstrap of calendar-aligned step buckets.
    tracks, quote_driven = sleeve_tracks(base, step_h)
    width = max((len(v) for v in tracks.values()), default=0)
    sleeve_returns: dict[str, np.ndarray] = {}
    if width:
        idx = stationary_bootstrap(width, steps, settings.block_days / step_d, rng)
        for name in sorted(tracks):
            row = tracks[name]
            hist = row[~np.isnan(row)]
            mean = float(hist.mean())
            out = np.empty(steps)
            for k, i in enumerate(idx):
                # A period this sleeve has no data for: one of its own buckets instead.
                r = float(row[int(i)]) if not math.isnan(row[int(i)]) else float(hist[int(rng.integers(len(hist)))])
                if stress is not None and stress.active(days[k]):
                    vm = _group_value(stress.return_vol_mult, name, 1.0)
                    r = mean + (r - mean) * vm
                    r += _group_value(stress.return_shift_apr_pp, name, 0.0) / 100.0 * step_h / HOURS_PER_YEAR
                out[k] = max(-0.95, r)
            sleeve_returns[name] = out

    # Quotes: target level (stress multiplier) plus an OU deviation.
    k_rev = settings.quote_mean_reversion_daily
    quotes: dict[str, np.ndarray] = {}
    for name in sorted(base.sleeves):
        info = base.sleeves[name]
        if name in NON_TRACK_SLEEVES or not isinstance(info, dict) or info.get("apr_pct") is None:
            continue
        q0 = as_float(info.get("apr_pct"))
        sigma = settings.quote_vol_frac_daily * max(abs(q0), 2.0)
        z, path = 0.0, np.empty(steps)
        for k in range(steps):
            z += -k_rev * z * step_d + sigma * math.sqrt(step_d) * float(rng.standard_normal())
            mult = _group_value(stress.quote_mult, name, 1.0) if stress is not None and stress.active(days[k]) else 1.0
            path[k] = q0 * mult + z
        quotes[name] = path
    # Sleeves too young to bootstrap earn their simulated quote, with the stress shift on top.
    for name in quote_driven:
        path = quotes.get(name)
        out = np.empty(steps)
        for k in range(steps):
            r = (float(path[k]) if path is not None else 0.0) / 100.0 * step_h / HOURS_PER_YEAR
            if stress is not None and stress.active(days[k]):
                r += _group_value(stress.return_shift_apr_pp, name, 0.0) / 100.0 * step_h / HOURS_PER_YEAR
            out[k] = max(-0.95, r)
        sleeve_returns[name] = out
    t0 = as_float((base.sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"), 0.0)
    z, tier0 = 0.0, np.empty(steps)
    for k in range(steps):
        z += -k_rev * z * step_d + settings.tier0_vol_frac_daily * max(t0, 1.0) * math.sqrt(step_d) * float(rng.standard_normal())
        mult = stress.tier0_apr_mult if stress is not None and stress.active(days[k]) else 1.0
        tier0[k] = max(0.0, t0 * mult + z)

    # CTA prices: joint bootstrap of daily log returns over UTC days, linear within a day, starting
    # from the fund's accepted marks partway through the start's UTC day; a one-off shock on its start day.
    price_paths: dict[str, np.ndarray] = {}
    day_closes: dict[str, list[float]] = {}
    step_ms = int(round(step_h * HOUR_MS))
    times = [base.start_ms + (k + 1) * step_ms for k in range(steps)]
    day0 = base.start_ms // DAY_MS
    completed = [int(t // DAY_MS - day0) for t in times]
    n_days = completed[-1] + 1
    coins = sorted(base.price_history)
    if coins:
        mat = np.array([base.price_history[c] for c in coins], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            logret = np.diff(np.log(mat), axis=1)
        # Sample the same observed intervals for all symbols, preserving cross-asset moves.
        logret = logret[:, np.isfinite(logret).all(axis=0)]
        if logret.shape[1] < 2:
            raise ValueError("Insufficient overlapping CTA history: need at least two jointly observed returns")
        daily = logret[:, stationary_bootstrap(logret.shape[1], n_days, settings.block_days, rng)]
        # A one-off jump at the stress start, applied only when that instant falls inside the horizon.
        shock_t, shock_mult = math.inf, 1.0
        if stress is not None and stress.price_shock_pct:
            shock_t = base.start_ms + max(0.0, stress.start_day) * DAY_MS
            if shock_t <= times[-1]:
                shock_mult = 1.0 + stress.price_shock_pct / 100.0
        rest0 = 1.0 - (base.start_ms - day0 * DAY_MS) / DAY_MS  # share of the start day still ahead
        for ci, coin in enumerate(coins):
            last = base.start_marks.get(coin) or next(v for v in reversed(base.price_history[coin]) if math.isfinite(v))
            if not math.isfinite(last) or last <= 0:
                continue
            day_end = np.empty(n_days)
            px = last
            for d in range(n_days):
                px *= math.exp(daily[ci, d] * (rest0 if d == 0 else 1.0))
                day_end[d] = px
            marks = np.empty(steps)
            for k, t in enumerate(times):
                d = completed[k]
                start_t = base.start_ms if d == 0 else (day0 + d) * DAY_MS
                start_px = last if d == 0 else day_end[d - 1]
                marks[k] = start_px * math.exp(daily[ci, d] * (t - start_t) / DAY_MS)
                if t >= shock_t:
                    marks[k] *= shock_mult
            price_paths[coin] = marks
            day_closes[coin] = [
                float(x) * (shock_mult if (day0 + d + 1) * DAY_MS >= shock_t else 1.0) for d, x in enumerate(day_end)
            ]
    return _PathWorld(sleeve_returns, quotes, tier0, price_paths, day_closes, completed)


# --- one path --------------------------------------------------------------------------------------------------


def _align_watch(state_dir: Path, start_ms: int, first_ms: int) -> None:
    """Let the first simulated tick pick up the risk watch of the base tick, as the next live tick would.

    The allocator reads a watch only if it was taken after the last tick and no later than the current
    one, so a watch newer than the first simulated step (a snapshot taken late in the interval) is moved
    onto that step. A watch from an earlier UTC day stays as it is: its latch has already expired.
    """
    path = state_dir / "risk_watch.json"
    watch = read_json_safe(path)
    if not isinstance(watch, dict) or as_int(watch.get("base_tick_ms")) != start_ms:
        return
    ts = as_int(watch.get("ts_ms"))
    if ts > first_ms and ts // DAY_MS == first_ms // DAY_MS:
        write_json_atomic(path, {**watch, "ts_ms": first_ms})


def _link_tree(src: Path, dst: Path) -> None:
    """Per-path data root: hard links (copies across filesystems); every write replaces, never edits."""

    def _link(s: str, d: str) -> None:
        try:
            os.link(s, d)
        except OSError:
            shutil.copy2(s, d)

    shutil.copytree(src, dst, copy_function=_link)


_RESERVE_QUOTES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (QUOTE_FILE, ("observed_ms",)),
    ("hl_hyperevm_defi/snapshot.json", ("observed_at_ms",)),
    ("hl_hyperevm_yield_stack/snapshot.json", ("inputs", "observed_at_ms")),
)


def _quote_stamp(doc: Any, keys: tuple[str, ...]) -> int:
    holder = doc if len(keys) == 1 else dict_or_empty(dict_or_empty(doc).get(keys[0]))
    return as_int(dict_or_empty(holder).get(keys[-1]))


def _quote_anchor_ms(frozen: Path, start_ms: int, capture_ms: int) -> int:
    """The instant reserve quote ages are measured from: the snapshot's capture time.

    Ages are kept as they were at capture, so a quote that was already stale stays stale, and one the
    peg watch refreshed after ``last_tick_ms`` is not pushed into the future (which the reserve guard
    rejects). Never earlier than the last fund tick or the newest quote, in case of clock skew.
    """
    stamps = [_quote_stamp(read_json_safe(frozen / rel), keys) for rel, keys in _RESERVE_QUOTES]
    return max([start_ms, capture_ms, *stamps])


def _freshen_reserve_quotes(frozen: Path, root: Path, base_ms: int, now_ms: int) -> None:
    """Keep the reserve guard's quote ages as they were at the base tick (it checks them against ``now_ms``).

    Reads the untouched frozen copy and writes shifted copies into the path's own data root (a write
    replaces the hard link, so the frozen file never changes).
    """
    shift = now_ms - base_ms
    for rel, keys in _RESERVE_QUOTES:
        doc = read_json_safe(frozen / rel)
        if not isinstance(doc, dict):
            continue
        holder = doc if len(keys) == 1 else dict_or_empty(doc.get(keys[0]))
        stamp = as_int(holder.get(keys[-1]))
        if stamp <= 0:
            continue
        shifted = {**holder, keys[-1]: stamp + shift}
        write_json_atomic(root / rel, shifted if len(keys) == 1 else {**doc, keys[0]: shifted})


def _sync_xs_children(frozen: Path, root: Path, sleeves: dict[str, dict[str, Any]], mids: dict[str, float], now_ms: int) -> None:
    """Make the tick's XS mark-to-market reproduce the simulated equity.

    ``marked_xs_book`` replaces XS sleeve equities with ``child equity + qty * (mark - last_mark_px)``
    from the child ledgers, which are otherwise frozen. Write each path's own ledger copy as a fresh
    child tick at the simulated equity, with every position's last mark equal to the mark the tick
    will use, so the book keeps its quantities and exposures and books no extra price move.
    """
    for name in XS:
        info = sleeves.get(name)
        rel = Path(f"hl_{name}") / "state.json"
        child = read_json_safe(frozen / rel)
        if not isinstance(info, dict) or not isinstance(child, dict) or as_float(child.get("equity_usd")) <= 0:
            continue
        positions: dict[str, Any] = {}
        for key, pos in dict_or_empty(child.get("positions")).items():
            if isinstance(pos, dict) and as_float(mids.get(pos.get("coin") or key)) > 0 and as_float(pos.get("last_mark_px")) > 0:
                pos = {**pos, "last_mark_px": as_float(mids[pos.get("coin") or key])}
            positions[key] = pos
        doc = {**child, "equity_usd": max(1e-6, as_float(info.get("equity_usd"))), "last_tick_ms": now_ms}
        if "positions" in child:
            doc["positions"] = positions
        write_json_atomic(root / rel, doc, indent=None)


def _advance_sleeves(
    sleeves: dict[str, dict[str, Any]],
    world: _PathWorld,
    k: int,
    step_h: float,
    peaks: dict[str, float] | None = None,
) -> None:
    for name, rets in world.sleeve_returns.items():
        info = sleeves.get(name)
        if not isinstance(info, dict):
            continue
        r = float(rets[k])
        prev_eq = as_float(info.get("equity_usd"))
        if "cum_idle_yield_usd" in info:
            # The overlay deducts the observed idle-yield increment from the sleeve's return; book the
            # treasury part of the simulated return explicitly so it is not counted as trading alpha.
            apr = as_float(info.get("reserve_apr_pct")) or float(world.tier0_apr[k])
            share = min(1.0, max(0.0, as_float(info.get("swept_share"))))
            info["cum_idle_yield_usd"] = as_float(info["cum_idle_yield_usd"]) + max(0.0, prev_eq) * share * apr / 100.0 * step_h / HOURS_PER_YEAR
        info["equity_usd"] = prev_eq * (1.0 + r)
        if peaks is not None and name in peaks:
            # The drawdown brake reads trailing_dd_pct; keep it in step with the simulated equity.
            peaks[name] = max(peaks[name], info["equity_usd"])
            info["trailing_dd_pct"] = round(max(0.0, (1.0 - info["equity_usd"] / peaks[name]) * 100.0), 3)
        for rk, dk, ek in (("returns", "returns_dt_hours", ""), ("full_returns", "full_returns_dt_hours", "full_returns_end_ms")):
            if isinstance(info.get(rk), list):
                paired = [key for key in (dk, ek) if isinstance(info.get(key), list) and len(info[key]) == len(info[rk])]
                info[rk] = [*info[rk], r]
                for key in paired:
                    info[key] = [*info[key], info[key][-1] + step_h * 3_600_000.0 if key == ek else step_h]
        if "elapsed_days" in info:
            info["elapsed_days"] = as_float(info["elapsed_days"]) + step_h / 24.0
    for name, path in world.quotes.items():
        if isinstance(sleeves.get(name), dict):
            sleeves[name]["apr_pct"] = round(float(path[k]), 4)
    t0 = sleeves.get("tier0_lending_reserve")
    if isinstance(t0, dict):
        t0["apr_pct"] = round(float(world.tier0_apr[k]), 4)


def _market(
    base: SimBase, world: _PathWorld, k: int, step_h: float, universe: tuple[str, ...] | None = None
) -> dict[str, Any]:
    """Completed UTC daily candles (as the live collector admits them) plus the path's current marks.

    Like the live collector, daily closes (the CTA signal inputs) cover only the config's ``universe``;
    marks cover every simulated symbol.
    """
    n_done = world.completed_days[k] if k < len(world.completed_days) else 0
    # A partial candle for the start's UTC day in the history is superseded by its simulated close.
    start_day = _utc_day(base.start_ms)
    closes: dict[str, list[float]] = {}
    mids: dict[str, float] = {}
    for coin, hist in base.price_history.items():
        if coin not in world.price_paths:
            continue
        if n_done and base.price_dates and base.price_dates[-1] == start_day:
            hist = hist[:-1]
        done = world.day_closes[coin][:n_done]
        mids[coin] = float(world.price_paths[coin][k])
        if universe is None or coin in universe:
            closes[coin] = [float(x) for x in [*hist, *done][-75:] if math.isfinite(x)]
    return {"closes": closes, "mids": mids, "funding": {}}


def _utc_day(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _roll_coin_closes(base: SimBase, world: _PathWorld, root: Path, n_done: int) -> None:
    """Give the coin-risk history the ``n_done`` UTC days completed since the start.

    The tick drops a coin whose last close is a week old and then sizes it as an unknown, 8%-a-day coin. A
    simulated coin gets its simulated closes; for any other the history moves forward and keeps its volatility.
    """
    if n_done <= 0:
        return
    start = date.fromisoformat(_utc_day(base.start_ms))
    rolled: dict[str, list[dict[str, Any]]] = {}
    for coin, rows in stored_closes(base.data_root).items():
        rows = [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
        if coin in world.day_closes:
            past = [r for r in rows if str(r.get("date") or "") < str(start)]
            done = world.day_closes[coin][:n_done]
            rolled[coin] = past + [{"date": str(start + timedelta(days=i)), "close": px} for i, px in enumerate(done)]
        else:
            rolled[coin] = [
                {**r, "date": str(date.fromisoformat(str(r["date"])[:10]) + timedelta(days=n_done))} for r in rows if r.get("date")
            ]
    write_json_atomic(root / COIN_CLOSES, {"closes": rolled})


class _DailyBook:
    """Roll simulated equities into dated ``daily_returns`` (last equity per UTC day, as sleeve_metrics does).

    The allocator's risk-parity correlations read ``daily_returns`` first, so they must see simulated days.
    """

    def __init__(self, sleeves: dict[str, dict[str, Any]], names: Any, start_ms: int) -> None:
        day = _utc_day(start_ms)
        # name -> [open day, its latest equity, previous day's closing equity]
        self.open: dict[str, list[Any]] = {}
        for name in names:
            info = sleeves.get(name)
            if not isinstance(info, dict) or not isinstance(info.get("daily_returns"), dict):
                continue
            eq = as_float(info.get("equity_usd"))
            r0 = info["daily_returns"].get(day)
            prev = eq / (1.0 + float(r0)) if isinstance(r0, (int, float)) and float(r0) > -1.0 else None
            self.open[name] = [day, eq, prev]

    def update(self, sleeves: dict[str, dict[str, Any]], now_ms: int) -> None:
        """Record the equity observed at ``now_ms``, after the sleeves advanced to it.

        Like ``_read_sleeve_daily_returns_and_days``, the open day's return runs to its latest
        observation, so an intraday move reaches the allocator's correlations on the same tick.
        """
        day = _utc_day(now_ms)
        for name, rec in self.open.items():
            info = sleeves[name]
            if day != rec[0]:
                if "days_tracked" in info:
                    info["days_tracked"] = as_int(info["days_tracked"]) + 1
                rec[0], rec[2] = day, rec[1]
            rec[1] = as_float(info.get("equity_usd"))
            if rec[2] is not None and rec[2] > 0:
                info["daily_returns"] = {**info["daily_returns"], rec[0]: rec[1] / rec[2] - 1.0}


def _start_peak(info: Any) -> float:
    """Peak equity implied by the sleeve's starting equity and trailing drawdown."""
    if not isinstance(info, dict):
        return 0.0
    eq = as_float(info.get("equity_usd"))
    dd = min(99.0, max(0.0, as_float(info.get("trailing_dd_pct"))))
    return eq / (1.0 - dd / 100.0)


def _max_drawdown_pct(series: list[float]) -> float:
    peak, worst = -math.inf, 0.0
    for v in series:
        peak = max(peak, v)
        if peak > 0:
            worst = max(worst, (peak - v) / peak * 100.0)
    return worst


def run_path(
    base: SimBase,
    cfg: AutopilotConfig,
    policy: PaperRiskPolicy | None,
    settings: SimSettings,
    stress: StressScenario | None,
    seed: int,
    work: Path,
    sleeves: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """One simulated future for ``cfg``; ``sleeves`` are its own starting records (default: the base's)."""
    world = build_world(base, settings, stress, seed)
    universe = cta_coins(base.data_root, cfg)
    step_h = settings.step_hours
    step_ms = int(round(step_h * HOUR_MS))
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp) / "data"
        _link_tree(base.data_root, root)
        state_dir = Path(tmp) / "state"
        shutil.copytree(base.state_dir, state_dir)
        _align_watch(state_dir, base.start_ms, base.start_ms + step_ms)
        sleeves = deepcopy(sleeves if sleeves is not None else base.sleeves)
        peaks = {name: _start_peak(sleeves.get(name)) for name in world.sleeve_returns}
        daily = _DailyBook(sleeves, world.sleeve_returns, base.start_ms)
        start_state = read_json_safe(state_dir / "state.json") or {}
        cum_cost0 = as_float(start_state.get("cum_rebalance_cost_usd"))
        bench = base.start_net_equity_usd
        ticks: list[dict[str, Any]] = []
        days_rolled = 0
        for k in range(settings.steps):
            now_ms = base.start_ms + (k + 1) * step_ms
            if k < len(world.completed_days) and world.completed_days[k] > days_rolled:
                days_rolled = world.completed_days[k]
                _roll_coin_closes(base, world, root, days_rolled)
            _advance_sleeves(sleeves, world, k, step_h, peaks)
            daily.update(sleeves, now_ms)
            _freshen_reserve_quotes(base.data_root, root, base.quote_anchor_ms or base.start_ms, now_ms)
            market = _market(base, world, k, step_h, universe)
            _sync_xs_children(base.data_root, root, sleeves, market["mids"], now_ms)
            res = run_autopilot_tick(
                data_root=root,
                state_dir=state_dir,
                cfg=cfg,
                now_ms=now_ms,
                market_snapshot=market,
                sleeve_snapshot=deepcopy(sleeves),
                risk_policy=policy,
            )
            st = res.get("state") or {}
            # A skipped tick returns the previous accepted state: its decision telemetry is not this step's.
            accepted = res.get("status") != "duplicate_tick_skipped" and as_int(st.get("last_tick_ms")) == now_ms
            rt = dict_or_empty(st.get("risk_telemetry")) if accepted else {}
            bench *= 1.0 + float(world.tier0_apr[k]) / 100.0 * step_h / HOURS_PER_YEAR
            ticks.append(
                {
                    "step": k + 1,
                    "hours": (k + 1) * step_h,
                    "status": (res.get("status") or "ok") if accepted else "duplicate_tick_skipped",
                    "net_equity_usd": as_float(st.get("net_equity_usd")),
                    "tier0_benchmark_usd": bench,
                    "tier0_apr_pct": float(world.tier0_apr[k]),
                    "rebalanced": bool(rt.get("rebalanced_this_tick")),
                    "skip_reason": str(rt.get("rebalance_skip_reason") or "") if accepted else "tick_skipped",
                    "derisk_donors": list(rt.get("rebalance_derisk_donors") or []),
                    "cum_rebalance_cost_usd": as_float(st.get("cum_rebalance_cost_usd")) - cum_cost0,
                    "weights": {
                        str(n): round(as_float(w), 5)
                        for n, w in dict_or_empty(st.get("actual_weights")).items()
                        if as_float(w) > 1e-6
                    },
                }
            )
    return _summarize_path(ticks, base.start_net_equity_usd, settings, seed)


def _summarize_path(ticks: list[dict[str, Any]], start_eq: float, settings: SimSettings, seed: int) -> dict[str, Any]:
    days = settings.steps * settings.step_hours / 24.0
    eq = [start_eq, *[t["net_equity_usd"] for t in ticks]]
    final, bench = eq[-1], ticks[-1]["tier0_benchmark_usd"] if ticks else start_eq
    rebal_hours = [t["hours"] for t in ticks if t["rebalanced"]]
    mean_w: Counter[str] = Counter()
    for t in ticks:
        mean_w.update(t["weights"])
    return {
        "seed": seed,
        "final_net_equity_usd": round(final, 2),
        "net_return_pct": round((final / start_eq - 1.0) * 100.0, 4) if start_eq > 0 else 0.0,
        "net_apr_pct": round((final / start_eq - 1.0) * 100.0 * 365.0 / days, 3) if start_eq > 0 else 0.0,
        "excess_vs_tier0_usd": round(final - bench, 2),
        "excess_vs_tier0_apr_pp": round((final - bench) / start_eq * 100.0 * 365.0 / days, 3) if start_eq > 0 else 0.0,
        "max_drawdown_pct": round(_max_drawdown_pct(eq), 4),
        "rebalances": len(rebal_hours),
        "first_rebalance_hours": rebal_hours[0] if rebal_hours else None,
        "rebalance_cost_usd": round(ticks[-1]["cum_rebalance_cost_usd"], 2) if ticks else 0.0,
        "skip_reasons": dict(Counter(t["skip_reason"] for t in ticks if t["skip_reason"] and not t["rebalanced"])),
        "derisk_donors": dict(Counter(d for t in ticks for d in t["derisk_donors"])),
        "final_weights": ticks[-1]["weights"] if ticks else {},
        "mean_weights": {k: round(v / max(1, len(ticks)), 5) for k, v in mean_w.items()},
        "ticks": ticks,
    }


# --- orchestration ---------------------------------------------------------------------------------------------


def _path_job(args: tuple[Any, ...]) -> tuple[str, str, int, dict[str, Any]]:
    label, scenario, idx, base, cfg, policy, settings, stress, seed, work, sleeves = args
    return label, scenario, idx, run_path(base, cfg, policy, settings, stress, seed, work, sleeves)


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    return {f"p{int(q * 100)}": round(float(np.quantile(arr, q)), 3) for q in QUANTILES} | {
        "mean": round(float(arr.mean()), 3)
    }


def summarize_runs(paths: list[dict[str, Any]], settings: SimSettings) -> dict[str, Any]:
    first = [p["first_rebalance_hours"] for p in paths if p["first_rebalance_hours"] is not None]
    skips: Counter[str] = Counter()
    donors: Counter[str] = Counter()
    final_w: Counter[str] = Counter()
    mean_w: Counter[str] = Counter()
    for p in paths:
        skips.update(p["skip_reasons"])
        donors.update(p["derisk_donors"])
        final_w.update(p["final_weights"])
        mean_w.update(p["mean_weights"])
    n = max(1, len(paths))
    return {
        "paths": len(paths),
        "net_apr_pct": _quantiles([p["net_apr_pct"] for p in paths]),
        "excess_vs_tier0_usd": _quantiles([p["excess_vs_tier0_usd"] for p in paths]),
        "excess_vs_tier0_apr_pp": _quantiles([p["excess_vs_tier0_apr_pp"] for p in paths]),
        "prob_beats_tier0": round(sum(p["excess_vs_tier0_usd"] > 0 for p in paths) / n, 3),
        "max_drawdown_pct": _quantiles([p["max_drawdown_pct"] for p in paths]),
        "rebalances_per_path": _quantiles([float(p["rebalances"]) for p in paths]),
        "rebalance_cost_usd": _quantiles([p["rebalance_cost_usd"] for p in paths]),
        "share_paths_rebalanced": round(len(first) / n, 3),
        "first_rebalance_hours": _quantiles([float(h) for h in first]),
        "share_rebalanced_within_24h": round(sum(h <= 24.0 for h in first) / n, 3),
        "skip_reasons": dict(skips.most_common()),
        "derisk_donor_ticks": dict(donors.most_common()),
        "final_weights_mean": {k: round(v / n, 4) for k, v in sorted(final_w.items(), key=lambda kv: -kv[1])},
        "time_weights_mean": {k: round(v / n, 4) for k, v in sorted(mean_w.items(), key=lambda kv: -kv[1])},
    }


def paired_delta(base_paths: list[dict[str, Any]], cand_paths: list[dict[str, Any]]) -> dict[str, Any]:
    """Candidate minus baseline on identical simulated futures."""
    deltas = [c["excess_vs_tier0_usd"] - b["excess_vs_tier0_usd"] for b, c in zip(base_paths, cand_paths, strict=True)]
    reb = [c["rebalances"] - b["rebalances"] for b, c in zip(base_paths, cand_paths, strict=True)]
    return {
        "delta_excess_usd": _quantiles(deltas),
        "prob_candidate_better": round(sum(d > 0 for d in deltas) / max(1, len(deltas)), 3),
        "delta_rebalances": _quantiles([float(r) for r in reb]),
    }


def run_scenarios(
    data_root: Path,
    out_dir: Path,
    *,
    cfg: AutopilotConfig,
    candidate: AutopilotConfig | None = None,
    policy: PaperRiskPolicy | None = None,
    settings: SimSettings = SimSettings(),
    stresses: tuple[StressScenario, ...] = DEFAULT_STRESSES,
) -> dict[str, Any]:
    """Run every scenario for the baseline (and candidate) config; write ``summary.json`` + ``paths.json``."""
    source, target = data_root.resolve(), out_dir.resolve()
    if target.is_relative_to(source) and not target.is_relative_to(source / "hl_autopilot_scenarios"):
        raise ValueError("Refusing to write scenario reports into paper inputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = {"baseline": cfg, **({"candidate": candidate} if candidate is not None else {})}
    with tempfile.TemporaryDirectory(prefix="hl_ap_scenarios_") as tmp:
        work = Path(tmp)
        base = prepare_base(data_root, work / "base", cfg, capture_ms=settings.capture_ms)
        # One set of futures for every config: prices for the union of their CTA universes.
        held = _held_cta_symbols(base)
        coins = tuple(sorted(held | {c for conf in configs.values() for c in cta_coins(base.data_root, conf)}))
        if set(coins) != set(base.price_history):
            history, dates = _price_history(base.data_root, coins)
            base = replace(base, price_history=history, price_dates=dates)
        missing_prices = _check_price_coverage(base, cta_coins(base.data_root, cfg), coins, held)
        before = _inventory(base.data_root)
        # Config-dependent sleeve metadata (readiness caps, default reserve rates) per config.
        starts = {
            label: base.sleeves if label == "baseline" else config_sleeves(base.data_root, base.state_dir, conf)
            for label, conf in configs.items()
        }
        # Path i draws the same random future in every scenario (the stresses only reshape it from
        # their start) and for every config, so differences isolate the stress or config effect.
        path_seeds = np.random.SeedSequence(settings.seed).generate_state(max(1, settings.paths, settings.stress_paths))
        plan: list[tuple[str, StressScenario | None, int]] = [("bootstrap", None, settings.paths)]
        plan += [(s.name, s, settings.stress_paths) for s in stresses if settings.stress_paths > 0]
        jobs = []
        for scen_name, stress, count in plan:
            for i in range(count):
                for label, c in configs.items():
                    jobs.append(
                        (label, scen_name, i, base, c, policy, settings, stress, int(path_seeds[i]), work, starts[label])
                    )
        workers = settings.workers or max(1, (os.cpu_count() or 2) - 1)
        results: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
        if workers == 1:
            outputs = [_path_job(j) for j in jobs]
        else:
            # spawn, not fork: the caller may hold threads (an HTTP client, pyarrow), and a forked child can deadlock.
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                outputs = list(pool.map(_path_job, jobs, chunksize=1))
        for label, scen_name, i, path in outputs:
            results.setdefault((label, scen_name), {})[i] = path
        if _inventory(base.data_root) != before:
            raise RuntimeError("scenario run modified its frozen inputs")
        quote_driven = sleeve_tracks(base, settings.step_hours)[1]
        start_ms = base.start_ms
        start_eq = base.start_net_equity_usd
        base_t0 = as_float((base.sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"))

    scenarios: dict[str, Any] = {}
    all_paths: dict[str, Any] = {}
    for scen_name, stress, _count in plan:
        entry: dict[str, Any] = {
            "description": stress.description if stress else "Будущее как прошлое: совместный блочный бутстрэп треков рукавов и цен",
        }
        ordered: dict[str, list[dict[str, Any]]] = {}
        for label in configs:
            paths = [results[(label, scen_name)][i] for i in sorted(results.get((label, scen_name), {}))]
            ordered[label] = paths
            entry[label] = summarize_runs(paths, settings)
            all_paths[f"{scen_name}/{label}"] = paths
        if candidate is not None:
            entry["candidate_minus_baseline"] = paired_delta(ordered["baseline"], ordered["candidate"])
        scenarios[scen_name] = entry
    changed = (
        {f.name: getattr(candidate, f.name) for f in fields(AutopilotConfig) if getattr(candidate, f.name) != getattr(cfg, f.name)}
        if candidate is not None
        else {}
    )
    summary = {
        "start_ms": start_ms,
        "start_net_equity_usd": round(start_eq, 2),
        "tier0_apr_pct_at_start": base_t0,
        "settings": {f.name: getattr(settings, f.name) for f in fields(SimSettings)},
        "risk_policy": "custom" if policy is not None else None,
        "candidate_changes": {k: list(v) if isinstance(v, tuple) else v for k, v in changed.items()},
        "quote_driven_sleeves": quote_driven,
        "symbols_without_prices": missing_prices,
        "quote_anchor_ms": base.quote_anchor_ms,
        "scenarios": scenarios,
    }
    write_json_atomic(out_dir / "summary.json", summary)
    write_json_atomic(out_dir / "paths.json", all_paths)
    # Replace the directory entry, never follow a report symlink into a source ledger.
    with tempfile.TemporaryDirectory(dir=out_dir) as staging:
        report = Path(staging) / "report.md"
        report.write_text(format_report(summary), encoding="utf-8")
        report.replace(out_dir / "report.md")
    return summary


# --- report ----------------------------------------------------------------------------------------------------


def format_report(summary: dict[str, Any]) -> str:
    s = summary["settings"]
    lines = [
        "# Сценарии Autopilot",
        "",
        f"Старт: NAV ${summary['start_net_equity_usd']:,.0f}, Tier-0 {summary['tier0_apr_pct_at_start']:.2f}%. "
        f"Горизонт {s['horizon_days']:g} дн., шаг {s['step_hours']:g} ч, seed {s['seed']}.",
        "",
        "Это проверка решений аллокатора на смоделированном будущем, а не прогноз цены: доходности рукавов "
        "берутся из их собственной короткой истории, хвосты — из стресс-сценариев.",
        "",
    ]
    if summary.get("quote_driven_sleeves"):
        lines += [
            "Мало истории для бутстрэпа (доходность = котировка APR + стресс): "
            + ", ".join(f"`{n}`" for n in summary["quote_driven_sleeves"]),
            "",
        ]
    if summary.get("symbols_without_prices"):
        lines += [
            "Нет дневных цен в кэше (CTA их не торгует, как и живой тик): "
            + ", ".join(f"`{c}`" for c in summary["symbols_without_prices"]),
            "",
        ]
    if summary.get("candidate_changes"):
        lines += ["Кандидат меняет: " + ", ".join(f"`{k}={v}`" for k, v in summary["candidate_changes"].items()), ""]
    for name, entry in summary["scenarios"].items():
        lines += [f"## {name}", "", entry["description"], ""]
        labels = [lb for lb in ("baseline", "candidate") if lb in entry]
        lines += [
            "| Показатель | " + " | ".join(labels) + " |",
            "|---|" + "---|" * len(labels),
        ]

        cols = [entry[lb] for lb in labels]

        def row(title: str, fn: Any, cols: list[dict[str, Any]] = cols, out: list[str] = lines) -> None:
            out.append(f"| {title} | " + " | ".join(fn(e) for e in cols) + " |")

        row("Путей", lambda e: str(e["paths"]))
        row("Превышение над Tier-0, $ (p5 / p50 / p95)", lambda e: "{} / {} / {}".format(*(f"{e['excess_vs_tier0_usd'].get(k, 0):+,.0f}" for k in ("p5", "p50", "p95"))))
        row("Превышение над Tier-0, п.п. APR (p50)", lambda e: f"{e['excess_vs_tier0_apr_pp'].get('p50', 0):+.2f}")
        row("Доля путей, где фонд обгоняет Tier-0", lambda e: f"{e['prob_beats_tier0'] * 100:.0f}%")
        row("Net APR (p5 / p50 / p95)", lambda e: "{} / {} / {}".format(*(f"{e['net_apr_pct'].get(k, 0):.1f}%" for k in ("p5", "p50", "p95"))))
        row("Макс. просадка p95", lambda e: f"{e['max_drawdown_pct'].get('p95', 0):.2f}%")
        row("Ребалансов на путь (p50)", lambda e: f"{e['rebalances_per_path'].get('p50', 0):.0f}")
        row("Первый ребаланс через, ч (p50)", lambda e: f"{e['first_rebalance_hours'].get('p50', 0):.0f}" if e["first_rebalance_hours"] else "нет")
        row("Ребаланс в первые 24 ч", lambda e: f"{e['share_rebalanced_within_24h'] * 100:.0f}%")
        row("Стоимость ребалансов, $ (p50)", lambda e: f"{e['rebalance_cost_usd'].get('p50', 0):,.0f}")
        lines.append("")
        for lb in labels:
            top = list(entry[lb]["time_weights_mean"].items())[:8]
            lines.append(f"Средние веса ({lb}): " + ", ".join(f"{k} {v * 100:.1f}%" for k, v in top))
            skips = list(entry[lb]["skip_reasons"].items())[:4]
            if skips:
                lines.append(f"Причины пропуска ребаланса ({lb}): " + ", ".join(f"{k} ×{v}" for k, v in skips))
        if "candidate_minus_baseline" in entry:
            d = entry["candidate_minus_baseline"]
            lines.append(
                "Кандидат минус база на тех же путях: превышение p5/p50/p95 "
                + " / ".join(f"{d['delta_excess_usd'].get(k, 0):+,.0f}$" for k in ("p5", "p50", "p95"))
                + f", кандидат лучше в {d['prob_candidate_better'] * 100:.0f}% путей"
            )
        lines.append("")
    return "\n".join(lines) + "\n"
