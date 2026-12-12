"""Ultra-Liquid Cross-Sectional 24h BTC-Residual Reversal + Dislocation Paper Sleeve (HyperCore).

Single-venue unified cross-margin market-neutral alpha sleeve empirically validated on 100d real
Hyperliquid hourly candles and funding history (Train +119.6% Sh 4.19 -> Crash OOS +70.7% Sh 3.08
under dynamic per-coin impact-spread slippage; near-zero correlation to BTC (+0.05) and Stat-Arb
(+0.04..+0.08)).

Design invariants:
- Ultra-liquid universe only (OI >= $10M, 24h vol >= $10M, live impact spread <= 12 bps) to prevent
  microcap manipulation / slippage decay.
- Strictly causal signal: 80% 24h BTC-residual return reversal (168h rolling OLS beta) + 10%
  funding-rate shock (8h - 168h mean) + 10% mark-oracle premium dislocation (4h - 72h mean).
  Never uses raw funding levels or raw premium levels (which failed OOS).
- Dollar-neutral and BTC-beta-neutral via Gram-Schmidt projection + inverse-volatility scaling,
  EMA weight smoothing, and turnover deadbands.
- Hourly mark-to-market + exact integer-hour funding settlement with zero rebalance churn between
  scheduled 12h (or 8h) rebalances; idle cash swept to Tier-0 lending reserve.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd

from hl_quant import persistence_clock as pc
from hl_quant.hl_diagnostics_doctor import compute_config_hash, current_build_sha
from hl_quant.hl_payback import (
    accrue_idle_cash_reserve_yield,
    apply_idle_cash_reserve_sweep_to_state,
)
from hl_quant.hl_portfolio_netting import SleeveOrderIntent
from hl_quant.hl_promoted_alpha_pool import (
    PromotedAlphaPoolSnapshot,
    evaluate_promoted_alpha_pool_snapshot,
)
from hl_quant.hl_rl_alpha_ensemble import (
    RLAlphaEnsembleConfig,
    compute_rl_alpha_ensemble_snapshot,
)
from hl_quant.hl_telemetry_diagnostics import (
    append_trade_timeline_snapshot,
    finalize_closed_position_timeline,
    record_gate_rejection,
    stamp_strategy_tick_artifacts,
    update_position_excursion,
)
from hl_quant.instrument_registry import compute_rolling_btc_betas
from hl_quant.common.io import write_json_atomic
from hl_quant.common.state_io import read_state
from hl_quant.common.num import as_float, opt_finite_float

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
NAV_GUARD_CONFIRM_MS = 300_000
MS_PER_HOUR = 3_600_000
DEFAULT_XSEC_CACHE_FRESH_TTL_MS = 600_000
DEFAULT_XS_BLACKLISTED_COINS: tuple[str, ...] = (
    "WLFI",
    "TRUMP",
    "FARTCOIN",
    "PUMP",
    "MELANIA",
    "LIT",
)


def _fmt_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _fmt_iso_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _int_safe(val: object, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return int(f) if math.isfinite(f) else default


@dataclass(frozen=True, slots=True)
class XSecAlphaConfig:
    """Configuration for the HyperCore Ultra-Liquid Cross-Sectional Alpha Paper Sleeve."""

    starting_capital_usd: float = 50_000.0
    target_gross_leverage: float = 1.5  # 0.75x long + 0.75x short on unified HyperCore cross-margin
    max_gross_leverage: float = 2.0
    per_leg_margin_leverage: float = 3.0  # locks gross_notional / 3.0 margin; rest swept to Tier-0
    min_oi_usd: float = 10_000_000.0
    min_day_vol_usd: float = 10_000_000.0
    max_impact_spread_bps: float = 12.0
    min_active_coins: int = 8
    max_single_coin_weight: float = 0.15  # max |notional| / equity per coin (before gross cap)
    max_effective_coin_weight: float = 0.12  # hardened NAV cap on >=15-coin live baskets & liquidity-scaled tier
    max_coin_daily_vol_risk_pct: float = 0.015  # max 24h daily 1-sigma vol risk per coin (|w| * vol_24h <= 1.5% NAV)
    max_coin_oi_share: float = 0.01  # never exceed 1% of coin OI
    max_coin_adv_share: float = 0.002  # never exceed 0.2% of 24h ADV
    liquidity_cap_oi_usd: float = 20_000_000.0  # full-weight OI floor ($20M) for liquidity-scaled cap
    liquidity_cap_day_vol_usd: float = 20_000_000.0  # full-weight 24h ADV floor ($20M) for liquidity-scaled cap
    rebalance_interval_hours: float = 12.0  # 12h sweet spot: Sh 4.19 Tr / 3.08 OOS / 3.85 1h-lag
    signal_lookback_hours: int = 24
    beta_lookback_hours: int = 168
    vol_lookback_hours: int = 72
    rev_weight: float = 0.80
    funding_shock_weight: float = 0.10
    premium_disloc_weight: float = 0.10
    us_session_weight: float = 0.0  # > 0 adds 14d US-session (13-21 UTC) BTC-residual momentum
    vol_surge_weight: float = 0.0  # > 0 adds log(MA_short(vol_usd) / MA_long(vol_usd)) high-volume premium
    us_session_lookback_hours: int = 336
    us_session_start_utc: int = 13
    us_session_end_utc: int = 21
    vol_surge_short_hours: int = 12
    vol_surge_long_hours: int = 168
    clv_pressure_weight: float = 0.0  # > 0 adds 14d unweighted mean Close Location Value ((2C-H-L)/(H-L))
    clv_lookback_hours: int = 336
    nfrc_weight: float = 0.0  # > 0 adds 30d Spot-vs-Perp Funding Decoupling -corr(r_resid_8h, fund_8h)
    nfrc_horizon_hours: int = 8
    nfrc_lookback_hours: int = 720
    var_ratio_weight: float = 0.0  # > 0 adds 14d multi-horizon Lo-MacKinlay variance ratio on BTC-residual returns
    var_ratio_lookback_hours: int = 336
    var_ratio_horizons: tuple[int, ...] = (4, 8)
    use_rank_normalization: bool = False  # Optional [-1, +1] cross-sectional rank normalization for outlier resilience
    weight_ema_alpha: float = 0.45
    rebalance_deadband_frac: float = 0.025  # skip coin delta < 2.5% of equity unless exiting
    relative_no_trade_buffer_frac: float = 0.25  # skip same-side resize < 25% of leg size
    max_post_deadband_net_delta_frac: float = 0.0075  # re-center skipped/overweight legs if |net_delta|/eq > 0.75%
    max_post_deadband_net_beta: float = 0.05  # re-center BTC-beta residual if |net_beta| > 0.05
    drift_recenter_net_delta_frac: float = 0.025  # inter-rebalance MTM drift trigger (well below 5% INV-08 limit)
    exit_impact_spread_mult: float = 1.75  # entry/exit spread hysteresis so transient widening doesn't force-close open legs
    min_position_notional_usd: float = 250.0
    min_rebalance_notional_usd: float = 50.0  # suppress dust same-side resize deltas < $50 unless closing/flipping or required for neutrality
    per_coin_stop_loss_bps: float = 1200.0  # hard ceiling: close a coin once BTC-residual MTM loss breaches -1200 bps; the vol-scaled stop can only tighten it
    per_coin_stop_cooldown_hours: float = 6.0  # cooldown before re-entering a coin closed by per-coin stop-loss
    # Stale-loser time stop: once a leg has been held >= stale_loser_hours, its hard stop tightens to
    # stale_loser_stop_bps (it can only tighten per_coin_stop_loss_bps, never loosen it). Legs that keep
    # bleeding for days (ZEC -1318 USD after 144h on 2026-12-11) are cut near -600 bps instead of -1200 bps.
    # stale_loser_hours <= 0 or stale_loser_stop_bps <= 0 disables it.
    stale_loser_hours: float = 48.0
    stale_loser_stop_bps: float = 600.0
    use_vol_scaled_soft_trim: bool = True  # Vol-scaled 50% soft trim at -soft_trim_sigma*sigma and full stop at -hard_stop_sigma*sigma
    soft_trim_sigma: float = 3.0  # Horizon volatility multiple triggering 50% soft trim (PARTIAL_CLOSE / per_coin_soft_trim)
    hard_stop_sigma: float = 4.5  # Horizon volatility multiple triggering 100% hard stop-loss (per_coin_stop_loss)
    soft_trim_fraction: float = 0.50  # Fraction of leg trimmed on soft-trim breach
    soft_trim_min_bps: float = 350.0  # Sensible lower floor (bps) for vol-scaled soft trim
    soft_trim_max_bps: float = 1600.0  # Sensible upper cap (bps) for vol-scaled soft trim
    hard_stop_min_bps: float = 500.0  # Sensible lower floor (bps) for vol-scaled hard stop
    hard_stop_max_bps: float = 2400.0  # Upper cap (bps) for vol-scaled hard stop (per_coin_stop_loss_bps still binds first)
    maker_fee_bps: float = 1.5
    taker_fee_bps: float = 4.5
    min_slippage_bps: float = 1.5
    use_maker_alo: bool = True
    btc_beta_neutralize: bool = True
    # Short-leg asymmetry controls (all opt-in, default off -> byte-identical legacy sizing):
    alt_index_neutralize: bool = False  # add sum(w * gamma_alt) = 0: neutral to the BTC-residual equal-weight alt index
    vol_parity_legs: bool = False  # add sum(w * sigma) = 0: long and short legs carry equal sum(|w| * sigma)
    max_short_coin_vol_24h_daily: float = 0.0  # > 0 forbids new short weight on coins whose 24h daily sigma exceeds it
    enable_dvol_spike_guard: bool = False  # Opt-in defensive Deribit BTC DVOL spike cut (validated for xs_session_vol)
    dvol_spike_level: float = 65.0  # Static DVOL fallback cap when 24h baseline is missing
    dvol_spike_24h_ratio: float = 1.15  # Relative 24h spike trigger (dvol_24h_ratio > 1.15) when 24h baseline available
    dvol_spike_ratio_min_level: float = 48.0  # Absolute DVOL floor for 24h ratio trigger (avoids calm 30->34 false cuts)
    dvol_extreme_panic_level: float = 95.0  # Extreme panic absolute ceiling that always fires even with stable 24h ratio
    use_relative_dvol_guard: bool = True  # Use relative 24h ratio when baseline present; fallback to static cap if missing or > dvol_extreme_panic_level
    dvol_spike_gross_scale: float = 0.40
    min_tick_interval_ms: int = 600_000  # 10m idempotency guard
    max_tick_nav_jump_pct: float = 8.0
    dd_half_leverage_pct: float = 8.0
    dd_halt_entries_pct: float = 12.0
    idle_cash_lending_apr_pct: float | None = None
    margin_buffer_share: float = 0.05
    blacklisted_coins: tuple[str, ...] = DEFAULT_XS_BLACKLISTED_COINS
    min_expected_edge_to_cost_ratio: float = 0.0
    use_rl_alpha_ensemble: bool = False  # Opt-in verified 4-champion multi-family orthogonal neutral alpha ensemble
    use_promoted_alpha_pool: bool = False  # Opt-in daily-replenished sandboxed promoted neutral alpha pool
    promoted_alpha_registry_dir: str | None = None
    rl_ensemble_lookback_hours: int = 408  # 17d lookback so 336h funding-factor & beta windows warm up cleanly
    enable_realistic_alo_fill_model: bool = False  # Model <100% passive ALO fill rate + adverse-selection / missed-fill penalty
    strategy_id: str = "xsec_alpha_paper"

    def __post_init__(self) -> None:
        if self.blacklisted_coins is None:
            object.__setattr__(self, "blacklisted_coins", DEFAULT_XS_BLACKLISTED_COINS)

    @property
    def base_fee_bps(self) -> float:
        return self.maker_fee_bps if self.use_maker_alo else self.taker_fee_bps


def default_rl_alpha_ensemble_config() -> XSecAlphaConfig:
    """Live-calibrated config upgrading ``xsec_alpha_paper`` to the 4-champion neutral alpha ensemble."""
    return XSecAlphaConfig(
        target_gross_leverage=1.8,
        min_oi_usd=5_000_000.0,
        min_day_vol_usd=5_000_000.0,
        max_impact_spread_bps=15.0,
        rebalance_interval_hours=6.0,
        weight_ema_alpha=0.55,
        margin_buffer_share=0.02,
        per_coin_stop_loss_bps=1200.0,
        per_coin_stop_cooldown_hours=4.0,
        use_rl_alpha_ensemble=True,
        rl_ensemble_lookback_hours=408,
        strategy_id="xsec_alpha_paper",
    )


def _compute_coin_liquidity_cap(
    ctx: dict[str, Any] | None,
    *,
    cfg: XSecAlphaConfig,
    equity_usd: float | None = None,
    n_eligible: int = 0,
) -> float:
    """Resolve effective per-coin weight cap combining NAV cap, $20M OI/ADV liquidity scaling, and OI/ADV share."""
    cap_w = max(0.0, float(cfg.max_single_coin_weight))
    eff_cap_w = max(0.0, float(cfg.max_effective_coin_weight))
    if eff_cap_w > 0.0 and n_eligible >= 15:
        cap_w = min(cap_w, eff_cap_w)
    if isinstance(ctx, dict):
        c_oi = as_float(ctx.get("oi_usd"), 0.0)
        c_vol = as_float(ctx.get("day_vol_usd"), 0.0)
        oi_floor = float(cfg.liquidity_cap_oi_usd)
        vol_floor = float(cfg.liquidity_cap_day_vol_usd)
        oi_ratio = min(1.0, c_oi / oi_floor) if (c_oi > 0.0 and oi_floor > 0.0) else 1.0
        vol_ratio = min(1.0, c_vol / vol_floor) if (c_vol > 0.0 and vol_floor > 0.0) else 1.0
        liq_scale = max(0.25, min(oi_ratio, vol_ratio))
        if liq_scale < 1.0 and eff_cap_w > 0.0:
            cap_w = min(cap_w, eff_cap_w * liq_scale)
        if equity_usd is not None and equity_usd > 0.0:
            if cfg.max_coin_oi_share > 0.0 and c_oi > 0.0:
                cap_w = min(cap_w, (c_oi * cfg.max_coin_oi_share) / float(equity_usd))
            if cfg.max_coin_adv_share > 0.0 and c_vol > 0.0:
                cap_w = min(cap_w, (c_vol * cfg.max_coin_adv_share) / float(equity_usd))
    return cap_w


def estimate_passive_alo_fill_probability(imp_bps: float) -> float:
    """Estimate realistic passive Post-Only ALO queue fill probability in ``[0.35, 0.85]`` from impact spread."""
    clean_imp = max(0.0, as_float(imp_bps, 2.0))
    return round(max(0.35, min(0.85, 0.85 - 0.03 * clean_imp)), 4)


def _compute_one_way_cost_bps(cfg: XSecAlphaConfig, imp_bps: float) -> tuple[float, float, float]:
    """Return ``(fee_bps, slippage_bps, one_way_bps)`` for ALO maker or IOC taker execution."""
    fee_bps = float(cfg.base_fee_bps)
    if cfg.use_maker_alo:
        if cfg.enable_realistic_alo_fill_model:
            p_alo = estimate_passive_alo_fill_probability(imp_bps)
            eff_imp = max(0.0, float(imp_bps))
            slippage_bps = round(
                max(
                    float(cfg.min_slippage_bps),
                    p_alo * 0.35 * eff_imp + (1.0 - p_alo) * 0.60 * max(eff_imp, 2.0),
                ),
                4,
            )
            fee_bps = round(
                p_alo * float(cfg.maker_fee_bps) + (1.0 - p_alo) * float(cfg.taker_fee_bps),
                4,
            )
        else:
            slippage_bps = (
                min(float(cfg.min_slippage_bps), 0.25 * imp_bps)
                if imp_bps > 0.0
                else float(cfg.min_slippage_bps)
            )
    else:
        slippage_bps = max(float(cfg.min_slippage_bps), 0.5 * imp_bps)
    return fee_bps, slippage_bps, fee_bps + slippage_bps


def _compute_coin_btc_betas(
    candles_by_coin: dict[str, list[dict[str, Any]]] | None,
    coins: Iterable[str],
    *,
    now_ms: int,
    beta_lookback_hours: int = 168,
) -> dict[str, float]:
    """Compute trailing rolling OLS BTC betas for ``coins`` from closed hourly candles."""
    return compute_rolling_btc_betas(
        candles_by_coin,
        coins,
        now_ms=now_ms,
        beta_lookback_hours=beta_lookback_hours,
    )


_XSEC_LEDGER_LOCKS_GUARD = threading.Lock()
_XSEC_LEDGER_THREAD_LOCKS: dict[str, threading.Lock] = {}


@contextmanager
def _xsec_ledger_lock(state_dir: Path) -> Iterator[None]:
    """Serialize in-process and cross-process XS ledger ticks (hourly/15m + meta-combiner)."""
    state_dir.mkdir(parents=True, exist_ok=True)
    key = str(state_dir.resolve())
    with _XSEC_LEDGER_LOCKS_GUARD:
        t_lock = _XSEC_LEDGER_THREAD_LOCKS.setdefault(key, threading.Lock())
    t_lock.acquire()
    fd = -1
    try:
        try:
            import fcntl

            fd = os.open(state_dir / ".ledger.lock", os.O_RDWR | os.O_CREAT, 0o644)
            fcntl.flock(fd, fcntl.LOCK_EX)
        except (ImportError, OSError):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = -1
        yield
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        t_lock.release()


def _append_parquet_atomic(path: Path, rows: list[dict[str, Any]]) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return pd.read_parquet(path) if path.is_file() else pd.DataFrame()
    new_df = pd.DataFrame(rows)
    if path.is_file():
        try:
            old_df = pd.read_parquet(path)
            out_df = pd.concat([old_df, new_df], ignore_index=True)
        except Exception:
            out_df = new_df
    else:
        out_df = new_df
    tmp = path.with_suffix(".tmp.parquet")
    out_df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return out_df


def _winsorized_zscores(values: dict[str, float], clip: float = 3.0) -> dict[str, float]:
    """Cross-sectional z-scores with median/MAD fallback and winsorization."""
    if len(values) < 2:
        return {k: 0.0 for k in values}
    arr = np.array(list(values.values()), dtype=np.float64)
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if not math.isfinite(sd) or sd <= 1e-12:
        return {k: 0.0 for k in values}
    out: dict[str, float] = {}
    for k, v in values.items():
        z = (float(v) - mu) / sd
        out[k] = float(max(-clip, min(clip, z))) if math.isfinite(z) else 0.0
    return out


def _extract_closed_hourly_closes(
    candles: list[dict[str, Any]],
    *,
    now_ms: int,
) -> list[tuple[int, float]]:
    """Return sorted ``(open_ms, close_px)`` strictly for closed hourly bars <= ``now_ms``."""
    cur_hour_floor = (int(now_ms) // MS_PER_HOUR) * MS_PER_HOUR
    pts: dict[int, float] = {}
    for bar in candles:
        if not isinstance(bar, dict):
            continue
        t_open = _int_safe(bar.get("t") if "t" in bar else bar.get("ts_ms"), 0)
        t_close = _int_safe(bar.get("T"), t_open + MS_PER_HOUR - 1)
        px = as_float(bar.get("c") if "c" in bar else bar.get("close"), 0.0)
        if t_open <= 0 or px <= 0.0:
            continue
        # Strictly causal: exclude an in-progress candle whose bar end is beyond now_ms
        # unless the bar itself is strictly before the current UTC hour boundary.
        if t_open >= cur_hour_floor and t_close > now_ms:
            continue
        pts[t_open] = px
    return sorted(pts.items(), key=lambda x: x[0])


def _extract_closed_hourly_ohlc(
    candles: list[dict[str, Any]],
    *,
    now_ms: int,
) -> list[tuple[int, float, float, float]]:
    """Return sorted ``(open_ms, high, low, close)`` strictly for closed hourly bars <= ``now_ms``."""
    cur_hour_floor = (int(now_ms) // MS_PER_HOUR) * MS_PER_HOUR
    pts: dict[int, tuple[float, float, float]] = {}
    for bar in candles:
        if not isinstance(bar, dict):
            continue
        t_open = _int_safe(bar.get("t") if "t" in bar else bar.get("ts_ms"), 0)
        t_close = _int_safe(bar.get("T"), t_open + MS_PER_HOUR - 1)
        c_px = as_float(bar.get("c") if "c" in bar else bar.get("close"), 0.0)
        h_px = as_float(bar.get("h") if "h" in bar else bar.get("high"), c_px)
        l_px = as_float(bar.get("l") if "l" in bar else bar.get("low"), c_px)
        if t_open <= 0 or c_px <= 0.0 or h_px <= 0.0 or l_px <= 0.0 or h_px < l_px:
            continue
        if t_open >= cur_hour_floor and t_close > now_ms:
            continue
        pts[t_open] = (h_px, l_px, c_px)
    return [(t, v[0], v[1], v[2]) for t, v in sorted(pts.items(), key=lambda x: x[0])]


def _extract_funding_by_hour(
    rows: list[dict[str, Any]],
    *,
    now_ms: int,
) -> dict[int, float]:
    """Map UTC hour-boundary timestamp ``ms`` -> settled hourly funding rate strictly <= ``now_ms``."""
    by_hour: dict[int, float] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        ts = _int_safe(row.get("time") if "time" in row else row.get("ts_ms"), 0)
        if ts <= 0 or ts > now_ms:
            continue
        fr = opt_finite_float(row.get("fundingRate") if "fundingRate" in row else row.get("funding_rate"))
        if fr is None:
            continue
        nearest_h = int(round(ts / MS_PER_HOUR)) * MS_PER_HOUR
        bucket_ms = nearest_h if abs(ts - nearest_h) <= 300_000 else (ts // MS_PER_HOUR) * MS_PER_HOUR
        by_hour[bucket_ms] = fr
    return by_hour


def _extract_closed_hourly_volumes(
    candles: list[dict[str, Any]],
    *,
    now_ms: int,
) -> list[tuple[int, float]]:
    """Return sorted ``(open_ms, notional_vol_usd)`` strictly for closed hourly bars <= ``now_ms``."""
    cur_hour_floor = (int(now_ms) // MS_PER_HOUR) * MS_PER_HOUR
    pts: dict[int, float] = {}
    for bar in candles:
        if not isinstance(bar, dict):
            continue
        t_open = _int_safe(bar.get("t") if "t" in bar else bar.get("ts_ms"), 0)
        t_close = _int_safe(bar.get("T"), t_open + MS_PER_HOUR - 1)
        px = as_float(bar.get("c") if "c" in bar else bar.get("close"), 0.0)
        if t_open <= 0 or px <= 0.0:
            continue
        if t_open >= cur_hour_floor and t_close > now_ms:
            continue
        if "vol_usd" in bar or "quote_vol" in bar:
            vol_u = max(0.0, as_float(bar.get("vol_usd") if "vol_usd" in bar else bar.get("quote_vol"), 0.0))
        else:
            raw_v = max(0.0, as_float(bar.get("v") if "v" in bar else bar.get("volume"), 0.0))
            vol_u = raw_v * px
        pts[t_open] = vol_u
    return sorted(pts.items(), key=lambda x: x[0])


def _cross_sectional_rank_scores(raw: dict[str, float]) -> dict[str, float]:
    """Map cross-sectional factor values deterministically to centered ranks in ``[-1.0, +1.0]``."""
    if len(raw) < 2:
        return {k: 0.0 for k in raw}
    ordered = sorted(raw.items(), key=lambda kv: (float(kv[1]), kv[0]))
    n = len(ordered)
    out: dict[str, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(ordered[j + 1][1] - ordered[i][1]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + j)
        score = (2.0 * avg_rank / max(1, n - 1)) - 1.0
        for idx in range(i, j + 1):
            out[ordered[idx][0]] = float(score)
        i = j + 1
    return out


def _extract_funding_series(
    rows: list[dict[str, Any]],
    *,
    now_ms: int,
) -> tuple[list[float], list[float]]:
    """Return chronologically sorted ``(funding_rates, premiums)`` strictly <= ``now_ms``."""
    valid: list[tuple[int, float, float | None]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        ts = _int_safe(row.get("time") if "time" in row else row.get("ts_ms"), 0)
        if ts <= 0 or ts > now_ms:
            continue
        fr = opt_finite_float(row.get("fundingRate") if "fundingRate" in row else row.get("funding_rate"))
        pr = opt_finite_float(row.get("premium"))
        if fr is not None:
            valid.append((ts, fr, pr))
    valid.sort(key=lambda x: x[0])
    f_vals = [x[1] for x in valid]
    p_vals = [x[2] for x in valid if x[2] is not None]
    return f_vals, p_vals


def _compute_realized_funding_rate_sum(
    rows: list[dict[str, Any]],
    *,
    start_ms: int,
    end_ms: int,
    fallback_hourly_rate: float,
    cap_hours: float,
) -> tuple[float, int]:
    """Sum realized hourly funding rates over crossed ``:00`` settlements in ``(start_ms, end_ms]``.

    Uses realized ``fundingHistory`` rows when available for each crossed settlement hour,
    falling back to ``fallback_hourly_rate`` only for crossed hours absent from ``rows``.
    """
    settled_h = int(pc.settled_hours_between(start_ms, end_ms, cap_hours=cap_hours))
    if settled_h <= 0:
        return 0.0, 0
    end_hour = int(end_ms) // MS_PER_HOUR
    start_hour = max(int(start_ms) // MS_PER_HOUR, end_hour - settled_h)
    realized_by_hour: dict[int, float] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        ts = _int_safe(row.get("time") if "time" in row else row.get("ts_ms"), 0)
        if ts <= 0 or ts <= start_ms or ts > end_ms:
            continue
        fr = opt_finite_float(row.get("fundingRate") if "fundingRate" in row else row.get("funding_rate"))
        if fr is None:
            continue
        # Hyperliquid hourly settlements land on :00:00 (with occasional millisecond jitter).
        nearest_h = int(round(ts / MS_PER_HOUR))
        bucket_h = nearest_h if abs(ts - nearest_h * MS_PER_HOUR) <= 300_000 else (ts // MS_PER_HOUR)
        if start_hour < bucket_h <= end_hour:
            realized_by_hour[bucket_h] = fr
    total_rate = 0.0
    for h_bucket in range(start_hour + 1, end_hour + 1):
        total_rate += realized_by_hour.get(h_bucket, fallback_hourly_rate)
    return total_rate, settled_h


def _pos_margin_locked_usd(notional_usd: float, leverage: float) -> float:
    return round(abs(as_float(notional_usd, 0.0)) / max(as_float(leverage, 1.0), 1.0), 2)


def _project_dollar_and_beta_neutral(
    raw_weights: dict[str, float],
    betas: dict[str, float],
    *,
    target_gross: float,
    max_single_weight: float,
    btc_beta_neutralize: bool,
    allow_btc_hedge: bool,
    per_coin_caps: dict[str, float] | None = None,
    extra_neutral_loadings: dict[str, dict[str, float]] | None = None,
    short_side_caps: dict[str, float] | None = None,
) -> dict[str, float]:
    """Project weights onto dollar-neutral & BTC-beta-neutral subspace with per-coin caps.

    ``extra_neutral_loadings`` adds further exact linear neutrality constraints
    ``sum_i w_i * x_i = 0`` (e.g. alt-index beta, leg vol-parity); coins missing from a
    loading map get ``x_i = 0``. ``short_side_caps`` tightens the short-side bound per coin
    (``w_i >= -short_cap_i``); a zero short cap removes a coin from the basket whenever the
    projection would otherwise leave it short. Both default to ``None`` -> legacy behaviour.
    """
    if not raw_weights or target_gross <= 0.0:
        return {}
    if short_side_caps:
        # Coins whose short side is closed: iteratively drop those the projection leaves short.
        no_short = {c for c, v in short_side_caps.items() if float(v) <= 1e-9}
        dropped: set[str] = set()
        out: dict[str, float] = {}
        for _ in range(len(raw_weights) + 1):
            out = _project_dollar_and_beta_neutral_core(
                {c: v for c, v in raw_weights.items() if c not in dropped},
                betas,
                target_gross=target_gross,
                max_single_weight=max_single_weight,
                btc_beta_neutralize=btc_beta_neutralize,
                allow_btc_hedge=allow_btc_hedge and "BTC" not in dropped,
                per_coin_caps=per_coin_caps,
                extra_neutral_loadings=extra_neutral_loadings,
                short_side_caps=short_side_caps,
            )
            newly_short = {c for c, w in out.items() if c in no_short and w < 0.0}
            if not newly_short:
                return out
            dropped |= newly_short
        return {}
    return _project_dollar_and_beta_neutral_core(
        raw_weights,
        betas,
        target_gross=target_gross,
        max_single_weight=max_single_weight,
        btc_beta_neutralize=btc_beta_neutralize,
        allow_btc_hedge=allow_btc_hedge,
        per_coin_caps=per_coin_caps,
        extra_neutral_loadings=extra_neutral_loadings,
    )


def _project_dollar_and_beta_neutral_core(
    raw_weights: dict[str, float],
    betas: dict[str, float],
    *,
    target_gross: float,
    max_single_weight: float,
    btc_beta_neutralize: bool,
    allow_btc_hedge: bool,
    per_coin_caps: dict[str, float] | None = None,
    extra_neutral_loadings: dict[str, dict[str, float]] | None = None,
    short_side_caps: dict[str, float] | None = None,
) -> dict[str, float]:
    if not raw_weights or target_gross <= 0.0:
        return {}
    coins = sorted(raw_weights.keys())
    if btc_beta_neutralize and allow_btc_hedge and "BTC" not in raw_weights:
        coins = sorted(set(coins) | {"BTC"})
    n = len(coins)
    if n < 2:
        return {}
    w = np.array([float(raw_weights.get(c, 0.0)) for c in coins], dtype=np.float64)
    b = np.array([float(betas.get(c, 1.0)) for c in coins], dtype=np.float64)
    b_centered = b - np.mean(b)
    b_denom = float(np.dot(b_centered, b_centered))
    eff_cap = max(1e-6, float(max_single_weight))
    if per_coin_caps:
        cap_vec = np.array(
            [max(0.0, min(eff_cap, float(per_coin_caps.get(c, eff_cap)))) for c in coins],
            dtype=np.float64,
        )
    else:
        cap_vec = np.full(n, eff_cap, dtype=np.float64)
    if short_side_caps:
        short_cap_vec = np.array(
            [
                max(0.0, min(float(cap_vec[i]), float(short_side_caps.get(c, float(cap_vec[i])))))
                for i, c in enumerate(coins)
            ],
            dtype=np.float64,
        )
    else:
        short_cap_vec = cap_vec
    cap_sum = float(np.sum(cap_vec))
    if cap_sum <= 1e-12:
        return {}
    eff_target_gross = min(float(target_gross), cap_sum)

    # Orthonormal basis of the extra constraint loadings, orthogonalised against the dollar
    # (ones) and BTC-beta directions so the legacy projection steps stay untouched.
    extra_basis: np.ndarray | None = None
    if extra_neutral_loadings:
        base_cols = [np.ones(n, dtype=np.float64) / math.sqrt(n)]
        if btc_beta_neutralize and b_denom > 1e-10:
            base_cols.append(b_centered / math.sqrt(b_denom))
        cols: list[np.ndarray] = []
        for loading in extra_neutral_loadings.values():
            x = np.array([float(loading.get(c, 0.0)) for c in coins], dtype=np.float64)
            if not np.all(np.isfinite(x)):
                continue
            x_norm0 = float(np.linalg.norm(x))
            if x_norm0 <= 1e-12:
                continue
            for q in base_cols + cols:
                x = x - float(np.dot(x, q)) * q
            x_norm = float(np.linalg.norm(x))
            if x_norm > 1e-6 * x_norm0:
                cols.append(x / x_norm)
        # Keep at least one free dimension beyond the constraints so the basket cannot collapse.
        max_extra = max(0, n - len(base_cols) - 2)
        if cols and max_extra > 0:
            extra_basis = np.column_stack(cols[:max_extra])

    def _subspace_project(vec: np.ndarray) -> np.ndarray:
        v = vec - np.mean(vec)
        if btc_beta_neutralize and b_denom > 1e-10:
            v = v - (float(np.dot(v, b_centered)) / b_denom) * b_centered
            v = v - np.mean(v)
        if extra_basis is not None:
            v = v - extra_basis @ (extra_basis.T @ v)
        return v

    for _ in range(40):
        w = _subspace_project(w)
        gross = float(np.sum(np.abs(w)))
        if gross <= 1e-12:
            return {}
        w = w * (eff_target_gross / gross)
        if bool(np.all(w <= cap_vec + 1e-9)) and bool(np.all(w >= -short_cap_vec - 1e-9)):
            break
        w = np.clip(w, -short_cap_vec, cap_vec)

    # Final exact subspace projection + uniform scaling (preserves exact neutrality and all per-coin & OI caps)
    w = _subspace_project(w)
    gross = float(np.sum(np.abs(w)))
    if gross <= 1e-12:
        return {}
    w = w * (eff_target_gross / gross)
    abs_w = np.abs(w)
    side_cap = np.where(w < 0.0, short_cap_vec, cap_vec)
    # A coin pinned at zero cap on its side contributes no ratio (handled by the caller's drop loop).
    ratios = np.where((abs_w > 1e-12) & (side_cap > 1e-12), side_cap / np.maximum(abs_w, 1e-12), np.inf)
    min_ratio = float(np.min(ratios))
    if min_ratio < 1.0:
        w = w * max(0.0, min_ratio)
    return {c: float(w[i]) for i, c in enumerate(coins) if abs(float(w[i])) > 1e-6}


def _compute_alt_index_betas(
    resid_by_coin_ts: dict[str, dict[int, float]],
    *,
    min_overlap: int = 24,
) -> dict[str, float]:
    """OLS betas of each coin's BTC-residual hourly returns to their equal-weight cross-sectional mean.

    The equal-weight mean of BTC-residual returns is the alt-index factor left over after BTC
    neutralization; a dollar- and BTC-neutral basket that is long low-gamma / short high-gamma
    alts still carries it. Betas are clipped to ``[0, 3]`` like the BTC betas; coins with fewer
    than ``min_overlap`` aligned bars are omitted (loading 0).
    """
    coins = [c for c, rows in resid_by_coin_ts.items() if rows]
    if len(coins) < 3:
        return {}
    all_ts = sorted({t for c in coins for t in resid_by_coin_ts[c]})
    min_members = max(3, len(coins) // 2)
    index_by_ts: dict[int, float] = {}
    for t in all_ts:
        vals = [resid_by_coin_ts[c][t] for c in coins if t in resid_by_coin_ts[c]]
        if len(vals) >= min_members:
            index_by_ts[t] = float(np.mean(vals))
    out: dict[str, float] = {}
    for c in coins:
        pairs = [(index_by_ts[t], r) for t, r in resid_by_coin_ts[c].items() if t in index_by_ts]
        if len(pairs) < min_overlap:
            continue
        x = np.array([p[0] for p in pairs], dtype=np.float64)
        y = np.array([p[1] for p in pairs], dtype=np.float64)
        var_x = float(np.var(x))
        if var_x <= 1e-14:
            continue
        cov_xy = float(np.mean((x - np.mean(x)) * (y - np.mean(y))))
        g = cov_xy / var_x
        if math.isfinite(g):
            out[c] = max(0.0, min(3.0, g))
    return out


def _clamp_directional_exposure_targets(
    targets: dict[str, float],
    *,
    equity_usd: float,
    max_net_frac: float = 0.02,
    frozen_net_dollar_usd: float = 0.0,
    min_position_notional_usd: float = 250.0,
) -> dict[str, float]:
    """Clamp post-sizing targets so |net_directional_exposure| <= max_net_frac * equity_usd."""
    out = dict(targets)
    eq = max(1.0, float(equity_usd))
    max_net_usd = max(0.0, float(max_net_frac)) * eq
    for _ in range(6):
        net_dollar = sum(out.values()) + float(frozen_net_dollar_usd)
        if abs(net_dollar) <= max_net_usd + 1e-6:
            break
        changed = False
        if net_dollar > max_net_usd:
            excess = net_dollar - max_net_usd
            long_sum = sum(v for v in out.values() if v > 0.0)
            if long_sum > 1e-6:
                scale = max(0.0, (long_sum - excess) / long_sum)
                for c, v in list(out.items()):
                    if v > 0.0:
                        nv = v * scale
                        nv_clamped = nv if abs(nv) >= min_position_notional_usd else 0.0
                        if nv_clamped != v:
                            out[c] = nv_clamped
                            changed = True
        elif net_dollar < -max_net_usd:
            excess = -net_dollar - max_net_usd
            short_sum = sum(-v for v in out.values() if v < 0.0)
            if short_sum > 1e-6:
                scale = max(0.0, (short_sum - excess) / short_sum)
                for c, v in list(out.items()):
                    if v < 0.0:
                        nv = v * scale
                        nv_clamped = nv if abs(nv) >= min_position_notional_usd else 0.0
                        if nv_clamped != v:
                            out[c] = nv_clamped
                            changed = True
        if not changed:
            break
    return out


def compute_xsec_target_weights(
    *,
    live_ctxs: dict[str, dict[str, Any]],
    candles_by_coin: dict[str, list[dict[str, Any]]],
    funding_by_coin: dict[str, list[dict[str, Any]]] | None,
    now_ms: int,
    cfg: XSecAlphaConfig,
    prev_weights: dict[str, float] | None = None,
    effective_gross_leverage: float | None = None,
    equity_usd: float | None = None,
    held_coins: set[str] | frozenset[str] | None = None,
    precomputed_betas: dict[str, float] | None = None,
    cooldown_coins: set[str] | frozenset[str] | None = None,
    state_dir: Path | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute strictly causal cross-sectional target weights and diagnostic metadata."""
    bl = {str(c).strip().upper() for c in cfg.blacklisted_coins if str(c).strip()}
    cd_set = {str(c).strip().upper() for c in (cooldown_coins or ()) if str(c).strip()}
    target_gross = (
        max(0.0, min(cfg.max_gross_leverage, float(effective_gross_leverage)))
        if effective_gross_leverage is not None
        else max(0.0, min(cfg.max_gross_leverage, float(cfg.target_gross_leverage)))
    )
    if target_gross <= 1e-12:
        return {}, {
            "eligible_count": 0,
            "alpha_count": 0,
            "min_active_coins": cfg.min_active_coins,
            "gross_leverage": 0.0,
            "intentional_flatten": True,
            "reason": "zero_target_gross",
        }
    btc_series = _extract_closed_hourly_closes(candles_by_coin.get("BTC") or [], now_ms=now_ms)
    btc_by_ts = dict(btc_series)
    btc_ts = [t for t, _ in btc_series]
    btc_ret_by_ts: dict[int, float] = {}
    for i in range(1, len(btc_series)):
        t_prev, p_prev = btc_series[i - 1]
        t_cur, p_cur = btc_series[i]
        if t_cur - t_prev == MS_PER_HOUR and p_prev > 0.0 and p_cur > 0.0:
            btc_ret_by_ts[t_cur] = math.log(p_cur / p_prev)

    lb_sig = max(6, int(cfg.signal_lookback_hours))
    lb_beta = max(48, int(cfg.beta_lookback_hours))
    lb_vol = max(24, int(cfg.vol_lookback_hours))
    expected_last_ts = ((int(now_ms) // MS_PER_HOUR) - 1) * MS_PER_HOUR
    min_fresh_end_ts = expected_last_ts - MS_PER_HOUR

    if cfg.btc_beta_neutralize and (
        len(btc_series) < max(lb_sig + 2, 48)
        or len(btc_ret_by_ts) < 24
        or btc_series[-1][0] < min_fresh_end_ts
    ):
        return {}, {
            "eligible_count": 0,
            "alpha_count": 0,
            "min_active_coins": cfg.min_active_coins,
            "rejected": {"BTC": "btc_history_unavailable"},
            "reason": "btc_history_unavailable",
        }
    common_end_ts = (
        btc_series[-1][0]
        if (btc_series and btc_series[-1][0] >= min_fresh_end_ts)
        else expected_last_ts
    )

    eligible_coins: list[str] = []
    rejected: dict[str, str] = {}
    resid_rev_raw: dict[str, float] = {}
    f_shock_raw: dict[str, float] = {}
    p_disloc_raw: dict[str, float] = {}
    us_session_raw: dict[str, float] = {}
    vol_surge_raw: dict[str, float] = {}
    clv_pressure_raw: dict[str, float] = {}
    nfrc_raw: dict[str, float] = {}
    var_ratio_raw: dict[str, float] = {}
    betas: dict[str, float] = {"BTC": 1.0}
    vols: dict[str, float] = {}
    vols_24h_daily: dict[str, float] = {}
    impact_by_coin: dict[str, float] = {}
    resid_by_coin_ts: dict[str, dict[int, float]] = {}

    for raw_coin, ctx in sorted(live_ctxs.items()):
        coin = str(raw_coin).strip()
        if not coin or ":" in coin or coin.upper() in bl:
            continue
        if coin.upper() in cd_set and not (cfg.btc_beta_neutralize and coin.upper() == "BTC"):
            rejected[coin] = "stop_loss_cooldown"
            continue
        mark_px = as_float(ctx.get("mark_px"), 0.0)
        oi_usd = as_float(ctx.get("oi_usd"), 0.0)
        day_vol = as_float(ctx.get("day_vol_usd"), 0.0)
        imp_bps = opt_finite_float(ctx.get("impact_spread_bps"))
        if mark_px <= 0.0:
            rejected[coin] = "invalid_mark"
            continue
        if oi_usd < cfg.min_oi_usd:
            rejected[coin] = f"oi<{cfg.min_oi_usd/1e6:.0f}M"
            continue
        if day_vol < cfg.min_day_vol_usd:
            rejected[coin] = f"vol<{cfg.min_day_vol_usd/1e6:.0f}M"
            continue
        if imp_bps is None or imp_bps < 0.0:
            rejected[coin] = "missing_impact_spread"
            continue
        eff_max_impact = (
            cfg.max_impact_spread_bps * max(1.0, float(cfg.exit_impact_spread_mult))
            if (held_coins and coin in held_coins)
            else cfg.max_impact_spread_bps
        )
        if imp_bps > eff_max_impact:
            rejected[coin] = f"impact>{eff_max_impact:.1f}bp"
            continue
        series = _extract_closed_hourly_closes(candles_by_coin.get(coin) or [], now_ms=now_ms)
        if len(series) < max(lb_sig + 2, 48):
            rejected[coin] = "short_history"
            continue

        # Hourly log returns aligned by timestamp for rolling OLS beta & vol
        coin_rets: list[tuple[int, float]] = []
        for i in range(1, len(series)):
            t_p, p_p = series[i - 1]
            t_c, p_c = series[i]
            if t_c - t_p == MS_PER_HOUR and p_p > 0.0 and p_c > 0.0:
                coin_rets.append((t_c, math.log(p_c / p_p)))
        if len(coin_rets) < max(lb_sig, 36):
            rejected[coin] = "gappy_candles"
            continue

        recent_vol_r = [r for _, r in coin_rets[-lb_vol:]]
        recent_24h_r = [r for _, r in coin_rets[-24:]]
        vol_h = max(0.002, float(np.std(recent_vol_r))) if len(recent_vol_r) >= 12 else 0.01
        vol_24h_h = max(0.002, float(np.std(recent_24h_r))) if len(recent_24h_r) >= 12 else vol_h
        vols[coin] = max(vol_h, vol_24h_h)
        vols_24h_daily[coin] = vol_24h_h * math.sqrt(24.0)
        impact_by_coin[coin] = imp_bps

        # Rolling OLS beta vs BTC over trailing beta_lookback_hours
        if coin == "BTC":
            beta_i = 1.0
        elif precomputed_betas is not None and coin in precomputed_betas:
            beta_i = float(precomputed_betas[coin])
        else:
            paired_x: list[float] = []
            paired_y: list[float] = []
            for t_c, r_c in coin_rets[-lb_beta:]:
                r_b = btc_ret_by_ts.get(t_c)
                if r_b is not None:
                    paired_x.append(r_b)
                    paired_y.append(r_c)
            if len(paired_x) >= 24:
                x_arr = np.array(paired_x, dtype=np.float64)
                y_arr = np.array(paired_y, dtype=np.float64)
                var_x = float(np.var(x_arr))
                if var_x > 1e-12:
                    cov_xy = float(np.mean((x_arr - np.mean(x_arr)) * (y_arr - np.mean(y_arr))))
                    beta_i = max(0.0, min(3.0, cov_xy / var_x))
                else:
                    beta_i = 1.0
            elif cfg.btc_beta_neutralize:
                rejected[coin] = "insufficient_btc_overlap"
                continue
            else:
                beta_i = 1.0
        betas[coin] = beta_i
        if cfg.alt_index_neutralize and coin != "BTC":
            resid_by_coin_ts[coin] = {
                t_c: r_c - beta_i * btc_ret_by_ts[t_c]
                for t_c, r_c in coin_rets[-lb_beta:]
                if t_c in btc_ret_by_ts
            }

        # 24h BTC-residual return (strictly closed bars on a common fresh UTC endpoint)
        series_by_ts = dict(series)
        if series[-1][0] < common_end_ts or common_end_ts not in series_by_ts:
            rejected[coin] = "stale_candle_endpoint"
            continue
        t_last = common_end_ts
        p_last = series_by_ts[t_last]
        t_prev_sig = t_last - lb_sig * MS_PER_HOUR
        p_prev_sig = series_by_ts.get(t_prev_sig)
        if p_prev_sig is None or p_prev_sig <= 0.0:
            rejected[coin] = "gappy_signal_window"
            continue
        ret_sig = math.log(p_last / p_prev_sig) if p_last > 0.0 else 0.0
        btc_now = btc_by_ts.get(t_last)
        btc_prev = btc_by_ts.get(t_prev_sig)
        if btc_now is None or btc_prev is None or btc_now <= 0.0 or btc_prev <= 0.0:
            if cfg.btc_beta_neutralize:
                rejected[coin] = "unaligned_btc_window"
                continue
            if btc_ts:
                btc_now = btc_by_ts[btc_ts[-1]]
                btc_prev = btc_by_ts[btc_ts[max(0, len(btc_ts) - lb_sig - 1)]]
        btc_ret_sig = (
            math.log(btc_now / btc_prev)
            if (btc_now is not None and btc_prev is not None and btc_now > 0.0 and btc_prev > 0.0)
            else 0.0
        )
        resid_24h = ret_sig - beta_i * btc_ret_sig
        eligible_coins.append(coin)
        # Reversal factor: negate 24h residual return (short winners, long oversold)
        resid_rev_raw[coin] = -resid_24h

        # Optional Dislocation Tilt: Funding Shock (8h - 168h) & Premium Dislocation (4h - 72h)
        f_rows = (funding_by_coin or {}).get(coin) or []
        f_vals, p_vals = _extract_funding_series(f_rows, now_ms=now_ms)
        if len(f_vals) >= 24:
            short_f = float(np.mean(f_vals[-8:]))
            long_f = float(np.mean(f_vals[-min(len(f_vals), 168) :]))
            f_shock_raw[coin] = -(short_f - long_f)
        if len(p_vals) >= 24:
            short_p = float(np.mean(p_vals[-4:]))
            long_p = float(np.mean(p_vals[-min(len(p_vals), 72) :]))
            p_disloc_raw[coin] = -(short_p - long_p)

        # Optional US Institutional Session Momentum (14d 13:00-21:00 UTC BTC-residual returns / vol_72h)
        if cfg.us_session_weight > 0.0 and coin != "BTC":
            us_lb_h = max(48, int(cfg.us_session_lookback_hours))
            us_min_ts = common_end_ts - us_lb_h * MS_PER_HOUR
            us_start_h = max(0, min(23, int(cfg.us_session_start_utc)))
            us_end_h = max(us_start_h + 1, min(24, int(cfg.us_session_end_utc)))
            us_resids: list[float] = []
            for t_c, r_c in coin_rets:
                if t_c <= us_min_ts or t_c > common_end_ts:
                    continue
                h_utc = datetime.fromtimestamp(t_c / 1000.0, tz=timezone.utc).hour
                if us_start_h <= h_utc < us_end_h:
                    r_b = btc_ret_by_ts.get(t_c)
                    if r_b is None:
                        continue
                    us_resids.append(r_c - beta_i * r_b)
            min_us_bars = max(16, int((us_lb_h * (us_end_h - us_start_h) / 24.0) * 0.5))
            if len(us_resids) >= min_us_bars:
                us_session_raw[coin] = float(sum(us_resids)) / max(vol_h, 0.002)

        # Optional High-Volume Return Premium (VolSurge: log(MA_short(vol_usd) / MA_long(vol_usd)))
        if cfg.vol_surge_weight > 0.0 and coin != "BTC":
            vol_series = _extract_closed_hourly_volumes(candles_by_coin.get(coin) or [], now_ms=now_ms)
            vs_short_h = max(2, int(cfg.vol_surge_short_hours))
            vs_long_h = max(vs_short_h * 2, int(cfg.vol_surge_long_hours))
            vs_short_min = common_end_ts - vs_short_h * MS_PER_HOUR
            vs_long_min = common_end_ts - vs_long_h * MS_PER_HOUR
            v_short = [v for t_v, v in vol_series if vs_short_min < t_v <= common_end_ts]
            v_long = [v for t_v, v in vol_series if vs_long_min < t_v <= common_end_ts]
            if len(v_short) >= max(3, vs_short_h // 2) and len(v_long) >= max(24, vs_long_h // 2):
                mean_long = float(np.mean(v_long))
                if mean_long > 0.0:
                    vol_surge_raw[coin] = math.log((float(np.mean(v_short)) + 1.0) / max(1.0, mean_long))

        # Optional Close Location Value Pressure (Wave-4 Winner #1: unweighted mean_336h((2C-H-L)/(H-L)))
        if cfg.clv_pressure_weight > 0.0 and coin != "BTC":
            clv_lb_h = max(48, int(cfg.clv_lookback_hours))
            clv_min_ts = common_end_ts - clv_lb_h * MS_PER_HOUR
            ohlc_series = _extract_closed_hourly_ohlc(candles_by_coin.get(coin) or [], now_ms=now_ms)
            clv_vals: list[float] = []
            for t_b, h_px, l_px, c_px in ohlc_series:
                if t_b <= clv_min_ts or t_b > common_end_ts:
                    continue
                rng_b = h_px - l_px
                if rng_b > 1e-12:
                    clv_b = (2.0 * c_px - h_px - l_px) / rng_b
                    if math.isfinite(clv_b):
                        clv_vals.append(max(-1.0, min(1.0, clv_b)))
            min_clv_bars = max(48, clv_lb_h // 3)
            if len(clv_vals) >= min_clv_bars:
                clv_pressure_raw[coin] = float(np.mean(clv_vals))

        # Optional Spot-vs-Perp Funding Decoupling NFRC (Wave-4 Winner #2a: -corr_30d(resid_8h, fund_8h))
        if cfg.nfrc_weight > 0.0 and coin != "BTC":
            nfrc_lb_h = max(120, int(cfg.nfrc_lookback_hours))
            nfrc_h = max(2, int(cfg.nfrc_horizon_hours))
            nfrc_min_ts = common_end_ts - nfrc_lb_h * MS_PER_HOUR
            f_by_hour = _extract_funding_by_hour(f_rows, now_ms=now_ms)
            resid_by_ts: dict[int, float] = {}
            for t_c, r_c in coin_rets:
                if t_c <= nfrc_min_ts or t_c > common_end_ts:
                    continue
                r_b = btc_ret_by_ts.get(t_c)
                if r_b is not None:
                    resid_by_ts[t_c] = r_c - beta_i * r_b
            # Align each closed candle [t_c, t_c+1h) with its closing :00 funding settlement (t_c + 1h),
            # falling back to same-timestamp alignment if an external feed labels funding by candle open.
            cnt_close_align = sum(1 for t_c in resid_by_ts if (t_c + MS_PER_HOUR) in f_by_hour)
            cnt_open_align = sum(1 for t_c in resid_by_ts if t_c in f_by_hour)
            f_offset = MS_PER_HOUR if cnt_close_align >= cnt_open_align else 0
            aligned_ts = sorted(t_c for t_c in resid_by_ts if (t_c + f_offset) in f_by_hour)
            r_win_list: list[float] = []
            f_win_list: list[float] = []
            for idx_a in range(nfrc_h - 1, len(aligned_ts)):
                t_start_w = aligned_ts[idx_a - (nfrc_h - 1)]
                t_end_w = aligned_ts[idx_a]
                if t_end_w - t_start_w != (nfrc_h - 1) * MS_PER_HOUR:
                    continue
                r_sum_w = 0.0
                f_sum_w = 0.0
                for j_w in range(idx_a - nfrc_h + 1, idx_a + 1):
                    tj = aligned_ts[j_w]
                    r_sum_w += resid_by_ts[tj]
                    f_sum_w += f_by_hour[tj + f_offset]
                r_win_list.append(r_sum_w)
                f_win_list.append(f_sum_w)
            min_nfrc_pairs = max(120, nfrc_lb_h // 3)
            if len(r_win_list) >= min_nfrc_pairs:
                r_arr_n = np.array(r_win_list, dtype=np.float64)
                f_arr_n = np.array(f_win_list, dtype=np.float64)
                sd_r = float(np.std(r_arr_n))
                sd_f = float(np.std(f_arr_n))
                if sd_r > 1e-10 and sd_f > 1e-10:
                    corr_rf = float(np.mean((r_arr_n - np.mean(r_arr_n)) * (f_arr_n - np.mean(f_arr_n)))) / (sd_r * sd_f)
                    if math.isfinite(corr_rf):
                        nfrc_raw[coin] = -max(-1.0, min(1.0, corr_rf))

        # Optional Multi-Horizon Variance Ratio (Wave-4 Winner #2b: mean_k(log(Var(r_k)/(k*Var(r_1h)))) over 14d)
        if cfg.var_ratio_weight > 0.0 and coin != "BTC":
            vr_lb_h = max(48, int(cfg.var_ratio_lookback_hours))
            vr_min_ts = common_end_ts - vr_lb_h * MS_PER_HOUR
            vr_pts: list[tuple[int, float]] = []
            for t_c, r_c in coin_rets:
                if t_c <= vr_min_ts or t_c > common_end_ts:
                    continue
                r_b = btc_ret_by_ts.get(t_c)
                if r_b is not None:
                    vr_pts.append((t_c, r_c - beta_i * r_b))
            min_vr_bars = max(48, vr_lb_h // 3)
            if len(vr_pts) >= min_vr_bars:
                r1_arr = np.array([v for _, v in vr_pts], dtype=np.float64)
                var_1h = float(np.var(r1_arr))
                if math.isfinite(var_1h) and var_1h > 1e-12:
                    horizons = tuple(int(k) for k in cfg.var_ratio_horizons if int(k) >= 2) or (4, 8)
                    vr_terms: list[float] = []
                    for k_h in horizons:
                        rk_vals: list[float] = []
                        for idx_v in range(k_h - 1, len(vr_pts)):
                            if vr_pts[idx_v][0] - vr_pts[idx_v - (k_h - 1)][0] != (k_h - 1) * MS_PER_HOUR:
                                continue
                            rk_vals.append(sum(vr_pts[j_v][1] for j_v in range(idx_v - k_h + 1, idx_v + 1)))
                        if len(rk_vals) >= 32:
                            var_kh = float(np.var(np.array(rk_vals, dtype=np.float64)))
                            ratio_k = var_kh / (float(k_h) * var_1h)
                            if math.isfinite(ratio_k) and ratio_k > 0.0:
                                vr_terms.append(math.log(max(0.1, min(4.0, ratio_k))))
                    if vr_terms:
                        var_ratio_raw[coin] = float(np.mean(vr_terms))

    # Exclude BTC from alpha-signal ranking when BTC acts as dedicated beta hedge (keep if < min_active_coins)
    alpha_coins = [c for c in eligible_coins if c != "BTC"]
    btc_eligible = "BTC" in eligible_coins
    if len(alpha_coins) < cfg.min_active_coins:
        return {}, {
            "eligible_count": len(eligible_coins),
            "alpha_count": len(alpha_coins),
            "min_active_coins": cfg.min_active_coins,
            "rejected": rejected,
            "reason": "insufficient_liquid_universe",
        }

    _norm_fn = _cross_sectional_rank_scores if cfg.use_rank_normalization else _winsorized_zscores
    z_rev = _norm_fn({c: resid_rev_raw[c] for c in alpha_coins}) if cfg.rev_weight > 0.0 else {}
    use_fshock = cfg.funding_shock_weight > 0.0 and len([c for c in alpha_coins if c in f_shock_raw]) >= cfg.min_active_coins
    use_pdisloc = cfg.premium_disloc_weight > 0.0 and len([c for c in alpha_coins if c in p_disloc_raw]) >= cfg.min_active_coins
    use_us_session = cfg.us_session_weight > 0.0 and len([c for c in alpha_coins if c in us_session_raw]) >= cfg.min_active_coins
    use_vol_surge = cfg.vol_surge_weight > 0.0 and len([c for c in alpha_coins if c in vol_surge_raw]) >= cfg.min_active_coins
    use_clv_pressure = cfg.clv_pressure_weight > 0.0 and len([c for c in alpha_coins if c in clv_pressure_raw]) >= cfg.min_active_coins
    use_nfrc = cfg.nfrc_weight > 0.0 and len([c for c in alpha_coins if c in nfrc_raw]) >= cfg.min_active_coins
    use_var_ratio = cfg.var_ratio_weight > 0.0 and len([c for c in alpha_coins if c in var_ratio_raw]) >= cfg.min_active_coins
    if cfg.rev_weight <= 0.0 and cfg.funding_shock_weight > 0.0 and not use_fshock:
        return {}, {
            "eligible_count": len(eligible_coins),
            "alpha_count": len(alpha_coins),
            "funding_count": len([c for c in alpha_coins if c in f_shock_raw]),
            "min_active_coins": cfg.min_active_coins,
            "rejected": rejected,
            "reason": "insufficient_funding_history",
        }
    if (
        cfg.rev_weight <= 0.0
        and cfg.funding_shock_weight <= 0.0
        and (cfg.us_session_weight > 0.0 or cfg.vol_surge_weight > 0.0)
        and not (use_us_session or use_vol_surge)
    ):
        return {}, {
            "eligible_count": len(eligible_coins),
            "alpha_count": len(alpha_coins),
            "us_session_count": len([c for c in alpha_coins if c in us_session_raw]),
            "vol_surge_count": len([c for c in alpha_coins if c in vol_surge_raw]),
            "min_active_coins": cfg.min_active_coins,
            "rejected": rejected,
            "reason": "insufficient_session_vol_history",
        }
    if (
        cfg.rev_weight <= 0.0
        and cfg.funding_shock_weight <= 0.0
        and cfg.us_session_weight <= 0.0
        and cfg.vol_surge_weight <= 0.0
        and (cfg.clv_pressure_weight > 0.0 or cfg.nfrc_weight > 0.0 or cfg.var_ratio_weight > 0.0)
        and not (use_clv_pressure or use_nfrc or use_var_ratio)
    ):
        return {}, {
            "eligible_count": len(eligible_coins),
            "alpha_count": len(alpha_coins),
            "clv_pressure_count": len([c for c in alpha_coins if c in clv_pressure_raw]),
            "nfrc_count": len([c for c in alpha_coins if c in nfrc_raw]),
            "var_ratio_count": len([c for c in alpha_coins if c in var_ratio_raw]),
            "min_active_coins": cfg.min_active_coins,
            "rejected": rejected,
            "reason": "insufficient_wave4_factor_history",
        }
    z_fshock = _norm_fn({c: f_shock_raw[c] for c in alpha_coins if c in f_shock_raw}) if use_fshock else {}
    z_pdisloc = _norm_fn({c: p_disloc_raw[c] for c in alpha_coins if c in p_disloc_raw}) if use_pdisloc else {}
    z_us_session = _norm_fn({c: us_session_raw[c] for c in alpha_coins if c in us_session_raw}) if use_us_session else {}
    z_vol_surge = _norm_fn({c: vol_surge_raw[c] for c in alpha_coins if c in vol_surge_raw}) if use_vol_surge else {}
    z_clv_pressure = _norm_fn({c: clv_pressure_raw[c] for c in alpha_coins if c in clv_pressure_raw}) if use_clv_pressure else {}
    z_nfrc = _norm_fn({c: nfrc_raw[c] for c in alpha_coins if c in nfrc_raw}) if use_nfrc else {}
    z_var_ratio = _norm_fn({c: var_ratio_raw[c] for c in alpha_coins if c in var_ratio_raw}) if use_var_ratio else {}

    raw_w: dict[str, float] = {}
    scores_by_coin: dict[str, float] = {}
    for c in alpha_coins:
        w_sum = 0.0
        comp = 0.0
        if cfg.rev_weight > 0.0 and c in z_rev:
            comp += cfg.rev_weight * z_rev[c]
            w_sum += cfg.rev_weight
        if use_fshock and c in z_fshock:
            comp += cfg.funding_shock_weight * z_fshock[c]
            w_sum += cfg.funding_shock_weight
        if use_pdisloc and c in z_pdisloc:
            comp += cfg.premium_disloc_weight * z_pdisloc[c]
            w_sum += cfg.premium_disloc_weight
        if use_us_session and c in z_us_session:
            comp += cfg.us_session_weight * z_us_session[c]
            w_sum += cfg.us_session_weight
        if use_vol_surge and c in z_vol_surge:
            comp += cfg.vol_surge_weight * z_vol_surge[c]
            w_sum += cfg.vol_surge_weight
        if use_clv_pressure and c in z_clv_pressure:
            comp += cfg.clv_pressure_weight * z_clv_pressure[c]
            w_sum += cfg.clv_pressure_weight
        if use_nfrc and c in z_nfrc:
            comp += cfg.nfrc_weight * z_nfrc[c]
            w_sum += cfg.nfrc_weight
        if use_var_ratio and c in z_var_ratio:
            comp += cfg.var_ratio_weight * z_var_ratio[c]
            w_sum += cfg.var_ratio_weight
        if w_sum <= 1e-9:
            continue
        score = comp / w_sum
        scores_by_coin[c] = round(score, 6)
        raw_w[c] = score / max(vols.get(c, 0.01), 0.002)

    n_elig = len(eligible_coins)
    per_coin_caps: dict[str, float] = {}
    for c in eligible_coins:
        cap_c_w = _compute_coin_liquidity_cap(
            live_ctxs.get(c),
            cfg=cfg,
            equity_usd=equity_usd,
            n_eligible=n_elig,
        )
        v24_d = vols_24h_daily.get(c, 0.0)
        if cfg.max_coin_daily_vol_risk_pct > 0.0 and v24_d > 1e-6:
            cap_c_w = min(cap_c_w, float(cfg.max_coin_daily_vol_risk_pct) / v24_d)
        per_coin_caps[c] = cap_c_w
    eff_max_single_w = min(cfg.max_single_coin_weight, cfg.max_effective_coin_weight) if n_elig >= 15 else cfg.max_single_coin_weight

    # Opt-in short-leg asymmetry controls (alt-index neutrality, leg vol-parity, short-side 24h vol cap)
    extra_neutral_loadings: dict[str, dict[str, float]] = {}
    alt_betas: dict[str, float] = {}
    if cfg.alt_index_neutralize:
        alt_betas = _compute_alt_index_betas({c: resid_by_coin_ts.get(c, {}) for c in alpha_coins})
        if alt_betas:
            extra_neutral_loadings["alt_index_beta"] = alt_betas
    if cfg.vol_parity_legs:
        extra_neutral_loadings["leg_vol_parity"] = {c: float(vols.get(c, 0.01)) for c in eligible_coins}
    short_side_caps: dict[str, float] = {}
    if cfg.max_short_coin_vol_24h_daily > 0.0:
        for c in alpha_coins:
            if vols_24h_daily.get(c, 0.0) > float(cfg.max_short_coin_vol_24h_daily):
                short_side_caps[c] = 0.0

    rl_snap = None
    pool_snap: PromotedAlphaPoolSnapshot | None = None
    if cfg.use_promoted_alpha_pool:
        pool_snap = evaluate_promoted_alpha_pool_snapshot(
            candles_by_coin,
            funding_by_coin or {},
            eligible_coins=eligible_coins,
            now_ms=now_ms,
            registry_dir=cfg.promoted_alpha_registry_dir,
            state_dir=state_dir,
            min_assets=max(4, int(cfg.min_active_coins)),
            live_ctxs=live_ctxs,
        )
        if not pool_snap.weights:
            # A data outage alone preserves the basket. A risk exit must still remove
            # quarantined exposure when a different model cannot run in this same tick.
            unavailable = (
                not pool_snap.quarantined_models
                and not pool_snap.integrity_errors
                and any(row.get("deferred_reason") for row in pool_snap.model_summaries)
                and not any(row.get("runtime_failed") for row in pool_snap.model_summaries)
            )
            return {}, {
                "eligible_count": len(eligible_coins),
                "alpha_count": len(alpha_coins),
                "rejected": rejected,
                "reason": "promoted_pool_unavailable" if unavailable else "promoted_pool_empty",
                "intentional_flatten": not unavailable,
                "used_promoted_alpha_pool": True,
                "promoted_pool_models_total": int(pool_snap.total_models),
                "promoted_pool_active_models": int(pool_snap.active_models),
                "promoted_pool_quarantined_models": int(pool_snap.quarantined_models),
                "promoted_pool_retired_models": int(pool_snap.retired_models),
                "promoted_pool_tier_counts": dict(pool_snap.tier_counts),
                "promoted_pool_internal_netting_pct": float(pool_snap.internal_netting_pct),
                "promoted_pool_last_replenished_date_utc": pool_snap.last_replenished_date_utc,
                "promoted_pool_integrity_errors": list(pool_snap.integrity_errors),
            }
        raw_w = dict(pool_snap.weights)
        scores_by_coin = {c: round(float(v), 6) for c, v in pool_snap.weights.items()}
    elif cfg.use_rl_alpha_ensemble:
        rl_cfg = RLAlphaEnsembleConfig(
            target_gross=float(target_gross),
            max_single_coin_weight=float(eff_max_single_w),
            min_assets=max(4, min(int(cfg.min_active_coins), n_elig)),
        )
        rl_snap = compute_rl_alpha_ensemble_snapshot(
            candles_by_coin,
            funding_by_coin,
            eligible_coins=eligible_coins,
            now_ms=now_ms,
            config=rl_cfg,
            project_final=False,
        )
        if rl_snap.weights:
            raw_w = dict(rl_snap.weights)
            scores_by_coin = {c: round(float(v), 6) for c, v in rl_snap.weights.items()}

    fresh_weights = _project_dollar_and_beta_neutral(
        raw_w,
        betas,
        target_gross=target_gross,
        max_single_weight=eff_max_single_w,
        btc_beta_neutralize=cfg.btc_beta_neutralize,
        allow_btc_hedge=btc_eligible,
        per_coin_caps=per_coin_caps,
        extra_neutral_loadings=extra_neutral_loadings or None,
        short_side_caps=short_side_caps or None,
    )
    if not fresh_weights:
        return {}, {
            "eligible_count": len(eligible_coins),
            "alpha_count": len(alpha_coins),
            "rejected": rejected,
            "reason": "degenerate_signal",
        }

    # EMA smoothing against prior drifted weights to control rebalance turnover (floor 0.01 allows slow hourly 0.03-0.04 smoothing)
    alpha = max(0.01, min(1.0, float(cfg.weight_ema_alpha)))
    prev_w = dict(prev_weights or {})
    if prev_w and alpha < 1.0:
        blended: dict[str, float] = {}
        for c in set(fresh_weights.keys()) | set(prev_w.keys()):
            if c not in eligible_coins:
                continue  # dropped from liquid universe -> exit cleanly to 0
            blended[c] = alpha * fresh_weights.get(c, 0.0) + (1.0 - alpha) * prev_w.get(c, 0.0)
        # Re-project lightly to preserve neutrality and gross leverage after EMA blend
        target_weights = _project_dollar_and_beta_neutral(
            blended,
            betas,
            target_gross=target_gross,
            max_single_weight=eff_max_single_w,
            btc_beta_neutralize=cfg.btc_beta_neutralize,
            allow_btc_hedge=btc_eligible,
            per_coin_caps=per_coin_caps,
            extra_neutral_loadings=extra_neutral_loadings or None,
            short_side_caps=short_side_caps or None,
        )
    else:
        target_weights = fresh_weights

    net_dollar = sum(target_weights.values())
    net_beta = sum(w * float(betas.get(c, 1.0)) for c, w in target_weights.items())
    gross_lev = sum(abs(w) for w in target_weights.values())
    meta = {
        "eligible_count": len(eligible_coins),
        "alpha_count": len(alpha_coins),
        "active_weights_count": len(target_weights),
        "used_funding_shock": use_fshock,
        "used_premium_disloc": use_pdisloc,
        "used_us_session_mom": use_us_session,
        "used_vol_surge": use_vol_surge,
        "used_clv_pressure": use_clv_pressure,
        "used_nfrc": use_nfrc,
        "used_var_ratio": use_var_ratio,
        "used_rl_alpha_ensemble": bool(rl_snap is not None and bool(rl_snap.weights)),
        "rl_ensemble_active_components": int(rl_snap.active_components) if rl_snap is not None else 0,
        "rl_ensemble_internal_netting_pct": float(rl_snap.internal_netting_pct) if rl_snap is not None else 0.0,
        "rl_ensemble_component_gross": dict(rl_snap.component_gross) if rl_snap is not None else {},
        "used_promoted_alpha_pool": bool(pool_snap is not None and bool(pool_snap.weights)),
        "promoted_pool_models_total": int(pool_snap.total_models) if pool_snap is not None else 0,
        "promoted_pool_active_models": int(pool_snap.active_models) if pool_snap is not None else 0,
        "promoted_pool_quarantined_models": int(pool_snap.quarantined_models) if pool_snap is not None else 0,
        "promoted_pool_retired_models": int(pool_snap.retired_models) if pool_snap is not None else 0,
        "promoted_pool_tier_counts": dict(pool_snap.tier_counts) if pool_snap is not None else {},
        "promoted_pool_internal_netting_pct": float(pool_snap.internal_netting_pct) if pool_snap is not None else 0.0,
        "promoted_pool_last_replenished_date_utc": pool_snap.last_replenished_date_utc if pool_snap is not None else None,
        "alpha_bps_by_coin": (
            dict(pool_snap.alpha_bps_by_coin)
            if pool_snap is not None
            else (dict(rl_snap.alpha_bps_by_coin) if rl_snap is not None else {})
        ),
        "gross_leverage": round(gross_lev, 4),
        "net_dollar_exposure": round(net_dollar, 6),
        "net_btc_beta": round(net_beta, 6),
        "betas": {
            c: round(float(betas.get(c, 1.0)), 4)
            for c in (set(target_weights.keys()) | (set(held_coins or ()) & set(betas.keys())))
        },
        "impact_bps": {c: round(float(impact_by_coin.get(c, 0.0)), 2) for c in target_weights},
        "scores": {c: scores_by_coin[c] for c in target_weights if c in scores_by_coin},
        "vols": {c: round(float(vols.get(c, 0.01)), 6) for c in target_weights},
        "vols_24h_daily": {
            c: round(float(vols_24h_daily.get(c, 0.05)), 6)
            for c in (set(target_weights.keys()) | (set(held_coins or ()) & set(vols_24h_daily.keys())))
        },
        "rejected": rejected,
    }
    if cfg.alt_index_neutralize:
        meta["net_alt_index_beta"] = round(
            sum(w * float(alt_betas.get(c, 0.0)) for c, w in target_weights.items()), 6
        )
    if cfg.vol_parity_legs or cfg.max_short_coin_vol_24h_daily > 0.0:
        meta["leg_vol_long"] = round(
            sum(w * float(vols.get(c, 0.01)) for c, w in target_weights.items() if w > 0.0), 6
        )
        meta["leg_vol_short"] = round(
            sum(-w * float(vols.get(c, 0.01)) for c, w in target_weights.items() if w < 0.0), 6
        )
    if short_side_caps:
        meta["short_vol_capped_coins"] = sorted(short_side_caps)
    return target_weights, meta


def _load_or_init_state(state_path: Path, cfg: XSecAlphaConfig) -> dict[str, Any]:
    st = read_state(state_path)
    if (state_path.parent / "ticks.parquet").exists() or (state_path.parent / "trades.parquet").exists():
        if st is None or as_float(st.get("equity_usd"), -1) < 0 or not isinstance(st.get("positions"), dict):
            raise ValueError("Invalid XS checkpoint for existing ledger")
    if st is not None:
        start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
        if start_cap <= 0.0:
            start_cap = cfg.starting_capital_usd
        st["starting_capital_usd"] = start_cap
        st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
        st["hwm_equity_usd"] = max(start_cap, as_float(st.get("hwm_equity_usd"), st["equity_usd"]), st["equity_usd"])
        st["max_dd_pct"] = max(0.0, as_float(st.get("max_dd_pct"), 0.0))
        st["current_dd_pct"] = max(0.0, as_float(st.get("current_dd_pct"), 0.0))
        st["cum_funding_usd"] = as_float(st.get("cum_funding_usd"), 0.0)
        st["cum_price_pnl_usd"] = as_float(st.get("cum_price_pnl_usd"), 0.0)
        st["cum_costs_usd"] = as_float(st.get("cum_costs_usd"), 0.0)
        st["cum_idle_yield_usd"] = max(0.0, as_float(st.get("cum_idle_yield_usd"), 0.0))
        st["cum_tier0_lending_yield_usd"] = max(0.0, as_float(st.get("cum_tier0_lending_yield_usd"), st["cum_idle_yield_usd"]))
        st["rebalance_count"] = max(0, _int_safe(st.get("rebalance_count"), 0))
        st["closed_trades_count"] = max(0, _int_safe(st.get("closed_trades_count"), 0))
        st["last_tick_ms"] = max(0, _int_safe(st.get("last_tick_ms"), 0))
        st["last_rebalance_ms"] = max(0, _int_safe(st.get("last_rebalance_ms"), 0))
        if not isinstance(st.get("positions"), dict):
            st["positions"] = {}
        if not isinstance(st.get("closed_trade_returns_bps"), list):
            st["closed_trade_returns_bps"] = []
        raw_cd = st.get("stop_loss_cooldowns")
        st["stop_loss_cooldowns"] = (
            {
                str(k): _int_safe(v, 0)
                for k, v in raw_cd.items()
                if str(k).strip() and _int_safe(v, 0) > 0
            }
            if isinstance(raw_cd, dict)
            else {}
        )
        st["stop_loss_triggers_count"] = max(0, _int_safe(st.get("stop_loss_triggers_count"), 0))
        return st
    return {
        "schema_version": 1,
        "strategy": cfg.strategy_id,
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "hwm_equity_usd": cfg.starting_capital_usd,
        "max_dd_pct": 0.0,
        "current_dd_pct": 0.0,
        "cum_funding_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "idle_cash_usd": cfg.starting_capital_usd,
        "swept_treasury_usd": cfg.starting_capital_usd,
        "reserve_apr_pct": 0.0,
        "gross_notional_usd": 0.0,
        "gross_leverage": 0.0,
        "margin_locked_usd": 0.0,
        "net_btc_beta": 0.0,
        "net_dollar_exposure_usd": 0.0,
        "rebalance_count": 0,
        "closed_trades_count": 0,
        "closed_trade_returns_bps": [],
        "stop_loss_cooldowns": {},
        "stop_loss_triggers_count": 0,
        "last_tick_ms": 0,
        "last_rebalance_ms": 0,
        "last_idle_accrual_ms": 0,
        "positions": {},
        "last_signal_meta": {},
        "build_sha": current_build_sha(),
        "config_hash": compute_config_hash(asdict(cfg)),
    }


def build_summary(state: dict[str, Any]) -> dict[str, Any]:
    start_cap = max(1.0, as_float(state.get("starting_capital_usd"), 50_000.0))
    equity = as_float(state.get("equity_usd"), start_cap)
    net_pnl = equity - start_cap
    ret_pct = (net_pnl / start_cap) * 100.0
    pos_map = state.get("positions") if isinstance(state.get("positions"), dict) else {}
    gross_ntl = sum(abs(as_float(p.get("notional_usd"))) for p in pos_map.values() if isinstance(p, dict))
    closed_bps = [
        as_float(x)
        for x in (state.get("closed_trade_returns_bps") or [])
        if isinstance(x, (int, float)) and math.isfinite(float(x))
    ]
    win_rate = (sum(1 for x in closed_bps if x > 0.0) / len(closed_bps) * 100.0) if closed_bps else 0.0
    return {
        "strategy": str(state.get("strategy") or "xsec_alpha_paper"),
        "equity_usd": round(equity, 4),
        "starting_capital_usd": round(start_cap, 4),
        "return_pct": round(ret_pct, 4),
        "net_pnl_usd": round(net_pnl, 4),
        "funding_pnl_usd": round(as_float(state.get("cum_funding_usd")), 4),
        "price_pnl_usd": round(as_float(state.get("cum_price_pnl_usd")), 4),
        "costs_usd": round(as_float(state.get("cum_costs_usd")), 4),
        "reserve_yield_usd": round(as_float(state.get("cum_idle_yield_usd")), 4),
        "max_dd_pct": round(as_float(state.get("max_dd_pct")), 4),
        "current_dd_pct": round(as_float(state.get("current_dd_pct")), 4),
        "open_positions": len(pos_map),
        "gross_notional_usd": round(gross_ntl, 2),
        "gross_leverage": round(gross_ntl / max(equity, 1.0), 4),
        "margin_locked_usd": round(as_float(state.get("margin_locked_usd")), 2),
        "net_btc_beta": round(as_float(state.get("net_btc_beta")), 4),
        "rebalance_count": int(state.get("rebalance_count") or 0),
        "closed_trades_count": int(state.get("closed_trades_count") or 0),
        "win_rate_pct": round(win_rate, 2),
        "reserve_apr_pct": round(as_float(state.get("reserve_apr_pct")), 3),
        "last_tick_ms": int(state.get("last_tick_ms") or 0),
        "last_rebalance_ms": int(state.get("last_rebalance_ms") or 0),
    }


def _safe_cache_coin_name(coin: str) -> str:
    return "".join(ch for ch in coin if ch.isalnum() or ch in ("_", "-")) or "coin"


def _candle_row_ts_ms(row: dict[str, Any]) -> int:
    return _int_safe(row.get("t") if "t" in row else row.get("ts_ms"), 0)


def _funding_row_ts_ms(row: dict[str, Any]) -> int:
    return _int_safe(row.get("time"), 0)


def _load_ts_cache(
    cache_path: Path,
    *,
    keep_min_ms: int,
    ts_extractor: Callable[[dict[str, Any]], int],
) -> tuple[dict[int, dict[str, Any]], int, int]:
    """Load an on-disk timestamped cache (supports both legacy list and envelope dict formats)."""
    by_ts: dict[int, dict[str, Any]] = {}
    fetched_start_ms = 0
    fetched_end_ms = 0
    if not cache_path.is_file():
        return by_ts, fetched_start_ms, fetched_end_ms
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            rows = raw.get("rows")
            fetched_start_ms = _int_safe(raw.get("fetched_start_ms"), 0)
            fetched_end_ms = _int_safe(raw.get("fetched_end_ms"), 0)
            if fetched_start_ms > 0:
                fetched_start_ms = max(fetched_start_ms, keep_min_ms)
        elif isinstance(raw, list):
            rows = raw
        else:
            rows = None
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    ts = ts_extractor(row)
                    if ts >= keep_min_ms:
                        by_ts[ts] = row
    except Exception:
        return {}, 0, 0
    return by_ts, fetched_start_ms, fetched_end_ms


def _write_ts_cache_atomic(
    cache_path: Path,
    *,
    rows: list[dict[str, Any]],
    fetched_start_ms: int,
    fetched_end_ms: int,
) -> None:
    """Atomically write timestamped cache using a PID+TID-unique temp file."""
    tmp = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fetched_start_ms": int(fetched_start_ms),
            "fetched_end_ms": int(fetched_end_ms),
            "rows": rows,
        }
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(cache_path)
    except Exception:
        pass
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _fetch_paginated_funding_history(
    client: httpx.Client,
    coin: str,
    start_ms: int,
    end_ms: int,
    *,
    info_url: str = HL_INFO_URL,
    cache_dir: Path | None = None,
    fresh_ttl_ms: int = DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
) -> list[dict[str, Any]]:
    """Fetch HyperCore hourly fundingHistory across arbitrary windows with incremental 35d disk cache."""
    start_i = int(start_ms)
    end_i = int(end_ms)
    keep_min_ms = max(0, end_i - 35 * 24 * MS_PER_HOUR)
    cache_path: Path | None = None
    by_ts: dict[int, dict[str, Any]] = {}
    prev_start_ms = 0
    prev_end_ms = 0
    if cache_dir is not None:
        cache_path = cache_dir / f"{_safe_cache_coin_name(coin)}.json"
        by_ts, prev_start_ms, prev_end_ms = _load_ts_cache(
            cache_path, keep_min_ms=keep_min_ms, ts_extractor=_funding_row_ts_ms
        )

    covers_start = False
    max_cached = 0
    if by_ts:
        min_cached = min(by_ts.keys())
        max_cached = max(by_ts.keys())
        covers_start = min_cached <= start_i + 6 * MS_PER_HOUR or (prev_start_ms > 0 and prev_start_ms <= start_i)
        fresh_ref = max(max_cached, prev_end_ms)
        if covers_start and int(fresh_ttl_ms) > 0 and fresh_ref >= end_i - int(fresh_ttl_ms):
            return [by_ts[t] for t in sorted(by_ts.keys()) if start_i <= t <= end_i]

    # If cache already spans start_ms (within 6h tolerance), only fetch incremental tail!
    fetch_cursor = start_i
    if by_ts and covers_start and max_cached >= end_i - 48 * MS_PER_HOUR:
        fetch_cursor = max(start_i, max_cached - 2 * MS_PER_HOUR)

    fetched_ok = False
    for _ in range(3):
        if fetch_cursor >= end_i:
            break
        try:
            f_resp = client.post(
                info_url,
                json={"type": "fundingHistory", "coin": coin, "startTime": fetch_cursor, "endTime": end_i},
                timeout=8.0,
            )
            if f_resp.status_code != 200:
                break
            chunk = f_resp.json()
            if not isinstance(chunk, list):
                break
            fetched_ok = True
            if not chunk:
                break
            max_ts_chunk = 0
            for row in chunk:
                if isinstance(row, dict):
                    ts = _funding_row_ts_ms(row)
                    if ts >= keep_min_ms:
                        by_ts[ts] = row
                    if ts > max_ts_chunk:
                        max_ts_chunk = ts
            if len(chunk) < 450 or max_ts_chunk <= fetch_cursor:
                break
            fetch_cursor = max_ts_chunk + 1
        except Exception:
            break

    merged = [by_ts[t] for t in sorted(by_ts.keys())]
    if cache_path is not None and merged and fetched_ok:
        new_start_ms = (
            min(prev_start_ms, start_i)
            if (prev_start_ms > 0 and (covers_start or fetch_cursor <= prev_start_ms))
            else start_i
        )
        _write_ts_cache_atomic(
            cache_path,
            rows=merged,
            fetched_start_ms=max(keep_min_ms, new_start_ms),
            fetched_end_ms=max(prev_end_ms, end_i),
        )
    return [row for row in merged if start_i <= _funding_row_ts_ms(row) <= end_i]


fetch_hypercore_funding_history_paginated = _fetch_paginated_funding_history


def fetch_hypercore_candles_cached(
    client: httpx.Client,
    coin: str,
    start_ms: int,
    end_ms: int,
    *,
    cache_dir: Path | None = None,
    info_url: str = HL_INFO_URL,
    fresh_ttl_ms: int = DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
) -> list[dict[str, Any]]:
    """Fetch HyperCore 1h candleSnapshot with shared incremental 35d disk cache and freshness TTL."""
    start_i = int(start_ms)
    end_i = int(end_ms)
    keep_min_ms = max(0, end_i - 35 * 24 * MS_PER_HOUR)
    cache_path: Path | None = None
    by_ts: dict[int, dict[str, Any]] = {}
    prev_start_ms = 0
    prev_end_ms = 0
    if cache_dir is not None:
        cache_path = cache_dir / f"{_safe_cache_coin_name(coin)}.json"
        by_ts, prev_start_ms, prev_end_ms = _load_ts_cache(
            cache_path, keep_min_ms=keep_min_ms, ts_extractor=_candle_row_ts_ms
        )

    covers_start = False
    max_cached = 0
    if by_ts:
        min_cached = min(by_ts.keys())
        max_cached = max(by_ts.keys())
        covers_start = min_cached <= start_i + 6 * MS_PER_HOUR or (prev_start_ms > 0 and prev_start_ms <= start_i)
        fresh_ref = max(max_cached, prev_end_ms)
        if covers_start and int(fresh_ttl_ms) > 0 and fresh_ref >= end_i - int(fresh_ttl_ms):
            return [by_ts[t] for t in sorted(by_ts.keys()) if t + MS_PER_HOUR > start_i and t <= end_i]

    fetch_cursor = start_i
    if by_ts and covers_start and max_cached >= end_i - 48 * MS_PER_HOUR:
        fetch_cursor = max(start_i, max_cached - 2 * MS_PER_HOUR)

    fetched_ok = False
    for _ in range(2):
        if fetch_cursor >= end_i:
            break
        try:
            c_resp = client.post(
                info_url,
                json={
                    "type": "candleSnapshot",
                    "req": {"coin": coin, "interval": "1h", "startTime": fetch_cursor, "endTime": end_i},
                },
                timeout=8.0,
            )
            if c_resp.status_code != 200:
                break
            chunk = c_resp.json()
            if not isinstance(chunk, list):
                break
            fetched_ok = True
            if not chunk:
                break
            max_ts_chunk = 0
            for row in chunk:
                if isinstance(row, dict):
                    ts = _candle_row_ts_ms(row)
                    if ts >= keep_min_ms:
                        by_ts[ts] = row
                    if ts > max_ts_chunk:
                        max_ts_chunk = ts
            if len(chunk) < 4500 or max_ts_chunk <= fetch_cursor:
                break
            fetch_cursor = max_ts_chunk + 1
        except Exception:
            break

    merged = [by_ts[t] for t in sorted(by_ts.keys())]
    if cache_path is not None and merged and fetched_ok:
        new_start_ms = (
            min(prev_start_ms, start_i)
            if (prev_start_ms > 0 and (covers_start or fetch_cursor <= prev_start_ms))
            else start_i
        )
        _write_ts_cache_atomic(
            cache_path,
            rows=merged,
            fetched_start_ms=max(keep_min_ms, new_start_ms),
            fetched_end_ms=max(prev_end_ms, end_i),
        )
    return [row for row in merged if _candle_row_ts_ms(row) + MS_PER_HOUR > start_i and _candle_row_ts_ms(row) <= end_i]


def _parse_meta_and_asset_ctxs(body: Any) -> dict[str, dict[str, Any]]:
    if not (isinstance(body, list) and len(body) >= 2 and isinstance(body[0], dict) and isinstance(body[1], list)):
        return {}
    universe = body[0].get("universe") or []
    ctxs = body[1]
    live_ctxs: dict[str, dict[str, Any]] = {}
    for u_row, ctx in zip(universe, ctxs, strict=False):
        if not isinstance(u_row, dict) or not isinstance(ctx, dict):
            continue
        if u_row.get("isDelisted"):
            continue
        coin = str(u_row.get("name") or "").strip()
        if not coin or ":" in coin:
            continue
        mark_px = as_float(ctx.get("markPx"), 0.0)
        oracle_px = as_float(ctx.get("oraclePx"), mark_px)
        oi_coins = as_float(ctx.get("openInterest"), 0.0)
        oi_usd = oi_coins * mark_px
        day_vol = as_float(ctx.get("dayNtlVlm"), 0.0)
        fund_h = as_float(ctx.get("funding"), 0.0)
        imp_pxs = ctx.get("impactPxs")
        imp_bps: float | None = None
        if isinstance(imp_pxs, list) and len(imp_pxs) >= 2:
            ib = as_float(imp_pxs[0], 0.0)
            ia = as_float(imp_pxs[1], 0.0)
            if ib > 0.0 and ia >= ib and mark_px > 0.0:
                imp_bps = round(((ia - ib) / mark_px) * 1e4, 3)
        if mark_px > 0.0:
            live_ctxs[coin] = {
                "mark_px": mark_px,
                "oracle_px": oracle_px,
                "oi_usd": oi_usd,
                "day_vol_usd": day_vol,
                "funding_hourly": fund_h,
                "funding_apr_pct": fund_h * 8760.0 * 100.0,
                "impact_spread_bps": imp_bps,
            }
    return live_ctxs


def fetch_xsec_live_inputs(
    client: httpx.Client | None,
    *,
    now_ms: int,
    cfg: XSecAlphaConfig,
    info_url: str = HL_INFO_URL,
    max_fetch_coins: int = 45,
    lookback_hours: int = 192,
    extra_coins: list[str] | tuple[str, ...] | set[str] | None = None,
    funding_cache_dir: Path | None = None,
    candle_cache_dir: Path | None = None,
    fresh_ttl_ms: int = DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
    max_workers: int = 6,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Fetch public read-only HyperCore meta, 1h candles, and 1h funding history.

    When ``client is None``, opens a pooled thread-safe ``httpx.Client`` and fetches per-coin
    candles + funding concurrently with bounded ``ThreadPoolExecutor(max_workers=6)``.
    When an explicit ``client`` is provided (e.g. unit test mocks), runs strictly sequentially.
    """
    start_ms = max(0, int(now_ms) - max(72, int(lookback_hours)) * MS_PER_HOUR)

    def _fetch_one_coin(http_client: httpx.Client, coin: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        rows_c = fetch_hypercore_candles_cached(
            http_client,
            coin,
            start_ms,
            int(now_ms),
            cache_dir=candle_cache_dir,
            info_url=info_url,
            fresh_ttl_ms=fresh_ttl_ms,
        )
        rows_f = _fetch_paginated_funding_history(
            http_client,
            coin,
            start_ms,
            int(now_ms),
            info_url=info_url,
            cache_dir=funding_cache_dir,
            fresh_ttl_ms=fresh_ttl_ms,
        )
        return coin, rows_c, rows_f

    def _select_coins(live_ctxs: dict[str, dict[str, Any]]) -> list[str]:
        cand_coins = sorted(
            [
                c
                for c, d in live_ctxs.items()
                if c == "BTC"
                or (d["oi_usd"] >= 0.5 * cfg.min_oi_usd and d["day_vol_usd"] >= 0.5 * cfg.min_day_vol_usd)
            ],
            key=lambda c: (0 if c == "BTC" else 1, -live_ctxs[c]["oi_usd"]),
        )[: max(12, int(max_fetch_coins))]
        for ec in sorted(extra_coins or ()):
            if ec in live_ctxs and ec not in cand_coins:
                cand_coins.append(ec)
        return cand_coins

    candles_by_coin: dict[str, list[dict[str, Any]]] = {}
    funding_by_coin: dict[str, list[dict[str, Any]]] = {}

    if client is None:
        workers = max(1, min(int(max_workers), 6))
        limits = httpx.Limits(max_connections=workers + 4, max_keepalive_connections=workers + 2)
        with httpx.Client(timeout=12.0, limits=limits) as own_client:
            resp = own_client.post(info_url, json={"type": "metaAndAssetCtxs"}, timeout=10.0)
            resp.raise_for_status()
            live_ctxs = _parse_meta_and_asset_ctxs(resp.json())
            if not live_ctxs:
                return {}, {}, {}
            cand_coins = _select_coins(live_ctxs)
            eff_workers = max(1, min(workers, len(cand_coins)))
            if eff_workers > 1:
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    futures = [pool.submit(_fetch_one_coin, own_client, coin) for coin in cand_coins]
                    for fut in futures:
                        coin, rows_c, rows_f = fut.result()
                        if rows_c:
                            candles_by_coin[coin] = rows_c
                        if rows_f:
                            funding_by_coin[coin] = rows_f
            else:
                for coin in cand_coins:
                    _, rows_c, rows_f = _fetch_one_coin(own_client, coin)
                    if rows_c:
                        candles_by_coin[coin] = rows_c
                    if rows_f:
                        funding_by_coin[coin] = rows_f
        return live_ctxs, candles_by_coin, funding_by_coin

    resp = client.post(info_url, json={"type": "metaAndAssetCtxs"}, timeout=10.0)
    resp.raise_for_status()
    live_ctxs = _parse_meta_and_asset_ctxs(resp.json())
    if not live_ctxs:
        return {}, {}, {}
    cand_coins = _select_coins(live_ctxs)
    for coin in cand_coins:
        _, rows_c, rows_f = _fetch_one_coin(client, coin)
        if rows_c:
            candles_by_coin[coin] = rows_c
        if rows_f:
            funding_by_coin[coin] = rows_f
    return live_ctxs, candles_by_coin, funding_by_coin


fetch_hypercore_xsec_panel = fetch_xsec_live_inputs


def _normalize_dvol_snapshot(raw: Any) -> dict[str, Any]:
    """Normalize a Deribit BTC DVOL reading from either ``(dvol, ratio_24h)`` tuple or dict."""
    if isinstance(raw, dict):
        dv = opt_finite_float(raw.get("btc_dvol"))
        rat = opt_finite_float(raw.get("btc_dvol_24h_ratio"))
        ok = bool(raw.get("ok")) if "ok" in raw else (dv is not None or rat is not None)
        return {"ok": ok, "btc_dvol": dv, "btc_dvol_24h_ratio": rat}
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        dv = opt_finite_float(raw[0])
        rat = opt_finite_float(raw[1])
        return {"ok": (dv is not None or rat is not None), "btc_dvol": dv, "btc_dvol_24h_ratio": rat}
    return {"ok": False, "btc_dvol": None, "btc_dvol_24h_ratio": None}


def _estimate_coin_horizon_sigma_bps(
    coin: str,
    pos: dict[str, Any],
    *,
    candles_by_coin: dict[str, list[dict[str, Any]]] | None,
    sig_meta: dict[str, Any] | None,
    now_ms: int,
    cfg: XSecAlphaConfig,
) -> float | None:
    """Estimate per-coin horizon residual volatility ``sigma`` (in bps) for vol-scaled stop-loss / soft-trim."""
    vol_h: float | None = None
    lb_vol = max(24, int(cfg.vol_lookback_hours))
    if candles_by_coin and coin in candles_by_coin:
        series = _extract_closed_hourly_closes(candles_by_coin.get(coin) or [], now_ms=now_ms)
        coin_rets: list[tuple[int, float]] = []
        for i in range(1, len(series)):
            t_p, p_p = series[i - 1]
            t_c, p_c = series[i]
            if t_c - t_p == MS_PER_HOUR and p_p > 0.0 and p_c > 0.0:
                coin_rets.append((t_c, math.log(p_c / p_p)))
        if len(coin_rets) >= 12:
            recent_pairs = coin_rets[-lb_vol:]
            beta_i = as_float(pos.get("btc_beta"), 1.0)
            btc_ret_map: dict[int, float] = {}
            if coin.upper() != "BTC" and "BTC" in candles_by_coin:
                btc_ser = _extract_closed_hourly_closes(candles_by_coin.get("BTC") or [], now_ms=now_ms)
                for i in range(1, len(btc_ser)):
                    t_p, p_p = btc_ser[i - 1]
                    t_c, p_c = btc_ser[i]
                    if t_c - t_p == MS_PER_HOUR and p_p > 0.0 and p_c > 0.0:
                        btc_ret_map[t_c] = math.log(p_c / p_p)
            resid_samples = [
                r_c - beta_i * btc_ret_map[t_c]
                for t_c, r_c in recent_pairs
                if t_c in btc_ret_map
            ]
            samples = resid_samples if len(resid_samples) >= 12 else [r_c for _, r_c in recent_pairs]
            sd = float(np.std(samples))
            if math.isfinite(sd) and sd > 0.0:
                vol_h = sd

    if vol_h is None:
        stored_v = opt_finite_float(pos.get("hourly_vol"))
        if stored_v is not None and stored_v > 0.0:
            vol_h = stored_v
    if vol_h is None and isinstance(sig_meta, dict):
        meta_vols = sig_meta.get("vols")
        if isinstance(meta_vols, dict):
            mv = opt_finite_float(meta_vols.get(coin))
            if mv is not None and mv > 0.0:
                vol_h = mv
    if vol_h is None:
        return None

    # Clamp hourly vol cleanly to [20 bps/h, 800 bps/h] so sigma never divides by zero or explodes.
    eff_vol_h = max(0.002, min(0.08, float(vol_h)))
    rebal_h = float(cfg.rebalance_interval_hours)
    horizon_h = max(6.0, min(24.0, rebal_h if rebal_h >= 6.0 else 12.0))
    return round(eff_vol_h * math.sqrt(horizon_h) * 1e4, 4)


def _apply_opposite_leg_neutrality_trim(
    planned: dict[str, float],
    positions: dict[str, dict[str, Any]],
    *,
    locked_coins: set[str],
    equity_usd: float,
    frozen_net_dollar_usd: float,
    cfg: XSecAlphaConfig,
) -> set[str]:
    """Proportionally trim worst/largest opposite-side leg(s) after a stop/soft-trim to preserve INV-08 neutrality."""
    trimmed_opp: set[str] = set()
    if equity_usd <= 0.0 or not planned:
        return trimmed_opp
    post_net = frozen_net_dollar_usd + sum(planned.values())
    max_tol_frac = (
        min(float(cfg.max_post_deadband_net_delta_frac), 0.02)
        if cfg.max_post_deadband_net_delta_frac > 0.0
        else 0.0075
    )
    max_tol_usd = max_tol_frac * equity_usd
    if abs(post_net) <= max_tol_usd:
        return trimmed_opp

    excess_sign = 1.0 if post_net > 0.0 else -1.0
    opp_cands = [
        c
        for c, v in planned.items()
        if c not in locked_coins
        and (v * excess_sign) > 1e-6
        and not (cfg.btc_beta_neutralize and str(c).strip().upper() == "BTC")
    ]
    if not opp_cands:
        opp_cands = [
            c
            for c, v in planned.items()
            if c not in locked_coins and (v * excess_sign) > 1e-6
        ]
    if not opp_cands:
        return trimmed_opp

    # Prioritize trimming worst-performing opposite-side legs first, breaking ties by largest notional.
    opp_cands.sort(
        key=lambda c: (
            as_float((positions.get(c) or {}).get("net_pnl_usd"), 0.0),
            -abs(planned[c]),
            c,
        )
    )
    need_reduce = abs(post_net)
    min_ntl = max(0.0, float(cfg.min_position_notional_usd))
    inv08_safe_usd = 0.02 * equity_usd

    for idx, c_opp in enumerate(opp_cands):
        if need_reduce <= max_tol_usd * 0.25:
            break
        cur_v = planned[c_opp]
        cur_abs = abs(cur_v)
        sgn = 1.0 if cur_v > 0.0 else -1.0
        rem_others_abs = sum(abs(planned[o]) for o in opp_cands[idx + 1 :])
        if cur_abs - need_reduce >= min_ntl:
            trim_amt = need_reduce
        elif cur_abs > min_ntl and (need_reduce - (cur_abs - min_ntl)) <= inv08_safe_usd:
            # Keep leg above min_position_notional_usd while landing comfortably inside INV-08 <= 2% net delta.
            trim_amt = cur_abs - min_ntl
        elif rem_others_abs >= max(0.0, need_reduce - max(0.0, cur_abs - min_ntl)) and cur_abs > min_ntl:
            trim_amt = cur_abs - min_ntl
        else:
            trim_amt = cur_abs
        if trim_amt <= 1e-6:
            continue
        new_abs = max(0.0, cur_abs - trim_amt)
        planned[c_opp] = 0.0 if new_abs < min_ntl - 1e-6 else (sgn * new_abs)
        need_reduce = max(0.0, need_reduce - trim_amt)
        trimmed_opp.add(c_opp)
    return trimmed_opp


def _project_post_deadband_targets(
    planned: dict[str, float],
    raw_targets: dict[str, float],
    skipped_coins: list[str],
    *,
    equity_usd: float,
    max_net_delta_frac: float,
    min_position_notional_usd: float,
    frozen_net_dollar_usd: float = 0.0,
    betas: dict[str, float] | None = None,
    frozen_net_beta_usd: float = 0.0,
    max_net_beta: float = 0.0,
    max_single_notional_usd: float | None = None,
    max_notional_by_coin: dict[str, float] | None = None,
    min_rebalance_notional_usd: float = 0.0,
) -> dict[str, float]:
    """Ensure post-deadband/post-dust target notionals stay dollar- and BTC-beta-neutral.

    Accounts for any unpriced/frozen open exposure (``frozen_net_dollar_usd``, ``frozen_net_beta_usd``)
    so missing live contexts cannot leak directional bias past INV-08, while respecting per-coin
    NAV and OI notional ceilings (``max_notional_by_coin``) when adding neutrality hedges or
    performing same-side beta swaps.
    """
    if (max_net_delta_frac <= 0.0 and max_net_beta <= 0.0) or equity_usd <= 0.0 or not planned:
        return planned
    out = dict(planned)
    min_ntl = max(0.0, float(min_position_notional_usd))
    max_leg_cap = float(max_single_notional_usd) if (max_single_notional_usd is not None and max_single_notional_usd > 0.0) else 0.25 * float(equity_usd)
    max_allowed = float(max_net_delta_frac) * float(equity_usd) if max_net_delta_frac > 0.0 else 0.0
    tol_usd = 0.25 * max_allowed
    remaining_skipped = list(skipped_coins)

    def _coin_cap(c: str) -> float:
        if max_notional_by_coin and c in max_notional_by_coin:
            c_lim = float(max_notional_by_coin[c])
            if math.isfinite(c_lim) and c_lim >= 0.0:
                return min(max_leg_cap, c_lim)
        return max_leg_cap

    def _recenter_dollar() -> None:
        if max_allowed <= 0.0:
            return
        net_p = float(frozen_net_dollar_usd) + sum(out.values())
        if abs(net_p) <= max_allowed:
            return

        # Step 1: selectively un-skip deadband coins whose target delta reduces |net_p|
        aligned = [
            (c, raw_targets.get(c, 0.0) - out.get(c, 0.0))
            for c in list(remaining_skipped)
            if (raw_targets.get(c, 0.0) - out.get(c, 0.0)) * net_p < -1e-6
        ]
        aligned.sort(key=lambda kv: abs(kv[1]), reverse=True)
        for c, d_c in aligned:
            if abs(net_p) <= tol_usd:
                break
            if abs(net_p + d_c) < abs(net_p):
                out[c] = raw_targets.get(c, 0.0)
                net_p += d_c
                if c in remaining_skipped:
                    remaining_skipped.remove(c)

        # Step 2: iteratively trim slack above min_ntl, then discretely drop single overweight legs
        # while rechecking neutrality after each removal until |net_p| <= max_allowed.
        max_iters = 2 * len(out) + 4
        for _ in range(max_iters):
            net_p = float(frozen_net_dollar_usd) + sum(out.values())
            if abs(net_p) <= max_allowed + 1e-9:
                break
            ow_sign = 1.0 if net_p > 0.0 else -1.0
            slack_map = {
                c: max(0.0, abs(v) - min_ntl)
                for c, v in out.items()
                if v * ow_sign > 1e-6
            }
            tot_slack = sum(slack_map.values())
            if tot_slack > 1e-6:
                take = min(abs(net_p) - tol_usd, tot_slack)
                pos_slacks = [(c, sl) for c, sl in slack_map.items() if sl > 1e-6]
                min_rebal = max(0.0, float(min_rebalance_notional_usd))
                prop_creates_dust = min_rebal > 0.0 and any(
                    take * (sl / tot_slack) < min_rebal for _, sl in pos_slacks
                )
                if prop_creates_dust:
                    # Concentrate trim onto largest-slack legs so neutrality recentering does not spray dust trades
                    rem_take = take
                    for c, sl in sorted(pos_slacks, key=lambda kv: (-kv[1], kv[0])):
                        if rem_take <= 1e-6:
                            break
                        cut = min(sl, rem_take)
                        out[c] -= ow_sign * cut
                        rem_take -= cut
                else:
                    for c, sl in pos_slacks:
                        cut = take * (sl / tot_slack)
                        out[c] -= ow_sign * cut
                continue
            ow_legs = [(c, abs(v)) for c, v in out.items() if v * ow_sign > 1e-6]
            if ow_legs:
                best_c, _ = min(
                    ow_legs,
                    key=lambda kv: (abs(net_p - ow_sign * kv[1]), kv[1], kv[0]),
                )
                out[best_c] = 0.0
                continue
            # All priced overweight legs are 0 (only frozen/unpriced exposure remains): offset via opposite-side liquid legs
            opp_sign = -ow_sign
            opp_room = {
                c: max(0.0, _coin_cap(c) - abs(v))
                for c, v in out.items()
                if v * opp_sign > 1e-6 or (abs(v) <= 1e-6 and c == "BTC")
            }
            tot_room = sum(opp_room.values())
            if tot_room <= 1e-6:
                break
            add_tot = min(abs(net_p) - tol_usd, tot_room)
            for c, rm in opp_room.items():
                if rm > 1e-6:
                    add_c = add_tot * (rm / tot_room)
                    cand_v = out[c] + opp_sign * add_c
                    if abs(cand_v) >= min_ntl:
                        out[c] = cand_v
            break

    _recenter_dollar()

    # Step 3: BTC-beta re-centering via dollar-neutral pair adjustments
    if max_net_beta > 0.0 and betas:
        max_beta_usd = float(max_net_beta) * float(equity_usd)
        tol_beta_usd = 0.50 * max_beta_usd

        def _cur_net_beta_usd() -> float:
            return float(frozen_net_beta_usd) + sum(v * float(betas.get(c, 1.0)) for c, v in out.items())

        nb_usd = _cur_net_beta_usd()
        if abs(nb_usd) > max_beta_usd and remaining_skipped:
            b_aligned = [
                (c, (raw_targets.get(c, 0.0) - out.get(c, 0.0)) * float(betas.get(c, 1.0)))
                for c in list(remaining_skipped)
                if ((raw_targets.get(c, 0.0) - out.get(c, 0.0)) * float(betas.get(c, 1.0))) * nb_usd < -1e-6
            ]
            b_aligned.sort(key=lambda kv: abs(kv[1]), reverse=True)
            for c, db_c in b_aligned:
                if abs(nb_usd) <= tol_beta_usd:
                    break
                if abs(nb_usd + db_c) < abs(nb_usd):
                    out[c] = raw_targets.get(c, 0.0)
                    nb_usd += db_c
                    if c in remaining_skipped:
                        remaining_skipped.remove(c)
            _recenter_dollar()

        # Dollar-neutral pairs: decrease c_dec by d, increase c_inc by d -> delta_dollar = 0,
        # delta_beta = -d * (beta[c_dec] - beta[c_inc]).
        max_beta_iters = 2 * len(out) + 4
        for _ in range(max_beta_iters):
            nb_usd = _cur_net_beta_usd()
            if abs(nb_usd) <= max_beta_usd + 1e-9:
                break
            b_sign = 1.0 if nb_usd > 0.0 else -1.0
            # When b_sign > 0 (too long beta), want delta_beta < 0 => beta[c_dec] > beta[c_inc].
            # When b_sign < 0 (too short beta), want delta_beta > 0 => beta[c_inc] > beta[c_dec].
            # Prefer gross-reducing pairs first (trim long + trim short), then same-side beta swaps.
            longs = [(c, v, float(betas.get(c, 1.0))) for c, v in out.items() if v > min_ntl + 1e-6]
            shorts = [(c, v, float(betas.get(c, 1.0))) for c, v in out.items() if v < -(min_ntl + 1e-6)]
            best_pair: tuple[str, str, float, float] | None = None  # (c_dec, c_inc, max_d, b_diff)

            if b_sign > 0.0:
                # 1) Gross-reducing: trim high-beta long (c_dec) & trim low-beta short (c_inc, adds +d toward 0)
                if longs and shorts:
                    hi_l = max(longs, key=lambda x: x[2])
                    lo_s = min(shorts, key=lambda x: x[2])
                    b_diff = hi_l[2] - lo_s[2]
                    if b_diff > 0.05:
                        max_d = min(hi_l[1] - min_ntl, abs(lo_s[1]) - min_ntl)
                        if max_d > 1e-3:
                            best_pair = (hi_l[0], lo_s[0], max_d, b_diff)
                # 2) Same-side swap: shift long from high-beta to low-beta, or short from low-beta to high-beta
                if best_pair is None:
                    cands: list[tuple[str, str, float, float]] = []
                    if len(longs) >= 2:
                        hi_l = max(longs, key=lambda x: x[2])
                        lo_l_opts = [x for x in longs if x[0] != hi_l[0] and (_coin_cap(x[0]) - x[1]) > 1e-3]
                        if lo_l_opts:
                            lo_l = min(lo_l_opts, key=lambda x: x[2])
                            if hi_l[2] - lo_l[2] > 0.05:
                                cands.append((hi_l[0], lo_l[0], min(hi_l[1] - min_ntl, _coin_cap(lo_l[0]) - lo_l[1]), hi_l[2] - lo_l[2]))
                    if len(shorts) >= 2:
                        lo_s = min(shorts, key=lambda x: x[2])
                        hi_s_opts = [x for x in shorts if x[0] != lo_s[0] and (_coin_cap(x[0]) - abs(x[1])) > 1e-3]
                        if hi_s_opts:
                            hi_s = max(hi_s_opts, key=lambda x: x[2])
                            if hi_s[2] - lo_s[2] > 0.05:
                                # Making hi_s MORE negative (-d) and lo_s LESS negative (+d): c_dec=hi_s, c_inc=lo_s
                                cands.append((hi_s[0], lo_s[0], min(abs(lo_s[1]) - min_ntl, _coin_cap(hi_s[0]) - abs(hi_s[1])), hi_s[2] - lo_s[2]))
                    if cands:
                        best_pair = max(cands, key=lambda t: t[3] * t[2])
            else:
                # 1) Gross-reducing: trim high-beta short (c_inc, adds +d toward 0) & trim low-beta long (c_dec, subtracts -d toward 0)
                if longs and shorts:
                    hi_s = max(shorts, key=lambda x: x[2])
                    lo_l = min(longs, key=lambda x: x[2])
                    b_diff = hi_s[2] - lo_l[2]
                    if b_diff > 0.05:
                        max_d = min(abs(hi_s[1]) - min_ntl, lo_l[1] - min_ntl)
                        if max_d > 1e-3:
                            best_pair = (lo_l[0], hi_s[0], max_d, b_diff)
                # 2) Same-side swap: shift long from low-beta to high-beta, or short from high-beta to low-beta
                if best_pair is None:
                    cands = []
                    if len(longs) >= 2:
                        lo_l = min(longs, key=lambda x: x[2])
                        hi_l_opts = [x for x in longs if x[0] != lo_l[0] and (_coin_cap(x[0]) - x[1]) > 1e-3]
                        if hi_l_opts:
                            hi_l = max(hi_l_opts, key=lambda x: x[2])
                            if hi_l[2] - lo_l[2] > 0.05:
                                cands.append((lo_l[0], hi_l[0], min(lo_l[1] - min_ntl, _coin_cap(hi_l[0]) - hi_l[1]), hi_l[2] - lo_l[2]))
                    if len(shorts) >= 2:
                        hi_s = max(shorts, key=lambda x: x[2])
                        lo_s_opts = [x for x in shorts if x[0] != hi_s[0] and (_coin_cap(x[0]) - abs(x[1])) > 1e-3]
                        if lo_s_opts:
                            lo_s = min(lo_s_opts, key=lambda x: x[2])
                            if hi_s[2] - lo_s[2] > 0.05:
                                # Making lo_s MORE negative (-d) and hi_s LESS negative (+d): c_dec=lo_s, c_inc=hi_s
                                cands.append((lo_s[0], hi_s[0], min(abs(hi_s[1]) - min_ntl, _coin_cap(lo_s[0]) - abs(lo_s[1])), hi_s[2] - lo_s[2]))
                    if cands:
                        best_pair = max(cands, key=lambda t: t[3] * t[2])

            if best_pair is None:
                # Discrete pair-close fallback when continuous trimming hits min_ntl:
                # close one long/short pair (or trim by min(|v_l|, |v_s|)) that lowers |nb_usd|
                # while keeping dollar neutrality intact.
                all_longs = [(c, v, float(betas.get(c, 1.0))) for c, v in out.items() if v > 1e-6]
                all_shorts = [(c, v, float(betas.get(c, 1.0))) for c, v in out.items() if v < -1e-6]
                if not all_longs or not all_shorts:
                    break
                if b_sign > 0.0:
                    hi_l = max(all_longs, key=lambda x: (x[2], x[1]))
                    lo_s = min(all_shorts, key=lambda x: (x[2], -abs(x[1])))
                    b_diff_d = hi_l[2] - lo_s[2]
                    if b_diff_d <= 0.05:
                        break
                    pair_d = min(hi_l[1], abs(lo_s[1]))
                    if abs(nb_usd - pair_d * b_diff_d) >= abs(nb_usd) - 1e-6:
                        break
                    new_l = hi_l[1] - pair_d
                    new_s = lo_s[1] + pair_d
                    out[hi_l[0]] = 0.0 if new_l < min_ntl - 1e-9 else new_l
                    out[lo_s[0]] = 0.0 if abs(new_s) < min_ntl - 1e-9 else new_s
                else:
                    hi_s = max(all_shorts, key=lambda x: (x[2], abs(x[1])))
                    lo_l = min(all_longs, key=lambda x: (x[2], -x[1]))
                    b_diff_d = hi_s[2] - lo_l[2]
                    if b_diff_d <= 0.05:
                        break
                    pair_d = min(lo_l[1], abs(hi_s[1]))
                    if abs(nb_usd + pair_d * b_diff_d) >= abs(nb_usd) - 1e-6:
                        break
                    new_l = lo_l[1] - pair_d
                    new_s = hi_s[1] + pair_d
                    out[lo_l[0]] = 0.0 if new_l < min_ntl - 1e-9 else new_l
                    out[hi_s[0]] = 0.0 if abs(new_s) < min_ntl - 1e-9 else new_s
                _recenter_dollar()
                continue
            c_dec, c_inc, max_d, b_diff = best_pair
            need_d = max(0.0, (abs(nb_usd) - tol_beta_usd) / max(b_diff, 1e-6))
            step_d = min(max_d, need_d)
            if step_d <= 1e-3:
                break
            out[c_dec] -= step_d
            out[c_inc] += step_d

        _recenter_dollar()

    return out


def _suppress_dust_resizes(
    planned: dict[str, float],
    positions: dict[str, dict[str, Any]],
    *,
    min_rebalance_notional_usd: float,
    equity_usd: float,
    max_net_dollar_frac: float = 0.02,
    frozen_net_dollar_usd: float = 0.0,
    betas: dict[str, float] | None = None,
    frozen_net_beta_usd: float = 0.0,
    max_net_beta: float = 0.0,
    relative_deadband_frac: float = 0.0,
) -> dict[str, float]:
    """Suppress sub-threshold same-side resize deltas (< min_rebalance_notional_usd or < relative_deadband_frac) while preserving neutrality.

    Never suppresses opens, closes, or sign flips; only snaps tiny same-side adjustments back to held
    notional when doing so keeps dollar and BTC-beta exposure within neutrality limits.
    """
    min_rebal = max(0.0, float(min_rebalance_notional_usd))
    rel_db = max(0.0, float(relative_deadband_frac))
    if (min_rebal <= 0.0 and rel_db <= 0.0) or not planned or equity_usd <= 0.0:
        return planned
    out = dict(planned)
    max_net_dollar_usd = max(0.0, float(max_net_dollar_frac)) * float(equity_usd)
    max_net_beta_usd = max(0.0, float(max_net_beta)) * float(equity_usd) if (max_net_beta > 0.0 and betas) else 0.0

    candidates: list[tuple[float, str, float, float]] = []
    for c, target_v in out.items():
        cur_pos = positions.get(c)
        if cur_pos is None or target_v == 0.0:
            continue
        cur_v = as_float(cur_pos.get("signed_notional_usd"), 0.0)
        if (cur_v * target_v) <= 1e-6:
            continue  # flip or opening from zero -> never suppress
        delta = target_v - cur_v
        abs_d = abs(delta)
        eff_thresh = max(min_rebal, rel_db * abs(cur_v))
        if 1e-6 < abs_d < eff_thresh:
            candidates.append((abs_d, c, cur_v, delta))

    if not candidates:
        return out

    cur_net_dollar = float(frozen_net_dollar_usd) + sum(out.values())
    cur_net_beta_usd = (
        float(frozen_net_beta_usd) + sum(v * float(betas.get(c, 1.0)) for c, v in out.items())
        if betas
        else 0.0
    )
    candidates.sort(key=lambda item: (item[0], item[1]))
    for _abs_d, c, cur_v, delta in candidates:
        cand_net_dollar = cur_net_dollar - delta
        dollar_ok = (abs(cand_net_dollar) <= max_net_dollar_usd + 1e-6) or (
            abs(cand_net_dollar) <= abs(cur_net_dollar) + 1e-6
        )
        if not dollar_ok:
            continue
        if max_net_beta_usd > 0.0 and betas:
            b_c = float(betas.get(c, 1.0))
            cand_net_beta = cur_net_beta_usd - delta * b_c
            beta_ok = (abs(cand_net_beta) <= max_net_beta_usd + 1e-6) or (
                abs(cand_net_beta) <= abs(cur_net_beta_usd) + 1e-6
            )
            if not beta_ok:
                continue
            cur_net_beta_usd = cand_net_beta
        out[c] = cur_v
        cur_net_dollar = cand_net_dollar
    return out


def plan_xsec_alpha_tick_intents(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: XSecAlphaConfig = XSecAlphaConfig(),
    now_ms: int | None = None,
    live_ctxs: dict[str, dict[str, Any]] | None = None,
    candles_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    funding_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    btc_dvol_snap: dict[str, Any] | None = None,
    force_rebalance: bool = False,
    exit_only: bool = False,
    info_url: str = HL_INFO_URL,
    precomputed_betas: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Plan one idempotent HyperCore Cross-Sectional Alpha tick and return target intents."""
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"
    trades_path = state_dir / "trades.parquet"

    state = _load_or_init_state(state_path, cfg)
    prev_ms = int(state.get("last_tick_ms") or 0)
    if prev_ms > 0 and cfg.min_tick_interval_ms > 0 and (ts_ms - prev_ms) < cfg.min_tick_interval_ms and not force_rebalance:
        return {
            "skipped": True,
            "reason": "min_tick_interval",
            "state": state,
            "summary": build_summary(state),
            "tick": None,
            "trades": [],
            "intents": [],
        }

    if live_ctxs is None or candles_by_coin is None:
        open_pos_coins = list((state.get("positions") or {}).keys())
        req_lookback_h = 192
        if cfg.us_session_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(cfg.us_session_lookback_hours) + 48)
        if cfg.clv_pressure_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(cfg.clv_lookback_hours) + 48)
        if cfg.var_ratio_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(cfg.var_ratio_lookback_hours) + 48)
        if cfg.nfrc_weight > 0.0:
            req_lookback_h = max(req_lookback_h, int(cfg.nfrc_lookback_hours) + 48)
        if cfg.use_rl_alpha_ensemble or cfg.use_promoted_alpha_pool:
            req_lookback_h = max(req_lookback_h, int(cfg.rl_ensemble_lookback_hours) + 24)
        f_cache_dir = state_dir.parent / "xsec_funding_cache"
        c_cache_dir = state_dir.parent / "xsec_candle_cache"
        f_ctxs, f_candles, f_fund = fetch_xsec_live_inputs(
            client,
            now_ms=ts_ms,
            cfg=cfg,
            info_url=info_url,
            lookback_hours=req_lookback_h,
            extra_coins=open_pos_coins,
            funding_cache_dir=f_cache_dir,
            candle_cache_dir=c_cache_dir,
        )
        ctxs = live_ctxs if live_ctxs is not None else f_ctxs
        candles = candles_by_coin if candles_by_coin is not None else f_candles
        fund_hist = funding_by_coin if funding_by_coin is not None else f_fund
    else:
        ctxs = live_ctxs
        candles = candles_by_coin
        fund_hist = funding_by_coin or {}

    build_sha = current_build_sha()
    prev_cfg_hash = str(state.get("config_hash") or "").strip()
    cfg_hash = compute_config_hash(asdict(cfg))
    config_epoch_changed = bool(prev_cfg_hash and prev_cfg_hash != cfg_hash)
    state["build_sha"] = build_sha
    state["config_hash"] = cfg_hash

    dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0

    # 1. Idle-cash Tier-0 reserve sweep accrual (idempotent)
    positions: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in (state.get("positions") or {}).items() if isinstance(v, dict)
    }
    positions_backup = {k: dict(v) for k, v in positions.items()}
    prev_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
    prev_swept = max(0.0, as_float(state.get("swept_treasury_usd"), 0.0))
    prev_last_idle_ms = max(0, _int_safe(state.get("last_idle_accrual_ms"), prev_ms)) or prev_ms
    locked_start = sum(abs(as_float(p.get("notional_usd"))) for p in positions.values()) / max(cfg.per_leg_margin_leverage, 1.0)
    idle_accrual = accrue_idle_cash_reserve_yield(
        state,
        now_ms=ts_ms,
        locked_capital_usd=locked_start,
        equity_usd=prev_equity,
        reserve_apr_pct=cfg.idle_cash_lending_apr_pct,
        data_root=state_dir.parent,
        has_open_positions=bool(positions),
        margin_buffer_share=cfg.margin_buffer_share,
        dt_cap_hours=dt_cap_h,
        prev_tick_ms=prev_ms,
    )
    eff_idle_apr_pct = float(idle_accrual["reserve_apr_pct"])
    tick_idle_yield_usd = float(idle_accrual["tick_reserve_yield_usd"])

    # 2. Mark-to-Market + Exact Integer-Hour Funding Accrual on Open Positions
    btc_px_now = as_float((ctxs.get("BTC") or {}).get("mark_px"), 0.0)
    btc_closed_bars: list[tuple[int, float]] = (
        _extract_closed_hourly_closes(candles.get("BTC") or [], now_ms=ts_ms) if candles else []
    )
    if btc_px_now <= 0.0 and btc_closed_bars:
        btc_px_now = as_float(btc_closed_bars[-1][1], 0.0)

    def _resolve_btc_px_at_ms(target_ms: int) -> float:
        if btc_closed_bars and target_ms > 0:
            before = [px for t_b, px in btc_closed_bars if t_b <= target_ms and px > 0.0]
            if before:
                return float(before[-1])
            nearest = min(btc_closed_bars, key=lambda item: abs(item[0] - target_ms))
            if nearest[1] > 0.0:
                return float(nearest[1])
        return btc_px_now

    tick_price_pnl = 0.0
    tick_funding_pnl = 0.0
    tick_costs = 0.0
    trade_rows: list[dict[str, Any]] = []
    closed_returns_bps: list[float] = list(state.get("closed_trade_returns_bps") or [])

    for coin, pos in list(positions.items()):
        if as_float(pos.get("entry_btc_px"), 0.0) <= 0.0:
            backfill_btc = _resolve_btc_px_at_ms(_int_safe(pos.get("opened_ms"), 0))
            if backfill_btc > 0.0:
                pos["entry_btc_px"] = backfill_btc
        if as_float(pos.get("last_btc_px"), 0.0) <= 0.0:
            init_last_btc = btc_px_now if btc_px_now > 0.0 else as_float(pos.get("entry_btc_px"), 0.0)
            if init_last_btc > 0.0:
                pos["last_btc_px"] = init_last_btc
        c_ctx = ctxs.get(coin)
        if not isinstance(c_ctx, dict):
            continue
        cur_px = as_float(c_ctx.get("mark_px"), 0.0)
        last_px = as_float(pos.get("last_mark_px"), as_float(pos.get("entry_px"), 0.0))
        qty = as_float(pos.get("qty"), 0.0)
        if cur_px <= 0.0 or last_px <= 0.0 or abs(qty) <= 1e-12:
            continue
        p_start = pc.position_accrual_start_ms(pos, prev_ms)
        price_d = qty * (cur_px - last_px)
        beta_i = as_float(pos.get("btc_beta"), 1.0)
        prev_btc_px = as_float(pos.get("last_btc_px"), btc_px_now)
        r_coin_step = (cur_px - last_px) / last_px
        r_btc_step = (
            (btc_px_now - prev_btc_px) / prev_btc_px
            if (btc_px_now > 0.0 and prev_btc_px > 0.0)
            else 0.0
        )
        resid_price_d = (qty * last_px) * (r_coin_step - beta_i * r_btc_step)
        if not math.isfinite(resid_price_d):
            resid_price_d = price_d
        cur_signed_ntl = qty * cur_px
        fund_h = as_float(c_ctx.get("funding_hourly"), 0.0)
        total_fund_rate, _settled_h = _compute_realized_funding_rate_sum(
            fund_hist.get(coin) or [],
            start_ms=p_start,
            end_ms=ts_ms,
            fallback_hourly_rate=fund_h,
            cap_hours=dt_cap_h,
        )
        # Positive funding rate: shorts (cur_signed_ntl < 0) receive; longs pay.
        fund_d = (-cur_signed_ntl) * total_fund_rate
        if not (math.isfinite(price_d) and math.isfinite(fund_d)):
            continue
        tick_price_pnl += price_d
        tick_funding_pnl += fund_d
        prev_cum_price_pnl = as_float(pos.get("cum_price_pnl_usd"))
        pos["last_mark_px"] = cur_px
        if btc_px_now > 0.0:
            pos["last_btc_px"] = btc_px_now
        pos["notional_usd"] = round(abs(cur_signed_ntl), 2)
        pos["signed_notional_usd"] = round(cur_signed_ntl, 2)
        pos["margin_locked_usd"] = _pos_margin_locked_usd(cur_signed_ntl, cfg.per_leg_margin_leverage)
        pos["last_accrual_ms"] = ts_ms
        pos["hours_held"] = round(as_float(pos.get("hours_held")) + max(0.0, (ts_ms - p_start) / 3_600_000.0), 2)
        pos["cum_price_pnl_usd"] = round(prev_cum_price_pnl + price_d, 4)
        pos["cum_resid_price_pnl_usd"] = round(
            as_float(pos.get("cum_resid_price_pnl_usd"), prev_cum_price_pnl) + resid_price_d,
            4,
        )
        pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd")) + fund_d, 4)
        pos["net_pnl_usd"] = round(
            pos["cum_price_pnl_usd"] + pos["cum_funding_usd"] - as_float(pos.get("cum_cost_usd")),
            4,
        )
        update_position_excursion(pos, notional_usd=max(abs(cur_signed_ntl), 1.0), pnl_usd=pos["net_pnl_usd"])

    # 3. Two-Stage Bounded NAV Sanity Guard (before committing rebalance trades)
    raw_tick_pnl = tick_price_pnl + tick_funding_pnl + tick_idle_yield_usd
    raw_ret_pct = (raw_tick_pnl / max(prev_equity, 1.0)) * 100.0
    nav_guard_triggered = False
    pending_ms_f = opt_finite_float(state.get("nav_guard_pending_ms"))
    nav_guard_pending = int(pending_ms_f) if (pending_ms_f is not None and pending_ms_f > 0.0) else None
    nav_guard_pending_ret = opt_finite_float(state.get("nav_guard_pending_ret_pct"))
    jump_exceeded = prev_equity > 0.0 and (
        (not math.isfinite(raw_ret_pct))
        or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
    )
    if jump_exceeded and nav_guard_pending is not None and (ts_ms - nav_guard_pending) >= NAV_GUARD_CONFIRM_MS:
        confirmed = math.isfinite(raw_ret_pct) and (
            nav_guard_pending_ret is None
            or (
                (raw_ret_pct * nav_guard_pending_ret) > 0.0
                and abs(raw_ret_pct - nav_guard_pending_ret)
                <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
            )
        )
        if confirmed:
            jump_exceeded = False
            state.pop("nav_guard_pending_ms", None)
            state.pop("nav_guard_pending_ret_pct", None)
        else:
            # Opposite direction or inconsistent magnitude -> restart confirmation window
            state["nav_guard_pending_ms"] = ts_ms
            state["nav_guard_pending_ret_pct"] = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
    elif not jump_exceeded:
        state.pop("nav_guard_pending_ms", None)
        state.pop("nav_guard_pending_ret_pct", None)

    if jump_exceeded:
        nav_guard_triggered = True
        state["nav_guard_triggers"] = int(state.get("nav_guard_triggers") or 0) + 1
        if nav_guard_pending is None:
            state["nav_guard_pending_ms"] = ts_ms
            state["nav_guard_pending_ret_pct"] = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        positions = positions_backup
        tick_price_pnl = 0.0
        tick_funding_pnl = 0.0
        tick_idle_yield_usd = 0.0

    fresh_betas: dict[str, float] = {}
    if (not nav_guard_triggered) and positions and candles:
        if precomputed_betas is not None:
            fresh_betas = {c: float(precomputed_betas[c]) for c in positions if c in precomputed_betas}
            missing_pos_coins = [c for c in positions if c not in fresh_betas]
            if missing_pos_coins:
                fresh_betas.update(
                    _compute_coin_btc_betas(
                        candles,
                        missing_pos_coins,
                        now_ms=ts_ms,
                        beta_lookback_hours=cfg.beta_lookback_hours,
                    )
                )
        else:
            fresh_betas = _compute_coin_btc_betas(
                candles,
                positions.keys(),
                now_ms=ts_ms,
                beta_lookback_hours=cfg.beta_lookback_hours,
            )
        for coin_b, pos_b in positions.items():
            if coin_b in fresh_betas:
                pos_b["btc_beta"] = round(float(fresh_betas[coin_b]), 4)

    mid_equity = max(1.0, prev_equity + tick_price_pnl + tick_funding_pnl + tick_idle_yield_usd)
    hwm_cur = max(as_float(state.get("hwm_equity_usd"), cfg.starting_capital_usd), mid_equity)
    dd_cur = max(0.0, (hwm_cur - mid_equity) / max(hwm_cur, 1.0) * 100.0)

    # 3b. Per-coin tail stop-loss & cooldown enforcement (runs on every tick, including inter-rebalance)
    raw_cooldowns = state.get("stop_loss_cooldowns")
    clear_stale_cd = config_epoch_changed
    stop_loss_cooldowns: dict[str, int] = (
        {}
        if clear_stale_cd
        else {
            str(c): _int_safe(exp_ms, 0)
            for c, exp_ms in (raw_cooldowns.items() if isinstance(raw_cooldowns, dict) else ())
            if str(c).strip()
            and _int_safe(exp_ms, 0) > ts_ms
            and not (cfg.btc_beta_neutralize and str(c).strip().upper() == "BTC")
        }
    )
    stopped_coins: dict[str, float] = {}
    stale_stopped_coins: dict[str, float] = {}
    soft_trimmed_coins: dict[str, dict[str, float]] = {}
    stop_neutrality_trimmed_coins: set[str] = set()
    if (not nav_guard_triggered) and cfg.per_coin_stop_loss_bps > 0.0 and positions:
        stop_thresh_bps = float(cfg.per_coin_stop_loss_bps)
        cd_ms = int(max(0.0, float(cfg.per_coin_stop_cooldown_hours)) * MS_PER_HOUR)
        prior_sig_meta = state.get("last_signal_meta") if isinstance(state.get("last_signal_meta"), dict) else None
        for coin_sl, pos_sl in positions.items():
            # Never stop-loss or cooldown BTC when it serves as the portfolio's beta hedge leg.
            if cfg.btc_beta_neutralize and str(coin_sl).strip().upper() == "BTC":
                continue
            c_ctx_sl = ctxs.get(coin_sl)
            if not isinstance(c_ctx_sl, dict):
                continue
            cur_px_sl = as_float(c_ctx_sl.get("mark_px"), 0.0)
            if cur_px_sl <= 0.0:
                continue
            beta_i = as_float(pos_sl.get("btc_beta"), 1.0)
            entry_px_sl = as_float(pos_sl.get("entry_px"), 0.0)
            entry_btc_sl = as_float(pos_sl.get("entry_btc_px"), 0.0)
            qty_sl = as_float(pos_sl.get("qty"), 0.0)
            cur_signed_sl = as_float(pos_sl.get("signed_notional_usd"), 0.0)
            ref_ntl_sl = (
                abs(qty_sl) * entry_px_sl
                if (entry_px_sl > 0.0 and abs(qty_sl) > 1e-12)
                else abs(cur_signed_sl)
            )
            resid_net_pnl_usd = (
                as_float(pos_sl.get("cum_resid_price_pnl_usd"), as_float(pos_sl.get("cum_price_pnl_usd")))
                + as_float(pos_sl.get("cum_funding_usd"))
                - as_float(pos_sl.get("cum_cost_usd"))
            )
            resid_pnl_ret_bps = (resid_net_pnl_usd / max(ref_ntl_sl, 1.0)) * 1e4
            if entry_px_sl > 0.0 and abs(qty_sl) > 1e-12:
                side_sign_sl = 1.0 if qty_sl > 0.0 else -1.0
                coin_ret = (cur_px_sl / entry_px_sl) - 1.0
                btc_ret = (
                    ((btc_px_now / entry_btc_sl) - 1.0)
                    if (btc_px_now > 0.0 and entry_btc_sl > 0.0)
                    else 0.0
                )
                resid_px_ret_bps = side_sign_sl * (coin_ret - beta_i * btc_ret) * 1e4
                live_mtm_ret_bps = min(resid_px_ret_bps, resid_pnl_ret_bps)
            else:
                live_mtm_ret_bps = resid_pnl_ret_bps

            eff_hard_thresh_bps = stop_thresh_bps
            eff_soft_thresh_bps: float | None = None
            coin_sigma_bps: float | None = None
            if (
                cfg.use_vol_scaled_soft_trim
                and float(cfg.soft_trim_sigma) > 0.0
                and float(cfg.hard_stop_sigma) > float(cfg.soft_trim_sigma)
            ):
                coin_sigma_bps = _estimate_coin_horizon_sigma_bps(
                    coin_sl,
                    pos_sl,
                    candles_by_coin=candles,
                    sig_meta=prior_sig_meta,
                    now_ms=ts_ms,
                    cfg=cfg,
                )
                if coin_sigma_bps is not None and coin_sigma_bps > 0.0:
                    vol_soft = max(
                        float(cfg.soft_trim_min_bps),
                        min(float(cfg.soft_trim_max_bps), float(cfg.soft_trim_sigma) * coin_sigma_bps),
                    )
                    vol_hard = max(
                        max(vol_soft + 50.0, float(cfg.hard_stop_min_bps)),
                        min(float(cfg.hard_stop_max_bps), float(cfg.hard_stop_sigma) * coin_sigma_bps),
                    )
                    # per_coin_stop_loss_bps is always a hard ceiling: the vol-scaled stop may only
                    # tighten it, never loosen it (the default 1200 bps used to defer to vol_hard
                    # up to hard_stop_max_bps = 2400 bps). The soft trim keeps its sigma ratio below it.
                    eff_hard_thresh_bps = min(vol_hard, stop_thresh_bps)
                    ratio_sh = float(cfg.soft_trim_sigma) / max(float(cfg.hard_stop_sigma), 1e-6)
                    eff_soft_thresh_bps = min(vol_soft, eff_hard_thresh_bps * ratio_sh)

            stale_tightened = False
            if float(cfg.stale_loser_hours) > 0.0 and float(cfg.stale_loser_stop_bps) > 0.0:
                opened_ms_sl = _int_safe(pos_sl.get("opened_ms"), 0)
                age_h_sl = (
                    max(0.0, (ts_ms - opened_ms_sl) / MS_PER_HOUR)
                    if opened_ms_sl > 0
                    else as_float(pos_sl.get("hours_held"))
                )
                if age_h_sl >= float(cfg.stale_loser_hours) and float(cfg.stale_loser_stop_bps) < eff_hard_thresh_bps:
                    eff_hard_thresh_bps = float(cfg.stale_loser_stop_bps)
                    stale_tightened = True
                    if eff_soft_thresh_bps is not None:
                        eff_soft_thresh_bps = min(eff_soft_thresh_bps, eff_hard_thresh_bps)

            if math.isfinite(live_mtm_ret_bps) and live_mtm_ret_bps <= -eff_hard_thresh_bps:
                if stale_tightened:
                    stale_stopped_coins[coin_sl] = round(live_mtm_ret_bps, 2)
                stopped_coins[coin_sl] = round(live_mtm_ret_bps, 2)
                if cd_ms > 0:
                    stop_loss_cooldowns[coin_sl] = ts_ms + cd_ms
            elif (
                eff_soft_thresh_bps is not None
                and not bool(pos_sl.get("soft_trim_applied", False))
                and math.isfinite(live_mtm_ret_bps)
                and live_mtm_ret_bps <= -eff_soft_thresh_bps
            ):
                eff_trim_frac = max(0.10, min(0.90, float(cfg.soft_trim_fraction)))
                cur_abs_sl = abs(cur_signed_sl)
                post_trim_abs = cur_abs_sl * (1.0 - eff_trim_frac)
                if post_trim_abs < cfg.min_position_notional_usd:
                    if cur_abs_sl > cfg.min_position_notional_usd * 1.15:
                        eff_trim_frac = max(0.10, 1.0 - (cfg.min_position_notional_usd / cur_abs_sl))
                    else:
                        stopped_coins[coin_sl] = round(live_mtm_ret_bps, 2)
                        if cd_ms > 0:
                            stop_loss_cooldowns[coin_sl] = ts_ms + cd_ms
                        continue
                soft_trimmed_coins[coin_sl] = {
                    "ret_bps": round(live_mtm_ret_bps, 2),
                    "sigma_bps": round(coin_sigma_bps or 0.0, 2),
                    "soft_thresh_bps": round(eff_soft_thresh_bps, 2),
                    "hard_thresh_bps": round(eff_hard_thresh_bps, 2),
                    "trim_frac": round(eff_trim_frac, 4),
                }
    state["stop_loss_cooldowns"] = stop_loss_cooldowns
    if stale_stopped_coins:
        state["stale_loser_stops_count"] = _int_safe(state.get("stale_loser_stops_count"), 0) + len(stale_stopped_coins)
        state["last_stale_loser_stops"] = {"ts_ms": ts_ms, "coins": dict(stale_stopped_coins)}
    active_stop_excluded = set(stopped_coins.keys()) | set(stop_loss_cooldowns.keys())

    # 4. Scheduled Cross-Sectional Rebalance (every rebalance_interval_hours, initial open, or immediate DD halt)
    last_rebal_ms = int(state.get("last_rebalance_ms") or 0)
    dd_emergency_flatten = (not nav_guard_triggered) and (dd_cur >= cfg.dd_halt_entries_pct) and bool(positions)
    pre_net_dollar = sum(as_float(p.get("signed_notional_usd")) for p in positions.values())
    pre_net_beta_usd = sum(
        as_float(p.get("signed_notional_usd")) * as_float(p.get("btc_beta"), 1.0) for p in positions.values()
    )
    drift_recenter_needed = (
        (not nav_guard_triggered)
        and (not exit_only)
        and len(positions) >= 1
        and (len(positions) >= 2 or bool(candles))
        and (
            (abs(pre_net_dollar) / mid_equity) > 0.025
            or (
                cfg.drift_recenter_net_delta_frac > 0.0
                and (abs(pre_net_dollar) / mid_equity) >= cfg.drift_recenter_net_delta_frac
            )
            or (
                cfg.btc_beta_neutralize
                and cfg.max_post_deadband_net_beta > 0.0
                and (abs(pre_net_beta_usd) / mid_equity) >= cfg.max_post_deadband_net_beta
            )
        )
    )
    rebal_jitter_ms = min(300_000, int(0.1 * max(0.0, float(cfg.rebalance_interval_hours)) * MS_PER_HOUR))
    rebal_due = dd_emergency_flatten or (
        (not nav_guard_triggered)
        and (not exit_only)
        and (
            force_rebalance
            or config_epoch_changed
            or last_rebal_ms <= 0
            or (ts_ms - last_rebal_ms) >= max(0, int(cfg.rebalance_interval_hours * MS_PER_HOUR) - rebal_jitter_ms)
        )
    )
    did_rebalance = False
    did_drift_recenter = False
    rebal_turnover_usd = 0.0
    sig_meta: dict[str, Any] = dict(state.get("last_signal_meta") or {})
    exec_planned_targets: dict[str, float] | None = None
    exec_valid_coins: list[str] = []

    if rebal_due:
        # Drawdown brake: halve leverage above dd_half_leverage_pct, flatten above dd_halt_entries_pct
        eff_gross = 0.0
        dvol_guard_active = False
        if dd_cur >= cfg.dd_halt_entries_pct:
            target_weights: dict[str, float] = {}
            sig_meta = {"reason": f"dd_halt({dd_cur:.2f}%)", "gross_leverage": 0.0, "intentional_flatten": True}
        else:
            eff_gross = cfg.target_gross_leverage * (0.5 if dd_cur >= cfg.dd_half_leverage_pct else 1.0)
            dvol_guard_info: dict[str, Any] = {"enabled": bool(cfg.enable_dvol_spike_guard), "active": False, "gross_scale": 1.0}
            if cfg.enable_dvol_spike_guard:
                dvol_raw: Any = btc_dvol_snap
                if dvol_raw is None and (client is not None or live_ctxs is None):
                    try:
                        from hl_quant.hl_mm_avellaneda_stoikov import fetch_deribit_btc_dvol

                        if client is not None:
                            dvol_raw = fetch_deribit_btc_dvol(client, now_ms=ts_ms)
                        else:
                            with httpx.Client(timeout=5.0) as dvol_client:
                                dvol_raw = fetch_deribit_btc_dvol(dvol_client, now_ms=ts_ms)
                    except Exception:
                        dvol_raw = {"ok": False}
                dvol_doc = _normalize_dvol_snapshot(dvol_raw)
                if bool(dvol_doc.get("ok")):
                    cur_dv = opt_finite_float(dvol_doc.get("btc_dvol"))
                    cur_dv_ratio = opt_finite_float(dvol_doc.get("btc_dvol_24h_ratio"))
                    dvol_guard_info["btc_dvol"] = round(cur_dv, 2) if cur_dv is not None else None
                    dvol_guard_info["btc_dvol_24h_ratio"] = round(cur_dv_ratio, 4) if cur_dv_ratio is not None else None
                    eff_ratio_thresh = float(cfg.dvol_spike_24h_ratio)
                    if cfg.use_relative_dvol_guard and cur_dv_ratio is not None:
                        rel_ratio_thresh = (
                            max(eff_ratio_thresh, 1.15)
                            if abs(eff_ratio_thresh - 1.12) < 1e-9
                            else eff_ratio_thresh
                        )
                        is_dv_spike = bool(
                            (cur_dv is not None and cur_dv > float(cfg.dvol_extreme_panic_level))
                            or (
                                cur_dv_ratio > rel_ratio_thresh
                                and (cur_dv is None or cur_dv >= float(cfg.dvol_spike_ratio_min_level))
                            )
                        )
                        dvol_guard_info["mode"] = "relative_24h"
                        dvol_guard_info["ratio_threshold"] = round(rel_ratio_thresh, 4)
                    else:
                        is_dv_spike = bool(
                            (cur_dv is not None and cur_dv > float(cfg.dvol_spike_level))
                            or (
                                cur_dv_ratio is not None
                                and cur_dv_ratio > eff_ratio_thresh
                                and (cur_dv is None or cur_dv >= float(cfg.dvol_spike_ratio_min_level))
                            )
                        )
                        dvol_guard_info["mode"] = "static_fallback" if cfg.use_relative_dvol_guard else "static"
                    if is_dv_spike:
                        dv_scale = max(0.05, min(1.0, float(cfg.dvol_spike_gross_scale)))
                        eff_gross *= dv_scale
                        dvol_guard_active = True
                        dvol_guard_info["active"] = True
                        dvol_guard_info["gross_scale"] = round(dv_scale, 4)
            state["dvol_guard"] = dvol_guard_info
            cur_weights = {
                c: as_float(p.get("signed_notional_usd")) / mid_equity
                for c, p in positions.items()
                if abs(as_float(p.get("signed_notional_usd"))) > 1e-6
            }
            # Persist and accumulate latent smoothed EMA target weights separately from executed
            # positions so sub-deadband hourly EMA steps (e.g. alpha=0.04 vs 3% deadband) accumulate
            # smoothly across ticks until they breach the turnover deadband instead of freezing.
            ema_prev_weights = cur_weights
            if cfg.weight_ema_alpha < 1.0:
                raw_latent = state.get("latent_target_weights")
                if isinstance(raw_latent, dict) and raw_latent:
                    parsed_latent = {
                        str(k): float(v)
                        for k, v in raw_latent.items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and abs(float(v)) > 1e-8
                    }
                    if parsed_latent:
                        ema_prev_weights = parsed_latent
            target_weights, sig_meta = compute_xsec_target_weights(
                live_ctxs=ctxs,
                candles_by_coin=candles,
                funding_by_coin=fund_hist,
                now_ms=ts_ms,
                cfg=cfg,
                prev_weights=ema_prev_weights,
                effective_gross_leverage=eff_gross,
                equity_usd=mid_equity,
                held_coins=frozenset(positions.keys()),
                precomputed_betas=precomputed_betas,
                cooldown_coins=active_stop_excluded,
                state_dir=state_dir,
            )
            if cfg.enable_dvol_spike_guard:
                sig_meta = {**sig_meta, "dvol_guard": dvol_guard_info}
            if not target_weights and sig_meta.get("reason") in (
                "insufficient_liquid_universe",
                "btc_history_unavailable",
                "insufficient_funding_history",
                "insufficient_session_vol_history",
                "insufficient_wave4_factor_history",
            ):
                rsn_str = str(sig_meta.get("reason") or "other")
                record_gate_rejection(
                    state,
                    ts_ms=ts_ms,
                    symbol="BTC" if rsn_str == "btc_history_unavailable" else "BASKET",
                    venue="hyperliquid",
                    apr_pct=0.0,
                    reason="other",
                    detail=(
                        "btc_history_unavailable"
                        if rsn_str == "btc_history_unavailable"
                        else f"eligible={sig_meta.get('alpha_count', 0)}<{cfg.min_active_coins}"
                    ),
                )

        intentional_flatten = bool(sig_meta.get("intentional_flatten")) or dd_cur >= cfg.dd_halt_entries_pct
        if target_weights or (intentional_flatten and positions):
            did_rebalance = True
            state["last_rebalance_ms"] = ts_ms
            state["rebalance_count"] = int(state.get("rebalance_count") or 0) + 1
            state["last_signal_meta"] = sig_meta

            deadband_usd = max(cfg.min_position_notional_usd, mid_equity * cfg.rebalance_deadband_frac)
            # Defensive uniform scale if any leg still exceeds OI cap (preserves dollar + BTC-beta neutrality)
            oi_scale = 1.0
            if target_weights and cfg.max_coin_oi_share > 0.0:
                for c_chk, w_chk in target_weights.items():
                    c_oi_chk = as_float((ctxs.get(c_chk) or {}).get("oi_usd"), 0.0)
                    raw_abs = abs(w_chk * mid_equity)
                    if c_oi_chk > 0.0 and raw_abs > c_oi_chk * cfg.max_coin_oi_share:
                        oi_scale = min(oi_scale, (c_oi_chk * cfg.max_coin_oi_share) / raw_abs)
            if intentional_flatten and not target_weights:
                state["latent_target_weights"] = {}
            elif target_weights:
                state["latent_target_weights"] = {
                    c: round(float(w) * oi_scale, 8)
                    for c, w in target_weights.items()
                    if abs(float(w) * oi_scale) > 1e-8
                }
            all_coins = sorted(set(positions.keys()) | set(target_weights.keys()))
            defensive_gross_cut = bool(dvol_guard_active or dd_cur >= cfg.dd_half_leverage_pct)
            # Phase A: compute initial post-dust & post-deadband planned target notionals
            raw_targets_map: dict[str, float] = {}
            planned_targets_map: dict[str, float] = {}
            skipped_deadband_coins: list[str] = []
            spread_capped_coins: dict[str, float] = {}
            valid_exec_coins: list[str] = []
            frozen_net_dollar_usd = 0.0
            frozen_net_beta_usd = 0.0
            for coin in all_coins:
                c_ctx = ctxs.get(coin)
                if not isinstance(c_ctx, dict) or as_float(c_ctx.get("mark_px"), 0.0) <= 0.0:
                    cur_unpriced = positions.get(coin)
                    if cur_unpriced is not None:
                        u_ntl = as_float(cur_unpriced.get("signed_notional_usd"), 0.0)
                        frozen_net_dollar_usd += u_ntl
                        frozen_net_beta_usd += u_ntl * as_float(cur_unpriced.get("btc_beta"), 1.0)
                    continue
                valid_exec_coins.append(coin)
                raw_t = target_weights.get(coin, 0.0) * oi_scale * mid_equity
                if coin in stopped_coins or (coin in stop_loss_cooldowns and positions.get(coin) is None):
                    raw_t = 0.0
                    raw_targets_map[coin] = 0.0
                    planned_targets_map[coin] = 0.0
                    spread_capped_coins[coin] = 0.0
                    continue
                if coin in soft_trimmed_coins and positions.get(coin) is not None:
                    cur_signed_st = as_float(positions[coin].get("signed_notional_usd"), 0.0)
                    st_frac = float(soft_trimmed_coins[coin].get("trim_frac", cfg.soft_trim_fraction))
                    st_cap_abs = abs(cur_signed_st) * (1.0 - st_frac)
                    if (raw_t * cur_signed_st) > 0.0 and abs(raw_t) > st_cap_abs:
                        raw_t = math.copysign(st_cap_abs, cur_signed_st)
                    if abs(raw_t) < cfg.min_position_notional_usd:
                        raw_t = 0.0
                    raw_targets_map[coin] = raw_t
                    planned_targets_map[coin] = raw_t
                    spread_capped_coins[coin] = abs(raw_t)
                    continue
                if abs(raw_t) < cfg.min_position_notional_usd:
                    raw_t = 0.0
                raw_targets_map[coin] = raw_t
                cur_pos = positions.get(coin)
                cur_signed_ntl = as_float(cur_pos.get("signed_notional_usd"), 0.0) if cur_pos else 0.0
                delta_ntl = raw_t - cur_signed_ntl
                is_closing = raw_t == 0.0 and cur_pos is not None
                is_opening = raw_t != 0.0 and cur_pos is None
                is_flip = (cur_signed_ntl * raw_t) < -1e-6
                # Never let turnover deadband suppress defensive DVOL / DD risk reductions on open books
                is_defensive_trim = bool(defensive_gross_cut and abs(raw_t) < abs(cur_signed_ntl) - 1e-6)
                rel_deadband_usd = (
                    max(0.0, float(cfg.relative_no_trade_buffer_frac)) * max(abs(raw_t), abs(cur_signed_ntl))
                    if cfg.relative_no_trade_buffer_frac > 0.0
                    else 0.0
                )
                eff_coin_deadband_usd = max(deadband_usd, rel_deadband_usd)
                imp_bps_cur = opt_finite_float(c_ctx.get("impact_spread_bps"))
                in_spread_hysteresis = bool(
                    imp_bps_cur is not None and imp_bps_cur > cfg.max_impact_spread_bps
                )
                in_spread_hysteresis_expand = bool(
                    cur_pos is not None
                    and in_spread_hysteresis
                    and abs(raw_t) > abs(cur_signed_ntl) + 1e-6
                )
                if cur_pos is not None and is_flip and in_spread_hysteresis:
                    # Exit-only hysteresis band: permit closing the existing leg, but suppress
                    # opening a fresh opposite-side position until live spread returns within entry cap.
                    raw_targets_map[coin] = 0.0
                    planned_targets_map[coin] = 0.0
                    spread_capped_coins[coin] = 0.0
                elif (not is_closing) and (not is_opening) and (not is_flip) and in_spread_hysteresis_expand:
                    # Keep liquidity-blocked expansions out of skipped_deadband_coins so neutrality
                    # projection can never un-skip and expand a wide-spread coin past its held size.
                    raw_targets_map[coin] = cur_signed_ntl
                    planned_targets_map[coin] = cur_signed_ntl
                    spread_capped_coins[coin] = abs(cur_signed_ntl)
                elif (
                    (not is_closing)
                    and (not is_opening)
                    and (not is_flip)
                    and (not is_defensive_trim)
                    and abs(delta_ntl) < eff_coin_deadband_usd
                ):
                    planned_targets_map[coin] = cur_signed_ntl
                    skipped_deadband_coins.append(coin)
                else:
                    edge_cost_blocked = False
                    if (
                        cfg.min_expected_edge_to_cost_ratio > 0.0
                        and raw_t != 0.0
                        and (not is_closing)
                        and (not is_defensive_trim)
                        and (is_opening or is_flip or abs(raw_t) > abs(cur_signed_ntl))
                    ):
                        score_c = abs(as_float((sig_meta.get("scores") or {}).get(coin), 0.0))
                        vol_c = max(1e-4, as_float((sig_meta.get("vols") or {}).get(coin), 0.01))
                        exp_edge_bps = score_c * vol_c * math.sqrt(max(1.0, float(cfg.rebalance_interval_hours))) * 1e4 * 0.05
                        eff_imp_c = imp_bps_cur if (imp_bps_cur is not None and imp_bps_cur >= 0.0) else cfg.max_impact_spread_bps
                        _, _, one_way_bps_c = _compute_one_way_cost_bps(cfg, eff_imp_c)
                        rt_cost_bps_c = 2.0 * one_way_bps_c
                        if exp_edge_bps < float(cfg.min_expected_edge_to_cost_ratio) * max(rt_cost_bps_c, 1e-6):
                            edge_cost_blocked = True
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=coin,
                                venue="hyperliquid",
                                apr_pct=exp_edge_bps,
                                reason="edge_to_cost",
                                detail=f"edge={exp_edge_bps:.1f}bps<{cfg.min_expected_edge_to_cost_ratio:.2f}x*{rt_cost_bps_c:.1f}bps",
                            )
                    if edge_cost_blocked:
                        held_target = 0.0 if (is_opening or is_flip) else cur_signed_ntl
                        planned_targets_map[coin] = held_target
                        spread_capped_coins[coin] = abs(held_target)
                    else:
                        planned_targets_map[coin] = raw_t
                        if in_spread_hysteresis:
                            spread_capped_coins[coin] = abs(raw_t)

            # Enforce guarded gross leverage ceiling when defensive DVOL / DD cut is active
            if defensive_gross_cut and eff_gross > 0.0:
                max_guarded_gross_usd = eff_gross * oi_scale * mid_equity
                planned_gross_usd = sum(abs(v) for v in planned_targets_map.values())
                if planned_gross_usd > max_guarded_gross_usd * 1.02 and planned_gross_usd > 1e-6:
                    # First apply exact raw targets on any remaining skipped legs before proportional cap
                    for c_sk in list(skipped_deadband_coins):
                        planned_targets_map[c_sk] = raw_targets_map.get(c_sk, 0.0)
                    skipped_deadband_coins.clear()
                    planned_gross_usd = sum(abs(v) for v in planned_targets_map.values())
                    if planned_gross_usd > max_guarded_gross_usd * 1.02 and planned_gross_usd > 1e-6:
                        g_scale = max_guarded_gross_usd / planned_gross_usd
                        for c_k, v_k in list(planned_targets_map.items()):
                            nv = v_k * g_scale
                            planned_targets_map[c_k] = nv if abs(nv) >= cfg.min_position_notional_usd else 0.0

            # Phase B: Post-deadband dollar & BTC-beta neutrality guard (accounts for unpriced/frozen legs)
            if (not intentional_flatten) and (
                cfg.max_post_deadband_net_delta_frac > 0.0
                or (cfg.btc_beta_neutralize and cfg.max_post_deadband_net_beta > 0.0)
            ):
                sig_betas = sig_meta.get("betas") if isinstance(sig_meta.get("betas"), dict) else {}
                proj_betas = {
                    c: as_float(sig_betas.get(c), as_float((positions.get(c) or {}).get("btc_beta"), 1.0))
                    for c in planned_targets_map
                }
                proj_coin_caps: dict[str, float] = {}
                n_elig_p = _int_safe(sig_meta.get("eligible_count"), len(planned_targets_map))
                sig_vols_24h = sig_meta.get("vols_24h_daily") if isinstance(sig_meta.get("vols_24h_daily"), dict) else {}
                for c in planned_targets_map:
                    c_ctx_p = ctxs.get(c) or {}
                    cap_c_w_p = _compute_coin_liquidity_cap(
                        c_ctx_p,
                        cfg=cfg,
                        equity_usd=mid_equity,
                        n_eligible=n_elig_p,
                    )
                    v24_p = as_float(sig_vols_24h.get(c), 0.0)
                    if cfg.max_coin_daily_vol_risk_pct > 0.0 and v24_p > 1e-6:
                        cap_c_w_p = min(cap_c_w_p, float(cfg.max_coin_daily_vol_risk_pct) / v24_p)
                    cap_c = cap_c_w_p * mid_equity
                    if c in spread_capped_coins:
                        cap_c = min(cap_c, spread_capped_coins[c])
                    imp_bps_p = opt_finite_float(c_ctx_p.get("impact_spread_bps"))
                    if imp_bps_p is None or imp_bps_p < 0.0 or imp_bps_p > cfg.max_impact_spread_bps:
                        # Universally cap every exit-only / wide-spread leg (including deadband-held legs)
                        # so neutrality projection can never expand it beyond its planned/held notional.
                        cap_c = min(cap_c, abs(planned_targets_map[c]))
                    proj_coin_caps[c] = cap_c
                planned_targets_map = _project_post_deadband_targets(
                    planned_targets_map,
                    raw_targets_map,
                    skipped_deadband_coins,
                    equity_usd=mid_equity,
                    max_net_delta_frac=min(cfg.max_post_deadband_net_delta_frac, 0.02) if cfg.max_post_deadband_net_delta_frac > 0.0 else 0.02,
                    min_position_notional_usd=cfg.min_position_notional_usd,
                    frozen_net_dollar_usd=frozen_net_dollar_usd,
                    betas=proj_betas,
                    frozen_net_beta_usd=frozen_net_beta_usd,
                    max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
                    max_single_notional_usd=cfg.max_single_coin_weight * mid_equity,
                    max_notional_by_coin=proj_coin_caps,
                    min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
                )
            if not intentional_flatten:
                planned_targets_map = _clamp_directional_exposure_targets(
                    planned_targets_map,
                    equity_usd=mid_equity,
                    max_net_frac=0.02,
                    frozen_net_dollar_usd=frozen_net_dollar_usd,
                    min_position_notional_usd=cfg.min_position_notional_usd,
                )
                sig_betas_dust = sig_meta.get("betas") if isinstance(sig_meta.get("betas"), dict) else {}
                dust_betas = {
                    c: as_float(sig_betas_dust.get(c), as_float((positions.get(c) or {}).get("btc_beta"), 1.0))
                    for c in planned_targets_map
                }
                planned_targets_map = _suppress_dust_resizes(
                    planned_targets_map,
                    positions,
                    min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
                    equity_usd=mid_equity,
                    max_net_dollar_frac=(
                        min(cfg.max_post_deadband_net_delta_frac, 0.02)
                        if cfg.max_post_deadband_net_delta_frac > 0.0
                        else 0.02
                    ),
                    frozen_net_dollar_usd=frozen_net_dollar_usd,
                    betas=dust_betas,
                    frozen_net_beta_usd=frozen_net_beta_usd,
                    max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
                    relative_deadband_frac=min(0.20, max(0.0, float(cfg.relative_no_trade_buffer_frac))),
                )
            exec_planned_targets = planned_targets_map
            exec_valid_coins = valid_exec_coins

    # 4a. Immediate per-coin stop-loss / vol-scaled soft-trim execution on inter-rebalance or exit_only ticks
    if (exec_planned_targets is None) and (stopped_coins or soft_trimmed_coins):
        sl_planned: dict[str, float] = {}
        sl_valid: list[str] = []
        sl_frozen_dollar = 0.0
        sl_frozen_beta = 0.0
        sl_betas: dict[str, float] = {}
        sl_soft_targets: dict[str, float] = {}
        for coin in sorted(positions.keys()):
            cur_pos = positions[coin]
            cur_signed_ntl = as_float(cur_pos.get("signed_notional_usd"), 0.0)
            cur_beta = as_float(cur_pos.get("btc_beta"), 1.0)
            c_ctx = ctxs.get(coin)
            if not isinstance(c_ctx, dict) or as_float(c_ctx.get("mark_px"), 0.0) <= 0.0:
                sl_frozen_dollar += cur_signed_ntl
                sl_frozen_beta += cur_signed_ntl * cur_beta
                continue
            sl_valid.append(coin)
            if coin in stopped_coins:
                sl_planned[coin] = 0.0
            elif coin in soft_trimmed_coins:
                st_frac = float(soft_trimmed_coins[coin].get("trim_frac", cfg.soft_trim_fraction))
                trimmed_val = cur_signed_ntl * (1.0 - st_frac)
                if abs(trimmed_val) < cfg.min_position_notional_usd:
                    trimmed_val = 0.0
                sl_planned[coin] = trimmed_val
                sl_soft_targets[coin] = trimmed_val
            else:
                sl_planned[coin] = cur_signed_ntl
            sl_betas[coin] = cur_beta
        if sl_planned:
            sl_before = dict(sl_planned)
            # First proportionally trim worst/largest opposite-side leg(s) to preserve dollar neutrality (INV-08)
            stop_neutrality_trimmed_coins = _apply_opposite_leg_neutrality_trim(
                sl_planned,
                positions,
                locked_coins=set(stopped_coins.keys()) | set(soft_trimmed_coins.keys()),
                equity_usd=mid_equity,
                frozen_net_dollar_usd=sl_frozen_dollar,
                cfg=cfg,
            )
            sl_post_net = sl_frozen_dollar + sum(sl_planned.values())
            sl_post_beta = sl_frozen_beta + sum(v * sl_betas.get(c, 1.0) for c, v in sl_planned.items())
            sl_needs_recenter = (
                (abs(sl_post_net) / mid_equity) > 0.025
                or (
                    cfg.drift_recenter_net_delta_frac > 0.0
                    and (abs(sl_post_net) / mid_equity) >= cfg.drift_recenter_net_delta_frac
                )
                or (
                    cfg.btc_beta_neutralize
                    and cfg.max_post_deadband_net_beta > 0.0
                    and (abs(sl_post_beta) / mid_equity) >= cfg.max_post_deadband_net_beta
                )
            )
            if sl_needs_recenter:
                sl_coin_caps: dict[str, float] = {}
                for c in sl_planned:
                    if c in stopped_coins:
                        sl_coin_caps[c] = 0.0
                        continue
                    if c in soft_trimmed_coins:
                        sl_coin_caps[c] = abs(sl_soft_targets.get(c, sl_planned[c]))
                        continue
                    c_ctx_sl = ctxs.get(c) or {}
                    cap_sl = _compute_coin_liquidity_cap(
                        c_ctx_sl,
                        cfg=cfg,
                        equity_usd=mid_equity,
                        n_eligible=len(sl_planned),
                    ) * mid_equity
                    imp_bps_sl = opt_finite_float(c_ctx_sl.get("impact_spread_bps"))
                    if exit_only or imp_bps_sl is None or imp_bps_sl < 0.0 or imp_bps_sl > cfg.max_impact_spread_bps:
                        cap_sl = min(cap_sl, abs(sl_planned[c]))
                    sl_coin_caps[c] = cap_sl
                sl_planned = _project_post_deadband_targets(
                    sl_planned,
                    sl_planned,
                    [],
                    equity_usd=mid_equity,
                    max_net_delta_frac=(cfg.max_post_deadband_net_delta_frac if cfg.max_post_deadband_net_delta_frac > 0.0 else 0.0075),
                    min_position_notional_usd=cfg.min_position_notional_usd,
                    frozen_net_dollar_usd=sl_frozen_dollar,
                    betas=sl_betas,
                    frozen_net_beta_usd=sl_frozen_beta,
                    max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
                    max_single_notional_usd=cfg.max_single_coin_weight * mid_equity,
                    max_notional_by_coin=sl_coin_caps,
                    min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
                )
                sl_planned = _clamp_directional_exposure_targets(
                    sl_planned,
                    equity_usd=mid_equity,
                    max_net_frac=0.02,
                    frozen_net_dollar_usd=sl_frozen_dollar,
                    min_position_notional_usd=cfg.min_position_notional_usd,
                )
                for c_st in stopped_coins:
                    if c_st in sl_planned:
                        sl_planned[c_st] = 0.0
                for c_trim, trim_v in sl_soft_targets.items():
                    if c_trim in sl_planned and abs(sl_planned[c_trim]) > abs(trim_v) + 1e-6:
                        sl_planned[c_trim] = trim_v
                sl_planned = _suppress_dust_resizes(
                    sl_planned,
                    positions,
                    min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
                    equity_usd=mid_equity,
                    max_net_dollar_frac=(
                        min(cfg.max_post_deadband_net_delta_frac, 0.02)
                        if cfg.max_post_deadband_net_delta_frac > 0.0
                        else 0.02
                    ),
                    frozen_net_dollar_usd=sl_frozen_dollar,
                    betas=sl_betas,
                    frozen_net_beta_usd=sl_frozen_beta,
                    max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
                )
                for c_trim, trim_v in sl_soft_targets.items():
                    if c_trim in sl_planned and abs(sl_planned[c_trim]) > abs(trim_v) + 1e-6:
                        sl_planned[c_trim] = trim_v
            if any(
                abs(sl_planned.get(c, 0.0) - sl_before.get(c, 0.0)) > 1e-6
                for c in sl_valid
                if c not in stopped_coins and c not in soft_trimmed_coins
            ):
                did_drift_recenter = True
            exec_planned_targets = sl_planned
            exec_valid_coins = sl_valid

    # 4b. Inter-rebalance & failed-signal MTM drift neutrality re-centering (keeps INV-08 strictly green without churning alpha)
    if (exec_planned_targets is None) and drift_recenter_needed:
        rc_planned: dict[str, float] = {}
        rc_valid: list[str] = []
        rc_frozen_dollar = 0.0
        rc_frozen_beta = 0.0
        rc_betas: dict[str, float] = {}
        for coin in sorted(positions.keys()):
            cur_pos = positions[coin]
            cur_signed_ntl = as_float(cur_pos.get("signed_notional_usd"), 0.0)
            cur_beta = as_float(cur_pos.get("btc_beta"), 1.0)
            c_ctx = ctxs.get(coin)
            if not isinstance(c_ctx, dict) or as_float(c_ctx.get("mark_px"), 0.0) <= 0.0:
                rc_frozen_dollar += cur_signed_ntl
                rc_frozen_beta += cur_signed_ntl * cur_beta
                continue
            rc_valid.append(coin)
            rc_planned[coin] = cur_signed_ntl
            rc_betas[coin] = cur_beta
        if rc_planned:
            rc_coin_caps: dict[str, float] = {}
            for c in rc_planned:
                c_ctx_rc = ctxs.get(c) or {}
                cap_rc = _compute_coin_liquidity_cap(
                    c_ctx_rc,
                    cfg=cfg,
                    equity_usd=mid_equity,
                    n_eligible=len(rc_planned),
                ) * mid_equity
                imp_bps_rc = opt_finite_float(c_ctx_rc.get("impact_spread_bps"))
                if imp_bps_rc is None or imp_bps_rc < 0.0 or imp_bps_rc > cfg.max_impact_spread_bps:
                    # Exit-only spread band: never expand a wide-spread leg during drift recentering.
                    cap_rc = min(cap_rc, abs(rc_planned[c]))
                rc_coin_caps[c] = cap_rc
            recentered = _project_post_deadband_targets(
                rc_planned,
                rc_planned,
                [],
                equity_usd=mid_equity,
                max_net_delta_frac=(cfg.max_post_deadband_net_delta_frac if cfg.max_post_deadband_net_delta_frac > 0.0 else 0.0075),
                min_position_notional_usd=cfg.min_position_notional_usd,
                frozen_net_dollar_usd=rc_frozen_dollar,
                betas=rc_betas,
                frozen_net_beta_usd=rc_frozen_beta,
                max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
                max_single_notional_usd=cfg.max_single_coin_weight * mid_equity,
                max_notional_by_coin=rc_coin_caps,
                min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
            )
            recentered = _clamp_directional_exposure_targets(
                recentered,
                equity_usd=mid_equity,
                max_net_frac=0.02,
                frozen_net_dollar_usd=rc_frozen_dollar,
                min_position_notional_usd=cfg.min_position_notional_usd,
            )
            recentered = _suppress_dust_resizes(
                recentered,
                positions,
                min_rebalance_notional_usd=cfg.min_rebalance_notional_usd,
                equity_usd=mid_equity,
                max_net_dollar_frac=(
                    min(cfg.max_post_deadband_net_delta_frac, 0.02)
                    if cfg.max_post_deadband_net_delta_frac > 0.0
                    else 0.02
                ),
                frozen_net_dollar_usd=rc_frozen_dollar,
                betas=rc_betas,
                frozen_net_beta_usd=rc_frozen_beta,
                max_net_beta=(cfg.max_post_deadband_net_beta if cfg.btc_beta_neutralize else 0.0),
            )
            if any(abs(recentered.get(c, 0.0) - rc_planned.get(c, 0.0)) > 1e-6 for c in rc_valid):
                did_drift_recenter = True
                exec_planned_targets = recentered
                exec_valid_coins = rc_valid

    if (
        exec_planned_targets is not None
        and cfg.use_maker_alo
        and cfg.enable_realistic_alo_fill_model
        and did_rebalance
        and (not did_drift_recenter)
        and any(abs(v) > 1e-6 for v in exec_planned_targets.values())
    ):
        # Uniform basket passive ALO fill damping (<100% fill) preserves exact convex dollar/BTC-beta neutrality.
        traded_imps = [
            max(0.0, as_float((ctxs.get(c) or {}).get("impact_spread_bps"), 4.0))
            for c in exec_valid_coins
            if abs(exec_planned_targets.get(c, 0.0) - as_float((positions.get(c) or {}).get("signed_notional_usd"), 0.0)) > 1e-6
        ]
        if traded_imps:
            p_basket = sum(estimate_passive_alo_fill_probability(iv) for iv in traded_imps) / len(traded_imps)
            damped_targets: dict[str, float] = {}
            for c in exec_valid_coins:
                tgt_c = exec_planned_targets.get(c, 0.0)
                cur_c = as_float((positions.get(c) or {}).get("signed_notional_usd"), 0.0)
                blended_c = cur_c + p_basket * (tgt_c - cur_c)
                if abs(blended_c) < cfg.min_position_notional_usd:
                    blended_c = 0.0 if abs(tgt_c) < cfg.min_position_notional_usd else tgt_c
                damped_targets[c] = round(blended_c, 4)
            exec_planned_targets = damped_targets

    intents: list[SleeveOrderIntent] = []
    if exec_planned_targets is not None:
        for coin in exec_valid_coins:
            raw_target_ntl = exec_planned_targets.get(coin, 0.0)
            cur_pos = positions.get(coin)
            cur_signed_ntl = as_float(cur_pos.get("signed_notional_usd"), 0.0) if cur_pos else 0.0
            delta_ntl = raw_target_ntl - cur_signed_ntl
            if abs(delta_ntl) > 1e-6:
                intents.append(
                    SleeveOrderIntent(
                        intent_id=f"{cfg.strategy_id}:{ts_ms}:{coin}",
                        sleeve_id=cfg.strategy_id,
                        venue="hypercore",
                        coin=coin,
                        target_signed_notional_usd=raw_target_ntl,
                        current_signed_notional_usd=cur_signed_ntl,
                        delta_usd=delta_ntl,
                        urgency="batch_hourly",
                        max_slip_bps=cfg.max_impact_spread_bps,
                        tif="Alo" if cfg.use_maker_alo else "Ioc",
                        ts_ms=ts_ms,
                    )
                )

    return {
        "skipped": False,
        "ts_ms": ts_ms,
        "state_dir": state_dir,
        "state_path": state_path,
        "ticks_path": ticks_path,
        "trades_path": trades_path,
        "cfg": cfg,
        "state": state,
        "positions": positions,
        "ctxs": ctxs,
        "sig_meta": sig_meta,
        "fresh_betas": fresh_betas,
        "exec_planned_targets": exec_planned_targets,
        "exec_valid_coins": exec_valid_coins,
        "did_rebalance": did_rebalance,
        "did_drift_recenter": did_drift_recenter,
        "dd_cur": dd_cur,
        "dt_hours": dt_hours,
        "prev_equity": prev_equity,
        "prev_swept": prev_swept,
        "prev_last_idle_ms": prev_last_idle_ms,
        "eff_idle_apr_pct": eff_idle_apr_pct,
        "tick_price_pnl": tick_price_pnl,
        "tick_funding_pnl": tick_funding_pnl,
        "tick_idle_yield_usd": tick_idle_yield_usd,
        "tick_costs": tick_costs,
        "rebal_turnover_usd": rebal_turnover_usd,
        "trade_rows": trade_rows,
        "closed_returns_bps": closed_returns_bps,
        "nav_guard_triggered": nav_guard_triggered,
        "build_sha": build_sha,
        "cfg_hash": cfg_hash,
        "stopped_coins": stopped_coins,
        "soft_trimmed_coins": soft_trimmed_coins,
        "stop_neutrality_trimmed_coins": sorted(stop_neutrality_trimmed_coins),
        "btc_px_now": btc_px_now,
        "intents": intents,
    }


def apply_xsec_alpha_fills(
    plan: dict[str, Any],
    *,
    fee_override_by_coin: dict[str, float | dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Commit planned cross-sectional fills (with optional pre-trade netted cost overrides) and persist ledgers."""
    if plan.get("skipped"):
        return {
            "skipped": True,
            "reason": plan.get("reason", "min_tick_interval"),
            "state": plan["state"],
            "summary": plan["summary"],
            "tick": None,
            "trades": [],
        }

    ts_ms: int = int(plan["ts_ms"])
    state_dir: Path = plan["state_dir"]
    state_path: Path = plan["state_path"]
    ticks_path: Path = plan["ticks_path"]
    trades_path: Path = plan["trades_path"]
    cfg: XSecAlphaConfig = plan["cfg"]
    state: dict[str, Any] = plan["state"]
    positions: dict[str, dict[str, Any]] = plan["positions"]
    ctxs: dict[str, dict[str, Any]] = plan["ctxs"]
    sig_meta: dict[str, Any] = plan["sig_meta"]
    fresh_betas: dict[str, float] = plan.get("fresh_betas") or {}
    exec_planned_targets: dict[str, float] | None = plan["exec_planned_targets"]
    exec_valid_coins: list[str] = plan["exec_valid_coins"]
    did_rebalance: bool = bool(plan["did_rebalance"])
    did_drift_recenter: bool = bool(plan["did_drift_recenter"])
    dd_cur: float = float(plan["dd_cur"])
    dt_hours: float = float(plan["dt_hours"])
    prev_equity: float = float(plan["prev_equity"])
    prev_swept: float = float(plan["prev_swept"])
    prev_last_idle_ms: int = int(plan["prev_last_idle_ms"])
    eff_idle_apr_pct: float = float(plan["eff_idle_apr_pct"])
    tick_price_pnl: float = float(plan["tick_price_pnl"])
    tick_funding_pnl: float = float(plan["tick_funding_pnl"])
    tick_idle_yield_usd: float = float(plan["tick_idle_yield_usd"])
    tick_costs: float = float(plan["tick_costs"])
    rebal_turnover_usd: float = float(plan["rebal_turnover_usd"])
    trade_rows: list[dict[str, Any]] = list(plan["trade_rows"])
    closed_returns_bps: list[float] = list(plan["closed_returns_bps"])
    nav_guard_triggered: bool = bool(plan["nav_guard_triggered"])
    build_sha: str = str(plan["build_sha"])
    cfg_hash: str = str(plan["cfg_hash"])
    stopped_coins: dict[str, float] = dict(plan.get("stopped_coins") or {})
    soft_trimmed_coins: dict[str, dict[str, float]] = dict(plan.get("soft_trimmed_coins") or {})
    stop_neutrality_trimmed_coins: set[str] = set(plan.get("stop_neutrality_trimmed_coins") or ())
    btc_px_now: float = as_float(plan.get("btc_px_now"), as_float((ctxs.get("BTC") or {}).get("mark_px"), 0.0))
    sig_betas = sig_meta.get("betas") if isinstance(sig_meta.get("betas"), dict) else {}
    sig_vols = sig_meta.get("vols") if isinstance(sig_meta.get("vols"), dict) else {}
    sig_alpha_bps = sig_meta.get("alpha_bps_by_coin") if isinstance(sig_meta.get("alpha_bps_by_coin"), dict) else {}

    # Phase C: execute finalized planned orders (full rebalance OR neutrality-only drift re-center)
    if exec_planned_targets is not None:
        for coin in exec_valid_coins:
            c_ctx = ctxs[coin]
            cur_px = as_float(c_ctx.get("mark_px"), 0.0)
            imp_bps_opt = opt_finite_float(c_ctx.get("impact_spread_bps"))
            imp_bps = imp_bps_opt if (imp_bps_opt is not None and imp_bps_opt >= 0.0) else cfg.max_impact_spread_bps
            fee_bps, slippage_bps, one_way_bps = _compute_one_way_cost_bps(cfg, imp_bps)

            raw_target_ntl = exec_planned_targets.get(coin, 0.0)
            cur_pos = positions.get(coin)
            cur_signed_ntl = as_float(cur_pos.get("signed_notional_usd"), 0.0) if cur_pos else 0.0
            delta_ntl = raw_target_ntl - cur_signed_ntl
            is_closing = raw_target_ntl == 0.0 and cur_pos is not None
            is_flip = (cur_signed_ntl * raw_target_ntl) < -1e-6

            trade_ntl = abs(delta_ntl)
            if trade_ntl <= 1e-6:
                if cur_pos is not None:
                    if coin in fresh_betas:
                        cur_pos["btc_beta"] = round(float(fresh_betas[coin]), 4)
                    elif coin in sig_betas:
                        cur_pos["btc_beta"] = round(float(sig_betas[coin]), 4)
                continue

            if fee_override_by_coin is not None and coin in fee_override_by_coin:
                ov = fee_override_by_coin[coin]
                if isinstance(ov, dict):
                    fee_part_usd = max(0.0, as_float(ov.get("fee_usd"), 0.0))
                    slip_part_usd = max(0.0, as_float(ov.get("slippage_usd"), 0.0))
                    fee_usd = max(0.0, as_float(ov.get("cost_usd"), fee_part_usd + slip_part_usd))
                    eff_slippage_bps = as_float(
                        ov.get("slippage_bps"),
                        (slip_part_usd / trade_ntl * 1e4) if trade_ntl > 1e-9 else 0.0,
                    )
                else:
                    fee_usd = max(0.0, as_float(ov, 0.0))
                    fee_share = (fee_bps / one_way_bps) if one_way_bps > 1e-9 else 0.5
                    fee_part_usd = fee_usd * fee_share
                    slip_part_usd = max(0.0, fee_usd - fee_part_usd)
                    eff_slippage_bps = (slip_part_usd / trade_ntl * 1e4) if trade_ntl > 1e-9 else 0.0
            else:
                fee_part_usd = trade_ntl * (fee_bps * 1e-4)
                slip_part_usd = trade_ntl * (slippage_bps * 1e-4)
                fee_usd = fee_part_usd + slip_part_usd
                eff_slippage_bps = slippage_bps

            tick_costs += fee_usd
            rebal_turnover_usd += trade_ntl

            if is_closing or is_flip:
                assert cur_pos is not None
                # Split exit vs new-side open fee cleanly on sign flip
                close_ntl = abs(cur_signed_ntl)
                close_ratio = min(1.0, max(0.0, close_ntl / trade_ntl)) if trade_ntl > 1e-9 else 1.0
                close_fee_part = fee_part_usd * close_ratio
                close_slip_part = slip_part_usd * close_ratio
                close_fee = close_fee_part + close_slip_part
                open_fee_part = max(0.0, fee_part_usd - close_fee_part)
                open_slip_part = max(0.0, slip_part_usd - close_slip_part)
                open_fee = open_fee_part + open_slip_part
                tot_cost = as_float(cur_pos.get("cum_cost_usd")) + close_fee
                tot_fund = as_float(cur_pos.get("cum_funding_usd"))
                tot_price = as_float(cur_pos.get("cum_price_pnl_usd"))
                final_net = round(tot_fund + tot_price - tot_cost, 4)
                whole_tot_fund = round(tot_fund + as_float(cur_pos.get("partial_realized_funding_usd")), 4)
                whole_tot_cost = round(tot_cost + as_float(cur_pos.get("partial_realized_fees_usd")), 4)
                whole_final_net = round(final_net + as_float(cur_pos.get("partial_realized_pnl_usd")), 4)
                exit_rsn = (
                    "per_coin_stop_loss"
                    if coin in stopped_coins
                    else (
                        "stop_loss_neutrality_trim"
                        if coin in stop_neutrality_trimmed_coins
                        else (
                            "neutrality_recenter"
                            if did_drift_recenter and not did_rebalance
                            else (
                                f"dd_halt({dd_cur:.1f}%)"
                                if dd_cur >= cfg.dd_halt_entries_pct
                                else (
                                    "zero_target_gross"
                                    if sig_meta.get("reason") == "zero_target_gross"
                                    else ("signal_flip" if is_flip else "rebalance_exit")
                                )
                            )
                        )
                    )
                )
                if coin in stopped_coins:
                    state["stop_loss_triggers_count"] = int(state.get("stop_loss_triggers_count") or 0) + 1
                    if isinstance(state.get("latent_target_weights"), dict):
                        state["latent_target_weights"].pop(coin, None)
                state["closed_trades_count"] = int(state.get("closed_trades_count") or 0) + 1
                if close_ntl > 0.0:
                    closed_returns_bps.append(round((final_net / close_ntl) * 1e4, 4))
                finalize_closed_position_timeline(
                    state_dir,
                    strategy_id=cfg.strategy_id,
                    pair=coin,
                    pos=cur_pos,
                    ts_ms=ts_ms,
                    exit_reason=exit_rsn,
                    cum_funding_usd=whole_tot_fund,
                    cum_fees_usd=whole_tot_cost,
                    net_pnl_usd=whole_final_net,
                )
                opened_iso_c = str(
                    cur_pos.get("opened_at") or _fmt_iso_utc(_int_safe(cur_pos.get("opened_ms"), ts_ms))
                )
                closed_iso_c = _fmt_iso_utc(ts_ms)
                trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "observed_at_utc": _fmt_utc(ts_ms),
                        "opened_at": opened_iso_c,
                        "closed_at": closed_iso_c,
                        "action": "CLOSE",
                        "coin": coin,
                        "side": str(cur_pos.get("side") or ("long" if cur_signed_ntl > 0 else "short")),
                        "notional_usd": round(close_ntl, 2),
                        "price": cur_px,
                        "cost_usd": round(close_fee, 4),
                        "entry_fee_usd": round(as_float(cur_pos.get("entry_fee_usd"), 0.0), 4),
                        "entry_slippage_usd": round(as_float(cur_pos.get("entry_slippage_usd"), 0.0), 4),
                        "exit_fee_usd": round(close_fee_part, 4),
                        "exit_slippage_usd": round(close_slip_part, 4),
                        "slippage_bps": round(eff_slippage_bps, 4),
                        "round_trip_cost_usd": round(tot_cost, 4),
                        "funding_pnl_usd": round(tot_fund, 4),
                        "basis_pnl_usd": round(tot_price, 4),
                        "final_net_pnl_usd": final_net,
                        "net_pnl_usd": final_net,
                        "mae_bps": cur_pos.get("mae_bps"),
                        "mfe_bps": cur_pos.get("mfe_bps"),
                        "exit_reason": exit_rsn,
                        "build_sha": cur_pos.get("build_sha") or build_sha,
                        "config_hash": cur_pos.get("config_hash") or cfg_hash,
                    }
                )
                positions.pop(coin, None)
                if is_flip and raw_target_ntl != 0.0:
                    new_side = "long" if raw_target_ntl > 0.0 else "short"
                    opened_iso_f = _fmt_iso_utc(ts_ms)
                    vol_f = opt_finite_float(sig_vols.get(coin))
                    new_pos = {
                        "coin": coin,
                        "side": new_side,
                        "qty": raw_target_ntl / cur_px,
                        "entry_px": cur_px,
                        "last_mark_px": cur_px,
                        **({"entry_btc_px": btc_px_now, "last_btc_px": btc_px_now} if btc_px_now > 0.0 else {}),
                        "notional_usd": round(abs(raw_target_ntl), 2),
                        "signed_notional_usd": round(raw_target_ntl, 2),
                        "margin_locked_usd": _pos_margin_locked_usd(raw_target_ntl, cfg.per_leg_margin_leverage),
                        "opened_ms": ts_ms,
                        "opened_at_utc": _fmt_utc(ts_ms),
                        "opened_at": opened_iso_f,
                        "last_accrual_ms": ts_ms,
                        "hours_held": 0.0,
                        "entry_cost_usd": round(open_fee, 4),
                        "entry_fee_usd": round(open_fee_part, 4),
                        "entry_slippage_usd": round(open_slip_part, 4),
                        "cum_fee_usd": round(open_fee_part, 4),
                        "cum_slippage_usd": round(open_slip_part, 4),
                        "cum_cost_usd": round(open_fee, 4),
                        "cum_funding_usd": 0.0,
                        "cum_price_pnl_usd": 0.0,
                        "cum_resid_price_pnl_usd": 0.0,
                        "partial_realized_pnl_usd": 0.0,
                        "partial_realized_fees_usd": 0.0,
                        "partial_realized_funding_usd": 0.0,
                        "partial_realized_cost_usd": 0.0,
                        "partial_realized_gross_pnl_usd": 0.0,
                        "net_pnl_usd": round(-open_fee, 4),
                        "btc_beta": round(float(fresh_betas.get(coin, sig_betas.get(coin, 1.0))), 4),
                        **({"hourly_vol": round(vol_f, 6)} if (vol_f is not None and vol_f > 0.0) else {}),
                        "alpha_bps": round(float(sig_alpha_bps.get(coin, 0.0)), 2),
                        "horizon_hours": 24.0,
                        "build_sha": build_sha,
                        "config_hash": cfg_hash,
                    }
                    positions[coin] = new_pos
                    trade_rows.append(
                        {
                            "ts_ms": ts_ms,
                            "observed_at_utc": new_pos["opened_at_utc"],
                            "opened_at": opened_iso_f,
                            "action": "OPEN",
                            "coin": coin,
                            "side": new_side,
                            "notional_usd": round(abs(raw_target_ntl), 2),
                            "price": cur_px,
                            "cost_usd": round(open_fee, 4),
                            "entry_fee_usd": round(open_fee_part, 4),
                            "entry_slippage_usd": round(open_slip_part, 4),
                            "exit_fee_usd": 0.0,
                            "exit_slippage_usd": 0.0,
                            "slippage_bps": round(eff_slippage_bps, 4),
                            "exit_reason": "signal_flip_open",
                            "build_sha": build_sha,
                            "config_hash": cfg_hash,
                        }
                    )
            elif cur_pos is None and raw_target_ntl != 0.0:
                new_side = "long" if raw_target_ntl > 0.0 else "short"
                opened_iso_n = _fmt_iso_utc(ts_ms)
                vol_n = opt_finite_float(sig_vols.get(coin))
                new_pos = {
                    "coin": coin,
                    "side": new_side,
                    "qty": raw_target_ntl / cur_px,
                    "entry_px": cur_px,
                    "last_mark_px": cur_px,
                    **({"entry_btc_px": btc_px_now, "last_btc_px": btc_px_now} if btc_px_now > 0.0 else {}),
                    "notional_usd": round(abs(raw_target_ntl), 2),
                    "signed_notional_usd": round(raw_target_ntl, 2),
                    "margin_locked_usd": _pos_margin_locked_usd(raw_target_ntl, cfg.per_leg_margin_leverage),
                    "opened_ms": ts_ms,
                    "opened_at_utc": _fmt_utc(ts_ms),
                    "opened_at": opened_iso_n,
                    "last_accrual_ms": ts_ms,
                    "hours_held": 0.0,
                    "entry_cost_usd": round(fee_usd, 4),
                    "entry_fee_usd": round(fee_part_usd, 4),
                    "entry_slippage_usd": round(slip_part_usd, 4),
                    "cum_fee_usd": round(fee_part_usd, 4),
                    "cum_slippage_usd": round(slip_part_usd, 4),
                    "cum_cost_usd": round(fee_usd, 4),
                    "cum_funding_usd": 0.0,
                    "cum_price_pnl_usd": 0.0,
                    "cum_resid_price_pnl_usd": 0.0,
                    "partial_realized_pnl_usd": 0.0,
                    "partial_realized_fees_usd": 0.0,
                    "partial_realized_funding_usd": 0.0,
                    "partial_realized_cost_usd": 0.0,
                    "partial_realized_gross_pnl_usd": 0.0,
                    "net_pnl_usd": round(-fee_usd, 4),
                    "btc_beta": round(float(fresh_betas.get(coin, sig_betas.get(coin, 1.0))), 4),
                    **({"hourly_vol": round(vol_n, 6)} if (vol_n is not None and vol_n > 0.0) else {}),
                    "alpha_bps": round(float(sig_alpha_bps.get(coin, 0.0)), 2),
                    "horizon_hours": 24.0,
                    "build_sha": build_sha,
                    "config_hash": cfg_hash,
                }
                positions[coin] = new_pos
                trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "observed_at_utc": new_pos["opened_at_utc"],
                        "opened_at": opened_iso_n,
                        "action": "OPEN",
                        "coin": coin,
                        "side": new_side,
                        "notional_usd": round(abs(raw_target_ntl), 2),
                        "price": cur_px,
                        "cost_usd": round(fee_usd, 4),
                        "entry_fee_usd": round(fee_part_usd, 4),
                        "entry_slippage_usd": round(slip_part_usd, 4),
                        "exit_fee_usd": 0.0,
                        "exit_slippage_usd": 0.0,
                        "slippage_bps": round(eff_slippage_bps, 4),
                        "exit_reason": "neutrality_recenter" if (did_drift_recenter and not did_rebalance) else "rebalance_open",
                        "build_sha": build_sha,
                        "config_hash": cfg_hash,
                    }
                )
            elif cur_pos is not None:
                # Same-side resize
                is_trim = abs(raw_target_ntl) < abs(cur_signed_ntl)
                old_abs_qty = abs(as_float(cur_pos.get("qty"), 0.0))
                new_qty = raw_target_ntl / cur_px
                new_abs_qty = abs(new_qty)
                cur_pos["qty"] = new_qty
                cur_pos["last_mark_px"] = cur_px
                if btc_px_now > 0.0:
                    cur_pos["last_btc_px"] = btc_px_now
                cur_pos["notional_usd"] = round(abs(raw_target_ntl), 2)
                cur_pos["signed_notional_usd"] = round(raw_target_ntl, 2)
                cur_pos["margin_locked_usd"] = _pos_margin_locked_usd(raw_target_ntl, cfg.per_leg_margin_leverage)
                trim_row_extras: dict[str, Any] = {}
                if is_trim:
                    keep_ratio = abs(raw_target_ntl) / max(abs(cur_signed_ntl), 1e-9)
                    trim_ratio = max(0.0, 1.0 - keep_ratio)
                    prev_price_pnl = as_float(cur_pos.get("cum_price_pnl_usd"))
                    prev_resid_price_pnl = as_float(cur_pos.get("cum_resid_price_pnl_usd"), prev_price_pnl)
                    prev_fund = as_float(cur_pos.get("cum_funding_usd"))
                    prev_cost = as_float(cur_pos.get("cum_cost_usd"))
                    prev_fee = as_float(cur_pos.get("cum_fee_usd"))
                    prev_slip = as_float(cur_pos.get("cum_slippage_usd"))
                    prev_entry_fee = as_float(cur_pos.get("entry_fee_usd"))
                    prev_entry_slip = as_float(cur_pos.get("entry_slippage_usd"))
                    trim_fund_usd = trim_ratio * prev_fund
                    trim_price_usd = trim_ratio * prev_price_pnl
                    trim_rt_fees_usd = trim_ratio * prev_cost + fee_usd
                    trim_net_pnl_usd = trim_price_usd + trim_fund_usd - trim_rt_fees_usd
                    cur_pos["cum_price_pnl_usd"] = round(prev_price_pnl * keep_ratio, 4)
                    cur_pos["cum_resid_price_pnl_usd"] = round(prev_resid_price_pnl * keep_ratio, 4)
                    cur_pos["cum_funding_usd"] = round(prev_fund * keep_ratio, 4)
                    cur_pos["cum_cost_usd"] = round(prev_cost * keep_ratio, 4)
                    cur_pos["cum_fee_usd"] = round(prev_fee * keep_ratio, 4)
                    cur_pos["cum_slippage_usd"] = round(prev_slip * keep_ratio, 4)
                    cur_pos["entry_fee_usd"] = round(prev_entry_fee * keep_ratio, 4)
                    cur_pos["entry_slippage_usd"] = round(prev_entry_slip * keep_ratio, 4)
                    cur_pos["net_pnl_usd"] = round(
                        cur_pos["cum_price_pnl_usd"] + cur_pos["cum_funding_usd"] - cur_pos["cum_cost_usd"],
                        4,
                    )
                    cur_pos["partial_realized_pnl_usd"] = round(
                        as_float(cur_pos.get("partial_realized_pnl_usd")) + trim_net_pnl_usd,
                        4,
                    )
                    cur_pos["partial_realized_fees_usd"] = round(
                        as_float(cur_pos.get("partial_realized_fees_usd")) + trim_rt_fees_usd,
                        4,
                    )
                    cur_pos["partial_realized_funding_usd"] = round(
                        as_float(cur_pos.get("partial_realized_funding_usd")) + trim_fund_usd,
                        4,
                    )
                    cur_pos["partial_realized_cost_usd"] = cur_pos["partial_realized_fees_usd"]
                    cur_pos["partial_realized_gross_pnl_usd"] = round(
                        as_float(cur_pos.get("partial_realized_gross_pnl_usd")) + trim_price_usd + trim_fund_usd,
                        4,
                    )
                    if coin in soft_trimmed_coins:
                        cur_pos["soft_trim_applied"] = True
                        cur_pos["soft_trim_ts_ms"] = ts_ms
                        state["soft_trim_triggers_count"] = int(state.get("soft_trim_triggers_count") or 0) + 1
                    try:
                        from hl_quant.hl_position_spread import extract_leg_marks

                        trim_leg_marks = extract_leg_marks(cur_pos) or {}
                    except Exception:
                        trim_leg_marks = {}
                    append_trade_timeline_snapshot(
                        cur_pos,
                        ts_ms=ts_ms,
                        cum_funding_usd=round(
                            cur_pos["cum_funding_usd"] + cur_pos["partial_realized_funding_usd"],
                            4,
                        ),
                        cum_fees_usd=round(
                            cur_pos["cum_cost_usd"] + cur_pos["partial_realized_fees_usd"],
                            4,
                        ),
                        net_pnl_usd=round(
                            cur_pos["net_pnl_usd"] + cur_pos["partial_realized_pnl_usd"],
                            4,
                        ),
                        event="PARTIAL_CLOSE",
                        px_long=trim_leg_marks.get("px_long"),
                        px_short=trim_leg_marks.get("px_short"),
                    )
                    trim_row_extras = {
                        "round_trip_cost_usd": round(trim_rt_fees_usd, 4),
                        "funding_pnl_usd": round(trim_fund_usd, 4),
                        "basis_pnl_usd": round(trim_price_usd, 4),
                        "final_net_pnl_usd": round(trim_net_pnl_usd, 4),
                        "mae_bps": cur_pos.get("mae_bps"),
                        "mfe_bps": cur_pos.get("mfe_bps"),
                    }
                else:
                    add_abs_qty = max(0.0, new_abs_qty - old_abs_qty)
                    if old_abs_qty > 1e-12 and add_abs_qty > 1e-12 and new_abs_qty > 1e-12:
                        old_epx = as_float(cur_pos.get("entry_px"), cur_px)
                        cur_pos["entry_px"] = (old_abs_qty * old_epx + add_abs_qty * cur_px) / new_abs_qty
                        if btc_px_now > 0.0:
                            old_ebtc = as_float(cur_pos.get("entry_btc_px"), btc_px_now)
                            cur_pos["entry_btc_px"] = (old_abs_qty * old_ebtc + add_abs_qty * btc_px_now) / new_abs_qty
                    cur_pos["cum_fee_usd"] = round(as_float(cur_pos.get("cum_fee_usd")) + fee_part_usd, 4)
                    cur_pos["cum_slippage_usd"] = round(as_float(cur_pos.get("cum_slippage_usd")) + slip_part_usd, 4)
                    cur_pos["cum_cost_usd"] = round(as_float(cur_pos.get("cum_cost_usd")) + fee_usd, 4)
                    cur_pos["net_pnl_usd"] = round(
                        as_float(cur_pos.get("cum_price_pnl_usd")) + as_float(cur_pos.get("cum_funding_usd")) - cur_pos["cum_cost_usd"],
                        4,
                    )
                cur_pos["btc_beta"] = round(
                    float(fresh_betas.get(coin, sig_betas.get(coin, cur_pos.get("btc_beta", 1.0)))),
                    4,
                )
                vol_r = opt_finite_float(sig_vols.get(coin))
                if vol_r is not None and vol_r > 0.0:
                    cur_pos["hourly_vol"] = round(vol_r, 6)
                resize_exit_rsn = (
                    "per_coin_soft_trim"
                    if (is_trim and coin in soft_trimmed_coins)
                    else (
                        "stop_loss_neutrality_trim"
                        if (is_trim and coin in stop_neutrality_trimmed_coins)
                        else ("neutrality_recenter" if (did_drift_recenter and not did_rebalance) else "rebalance_resize")
                    )
                )
                trade_rows.append(
                    {
                        "ts_ms": ts_ms,
                        "observed_at_utc": _fmt_utc(ts_ms),
                        "timestamp_utc": _fmt_iso_utc(ts_ms),
                        "opened_at": str(
                            cur_pos.get("opened_at") or _fmt_iso_utc(_int_safe(cur_pos.get("opened_ms"), ts_ms))
                        ),
                        "action": "PARTIAL_CLOSE" if is_trim else "REBALANCE",
                        "is_trim": bool(is_trim),
                        "coin": coin,
                        "side": str(cur_pos.get("side") or ("long" if raw_target_ntl > 0 else "short")),
                        "notional_usd": round(trade_ntl, 2),
                        "price": cur_px,
                        "cost_usd": round(fee_usd, 4),
                        "entry_fee_usd": 0.0 if is_trim else round(fee_part_usd, 4),
                        "entry_slippage_usd": 0.0 if is_trim else round(slip_part_usd, 4),
                        "exit_fee_usd": round(fee_part_usd, 4) if is_trim else 0.0,
                        "exit_slippage_usd": round(slip_part_usd, 4) if is_trim else 0.0,
                        "slippage_bps": round(eff_slippage_bps, 4),
                        **trim_row_extras,
                        "exit_reason": resize_exit_rsn,
                        "build_sha": cur_pos.get("build_sha") or build_sha,
                        "config_hash": cur_pos.get("config_hash") or cfg_hash,
                    }
                )

    # 5. Finalize equity, margin/sweep state, drawdown, and persist atomically
    tick_net_pnl = tick_price_pnl + tick_funding_pnl + tick_idle_yield_usd - tick_costs
    final_equity = round(prev_equity + tick_net_pnl, 4)
    state["equity_usd"] = final_equity
    state["hwm_equity_usd"] = round(max(as_float(state.get("hwm_equity_usd"), cfg.starting_capital_usd), final_equity), 4)
    cur_dd = max(0.0, (state["hwm_equity_usd"] - final_equity) / max(state["hwm_equity_usd"], 1.0) * 100.0)
    state["current_dd_pct"] = round(cur_dd, 4)
    state["max_dd_pct"] = round(max(as_float(state.get("max_dd_pct"), 0.0), cur_dd), 4)
    state["cum_funding_usd"] = round(as_float(state.get("cum_funding_usd")) + tick_funding_pnl, 4)
    state["cum_price_pnl_usd"] = round(as_float(state.get("cum_price_pnl_usd")) + tick_price_pnl, 4)
    state["cum_costs_usd"] = round(as_float(state.get("cum_costs_usd")) + tick_costs, 4)
    state["positions"] = positions
    state["closed_trade_returns_bps"] = closed_returns_bps[-500:]
    state["last_tick_ms"] = ts_ms

    gross_ntl = sum(abs(as_float(p.get("notional_usd"))) for p in positions.values())
    net_dollar = sum(as_float(p.get("signed_notional_usd")) for p in positions.values())
    net_beta_usd = sum(as_float(p.get("signed_notional_usd")) * as_float(p.get("btc_beta"), 1.0) for p in positions.values())
    locked_end = gross_ntl / max(cfg.per_leg_margin_leverage, 1.0)
    state["gross_notional_usd"] = round(gross_ntl, 2)
    state["gross_leverage"] = round(gross_ntl / max(final_equity, 1.0), 4)
    state["margin_locked_usd"] = round(locked_end, 2)
    state["net_dollar_exposure_usd"] = round(net_dollar, 2)
    state["net_delta_pct"] = round((net_dollar / max(final_equity, 1.0)) * 100.0, 4)
    state["net_btc_beta"] = round(net_beta_usd / max(final_equity, 1.0), 4)
    state["ex_ante_beta_btc"] = state["net_btc_beta"]

    apply_idle_cash_reserve_sweep_to_state(
        state,
        now_ms=ts_ms,
        locked_capital_usd=locked_end,
        equity_usd=final_equity,
        reserve_apr_pct=eff_idle_apr_pct,
        tick_reserve_yield_usd=tick_idle_yield_usd,
        has_open_positions=bool(positions),
        margin_buffer_share=cfg.margin_buffer_share,
        prev_swept_usd=prev_swept,
        prev_last_idle_ms=prev_last_idle_ms,
        signal_triggered=did_rebalance,
        nav_guard_triggered=nav_guard_triggered,
    )

    tick_row = {
        "ts_ms": ts_ms,
        "observed_at_utc": _fmt_iso_utc(ts_ms),
        "dt_hours": round(dt_hours, 4),
        "equity_usd": final_equity,
        "open_positions": len(positions),
        "gross_notional_usd": state["gross_notional_usd"],
        "gross_leverage": state["gross_leverage"],
        "margin_locked_usd": state["margin_locked_usd"],
        "net_dollar_exposure_usd": state["net_dollar_exposure_usd"],
        "net_delta_pct": state["net_delta_pct"],
        "net_btc_beta": state["net_btc_beta"],
        "idle_cash_usd": state.get("idle_cash_usd", 0.0),
        "swept_treasury_usd": state.get("swept_treasury_usd", 0.0),
        "tick_price_pnl_usd": round(tick_price_pnl, 4),
        "tick_funding_usd": round(tick_funding_pnl, 4),
        "tick_reserve_yield_usd": round(tick_idle_yield_usd, 6),
        "tick_costs_usd": round(tick_costs, 4),
        "tick_net_pnl_usd": round(tick_net_pnl, 4),
        "did_rebalance": bool(did_rebalance),
        "did_drift_recenter": bool(did_drift_recenter),
        "rebalance_turnover_usd": round(rebal_turnover_usd, 2),
        "nav_guard_triggered": bool(nav_guard_triggered),
        "build_sha": build_sha,
        "config_hash": cfg_hash,
    }
    stamp_strategy_tick_artifacts(
        state,
        trade_rows,
        cfg=cfg,
        build_sha=build_sha,
        ts_ms=ts_ms,
        tick_rows=[tick_row],
    )
    write_json_atomic(state_path, state)
    _append_parquet_atomic(ticks_path, [tick_row])
    if trade_rows:
        _append_parquet_atomic(trades_path, trade_rows)
    return {
        "skipped": False,
        "state": state,
        "summary": build_summary(state),
        "tick": tick_row,
        "trades": trade_rows,
    }


def run_xsec_alpha_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    cfg: XSecAlphaConfig = XSecAlphaConfig(),
    now_ms: int | None = None,
    live_ctxs: dict[str, dict[str, Any]] | None = None,
    candles_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    funding_by_coin: dict[str, list[dict[str, Any]]] | None = None,
    btc_dvol_snap: dict[str, Any] | None = None,
    force_rebalance: bool = False,
    exit_only: bool = False,
    info_url: str = HL_INFO_URL,
    precomputed_betas: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run one idempotent HyperCore Cross-Sectional Alpha paper tick."""
    with _xsec_ledger_lock(state_dir):
        plan = plan_xsec_alpha_tick_intents(
            client,
            state_dir=state_dir,
            cfg=cfg,
            now_ms=now_ms,
            live_ctxs=live_ctxs,
            candles_by_coin=candles_by_coin,
            funding_by_coin=funding_by_coin,
            btc_dvol_snap=btc_dvol_snap,
            force_rebalance=force_rebalance,
            exit_only=exit_only,
            info_url=info_url,
            precomputed_betas=precomputed_betas,
        )
        return apply_xsec_alpha_fills(plan)
