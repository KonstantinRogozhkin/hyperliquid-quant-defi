"""Zero-Beta Statistical Arbitrage Paper Engine (HyperCore Pairs Mean-Reversion).

Orthogonal alpha sleeve (modeled on Neutral Trade's Stat-Arb / Hachiko vaults):
trades cointegrated HyperCore perp pairs using 60-bar log-price ratio rolling z-score,
completely independent of perp funding rates.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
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

from hl_quant import cross_dex_scanner as cds
from hl_quant.hl_autopilot import (
    accrue_treasury_yield,
    apply_treasury_auto_sweep_to_state,
    compute_treasury_auto_sweep,
)
from hl_quant.hl_hip3_builder_arb import is_hip3_underlying_off_hours
from hl_quant.hl_mm_avellaneda_stoikov import HIP3_GROWTH_MAKER_FEE_BPS, is_hip3_growth_market
from hl_quant.hl_telemetry_diagnostics import (
    finalize_closed_position_timeline,
    record_gate_rejection,
    update_position_excursion,
)
from hl_quant.hl_xsec_alpha_paper import (
    DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
    _candle_row_ts_ms,
    _load_ts_cache,
    _safe_cache_coin_name,
    _write_ts_cache_atomic,
    fetch_hypercore_candles_cached,
)
from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float, as_int, opt_finite_float

# Legacy private aliases kept for backward-compatible external access
# (canonical implementations live in ``hl_quant.common``).
_f = as_float

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
NAV_GUARD_CONFIRM_MS = 3_600_000
_XSEC_CACHE_SAFE_LOOKBACK_HOURS = 768  # 32d: safely inside xsec_candle_cache's 35d retention window
DEFAULT_PAIRS: tuple[tuple[str, str], ...] = (
    ("ETH", "BTC"),
    ("SOL", "SUI"),
    ("AVAX", "LINK"),
    ("DOGE", "WIF"),
    ("ARB", "OP"),
    ("DYDX", "ARB"),
    ("TON", "SUI"),
    ("AVAX", "DOT"),
    ("AAVE", "UNI"),
    ("TAO", "RENDER"),
    ("SUI", "SEI"),
    ("BTC", "SOL"),
    ("LINK", "UNI"),
    # 90d/30d OOS walk-forward validated additions (Sharpe 2.39-5.34 under production z-hook/breakout/drift/ADF gates)
    ("ETH", "SOL"),
    ("SOL", "AVAX"),
    ("INJ", "TIA"),
    ("WLD", "FET"),
    ("FET", "RENDER"),
)
WAVE2_OOS_PAIRS: tuple[tuple[str, str], ...] = (
    ("AVAX", "NEAR"),
    ("AAVE", "CRV"),
    ("LTC", "BCH"),
)
HIP3_GROWTH_PAIRS: tuple[tuple[str, str], ...] = (
    ("xyz:NVDA", "xyz:AVGO"),
    ("xyz:NVDA", "xyz:MRVL"),
    ("xyz:LRCX", "xyz:INTC"),
    ("xyz:AVGO", "xyz:MRVL"),
    ("xyz:XYZ100", "xyz:SP500"),
    ("xyz:GOLD", "xyz:SILVER"),
)

# Wave-2 Stat-Arb V3: strictly IS-selected ultra-liquid HyperCore sector pairs (A5_UltraLiq27 ex-bleeders
# HYPE/SOL, HYPE/ETH, SOL/SUI + 5 OOS-verified liquid sector diversifiers; all OI >= $3.9M, tight impact spread).
STAT_ARB_V3_ULTRA_LIQ_PAIRS: tuple[tuple[str, str], ...] = (
    ("ADA", "AVAX"),
    ("BNB", "SOL"),
    ("ONDO", "LINK"),
    ("ETH", "LINK"),
    ("ETH", "AAVE"),
    ("AVAX", "SUI"),
    ("BTC", "BNB"),
    ("SUI", "NEAR"),
    ("ETH", "SOL"),
    ("AVAX", "LINK"),
    ("ADA", "SUI"),
    ("AAVE", "ONDO"),
    ("SOL", "LINK"),
    ("ETH", "BTC"),
    ("BTC", "HYPE"),
    ("SOL", "AVAX"),
    ("ETH", "BNB"),
    ("BTC", "SOL"),
    ("ADA", "LTC"),
    ("AVAX", "NEAR"),
    ("ADA", "SOL"),
    ("TAO", "NEAR"),
    ("LTC", "XRP"),
    ("XRP", "ADA"),
    # Liquid sector diversifiers (OOS PF >= 1.69, OI >= $3.9M)
    ("DOGE", "kPEPE"),
    ("ONDO", "ENA"),
    ("ADA", "XLM"),
    ("LINK", "UNI"),
    ("AVAX", "DOT"),
)

STAT_ARB_V3_BLACKLISTED_PAIRS: tuple[str, ...] = (
    "TON/SUI",
    "AAVE/MKR",
    "DYDX/ARB",
    "PENDLE/ENA",
    "HYPE/SOL",
    "HYPE/ETH",
    "SOL/SUI",
    "AAVE/CRV",
    "LTC/BCH",
    "INJ/TIA",
    "WLD/FET",
)

COIN_CLUSTERS: dict[str, str] = {
    "BTC": "majors_l1",
    "ETH": "majors_l1",
    "SOL": "majors_l1",
    "BNB": "majors_l1",
    "HYPE": "majors_l1",
    "ARB": "l2_perp",
    "OP": "l2_perp",
    "DYDX": "l2_perp",
    "STRK": "l2_perp",
    "ZK": "l2_perp",
    "SUI": "alt_l1",
    "SEI": "alt_l1",
    "TON": "alt_l1",
    "AVAX": "alt_l1",
    "DOT": "alt_l1",
    "NEAR": "alt_l1",
    "APT": "alt_l1",
    "INJ": "cosmos_l1",
    "TIA": "cosmos_l1",
    "AAVE": "defi",
    "UNI": "defi",
    "LINK": "defi",
    "ONDO": "defi",
    "PENDLE": "defi",
    "ENA": "synthetic_usd",
    "MKR": "defi",
    "CRV": "defi",
    "TAO": "ai_compute",
    "RENDER": "ai_compute",
    "FET": "ai_compute",
    "WLD": "ai_compute",
    "DOGE": "memes",
    "WIF": "memes",
    "kPEPE": "memes",
    "kBONK": "memes",
    "FARTCOIN": "memes",
    "LTC": "pow_legacy",
    "BCH": "pow_legacy",
    "ADA": "payments_pow",
    "XRP": "payments_pow",
    "XLM": "payments_pow",
    # HIP-3 Growth Mode sectors (semiconductors, indices, commodities)
    "NVDA": "hip3_semis",
    "AVGO": "hip3_semis",
    "MRVL": "hip3_semis",
    "LRCX": "hip3_semis",
    "INTC": "hip3_semis",
    "XYZ100": "hip3_indices",
    "SP500": "hip3_indices",
    "GOLD": "hip3_commodities",
    "SILVER": "hip3_commodities",
}


def pair_cluster(coin_a: str, coin_b: str) -> str:
    """Return canonical sector cluster label for a Stat-Arb pair."""
    a_up = str(coin_a or "").strip()
    b_up = str(coin_b or "").strip()
    a_base = a_up.split(":", 1)[-1]
    b_base = b_up.split(":", 1)[-1]
    ca = COIN_CLUSTERS.get(a_up, COIN_CLUSTERS.get(a_base, COIN_CLUSTERS.get(a_base.upper(), f"other:{a_base.upper()}")))
    cb = COIN_CLUSTERS.get(b_up, COIN_CLUSTERS.get(b_base, COIN_CLUSTERS.get(b_base.upper(), f"other:{b_base.upper()}")))
    if ca == cb:
        return ca
    return f"{min(ca, cb)}+{max(ca, cb)}"


@dataclass(frozen=True, slots=True)
class StatArbPaperConfig:
    starting_capital_usd: float = 100_000.0
    slot_notional_usd: float = 10_000.0
    slot_equity_frac: float = 0.0  # > 0 sizes each leg notional as cur_eq * slot_equity_frac
    per_leg_leverage: float = 2.0
    max_slots: int = 6
    max_pairs_per_cluster: int = 2  # Cap concurrent pairs in the same sector cluster (0 disables)
    max_pairs_per_coin: int = 2  # Cap concurrent pairs sharing the same underlying coin (0 disables)
    lookback_bars: int = 60
    entry_z: float = 2.0
    max_entry_z: float = 0.0  # Optional upper z-score cap (0 disables) to skip runaway trends near stop_z
    exit_z: float = 0.10
    stop_z: float = 3.1
    min_stop_z_distance: float = 0.0  # > 0 (e.g. 1.8 in prod) floors effective_stop_z at max(stop_z, |entry_z| + min_stop_z_distance)
    stop_cooldown_hours: float = 0.0  # > 0 blocks re-entering a pair for N hours after a stop_z exit
    min_half_life_hours: float = 0.0  # > 0 requires OU AR(1) half-life >= min hours
    max_half_life_hours: float = 0.0  # > 0 requires mean-reverting slope (beta < 0) and half-life <= max hours
    use_beta_neutral_sizing: bool = False  # Kalman hedge ratio beta in [0.5, 2.0] for spread & leg sizing
    enable_stationarity_filter: bool = False  # Require simultaneous (adf_tstat <= max_adf_tstat and reversion_prob >= stationarity_min_reversion_prob)
    max_adf_tstat: float = -2.86
    max_hurst: float = 0.45
    stationarity_min_reversion_prob: float = 0.58
    accrue_funding: bool = True  # Accrue hourly HL perp funding on both pair legs when quotes are available
    max_funding_drag_share: float = 0.0  # > 0 skips entries if negative net funding over half-life eats > share of expected edge
    max_adverse_funding_apr_pct: float = 0.0  # > 0 skips entries if annualized net funding drag > N% APR
    require_non_negative_funding: bool = False  # Reject entries whose expected net perp funding APR is < 0%
    time_stop_half_life_mult: float = 0.0  # > 0 exits when hours_held > mult * entry_half_life_hours
    enable_adaptive_hl_exit: bool = False  # Linearly widen exit_z after adaptive_hl_decay_start_mult * entry_hl
    adaptive_hl_decay_start_mult: float = 1.5
    adaptive_hl_max_exit_z: float = 0.40
    max_hold_hours: float = 168.0
    one_way_cost_bps: float = 1.5
    min_cash_buffer_share: float = 0.20
    max_tick_nav_jump_pct: float = 6.0
    # F4: Centralized Treasury / Tier-0 Lending auto-sweep
    enable_treasury_auto_sweep: bool = True
    treasury_margin_buffer_share: float = 0.10
    idle_cash_lending_apr_pct: float | None = None  # None = resolve live via hl_payback.resolve_live_reserve_benchmark_apr (fallback 5.5%)
    # F12: ALO Maker execution, cointegration/vol-jump exit, vol-scaled sizing, TP cost gate
    use_alo_maker: bool = True
    alo_urgency: float = 0.5
    maker_fee_bps: float = 1.5
    min_alo_cost_bps: float = 0.5
    enable_cointegration_break_exit: bool = True
    exit_max_adf_tstat: float = -2.0
    exit_max_hurst: float = 0.55
    enable_vol_jump_exit: bool = True
    vol_jump_short_window: int = 6
    vol_jump_exit_mult: float = 2.5
    enable_vol_scaled_sizing: bool = True
    target_spread_vol: float = 0.015
    min_vol_scale: float = 0.35
    max_vol_scale: float = 1.0
    max_effective_vol_scale: float = 1.25  # Hard ceiling on effective vol-parity multiplier even when callers pass higher max_vol_scale (<= 0 disables)
    max_pair_gross_equity_frac: float = 0.25  # Cap single-pair gross notional (2 * leg_notional) to <= 25% of sleeve equity (<= 0 disables)
    max_single_pair_equity_share: float | None = None  # Optional explicit per-leg equity share cap (None derives from max_pair_gross_equity_frac)
    enable_vol_parity_sizing: bool = False  # Normalize slot notional inversely to 14d realized spread vol across universe
    vol_parity_lookback_bars: int = 336  # 14d hourly realized spread volatility window
    enable_breakout_divergence_filter: bool = False  # Skip fading violent directional momentum/liquidation breakouts
    breakout_window_bars: int = 6
    max_leg_breakout_z: float = 2.3  # Strictly below stop_z (3.1) so entries do not fade accelerating breakouts
    require_z_hook_confirmation: bool = False  # Require |z_t| - |z_{t-1}| <= max_entry_z_accel (same sign) before opening
    max_entry_z_accel: float = 0.0  # 0.0 = strict z-hook reversal/stall (|z_t| <= |z_{t-1}|)
    hook_confirmed_max_entry_z: float = 0.0  # > max_entry_z allows z-hook-confirmed entries up to this |z| at scaled size
    hook_extended_slot_scale: float = 0.65  # Slot notional multiplier for z-hook-confirmed entries above max_entry_z
    partial_entry_on_unconfirmed_z_hook_fraction: float = 0.0  # > 0 (e.g. 0.40 in CLI) allows controlled partial probe entry when |z| >= partial_entry_min_abs_z is blocked solely by z_hook_unconfirmed
    partial_entry_min_abs_z: float = 2.5  # Min |z| threshold for partial probe entry on unconfirmed z-hook
    min_tp_cost_mult: float = 2.0
    blacklisted_pairs: tuple[str, ...] = ()
    extra_pairs: tuple[tuple[str, str], ...] = ()
    max_loss_bps: float = 0.0
    max_loss_spread_vol_mult: float = 0.0  # > 0 scales MAE stop-loss by entry_spread_vol * 1e4 (capped by max_loss_vol_cap_bps)
    max_loss_vol_cap_bps: float = 350.0  # Hard safety cap (bps) for vol-adaptive MAE stop-loss
    cap_trim_hysteresis_frac: float = 0.02  # 2% hysteresis buffer above equity cap before partial cap_trim fires
    cap_trim_min_notional_usd: float = 250.0  # Skip dust partial trims (< $250/leg) unless breach exceeds 5% of ceiling
    min_take_profit_roe_bps: float = 0.0
    max_drift_divergence_ann_pct: float = 0.0  # > 0 rejects pairs with |ann_drift_a - ann_drift_b| > threshold (%)
    enable_vol_normalized_drift_filter: bool = False  # When True, use vol-normalized drift t-stat (|cum_diff| / (bar_sd * sqrt(T))) instead of flat ann %
    max_drift_divergence_z: float = 1.5  # Max vol-normalized drift divergence t-stat when enable_vol_normalized_drift_filter=True
    # Lever 6: MFE partial TP + breakeven trailing stop, target_risk_usd / sigma_spread_24h, HIP-3 Growth Mode pairs
    enable_mfe_partial_tp: bool = True
    mfe_partial_tp_bps: float = 75.0
    mfe_partial_retrace_frac: float = 0.50
    mfe_partial_retrace_min_pnl_bps: float = 25.0  # Require net_pnl_bps >= threshold before z-retrace partial TP fires
    mfe_partial_realize_frac: float = 0.50
    mfe_breakeven_stop_bps: float = 10.0
    mfe_trailing_stop_vol_mult: float = 0.0  # > 0 dynamically ratchets post-partial-TP trailing stop to max(be, mfe - mult * sigma_24h_bps)
    target_risk_usd: float = 0.0  # > 0 sizes pair leg notional as target_risk_usd / sigma_spread_24h (clamped)
    min_slot_notional_usd: float = 0.0  # Optional lower clip for vol-parity notional (<= 0 uses min_vol_scale * base)
    max_slot_notional_usd: float = 0.0  # Optional upper clip for vol-parity notional (<= 0 uses max_vol_scale * base)
    enable_hip3_growth_pairs: bool = False  # Include HIP3_GROWTH_PAIRS (0.30 bps maker, off-hours guarded)
    hip3_growth_maker_fee_bps: float = HIP3_GROWTH_MAKER_FEE_BPS
    respect_hip3_off_hours: bool = True
    enable_realistic_alo_slippage: bool = False  # Enforce 4.0 bps RT HL ALO floor + capped passive ALO maker slippage
    realistic_hl_min_alo_cost_bps: float = 1.0  # 1.0 bps/leg/side (= 4.0 bps RT) for standard HL pairs
    alo_maker_slippage_fraction: float = 0.25  # Passive ALO adverse-selection/queue-reprice fraction of raw L2 book-walk slippage
    alo_maker_max_slippage_bps: float = 2.5  # Cap passive ALO maker slippage per leg one-way (bps)
    # Wave-2 Stat-Arb V3: Ultra-liquid universe, MeanReversionProbabilityModel overlay + confidence sizer,
    # positive-carry asymmetric exit, and live pre-trade liquidity floor (opt-in defaults for backward test compat)
    use_v3_ultra_liq_universe: bool = False  # Use STAT_ARB_V3_ULTRA_LIQ_PAIRS when default pairs passed
    enable_reversion_prob_model: bool = False  # Pure-NumPy B2 L2-LogReg overlay gate + 0.65x-1.35x confidence sizer
    reversion_prob_min_threshold: float = 0.4784  # IS-calibrated q30 trap filter threshold
    reversion_prob_hi_threshold: float = 0.5588  # IS-calibrated q85 full confidence threshold
    reversion_prob_min_scale: float = 0.65  # Confidence sizer lower bound at q30
    reversion_prob_max_scale: float = 1.35  # Confidence sizer upper bound at q85
    pos_funding_apr_thresh: float = 0.0  # > 0 (e.g. 15.0) shifts exit_z to pos_funding_exit_z when carrying rich positive funding
    pos_funding_exit_z: float = -0.15  # Let positive-carry spreads overshoot past 0 before voluntary TP
    min_pair_oi_usd: float = 0.0  # > 0 (e.g. 3_500_000) rejects entries if min(OI_A, OI_B) < floor (when live quotes present)
    max_pair_impact_spread_bps: float = 0.0  # > 0 (e.g. 15.0) rejects entries if max(spread_A, spread_B) > cap
    stationarity_lookback_bars: int = 0  # > 0 (168 = 7d in prod) computes ADF & Hurst on longer window than z-score lookback_bars
    enable_vol_adaptive_entry_z: bool = False  # Scale entry_z by sqrt(btc_vol_regime) clamped to [vol_adaptive_entry_z_min, vol_adaptive_entry_z_max]
    vol_adaptive_entry_z_min: float = 1.9
    vol_adaptive_entry_z_max: float = 2.5

    @property
    def effective_max_leg_equity_share(self) -> float:
        """Return effective per-leg equity cap fraction (<= 0 disables)."""
        if self.max_single_pair_equity_share is not None:
            return max(0.0, float(self.max_single_pair_equity_share))
        gross_cap = max(0.0, float(self.max_pair_gross_equity_frac))
        return min(0.25, gross_cap) if gross_cap > 0.0 else 0.0

    @property
    def effective_max_pair_gross_equity_frac(self) -> float:
        """Return effective pair gross equity cap fraction (<= 0 disables)."""
        gross_cap = max(0.0, float(self.max_pair_gross_equity_frac))
        if self.max_single_pair_equity_share is not None:
            leg_cap = max(0.0, float(self.max_single_pair_equity_share))
            if gross_cap <= 0.0:
                return 2.0 * leg_cap
            return min(gross_cap, 2.0 * leg_cap)
        return gross_cap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MeanReversionProbabilityModel:
    """Strictly causal pure-NumPy L2-regularized Logistic Regression (B2 11-feature overlay).

    Calibrated on purged 101d in-sample events (balanced class weights, lambda=400.0) and verified
    out-of-sample as a bottom-30% trap filter (``P >= q30``) + confidence-proportional notional
    multiplier (``0.65x`` at ``q30`` -> ``1.35x`` at ``q85``) on top of existing static safety gates.
    """

    feature_names: tuple[str, ...] = (
        "z_score",
        "ou_half_life",
        "half_life_change_24h",
        "adf_tstat",
        "hurst",
        "spread_vol_ratio",
        "net_funding_apr",
        "btc_vol_regime",
        "leg_breakout_z",
        "z_accel",
        "drift_z",
    )
    means: tuple[float, ...] = (
        2.4086,
        30.0319,
        0.4300,
        -1.1674,
        0.2985,
        1.2357,
        3.8889,
        0.9351,
        1.5293,
        0.6446,
        0.6820,
    )
    stds: tuple[float, ...] = (
        0.3380,
        53.1202,
        1.1861,
        1.0537,
        0.1561,
        0.6763,
        17.2845,
        0.4975,
        1.0587,
        0.6680,
        0.4889,
    )
    weights: tuple[float, ...] = (
        -0.0817,
        -0.0032,
        0.0406,
        -0.0545,
        0.0100,
        -0.0199,
        -0.0024,
        -0.1968,
        -0.0516,
        0.0364,
        0.0761,
    )
    bias: float = -0.0080

    def predict_probability(self, features: dict[str, float]) -> float:
        """Return calibrated mean-reversion probability ``P(revert | x)`` in ``(0, 1)``."""
        logit = float(self.bias)
        for name, mu, sd, w in zip(self.feature_names, self.means, self.stds, self.weights, strict=False):
            raw = as_float(features.get(name), mu)
            std_val = (raw - mu) / max(sd, 1e-8)
            logit += w * std_val
        logit = max(-20.0, min(20.0, logit))
        return round(1.0 / (1.0 + math.exp(-logit)), 6)

    @staticmethod
    def confidence_size_multiplier(
        prob: float,
        *,
        q_lo: float = 0.4784,
        q_hi: float = 0.5588,
        min_scale: float = 0.65,
        max_scale: float = 1.35,
    ) -> float:
        """Linearly map probability ``[q_lo, q_hi]`` onto ``[min_scale, max_scale]``."""
        lo = min(float(min_scale), float(max_scale))
        hi = max(float(min_scale), float(max_scale))
        span = max(float(q_hi) - float(q_lo), 1e-6)
        frac = max(0.0, min(1.0, (float(prob) - float(q_lo)) / span))
        return round(lo + frac * (hi - lo), 4)


DEFAULT_REVERSION_PROB_MODEL = MeanReversionProbabilityModel()


def compute_btc_vol_regime(btc_closes: list[float] | np.ndarray) -> float:
    """Compute strictly causal BTC 24h realized vol / 14d realized vol ratio clamped to ``[0.25, 4.0]``."""
    arr = np.asarray([c for c in btc_closes if math.isfinite(c) and c > 0.0], dtype=float)
    if len(arr) < 49:
        return 1.0
    lr = np.diff(np.log(arr))
    if len(lr) < 48:
        return 1.0
    rv24 = float(np.std(lr[-24:], ddof=1))
    rv336 = float(np.std(lr[-min(336, len(lr)) :], ddof=1))
    if not (math.isfinite(rv24) and math.isfinite(rv336)) or rv336 <= 1e-8:
        return 1.0
    return round(max(0.25, min(4.0, rv24 / rv336)), 4)


_LEDGER_LOCKS_GUARD = threading.Lock()
_LEDGER_THREAD_LOCKS: dict[str, threading.Lock] = {}


@contextmanager
def _stat_arb_ledger_lock(state_dir: Path) -> Iterator[None]:
    """Serialize in-process and cross-process Stat-Arb ledger ticks (hourly + 15m exit_only)."""
    state_dir.mkdir(parents=True, exist_ok=True)
    key = str(state_dir.resolve())
    with _LEDGER_LOCKS_GUARD:
        t_lock = _LEDGER_THREAD_LOCKS.setdefault(key, threading.Lock())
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


def _append_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if path.is_file():
        old = pd.read_parquet(path)
        combined = pd.concat([old, new_df], ignore_index=True)
    else:
        combined = new_df
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp.parquet")
    try:
        combined.to_parquet(tmp, index=False)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _sanitize_stat_arb_position(raw_pos: dict[str, Any], cfg: StatArbPaperConfig) -> dict[str, Any]:
    pos = dict(raw_pos)
    pos["opened_ms"] = max(0, as_int(pos.get("opened_ms"), 0))
    pos["last_accrual_ms"] = max(0, as_int(pos.get("last_accrual_ms"), 0))
    for opt_k in (
        "entry_hurst",
        "entry_adf_tstat",
        "entry_half_life_hours",
        "entry_limit_px_a",
        "entry_limit_px_b",
        "mae_bps",
        "mfe_bps",
        "trailing_stop_bps",
        "partial_realized_gross_pnl_usd",
        "partial_realized_cost_usd",
    ):
        if opt_k in pos:
            pos[opt_k] = opt_finite_float(pos.get(opt_k))
    if "partial_tp_taken" in pos:
        pos["partial_tp_taken"] = bool(pos.get("partial_tp_taken", False))
    float_defaults: dict[str, float] = {
        "sign_a": 1.0,
        "notional_a_usd": cfg.slot_notional_usd,
        "notional_b_usd": cfg.slot_notional_usd,
        "vol_scale": 1.0,
        "entry_spread_vol": 0.0,
        "entry_diff_vol": 0.0,
        "entry_hedge_beta": 1.0,
        "margin_locked_usd": 0.0,
        "last_px_a": 0.0,
        "last_px_b": 0.0,
        "entry_z": 0.0,
        "cum_cost_usd": 0.0,
        "cum_slippage_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_pair_pnl_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "net_pnl_usd": 0.0,
        "hours_held": 0.0,
    }
    for fk, fdef in float_defaults.items():
        if fk in pos:
            pos[fk] = as_float(pos.get(fk), fdef)
    if "cum_price_pnl_usd" not in pos and "cum_pair_pnl_usd" in pos:
        pos["cum_price_pnl_usd"] = round(as_float(pos.get("cum_pair_pnl_usd")) - as_float(pos.get("cum_funding_usd")), 4)
    for k, v in list(pos.items()):
        if isinstance(v, float) and not math.isfinite(v):
            pos[k] = 0.0
    return pos


def _load_or_init_state(state_path: Path, cfg: StatArbPaperConfig) -> dict[str, Any]:
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            st = None
        if isinstance(st, dict):
            start_cap = as_float(st.get("starting_capital_usd"), cfg.starting_capital_usd)
            if start_cap <= 0.0:
                start_cap = cfg.starting_capital_usd
            st["starting_capital_usd"] = start_cap
            st["equity_usd"] = as_float(st.get("equity_usd"), start_cap)
            st["free_cash_usd"] = as_float(st.get("free_cash_usd"), st["equity_usd"])
            if st.get("swept_treasury_usd") is None:
                legacy_swept = st.get("swept_to_treasury_usd")
                if legacy_swept is None:
                    legacy_swept = st.get("pooled_treasury_usd")
                st["swept_treasury_usd"] = max(0.0, as_float(legacy_swept, 0.0))
            else:
                st["swept_treasury_usd"] = max(0.0, as_float(st.get("swept_treasury_usd"), 0.0))
            st["swept_to_treasury_usd"] = max(0.0, as_float(st.get("swept_to_treasury_usd"), st["swept_treasury_usd"]))
            st["pooled_treasury_usd"] = max(0.0, as_float(st.get("pooled_treasury_usd"), st["swept_treasury_usd"]))
            st.setdefault("in_centralized_treasury", False)
            st.setdefault("capital_pullback_on_signal", False)
            st["capital_pulled_back_usd"] = as_float(st.get("capital_pulled_back_usd"), 0.0)
            st["cum_idle_yield_usd"] = as_float(st.get("cum_idle_yield_usd"), 0.0)
            st["cum_tier0_lending_yield_usd"] = as_float(st.get("cum_tier0_lending_yield_usd"), st["cum_idle_yield_usd"])
            st["reserve_yield_usd"] = as_float(st.get("reserve_yield_usd"), st["cum_idle_yield_usd"])
            st["idle_cash_yield_usd"] = as_float(st.get("idle_cash_yield_usd"), st["cum_idle_yield_usd"])
            st["tier0_reserve_usd"] = max(0.0, as_float(st.get("tier0_reserve_usd"), st["swept_treasury_usd"]))
            st["idle_cash_usd"] = max(0.0, as_float(st.get("idle_cash_usd"), st["free_cash_usd"]))
            st["reserve_apr_pct"] = max(0.0, as_float(st.get("reserve_apr_pct"), as_float(st.get("treasury_lending_apr_pct"), 0.0)))
            raw_positions = st.get("positions")
            st["positions"] = (
                {
                    str(pid): _sanitize_stat_arb_position(p_v, cfg)
                    for pid, p_v in raw_positions.items()
                    if isinstance(p_v, dict)
                }
                if isinstance(raw_positions, dict)
                else {}
            )
            raw_cd = st.get("pair_cooldowns_ms")
            st["pair_cooldowns_ms"] = (
                {
                    str(k): as_int(v, 0)
                    for k, v in raw_cd.items()
                    if as_int(v, 0) > 0
                }
                if isinstance(raw_cd, dict)
                else {}
            )
            st["cum_pair_pnl_usd"] = as_float(st.get("cum_pair_pnl_usd"), 0.0)
            st["cum_funding_usd"] = as_float(st.get("cum_funding_usd"), 0.0)
            st["cum_price_pnl_usd"] = round(
                as_float(st.get("cum_price_pnl_usd"), st["cum_pair_pnl_usd"] - st["cum_funding_usd"]),
                4,
            )
            st["cum_costs_usd"] = as_float(st.get("cum_costs_usd"), 0.0)
            st["cum_slippage_usd"] = as_float(st.get("cum_slippage_usd"), 0.0)
            if "cum_netted_fee_savings_usd" in st:
                st["cum_netted_fee_savings_usd"] = as_float(st.get("cum_netted_fee_savings_usd"), 0.0)
            st["closed_pairs_count"] = as_int(st.get("closed_pairs_count"), 0)
            st["payback_achieved_count"] = as_int(st.get("payback_achieved_count"), 0)
            st["nav_guard_triggers"] = as_int(st.get("nav_guard_triggers"), 0)
            st["last_tick_ms"] = as_int(st.get("last_tick_ms"), 0)
            st["last_clamped_ms"] = as_int(st.get("last_clamped_ms"), 0)
            ng_pend = as_int(st.get("nav_guard_pending_ms"), 0)
            st["nav_guard_pending_ms"] = ng_pend if ng_pend > 0 else None
            if st.get("nav_guard_pending_ret_pct") is not None:
                ng_ret = as_float(st.get("nav_guard_pending_ret_pct"), float("nan"))
                st["nav_guard_pending_ret_pct"] = ng_ret if math.isfinite(ng_ret) else None
            if not isinstance(st.get("gate_rejections"), dict):
                st["gate_rejections"] = {}
            if not isinstance(st.get("recent_gate_rejections"), list):
                st["recent_gate_rejections"] = []
            return st
    return {
        "starting_capital_usd": cfg.starting_capital_usd,
        "equity_usd": cfg.starting_capital_usd,
        "free_cash_usd": cfg.starting_capital_usd,
        "swept_treasury_usd": 0.0,
        "swept_to_treasury_usd": 0.0,
        "pooled_treasury_usd": 0.0,
        "in_centralized_treasury": False,
        "capital_pullback_on_signal": False,
        "capital_pulled_back_usd": 0.0,
        "cum_idle_yield_usd": 0.0,
        "cum_tier0_lending_yield_usd": 0.0,
        "reserve_yield_usd": 0.0,
        "idle_cash_yield_usd": 0.0,
        "tier0_reserve_usd": 0.0,
        "idle_cash_usd": cfg.starting_capital_usd,
        "reserve_apr_pct": 0.0,
        "margin_locked_usd": 0.0,
        "positions": {},
        "pair_cooldowns_ms": {},
        "cum_pair_pnl_usd": 0.0,
        "cum_price_pnl_usd": 0.0,
        "cum_funding_usd": 0.0,
        "cum_costs_usd": 0.0,
        "cum_slippage_usd": 0.0,
        "closed_pairs_count": 0,
        "payback_achieved_count": 0,
        "nav_guard_triggers": 0,
        "last_tick_ms": 0,
        "gate_rejections": {},
        "recent_gate_rejections": [],
    }


def _fetch_extended_hist_candles(
    client: httpx.Client,
    coin: str,
    *,
    start_ms: int,
    recent_floor_ms: int,
    recent_rows: list[dict[str, Any]],
    cache_dir: Path,
    info_url: str = HL_INFO_URL,
) -> list[dict[str, Any]]:
    """Fetch/cache immutable older 1h candles ``[start_ms, recent_floor_ms]`` beyond the 35d shared cache."""
    ms_per_hour = 3_600_000
    hist_path = cache_dir / f"{_safe_cache_coin_name(coin)}.statarb_hist.json"
    keep_min_ms = max(0, int(start_ms) - 24 * ms_per_hour)
    overlap_cap_ms = int(recent_floor_ms) + 72 * ms_per_hour
    hist_by_ts, prev_start_ms, prev_end_ms = _load_ts_cache(
        hist_path, keep_min_ms=keep_min_ms, ts_extractor=_candle_row_ts_ms
    )

    folded_recent = False
    for row in recent_rows:
        if not isinstance(row, dict):
            continue
        ts = _candle_row_ts_ms(row)
        if keep_min_ms <= ts <= overlap_cap_ms and ts not in hist_by_ts:
            hist_by_ts[ts] = row
            folded_recent = True

    covers_start = bool(hist_by_ts) and (
        min(hist_by_ts.keys()) <= int(start_ms) + 6 * ms_per_hour
        or (prev_start_ms > 0 and prev_start_ms <= int(start_ms))
    )
    covers_end = bool(hist_by_ts) and (
        max(hist_by_ts.keys()) >= int(recent_floor_ms) - 6 * ms_per_hour
        or prev_end_ms >= int(recent_floor_ms) - 6 * ms_per_hour
    )

    fetched_ok = False
    fetch_start = int(start_ms)
    fetch_end = int(recent_floor_ms) + 24 * ms_per_hour
    if not (covers_start and covers_end):
        if hist_by_ts and covers_start:
            fetch_start = max(int(start_ms), max(hist_by_ts.keys()) - 2 * ms_per_hour)
        try:
            resp = client.post(
                info_url,
                json={
                    "type": "candleSnapshot",
                    "req": {"coin": coin, "interval": "1h", "startTime": fetch_start, "endTime": fetch_end},
                },
                timeout=8.0,
            )
            if resp.status_code == 200:
                chunk = resp.json()
                if isinstance(chunk, list):
                    fetched_ok = True
                    for row in chunk:
                        if isinstance(row, dict):
                            ts = _candle_row_ts_ms(row)
                            if keep_min_ms <= ts <= overlap_cap_ms:
                                hist_by_ts[ts] = row
        except Exception:
            pass

    merged = [hist_by_ts[t] for t in sorted(hist_by_ts.keys())]
    if merged and (
        fetched_ok
        or (folded_recent and max(hist_by_ts.keys()) > prev_end_ms + 24 * ms_per_hour)
    ):
        new_start_ms = (
            min(prev_start_ms, int(start_ms))
            if (prev_start_ms > 0 and (covers_start or fetch_start <= prev_start_ms))
            else int(start_ms)
        )
        new_end_ms = max(prev_end_ms, max(hist_by_ts.keys()))
        _write_ts_cache_atomic(
            hist_path,
            rows=merged,
            fetched_start_ms=max(keep_min_ms, new_start_ms),
            fetched_end_ms=new_end_ms,
        )
    return merged


def _fetch_hourly_closes_by_ts(
    client: httpx.Client | None,
    coins: set[str],
    *,
    lookback_bars: int,
    now_ms: int,
    info_url: str = HL_INFO_URL,
    candle_cache_dir: Path | None = None,
    fresh_ttl_ms: int = DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
    max_workers: int = 6,
) -> dict[str, dict[int, float]]:
    """Fetch closed hourly bars keyed by open timestamp ``t`` (excluding the incomplete current hour).

    Reuses the shared incremental ``xsec_candle_cache`` via :func:`fetch_hypercore_candles_cached`
    so warm 1h candles are shared across all XS sleeves and Stat-Arb with zero redundant HTTP calls.
    When ``client is None``, opens a pooled ``httpx.Client`` and fetches cold/tail per-coin candles
    concurrently with a bounded ``ThreadPoolExecutor(max_workers=6)`` while preserving deterministic
    sorted coin ordering. When an explicit ``client`` is provided (e.g. unit test mocks), runs
    strictly sequentially on that ``client`` without spawning threads.
    """
    current_hour_ms = (int(now_ms) // 3_600_000) * 3_600_000
    req_bars = max(1, int(lookback_bars))
    start_ms = max(0, current_hour_ms - (req_bars + 8) * 3_600_000)
    recent_floor_ms = max(0, current_hour_ms - _XSEC_CACHE_SAFE_LOOKBACK_HOURS * 3_600_000)
    ordered_coins = sorted(coins)
    if not ordered_coins:
        return {}

    def _parse_rows(rows: list[dict[str, Any]]) -> dict[int, float]:
        by_ts: dict[int, float] = {}
        for b in rows:
            if not isinstance(b, dict):
                continue
            t_val = int(as_float(b.get("t"), -1.0))
            c_val = as_float(b.get("c"))
            if 0 <= t_val < current_hour_ms and c_val > 0.0:
                by_ts[t_val] = c_val
        if not by_ts:
            return {}
        sorted_ts = sorted(by_ts.keys())[-req_bars:]
        return {t: by_ts[t] for t in sorted_ts}

    def _fetch_one_coin(http_client: httpx.Client, coin: str) -> tuple[str, dict[int, float]]:
        try:
            if start_ms >= recent_floor_ms:
                rows = fetch_hypercore_candles_cached(
                    http_client,
                    coin,
                    start_ms,
                    int(now_ms),
                    cache_dir=candle_cache_dir,
                    info_url=info_url,
                    fresh_ttl_ms=int(fresh_ttl_ms),
                )
            elif candle_cache_dir is None:
                resp = http_client.post(
                    info_url,
                    json={
                        "type": "candleSnapshot",
                        "req": {"coin": coin, "interval": "1h", "startTime": start_ms, "endTime": int(now_ms)},
                    },
                )
                body = resp.json() if resp.status_code == 200 else None
                rows = body if isinstance(body, list) else []
            else:
                recent_rows = fetch_hypercore_candles_cached(
                    http_client,
                    coin,
                    recent_floor_ms,
                    int(now_ms),
                    cache_dir=candle_cache_dir,
                    info_url=info_url,
                    fresh_ttl_ms=int(fresh_ttl_ms),
                )
                hist_rows = _fetch_extended_hist_candles(
                    http_client,
                    coin,
                    start_ms=start_ms,
                    recent_floor_ms=recent_floor_ms,
                    recent_rows=recent_rows,
                    cache_dir=candle_cache_dir,
                    info_url=info_url,
                )
                rows = [*hist_rows, *recent_rows]
            return coin, _parse_rows(rows)
        except Exception:
            return coin, {}

    out: dict[str, dict[int, float]] = {}
    if client is None:
        workers = max(1, min(int(max_workers), 6))
        eff_workers = max(1, min(workers, len(ordered_coins)))
        limits = httpx.Limits(max_connections=workers + 4, max_keepalive_connections=workers + 2)
        with httpx.Client(timeout=12.0, limits=limits) as own_client:
            if eff_workers > 1:
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    futures = [pool.submit(_fetch_one_coin, own_client, coin) for coin in ordered_coins]
                    for fut in futures:
                        coin, ts_map = fut.result()
                        if ts_map:
                            out[coin] = ts_map
            else:
                for coin in ordered_coins:
                    _, ts_map = _fetch_one_coin(own_client, coin)
                    if ts_map:
                        out[coin] = ts_map
        return out

    for coin in ordered_coins:
        _, ts_map = _fetch_one_coin(client, coin)
        if ts_map:
            out[coin] = ts_map
    return out


def _fetch_hourly_closes(
    client: httpx.Client | None,
    coins: set[str],
    *,
    lookback_bars: int,
    now_ms: int,
    info_url: str = HL_INFO_URL,
    candle_cache_dir: Path | None = None,
    fresh_ttl_ms: int = DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
    max_workers: int = 6,
) -> dict[str, list[float]]:
    by_ts = _fetch_hourly_closes_by_ts(
        client,
        coins,
        lookback_bars=lookback_bars,
        now_ms=now_ms,
        info_url=info_url,
        candle_cache_dir=candle_cache_dir,
        fresh_ttl_ms=fresh_ttl_ms,
        max_workers=max_workers,
    )
    return {coin: [ts_map[t] for t in sorted(ts_map.keys())] for coin, ts_map in by_ts.items()}


def compute_kalman_hedge_ratio(
    series_a: list[float] | np.ndarray,
    series_b: list[float] | np.ndarray,
    *,
    lookback: int = 60,
    process_noise: float = 1e-4,
    obs_noise: float = 1e-3,
    min_beta: float = 0.5,
    max_beta: float = 2.0,
) -> float:
    """Estimate rolling OLS + 2D Kalman filter hedge ratio ``beta`` in ``log(A) ~ alpha + beta * log(B)``."""
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return 1.0
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)) or np.any(a <= 0.0) or np.any(b <= 0.0):
        return 1.0
    la = np.log(a)
    lb = np.log(b)

    w0 = min(20, max(10, n // 2))
    lb0 = lb[:w0]
    la0 = la[:w0]
    lb_dev = lb0 - float(np.mean(lb0))
    denom = float(np.dot(lb_dev, lb_dev))
    beta0 = float(np.dot(lb_dev, la0 - float(np.mean(la0))) / denom) if denom > 1e-12 else 1.0
    if not math.isfinite(beta0):
        beta0 = 1.0
    beta0 = max(min_beta, min(max_beta, beta0))
    alpha0 = float(np.mean(la0)) - beta0 * float(np.mean(lb0))

    theta = np.array([alpha0, beta0], dtype=float)
    cov_p = np.eye(2, dtype=float) * 1e-2
    q_mat = np.diag([process_noise, process_noise])
    eye2 = np.eye(2, dtype=float)

    for t in range(w0, n):
        h_vec = np.array([1.0, lb[t]], dtype=float)
        p_pred = cov_p + q_mat
        err = float(la[t] - (theta[0] + theta[1] * lb[t]))
        s_val = float(h_vec @ p_pred @ h_vec) + obs_noise
        if s_val <= 1e-15 or not math.isfinite(s_val):
            continue
        kalman_g = (p_pred @ h_vec) / s_val
        theta = theta + kalman_g * err
        cov_p = (eye2 - np.outer(kalman_g, h_vec)) @ p_pred

    beta = float(theta[1])
    if not math.isfinite(beta):
        return 1.0
    return round(max(min_beta, min(max_beta, beta)), 6)


def compute_adf_tstat(spread: list[float] | np.ndarray) -> float | None:
    """Compute pure-NumPy Augmented Dickey-Fuller t-statistic (with intercept, 1 lag) on ``spread``."""
    arr = np.asarray(spread, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 15:
        return None
    dy = np.diff(arr)
    y_lag = arr[:-1]
    if len(arr) >= 20:
        dep = dy[1:]
        x_mat = np.column_stack([np.ones(len(dep)), y_lag[1:], dy[:-1]])
    else:
        dep = dy
        x_mat = np.column_stack([np.ones(len(dep)), y_lag])
    if len(dep) <= x_mat.shape[1] + 1:
        return None
    try:
        coeff, _, _, _ = np.linalg.lstsq(x_mat, dep, rcond=None)
        resid = dep - x_mat @ coeff
        dof = max(len(dep) - x_mat.shape[1], 1)
        s2 = float(np.dot(resid, resid)) / float(dof)
        xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
        se_gamma = math.sqrt(max(s2 * float(xtx_inv[1, 1]), 1e-18))
        t_stat = float(coeff[1]) / se_gamma
        return t_stat if math.isfinite(t_stat) else None
    except Exception:
        return None


def compute_hurst_exponent(spread: list[float] | np.ndarray, *, max_lag: int = 16) -> float | None:
    """Compute pure-NumPy lagged-volatility Hurst exponent ``H`` on ``spread`` (< 0.5 implies mean reversion)."""
    arr = np.asarray(spread, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 20:
        return None
    hi = min(max_lag, n // 2)
    if hi < 4:
        return None
    lags = list(range(2, hi + 1))
    taus: list[float] = []
    valid_lags: list[int] = []
    for lag in lags:
        diffs = arr[lag:] - arr[:-lag]
        sd = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else 0.0
        if sd > 1e-12 and math.isfinite(sd):
            taus.append(sd)
            valid_lags.append(lag)
    if len(valid_lags) < 3:
        return None
    try:
        slope = float(np.polyfit(np.log(valid_lags), np.log(taus), 1)[0])
        if not math.isfinite(slope):
            return None
        return max(0.0, min(1.0, slope))
    except Exception:
        return None


def compute_pair_zscore(
    series_a: list[float],
    series_b: list[float],
    *,
    lookback: int = 60,
    hedge_beta: float = 1.0,
) -> tuple[float | None, float, float]:
    """Compute rolling spread z-score ``(log(A) - beta * log(B) - mean) / std`` across aligned trailing bars."""
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return None, 0.0, 0.0
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        return None, 0.0, 0.0
    ratio = np.log(a) - float(hedge_beta) * np.log(b)
    mu = float(np.mean(ratio[:-1]))
    sd = float(np.std(ratio[:-1], ddof=1))
    if sd <= 1e-8 or not math.isfinite(sd):
        return None, mu, 0.0
    z = float((ratio[-1] - mu) / sd)
    return (z if math.isfinite(z) else None), mu, sd


def compute_pair_prev_zscore(
    series_a: list[float],
    series_b: list[float],
    *,
    lookback: int = 60,
    hedge_beta: float = 1.0,
) -> float | None:
    """Compute previous bar's spread z-score on the exact same rolling ``(mu, sd)`` as ``compute_pair_zscore``.

    Allows apples-to-apples z-hook confirmation (``prev_z * z > 0`` and ``|z| <= |prev_z| + max_accel``)
    without conflating window-shift variance changes with spread reversal.
    """
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return None
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        return None
    ratio = np.log(a) - float(hedge_beta) * np.log(b)
    mu = float(np.mean(ratio[:-1]))
    sd = float(np.std(ratio[:-1], ddof=1))
    if sd <= 1e-8 or not math.isfinite(sd):
        return None
    prev_z = float((ratio[-2] - mu) / sd)
    return prev_z if math.isfinite(prev_z) else None


def compute_pair_half_life_hours(
    series_a: list[float],
    series_b: list[float],
    *,
    lookback: int = 60,
    hedge_beta: float = 1.0,
) -> float | None:
    """Estimate discrete OU AR(1) mean-reversion half-life in hours; returns None if trending (beta >= 0)."""
    n = min(len(series_a), len(series_b), lookback)
    if n < 20:
        return None
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        return None
    ratio = np.log(a) - float(hedge_beta) * np.log(b)
    hist = ratio[:-1] if len(ratio) > 20 else ratio
    y_lag = hist[:-1] - float(np.mean(hist[:-1]))
    dy = np.diff(hist)
    denom = float(np.dot(y_lag, y_lag))
    if denom <= 1e-12:
        return None
    beta = float(np.dot(y_lag, dy) / denom)
    if not math.isfinite(beta) or beta >= -1e-6:
        return None
    phi = 1.0 + beta
    if phi <= 1e-6:
        return 1.0
    hl_h = -math.log(2.0) / math.log(phi)
    return hl_h if (math.isfinite(hl_h) and hl_h > 0.0) else None


def compute_spread_vol_jump_ratio(
    spread: list[float] | np.ndarray,
    *,
    short_window: int = 6,
    baseline_diff_vol: float | None = None,
) -> tuple[float, float, float]:
    """Compare recent rolling spread-diff volatility against baseline/historical volatility.

    Returns ``(recent_diff_vol, base_diff_vol, ratio)``. Returns ``ratio = 1.0`` when
    the series is too short or baseline volatility is degenerate.
    """
    arr = np.asarray(spread, dtype=float)
    arr = arr[np.isfinite(arr)]
    w = max(3, int(short_window))
    if len(arr) < 2:
        base = max(0.0, as_float(baseline_diff_vol))
        return 0.0, base, 1.0
    d_ratio = np.diff(arr)
    if len(d_ratio) < max(16, 2 * w):
        base = max(0.0, as_float(baseline_diff_vol))
        return 0.0, base, 1.0
    recent_vol = float(np.std(d_ratio[-w:], ddof=1))
    hist_vol = float(np.std(d_ratio[:-w], ddof=1))
    base_vol = max(hist_vol, max(0.0, as_float(baseline_diff_vol)))
    if not math.isfinite(recent_vol) or not math.isfinite(base_vol) or base_vol <= 1e-8:
        return 0.0, max(0.0, base_vol if math.isfinite(base_vol) else 0.0), 1.0
    ratio = recent_vol / base_vol
    return recent_vol, base_vol, (ratio if math.isfinite(ratio) else 1.0)


def compute_vol_scaled_slot_scale(
    spread_vol: float,
    cfg: StatArbPaperConfig,
    *,
    median_universe_vol: float | None = None,
) -> float:
    """Scale slot notional inversely to spread volatility, clamped to ``[min_vol_scale, max_vol_scale]``."""
    if not cfg.enable_vol_scaled_sizing or not math.isfinite(spread_vol) or spread_vol <= 1e-8:
        return 1.0
    ref_vol = float(cfg.target_spread_vol)
    if (
        cfg.enable_vol_parity_sizing
        and median_universe_vol is not None
        and math.isfinite(median_universe_vol)
        and median_universe_vol > 1e-8
    ):
        ref_vol = float(median_universe_vol)
    if ref_vol <= 0.0:
        return 1.0
    raw = ref_vol / float(spread_vol)
    lo = max(0.05, float(cfg.min_vol_scale))
    eff_max_vs = (
        min(float(cfg.max_vol_scale), float(cfg.max_effective_vol_scale))
        if float(cfg.max_effective_vol_scale) > 0.0
        else float(cfg.max_vol_scale)
    )
    hi = max(lo, eff_max_vs)
    return round(max(lo, min(hi, raw)), 4)


def compute_vol_parity_notional_usd(
    sigma_spread_24h: float,
    cfg: StatArbPaperConfig,
    *,
    base_slot_ntl: float,
    fallback_vol_scale: float = 1.0,
    equity_usd: float | None = None,
) -> tuple[float, float]:
    """Size pair leg notional as ``target_risk_usd / sigma_spread_24h`` clamped to safe clip & equity bounds."""
    eff_max_vs = (
        min(float(cfg.max_vol_scale), float(cfg.max_effective_vol_scale))
        if float(cfg.max_effective_vol_scale) > 0.0
        else float(cfg.max_vol_scale)
    )
    eff_gross_cap_frac = cfg.effective_max_pair_gross_equity_frac
    eff_leg_cap_frac = cfg.effective_max_leg_equity_share
    eq_leg_cap = 0.0
    if equity_usd is not None and math.isfinite(float(equity_usd)) and float(equity_usd) > 0.0:
        eq_caps: list[float] = []
        if eff_gross_cap_frac > 0.0:
            eq_caps.append(0.5 * eff_gross_cap_frac * float(equity_usd))
        if eff_leg_cap_frac > 0.0:
            eq_caps.append(eff_leg_cap_frac * float(equity_usd))
        if eq_caps:
            eq_leg_cap = min(eq_caps)
    if cfg.target_risk_usd > 0.0 and math.isfinite(sigma_spread_24h) and sigma_spread_24h > 1e-8:
        raw_ntl = float(cfg.target_risk_usd) / float(sigma_spread_24h)
        lo_clip = (
            float(cfg.min_slot_notional_usd)
            if cfg.min_slot_notional_usd > 0.0
            else base_slot_ntl * max(0.05, float(cfg.min_vol_scale))
        )
        hi_clip = (
            float(cfg.max_slot_notional_usd)
            if cfg.max_slot_notional_usd > 0.0
            else base_slot_ntl * max(float(cfg.min_vol_scale), eff_max_vs)
        )
        if eq_leg_cap > 0.0:
            hi_clip = min(hi_clip, eq_leg_cap)
            lo_clip = min(lo_clip, hi_clip)
        hi_clip = max(lo_clip, hi_clip)
        eff_ntl = round(max(lo_clip, min(hi_clip, raw_ntl)), 4)
        scale = round(eff_ntl / max(base_slot_ntl, 1.0), 4)
        return eff_ntl, scale
    capped_scale = (
        min(float(fallback_vol_scale), eff_max_vs)
        if float(cfg.max_effective_vol_scale) > 0.0
        else float(fallback_vol_scale)
    )
    eff_ntl = round(base_slot_ntl * capped_scale, 4)
    if eq_leg_cap > 0.0 and eff_ntl > eq_leg_cap:
        eff_ntl = round(eq_leg_cap, 4)
        capped_scale = round(eff_ntl / max(base_slot_ntl, 1.0), 4)
    return eff_ntl, capped_scale


def compute_single_leg_breakout_divergence(
    series_a: list[float],
    series_b: list[float],
    *,
    window_bars: int = 6,
    lookback_bars: int = 60,
) -> tuple[float, float]:
    """Return ``(breakout_z_a, breakout_z_b)`` of recent ``window_bars`` log-returns vs rolling baseline vol."""
    w = max(2, int(window_bars))
    n = min(len(series_a), len(series_b), max(w * 4, int(lookback_bars)))
    if n < w + 12:
        return 0.0, 0.0
    a = np.asarray(series_a[-n:], dtype=float)
    b = np.asarray(series_b[-n:], dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        return 0.0, 0.0

    def _leg_z(arr: np.ndarray) -> float:
        lr = np.diff(np.log(arr))
        hist = lr[:-w]
        if len(hist) < 8:
            return 0.0
        bar_sd = float(np.std(hist, ddof=1))
        if not math.isfinite(bar_sd) or bar_sd <= 1e-8:
            return 0.0
        recent_ret = float(np.sum(lr[-w:]))
        denom = bar_sd * math.sqrt(float(w))
        val = recent_ret / denom
        return val if math.isfinite(val) else 0.0

    return _leg_z(a), _leg_z(b)


def _blocked_passive_quote(
    coin: str,
    side: str,
    *,
    px: float,
    cfg: StatArbPaperConfig,
    reduce_only: bool,
    reason: str,
) -> Any:
    from hl_quant.hl_mm_avellaneda_stoikov import PassiveLegExecutionQuote

    mid = max(0.0, float(px))
    fee = float(cfg.maker_fee_bps)
    return PassiveLegExecutionQuote(
        coin=coin,
        side=side,
        limit_px=0.0,
        sz=0.0,
        notional_usd=0.0,
        tif="Alo",
        reduce_only=bool(reduce_only),
        mid_px=mid,
        fair_px=mid,
        reservation_px=mid,
        best_bid=0.0,
        best_ask=0.0,
        half_spread_bps=0.0,
        tkan_tilt_bps=0.0,
        maker_fee_bps=fee,
        fill_prob_est=0.0,
        expected_spread_capture_bps=0.0,
        expected_edge_bps=0.0,
        expected_net_edge_bps=-fee,
        effective_cost_bps=float(cfg.one_way_cost_bps),
        post_only_safe=False,
        used_fallback=True,
        used_l2_fallback=True,
        fallback_reason=reason,
        halt_reason=reason,
    )


def _effective_leg_maker_fee_bps(
    coin: str,
    cfg: StatArbPaperConfig,
    maker_fee_bps_by_coin: dict[str, float] | None = None,
) -> float:
    """Return effective one-way maker fee (bps) using fetched HIP-3 metadata when available."""
    if maker_fee_bps_by_coin and coin in maker_fee_bps_by_coin:
        return float(maker_fee_bps_by_coin[coin])
    if is_hip3_growth_market(coin) and cfg.enable_hip3_growth_pairs:
        return float(cfg.hip3_growth_maker_fee_bps)
    return float(cfg.maker_fee_bps)


def _estimate_l2_book_slippage_bps(
    book: Any,
    side: str,
    notional_usd: float,
    mid_px: float,
) -> float:
    """Estimate extra L2 depth slippage (bps) beyond BBO for ``notional_usd``."""
    if book is None or notional_usd <= 0.0 or mid_px <= 0.0 or not math.isfinite(mid_px):
        return 0.0
    from hl_quant.hl_mm_avellaneda_stoikov import L2BookSnapshot

    s_norm = str(side or "").strip().lower()
    is_buy = s_norm in {"buy", "long", "b"}
    if isinstance(book, L2BookSnapshot):
        top_px = book.best_ask if is_buy else book.best_bid
        top_sz = book.ask_sz1 if is_buy else book.bid_sz1
        top_usd = max(0.0, float(top_px) * float(top_sz))
        if top_usd <= 0.0 or notional_usd <= top_usd:
            return 0.0
        half_sp = max(0.25, 0.5 * float(book.book_spread_bps))
        excess_ratio = (notional_usd - top_usd) / max(top_usd, 1.0)
        return round(min(25.0, half_sp * excess_ratio), 4)
    if isinstance(book, (tuple, list)) and len(book) == 2:
        levels = book[1] if is_buy else book[0]
        if not isinstance(levels, (list, tuple)) or not levels:
            return 0.0
        try:
            bbo_px = float(levels[0][0])
        except (TypeError, ValueError, IndexError):
            return 0.0
        if not math.isfinite(bbo_px) or bbo_px <= 0.0:
            return 0.0
        vwap_px, filled_usd = cds.compute_book_vwap(list(levels), notional_usd)
        if vwap_px is None or vwap_px <= 0.0:
            return 0.0
        depth_slip = (
            ((vwap_px - bbo_px) / mid_px * 1e4)
            if is_buy
            else ((bbo_px - vwap_px) / mid_px * 1e4)
        )
        depth_slip = max(0.0, depth_slip)
        if filled_usd < notional_usd * 0.99:
            shortfall_frac = (notional_usd - filled_usd) / max(notional_usd, 1.0)
            depth_slip += 5.0 * shortfall_frac
        return round(min(50.0, depth_slip), 4)
    return 0.0


def _quote_alo_pair_legs(
    coin_a: str,
    coin_b: str,
    side_a: str,
    side_b: str,
    notional_a: float,
    notional_b: float,
    *,
    marks: dict[str, float],
    hl_quotes: dict[str, Any],
    l2_books: dict[str, Any] | None,
    book_fetcher: Callable[[str], Any] | None,
    http_client: httpx.Client | None,
    live_marks_provided: bool,
    info_url: str,
    cfg: StatArbPaperConfig,
    ts_ms: int,
    reduce_only: bool,
    l2_cache: dict[str, Any],
    maker_fee_bps_by_coin: dict[str, float] | None = None,
    out_slippage_bps: list[float] | None = None,
) -> tuple[Any, Any, float, float]:
    """Quote both Stat-Arb legs via ``compute_passive_execution_quote`` (Post-Only ALO)."""
    from hl_quant.hl_mm_avellaneda_stoikov import L2BookSnapshot, compute_passive_execution_quote

    def _get_book(coin: str) -> Any:
        if coin in l2_cache:
            return l2_cache[coin]
        book = None
        if l2_books is not None and coin in l2_books:
            book = l2_books[coin]
        elif book_fetcher is not None:
            try:
                book = book_fetcher(coin)
            except Exception:
                book = None
        elif http_client is not None and not live_marks_provided:
            try:
                book = cds.fetch_dex_l2_book(http_client, "hyperliquid", coin, info_url=info_url)
            except Exception:
                book = None
        l2_cache[coin] = book
        return book

    quotes_out: list[Any] = []
    eff_bps_out: list[float] = []
    for coin, side, ntl in ((coin_a, side_a, notional_a), (coin_b, side_b, notional_b)):
        leg_maker_fee = _effective_leg_maker_fee_bps(coin, cfg, maker_fee_bps_by_coin)
        base_min_alo = (
            max(float(cfg.min_alo_cost_bps), float(cfg.realistic_hl_min_alo_cost_bps))
            if cfg.enable_realistic_alo_slippage
            else float(cfg.min_alo_cost_bps)
        )
        leg_min_alo = min(base_min_alo, leg_maker_fee) if is_hip3_growth_market(coin) else base_min_alo
        px = float(marks.get(coin, 0.0) or 0.0)
        book = _get_book(coin)
        q_hl = hl_quotes.get(coin)
        bb: float | None = None
        ba: float | None = None
        if book is None and q_hl is not None and as_float(getattr(q_hl, "spread_bps", 0.0)) > 0.0 and px > 0.0:
            half = px * (as_float(q_hl.spread_bps) * 0.5e-4)
            bb = px - half
            ba = px + half
        if book is not None:
            if isinstance(book, L2BookSnapshot):
                if (
                    not math.isfinite(book.best_bid)
                    or not math.isfinite(book.best_ask)
                    or book.best_bid <= 0.0
                    or book.best_bid >= book.best_ask
                ):
                    quotes_out.append(
                        _blocked_passive_quote(
                            coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                        )
                    )
                    eff_bps_out.append(float(cfg.one_way_cost_bps))
                    continue
            elif isinstance(book, (tuple, list)) and len(book) == 2:
                raw_b_side, raw_a_side = book[0], book[1]
                if (raw_b_side is not None and not isinstance(raw_b_side, (list, tuple))) or (
                    raw_a_side is not None and not isinstance(raw_a_side, (list, tuple))
                ):
                    quotes_out.append(
                        _blocked_passive_quote(
                            coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                        )
                    )
                    eff_bps_out.append(float(cfg.one_way_cost_bps))
                    continue
                raw_bids, raw_asks = raw_b_side or [], raw_a_side or []
                if bool(raw_bids) != bool(raw_asks):
                    quotes_out.append(
                        _blocked_passive_quote(
                            coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                        )
                    )
                    eff_bps_out.append(float(cfg.one_way_cost_bps))
                    continue
                if raw_bids and raw_asks:
                    lvl_b, lvl_a = raw_bids[0], raw_asks[0]
                    bad_lvl = (
                        not isinstance(lvl_b, (tuple, list))
                        or len(lvl_b) != 2
                        or not isinstance(lvl_a, (tuple, list))
                        or len(lvl_a) != 2
                        or isinstance(lvl_b[0], bool)
                        or isinstance(lvl_b[1], bool)
                        or isinstance(lvl_a[0], bool)
                        or isinstance(lvl_a[1], bool)
                    )
                    if not bad_lvl:
                        try:
                            b0 = float(lvl_b[0])
                            qb0 = float(lvl_b[1])
                            a0 = float(lvl_a[0])
                            qa0 = float(lvl_a[1])
                        except (TypeError, ValueError):
                            bad_lvl = True
                        else:
                            if (
                                not math.isfinite(b0)
                                or not math.isfinite(qb0)
                                or not math.isfinite(a0)
                                or not math.isfinite(qa0)
                                or b0 <= 0.0
                                or a0 <= 0.0
                                or b0 >= a0
                            ):
                                bad_lvl = True
                    if bad_lvl:
                        quotes_out.append(
                            _blocked_passive_quote(
                                coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                            )
                        )
                        eff_bps_out.append(float(cfg.one_way_cost_bps))
                        continue
            else:
                quotes_out.append(
                    _blocked_passive_quote(
                        coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                    )
                )
                eff_bps_out.append(float(cfg.one_way_cost_bps))
                continue
        if book is None and (bb is None or ba is None) and px <= 0.0:
            quotes_out.append(
                _blocked_passive_quote(
                    coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="missing_mark_or_book"
                )
            )
            eff_bps_out.append(float(cfg.one_way_cost_bps))
            continue
        try:
            q = compute_passive_execution_quote(
                coin,
                side,
                l2_book=book,
                best_bid=bb,
                best_ask=ba,
                mid_px=px if px > 0.0 else None,
                notional_usd=max(0.0, float(ntl)),
                urgency=cfg.alo_urgency,
                maker_fee_bps=leg_maker_fee,
                reduce_only=reduce_only,
                now_ms=ts_ms,
            )
        except (ValueError, TypeError):
            quotes_out.append(
                _blocked_passive_quote(
                    coin, side, px=px, cfg=cfg, reduce_only=reduce_only, reason="invalid_or_crossed_book"
                )
            )
            eff_bps_out.append(float(cfg.one_way_cost_bps))
            continue
        ref_mid = float(q.mid_px) if float(q.mid_px) > 0.0 else px
        raw_l2_slip_bps = (
            _estimate_l2_book_slippage_bps(book, side, max(0.0, float(ntl)), ref_mid)
            if cfg.enable_realistic_alo_slippage and not q.used_fallback
            else 0.0
        )
        if cfg.enable_realistic_alo_slippage and raw_l2_slip_bps > 0.0:
            maker_frac = max(0.0, min(1.0, float(cfg.alo_maker_slippage_fraction)))
            maker_cap = max(0.0, float(cfg.alo_maker_max_slippage_bps))
            l2_slip_bps = round(min(raw_l2_slip_bps * maker_frac, maker_cap), 4)
        else:
            l2_slip_bps = 0.0
        if cfg.enable_realistic_alo_slippage:
            base_eff = (
                max(leg_min_alo, float(q.maker_fee_bps))
                if q.used_fallback
                else max(leg_min_alo, float(q.effective_cost_bps))
            )
            eff_bps = base_eff + l2_slip_bps
        else:
            eff_bps = float(q.maker_fee_bps) if q.used_fallback else max(leg_min_alo, float(q.effective_cost_bps))
        if out_slippage_bps is not None:
            out_slippage_bps.append(l2_slip_bps)
        quotes_out.append(q)
        eff_bps_out.append(eff_bps)
    return quotes_out[0], quotes_out[1], eff_bps_out[0], eff_bps_out[1]


def run_stat_arb_paper_tick(
    client: httpx.Client | None = None,
    *,
    state_dir: Path,
    data_root: Path | None = None,
    cfg: StatArbPaperConfig = StatArbPaperConfig(),
    now_ms: int | None = None,
    pairs: tuple[tuple[str, str], ...] = DEFAULT_PAIRS,
    candle_closes: dict[str, list[float]] | None = None,
    live_marks: dict[str, float] | None = None,
    funding_rates_h: dict[str, float] | None = None,
    info_url: str = HL_INFO_URL,
    l2_books: dict[str, Any] | None = None,
    book_fetcher: Callable[[str], Any] | None = None,
    exit_only: bool = False,
) -> dict[str, Any]:
    """Run one idempotent hourly (or intrahour ``exit_only``) tick of the HyperCore Stat-Arb Pairs Paper sleeve."""
    with _stat_arb_ledger_lock(state_dir):
        return _run_stat_arb_paper_tick_locked(
            client=client,
            state_dir=state_dir,
            data_root=data_root,
            cfg=cfg,
            now_ms=now_ms,
            pairs=pairs,
            candle_closes=candle_closes,
            live_marks=live_marks,
            funding_rates_h=funding_rates_h,
            info_url=info_url,
            l2_books=l2_books,
            book_fetcher=book_fetcher,
            exit_only=exit_only,
        )


def _run_stat_arb_paper_tick_locked(
    *,
    client: httpx.Client | None = None,
    state_dir: Path,
    data_root: Path | None = None,
    cfg: StatArbPaperConfig = StatArbPaperConfig(),
    now_ms: int | None = None,
    pairs: tuple[tuple[str, str], ...] = DEFAULT_PAIRS,
    candle_closes: dict[str, list[float]] | None = None,
    live_marks: dict[str, float] | None = None,
    funding_rates_h: dict[str, float] | None = None,
    info_url: str = HL_INFO_URL,
    l2_books: dict[str, Any] | None = None,
    book_fetcher: Callable[[str], Any] | None = None,
    exit_only: bool = False,
) -> dict[str, Any]:
    """Locked implementation of :func:`run_stat_arb_paper_tick`."""
    if cfg.use_v3_ultra_liq_universe and pairs == DEFAULT_PAIRS:
        pairs = STAT_ARB_V3_ULTRA_LIQ_PAIRS
    if cfg.enable_hip3_growth_pairs:
        seen_p = {tuple(p) for p in pairs}
        pairs = tuple(pairs) + tuple(p for p in HIP3_GROWTH_PAIRS if tuple(p) not in seen_p)
    if cfg.extra_pairs:
        seen_p = {tuple(p) for p in pairs}
        pairs = tuple(pairs) + tuple(p for p in cfg.extra_pairs if tuple(p) not in seen_p)
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "state.json"
    ticks_path = state_dir / "ticks.parquet"
    trades_path = state_dir / "trades.parquet"
    snap_path = state_dir / "snapshot.json"
    state = _load_or_init_state(state_path, cfg)

    prev_ms = as_int(state.get("last_tick_ms"), 0)
    prev_risk_ms = as_int(state.get("last_risk_check_ms"), 0)
    prev_idle_ms = max(prev_ms, prev_risk_ms, as_int(state.get("last_idle_accrual_ms"), 0))
    last_clamped_ms = as_int(state.get("last_clamped_ms"), 0)
    if exit_only:
        same_prev = (
            (prev_risk_ms > 0 and (ts_ms <= prev_risk_ms or (ts_ms - prev_risk_ms) < 600_000))
            or (prev_ms > 0 and ts_ms <= prev_ms)
        )
        same_clamped = (
            bool(state.get("nav_guard_pending_ms"))
            and last_clamped_ms > 0
            and (ts_ms <= last_clamped_ms or (ts_ms - last_clamped_ms) < 600_000)
        )
        if same_prev or same_clamped:
            return {"status": "duplicate_hour_skipped", "state": state, "trades_this_tick": [], "exit_only": True}
    else:
        if prev_ms > 0 and (ts_ms <= prev_ms or (ts_ms // 3_600_000) == (prev_ms // 3_600_000) or (ts_ms - prev_ms) < 60_000):
            return {"status": "duplicate_hour_skipped", "state": state, "trades_this_tick": []}
        if bool(state.get("nav_guard_pending_ms")) and last_clamped_ms > 0 and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000):
            return {"status": "duplicate_hour_skipped", "state": state, "trades_this_tick": []}

    eff_data_root = data_root if data_root is not None else state_dir.parent
    if cfg.idle_cash_lending_apr_pct is not None:
        eff_tier0_apr = max(0.0, as_float(cfg.idle_cash_lending_apr_pct, 0.0))
    else:
        from hl_quant.hl_payback import resolve_live_reserve_benchmark_apr

        t0_apr_live, _hlp_apr_live, _bench_apr_live = resolve_live_reserve_benchmark_apr(
            eff_data_root,
            default_tier0_apr_pct=5.5,
        )
        eff_tier0_apr = max(0.0, round(as_float(t0_apr_live, 5.5), 4))

    # Preserve candle fetches and exit-signal computation (stop_z, mean_reverted,
    # cointegration_break, vol_jump_stop) for any open ledger pair retired from `pairs`
    # whenever pair signal scanning is active (`pairs` non-empty).
    # In ``exit_only`` mode, restrict scanning exclusively to currently open positions so
    # intrahour 15m risk/TP checks remain lightweight and never fetch idle-universe candles.
    configured_pair_ids = {f"{a}/{b}" for a, b in pairs}
    signal_pairs: list[tuple[str, str]] = [] if exit_only else list(pairs)
    retired_open_pair_ids: set[str] = set()
    open_seen_exit_only: set[str] = set()
    if exit_only or pairs:
        for pid, open_pos in (state.get("positions") or {}).items():
            if not isinstance(open_pos, dict):
                continue
            ca_open = str(open_pos.get("coin_a") or "").strip()
            cb_open = str(open_pos.get("coin_b") or "").strip()
            if (not ca_open or not cb_open) and "/" in str(pid):
                parts = str(pid).split("/", 1)
                ca_open, cb_open = parts[0].strip(), parts[1].strip()
            if ca_open and cb_open:
                open_pid = f"{ca_open}/{cb_open}"
                if exit_only:
                    if open_pid not in open_seen_exit_only:
                        signal_pairs.append((ca_open, cb_open))
                        open_seen_exit_only.add(open_pid)
                elif open_pid not in configured_pair_ids and open_pid not in retired_open_pair_ids:
                    signal_pairs.append((ca_open, cb_open))
                    retired_open_pair_ids.add(open_pid)

    has_open_positions = bool(state.get("positions"))
    need_coins = ({c for a, b in signal_pairs for c in (a, b)} | {"BTC"}) if (signal_pairs or not exit_only) else set()
    need_network_fetch = (not exit_only) or has_open_positions
    own_client = need_network_fetch and client is None and live_marks is None
    http_client = client or (httpx.Client(timeout=20.0) if own_client else None)
    candle_cache_dir = state_dir.parent / "xsec_candle_cache"
    closes_by_ts: dict[str, dict[int, float]] | None = None
    hl_q: dict[str, Any] = {}
    try:
        if candle_closes is None:
            if not need_network_fetch or not need_coins:
                closes_map: dict[str, list[float]] = {}
            else:
                need_drift_fetch = (not exit_only) and (
                    cfg.max_drift_divergence_ann_pct > 0.0
                    or (cfg.enable_vol_normalized_drift_filter and cfg.max_drift_divergence_z > 0.0)
                    or cfg.enable_reversion_prob_model
                    or cfg.enable_stationarity_filter
                )
                eff_fetch_bars = max(
                    cfg.lookback_bars,
                    cfg.vol_parity_lookback_bars
                    if (cfg.enable_vol_parity_sizing or cfg.enable_reversion_prob_model or cfg.enable_stationarity_filter)
                    else cfg.lookback_bars,
                    1440 if need_drift_fetch else cfg.lookback_bars,
                    max(0, int(cfg.stationarity_lookback_bars)),
                )
                closes_by_ts = _fetch_hourly_closes_by_ts(
                    client,
                    need_coins,
                    lookback_bars=eff_fetch_bars,
                    now_ms=ts_ms,
                    info_url=info_url,
                    candle_cache_dir=candle_cache_dir,
                    fresh_ttl_ms=DEFAULT_XSEC_CACHE_FRESH_TTL_MS,
                )
                closes_map = {
                    coin: [ts_map[t] for t in sorted(ts_map.keys())] for coin, ts_map in closes_by_ts.items()
                }
        else:
            closes_map = {str(k): list(v) for k, v in candle_closes.items()}

        rates_h: dict[str, float] = {str(k): as_float(v, 0.0) for k, v in (funding_rates_h or {}).items()}
        maker_fee_bps_by_coin: dict[str, float] = {}
        if live_marks is None:
            if not need_network_fetch:
                marks: dict[str, float] = {}
            else:
                assert http_client is not None
                hl_q = cds.fetch_hyperliquid_quotes(http_client, info_url=info_url)
                marks = {c: q.mark_px for c, q in hl_q.items() if math.isfinite(q.mark_px) and q.mark_px > 0.0}
                if funding_rates_h is None:
                    rates_h = {c: as_float(q.funding_rate_h, 0.0) for c, q in hl_q.items()}
                builder_coins = {c for a, b in signal_pairs for c in (a, b) if ":" in c}
                for _p in (state.get("positions") or {}).values():
                    if isinstance(_p, dict):
                        for _ck in ("coin_a", "coin_b"):
                            _cv = str(_p.get(_ck) or "").strip()
                            if ":" in _cv:
                                builder_coins.add(_cv)
                builder_dexes = tuple(sorted({c.split(":", 1)[0] for c in builder_coins if ":" in c}))
                if builder_dexes:
                    from hl_quant import hl_hip3_builder_arb as hip3_arb

                    _, builder_mkts = hip3_arb.fetch_hip3_builders_and_markets(
                        http_client, dex_names=builder_dexes, info_url=info_url
                    )
                    for bm in builder_mkts:
                        if math.isfinite(bm.mark_px) and bm.mark_px > 0.0:
                            marks[bm.full_symbol] = float(bm.mark_px)
                        if funding_rates_h is None and math.isfinite(bm.funding_rate_h):
                            rates_h[bm.full_symbol] = float(bm.funding_rate_h)
                        est_fee = float(getattr(bm, "est_maker_fee_bps", 0.0) or 0.0)
                        if bool(getattr(bm, "growth_mode", False)):
                            maker_fee_bps_by_coin[bm.full_symbol] = max(float(cfg.hip3_growth_maker_fee_bps), est_fee)
                        else:
                            maker_fee_bps_by_coin[bm.full_symbol] = max(float(cfg.maker_fee_bps), est_fee)
        else:
            marks = {str(k): as_float(v, 0.0) for k, v in live_marks.items() if as_float(v, 0.0) > 0.0}

        for c, vals in closes_map.items():
            if c not in marks and vals:
                last_c = as_float(vals[-1], 0.0)
                if last_c > 0.0:
                    marks[c] = last_c

        # Compute causal BTC volatility regime ratio (24h RV / 14d RV) for MeanReversionProbabilityModel
        btc_series = list(closes_map.get("BTC") or [])
        if marks.get("BTC", 0.0) > 0.0 and btc_series:
            if closes_by_ts is not None:
                btc_series = btc_series + [marks["BTC"]]
            else:
                btc_series = btc_series[:-1] + [marks["BTC"]]
        btc_vol_regime = compute_btc_vol_regime(btc_series)

        # Build z-score, OU half-life, stationarity, and rolling spread-vol signals for all pairs
        signals: list[dict[str, Any]] = []
        sig_by_pair: dict[str, dict[str, Any]] = {}
        vol_stats_by_pair: dict[str, dict[str, float]] = {}
        for a, b in signal_pairs:
            max_hist_bars = max(
                cfg.lookback_bars,
                cfg.vol_parity_lookback_bars if cfg.enable_vol_parity_sizing else cfg.lookback_bars,
                (cfg.lookback_bars + 24) if (cfg.enable_reversion_prob_model or cfg.enable_stationarity_filter) else cfg.lookback_bars,
                cfg.stationarity_lookback_bars if cfg.stationarity_lookback_bars > 0 else cfg.lookback_bars,
            )
            if closes_by_ts is not None:
                ts_a = closes_by_ts.get(a) or {}
                ts_b = closes_by_ts.get(b) or {}
                common_ts = sorted(ts_a.keys() & ts_b.keys())
                if a in marks and b in marks and marks[a] > 0.0 and marks[b] > 0.0:
                    hist_ts = common_ts[-(max(1, cfg.lookback_bars - 1)):]
                    sa = [ts_a[t] for t in hist_ts] + [marks[a]]
                    sb = [ts_b[t] for t in hist_ts] + [marks[b]]
                    hist_14d_ts = common_ts[-(max(1, max_hist_bars - 1)):]
                    sa_14d = [ts_a[t] for t in hist_14d_ts] + [marks[a]]
                    sb_14d = [ts_b[t] for t in hist_14d_ts] + [marks[b]]
                    drift_ts = common_ts[-1439:]
                    sa_drift = [ts_a[t] for t in drift_ts] + [marks[a]]
                    sb_drift = [ts_b[t] for t in drift_ts] + [marks[b]]
                else:
                    hist_ts = common_ts[-cfg.lookback_bars:]
                    sa = [ts_a[t] for t in hist_ts]
                    sb = [ts_b[t] for t in hist_ts]
                    hist_14d_ts = common_ts[-max_hist_bars:]
                    sa_14d = [ts_a[t] for t in hist_14d_ts]
                    sb_14d = [ts_b[t] for t in hist_14d_ts]
                    drift_ts = common_ts[-1440:]
                    sa_drift = [ts_a[t] for t in drift_ts]
                    sb_drift = [ts_b[t] for t in drift_ts]
            else:
                raw_sa = list(closes_map.get(a) or [])
                raw_sb = list(closes_map.get(b) or [])
                if a in marks and raw_sa:
                    raw_sa = raw_sa[:-1] + [marks[a]]
                if b in marks and raw_sb:
                    raw_sb = raw_sb[:-1] + [marks[b]]
                sa = raw_sa[-cfg.lookback_bars:] if len(raw_sa) > cfg.lookback_bars else raw_sa
                sb = raw_sb[-cfg.lookback_bars:] if len(raw_sb) > cfg.lookback_bars else raw_sb
                sa_14d = raw_sa[-max_hist_bars:]
                sb_14d = raw_sb[-max_hist_bars:]
                sa_drift = raw_sa[-1440:]
                sb_drift = raw_sb[-1440:]
            hedge_beta = (
                compute_kalman_hedge_ratio(sa, sb, lookback=cfg.lookback_bars)
                if cfg.use_beta_neutral_sizing
                else 1.0
            )
            z, mu, sd = compute_pair_zscore(sa, sb, lookback=cfg.lookback_bars, hedge_beta=hedge_beta)
            prev_z = compute_pair_prev_zscore(sa, sb, lookback=cfg.lookback_bars, hedge_beta=hedge_beta)
            z_delta_abs = (
                round(abs(z) - abs(prev_z), 3)
                if (z is not None and prev_z is not None)
                else None
            )
            sd_14d = sd
            sigma_spread_24h = sd * math.sqrt(24.0) if sd > 1e-8 else 0.0
            n_14d = min(len(sa_14d), len(sb_14d), max_hist_bars)
            if n_14d >= 20:
                arr_a14 = np.asarray(sa_14d[-n_14d:], dtype=float)
                arr_b14 = np.asarray(sb_14d[-n_14d:], dtype=float)
                if np.all(arr_a14 > 0.0) and np.all(arr_b14 > 0.0):
                    sp_14 = np.log(arr_a14) - hedge_beta * np.log(arr_b14)
                    cand_sd14 = float(np.std(np.diff(sp_14), ddof=1)) * math.sqrt(24.0) if len(sp_14) >= 24 else float(np.std(sp_14[:-1], ddof=1))
                    if math.isfinite(cand_sd14) and cand_sd14 > 1e-8:
                        sigma_spread_24h = cand_sd14
                        if cfg.enable_vol_parity_sizing:
                            sd_14d = cand_sd14
            brk_za, brk_zb = (
                compute_single_leg_breakout_divergence(
                    sa,
                    sb,
                    window_bars=cfg.breakout_window_bars,
                    lookback_bars=cfg.lookback_bars,
                )
                if cfg.enable_breakout_divergence_filter
                else (0.0, 0.0)
            )
            hl_h = compute_pair_half_life_hours(sa, sb, lookback=cfg.lookback_bars, hedge_beta=hedge_beta)
            hl_change_24h = 0.5
            if len(sa_14d) >= cfg.lookback_bars + 24 and len(sb_14d) >= cfg.lookback_bars + 24:
                hl_prev24 = compute_pair_half_life_hours(
                    sa_14d[:-24], sb_14d[:-24], lookback=cfg.lookback_bars, hedge_beta=hedge_beta
                )
                if hl_h is not None and hl_prev24 is not None:
                    hl_change_24h = max(-2.0, min(3.0, (hl_h - hl_prev24) / max(hl_prev24, 6.0)))
                elif hl_h is None and hl_prev24 is not None:
                    hl_change_24h = 2.0
                elif hl_h is not None and hl_prev24 is None:
                    hl_change_24h = -0.5
                else:
                    hl_change_24h = 1.0
            n_sp = min(len(sa), len(sb), cfg.lookback_bars)
            adf_tstat: float | None = None
            hurst_val: float | None = None
            recent_dv = 0.0
            base_dv = 0.0
            vol_jump_ratio = 1.0
            entry_dv = 0.0
            if n_sp >= 20:
                arr_a = np.asarray(sa[-n_sp:], dtype=float)
                arr_b = np.asarray(sb[-n_sp:], dtype=float)
                if np.all(arr_a > 0.0) and np.all(arr_b > 0.0):
                    spread_arr = np.log(arr_a) - hedge_beta * np.log(arr_b)
                    st_arr = spread_arr
                    if cfg.stationarity_lookback_bars > cfg.lookback_bars:
                        n_st = min(len(sa_14d), len(sb_14d), cfg.stationarity_lookback_bars)
                        if n_st >= 20:
                            arr_st_a = np.asarray(sa_14d[-n_st:], dtype=float)
                            arr_st_b = np.asarray(sb_14d[-n_st:], dtype=float)
                            if np.all(arr_st_a > 0.0) and np.all(arr_st_b > 0.0):
                                st_arr = np.log(arr_st_a) - hedge_beta * np.log(arr_st_b)
                    adf_tstat = compute_adf_tstat(st_arr)
                    hurst_val = compute_hurst_exponent(st_arr)
                    recent_dv, base_dv, vol_jump_ratio = compute_spread_vol_jump_ratio(
                        spread_arr,
                        short_window=cfg.vol_jump_short_window,
                    )
                    d_arr = np.diff(spread_arr)
                    if len(d_arr) >= 5:
                        entry_dv = float(np.std(d_arr[:-1], ddof=1))
            drift_divergence_ann_pct: float | None = None
            drift_divergence_z: float | None = None
            n_drift = min(len(sa_drift), len(sb_drift), 1440)
            if n_drift >= 24:
                a0, a1 = as_float(sa_drift[-n_drift]), as_float(sa_drift[-1])
                b0, b1 = as_float(sb_drift[-n_drift]), as_float(sb_drift[-1])
                if a0 > 0.0 and a1 > 0.0 and b0 > 0.0 and b1 > 0.0:
                    bars_elapsed = max(1, n_drift - 1)
                    cum_diff = math.log(a1 / a0) - math.log(b1 / b0)
                    drift_a_ann = (math.log(a1 / a0) / bars_elapsed) * 8760.0 * 100.0
                    drift_b_ann = (math.log(b1 / b0) / bars_elapsed) * 8760.0 * 100.0
                    drift_divergence_ann_pct = round(abs(drift_a_ann - drift_b_ann), 2)
                    arr_da = np.asarray(sa_drift[-n_drift:], dtype=float)
                    arr_db = np.asarray(sb_drift[-n_drift:], dtype=float)
                    if np.all(arr_da > 0.0) and np.all(arr_db > 0.0):
                        rel_diffs = np.diff(np.log(arr_da) - np.log(arr_db))
                        bar_sd = float(np.std(rel_diffs, ddof=1)) if len(rel_diffs) >= 2 else 0.0
                        if math.isfinite(bar_sd) and bar_sd > 1e-8:
                            dz = abs(cum_diff) / (bar_sd * math.sqrt(bars_elapsed))
                            if math.isfinite(dz):
                                drift_divergence_z = round(dz, 3)
                        elif abs(cum_diff) > 1e-6:
                            drift_divergence_z = 999.0
                        else:
                            drift_divergence_z = 0.0
            pair_id = f"{a}/{b}"
            row = {
                "pair": pair_id,
                "coin_a": a,
                "coin_b": b,
                "cluster": pair_cluster(a, b),
                "px_a": marks.get(a, 0.0),
                "px_b": marks.get(b, 0.0),
                "zscore": round(z, 3) if z is not None else None,
                "prev_zscore": round(prev_z, 3) if prev_z is not None else None,
                "z_delta_abs": z_delta_abs,
                "half_life_hours": round(hl_h, 2) if hl_h is not None else None,
                "half_life_change_24h": round(hl_change_24h, 4),
                "btc_vol_regime": btc_vol_regime,
                "hedge_beta": round(hedge_beta, 4),
                "adf_tstat": round(adf_tstat, 3) if adf_tstat is not None else None,
                "hurst": round(hurst_val, 3) if hurst_val is not None else None,
                "mean_log_ratio": round(mu, 6),
                "std_log_ratio": round(sd, 6),
                "spread_vol": round(sd, 6),
                "spread_vol_14d": round(sd_14d, 6),
                "sigma_spread_24h": round(sigma_spread_24h, 6),
                "breakout_z_a": round(brk_za, 3),
                "breakout_z_b": round(brk_zb, 3),
                "vol_jump_ratio": round(vol_jump_ratio, 3),
                "drift_divergence_ann_pct": drift_divergence_ann_pct,
                "drift_divergence_z": drift_divergence_z,
            }
            signals.append(row)
            sig_by_pair[pair_id] = row
            vol_stats_by_pair[pair_id] = {
                "recent_diff_vol": recent_dv,
                "base_diff_vol": base_dv,
                "entry_diff_vol": entry_dv if math.isfinite(entry_dv) else 0.0,
                "vol_jump_ratio": vol_jump_ratio,
            }

        prev_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
        prev_swept = max(
            0.0,
            as_float(
                state.get("swept_treasury_usd"),
                as_float(state.get("swept_to_treasury_usd"), as_float(state.get("pooled_treasury_usd"), 0.0)),
            ),
        )
        # Pull back swept centralized Treasury cash into working free cash at tick start.
        free_cash = as_float(state.get("free_cash_usd"), prev_equity) + prev_swept
        positions: dict[str, dict[str, Any]] = state.get("positions") or {}
        pair_cooldowns_ms: dict[str, int] = {
            str(k): as_int(v, 0) for k, v in (state.get("pair_cooldowns_ms") or {}).items() if as_int(v, 0) > 0
        }
        positions_backup = {k: dict(v) for k, v in positions.items()}
        dt_cap_h = 168.0 if state.get("nav_guard_pending_ms") else 24.0
        dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0
        idle_dt_hours = max(0.0, min(dt_cap_h, (ts_ms - prev_idle_ms) / 3_600_000.0)) if prev_idle_ms > 0 else 0.0

        # 1. MTM open positions & accrue directional funding
        tick_mtm_usd = 0.0
        tick_funding_usd = 0.0
        tick_costs_usd = 0.0
        tick_slippage_usd = 0.0
        trade_rows: list[dict[str, Any]] = []
        l2_cache: dict[str, Any] = {}
        for pos in positions.values():
            ca = str(pos.get("coin_a") or "")
            cb_coin = str(pos.get("coin_b") or "")
            px_a = as_float(marks.get(ca), 0.0)
            px_b = as_float(marks.get(cb_coin), 0.0)
            if px_a <= 0.0 or px_b <= 0.0:
                continue
            p0_a = as_float(pos.get("last_px_a"), px_a)
            p0_b = as_float(pos.get("last_px_b"), px_b)
            sign_a = as_float(pos.get("sign_a"), 1.0)  # +1 = Long A / Short B; -1 = Short A / Long B
            ntl_a = as_float(pos.get("notional_a_usd"), cfg.slot_notional_usd)
            ntl_b = as_float(pos.get("notional_b_usd"), cfg.slot_notional_usd)
            pnl_a = sign_a * ntl_a * ((px_a - p0_a) / p0_a) if p0_a > 0 else 0.0
            pnl_b = (-sign_a) * ntl_b * ((px_b - p0_b) / p0_b) if p0_b > 0 else 0.0
            p_start = as_int(pos.get("last_accrual_ms"), prev_ms) or prev_ms
            pos_dt_h = max(0.0, min(dt_cap_h, (ts_ms - p_start) / 3_600_000.0)) if p_start > 0 else dt_hours
            fund_pnl = 0.0
            if cfg.accrue_funding and rates_h and pos_dt_h > 0.0:
                fund_a = (-sign_a) * ntl_a * as_float(rates_h.get(ca, 0.0), 0.0) * pos_dt_h
                fund_b = sign_a * ntl_b * as_float(rates_h.get(cb_coin, 0.0), 0.0) * pos_dt_h
                fund_pnl = fund_a + fund_b
            pair_pnl = pnl_a + pnl_b + fund_pnl
            if not (math.isfinite(pair_pnl) and math.isfinite(fund_pnl)):
                continue
            pos["last_accrual_ms"] = ts_ms
            pos["last_px_a"] = px_a
            pos["last_px_b"] = px_b
            pos["notional_a_usd"] = round(max(1.0, ntl_a * (px_a / p0_a)) if p0_a > 0 else ntl_a, 4)
            pos["notional_b_usd"] = round(max(1.0, ntl_b * (px_b / p0_b)) if p0_b > 0 else ntl_b, 4)
            # Preserve signed cross-margin equity contribution so negative pair MTM is never floored to 0.
            pos["margin_locked_usd"] = round(as_float(pos.get("margin_locked_usd")) + pair_pnl, 4)
            pos["hours_held"] = round(as_float(pos.get("hours_held")) + pos_dt_h, 2)
            pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd")) + fund_pnl, 4)
            pos["cum_pair_pnl_usd"] = round(as_float(pos.get("cum_pair_pnl_usd")) + pair_pnl, 4)
            pos["cum_price_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - pos["cum_funding_usd"], 4)
            pos["net_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - as_float(pos.get("cum_cost_usd")), 4)
            update_position_excursion(pos, notional_usd=0.5 * (pos["notional_a_usd"] + pos["notional_b_usd"]), pnl_usd=pos["net_pnl_usd"])
            tick_mtm_usd += pair_pnl
            tick_funding_usd += fund_pnl

        # 2. NAV Sanity Guard
        raw_ret_pct = (tick_mtm_usd / prev_equity * 100.0) if prev_equity > 0 else 0.0
        pending_raw = as_int(state.get("nav_guard_pending_ms"), 0)
        nav_guard_pending: int | None = pending_raw if pending_raw > 0 else None
        pending_ret_raw = state.get("nav_guard_pending_ret_pct")
        pending_ret_f = as_float(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
        nav_guard_pending_ret: float | None = pending_ret_f if math.isfinite(pending_ret_f) else None
        nav_guard_triggered = False
        nav_guard_reason = ""
        jump_exceeded = prev_equity > 0 and (
            (not math.isfinite(raw_ret_pct))
            or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
        )
        if jump_exceeded and nav_guard_pending is not None and ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
            confirmed = math.isfinite(raw_ret_pct) and (
                nav_guard_pending_ret is None
                or (
                    (raw_ret_pct * nav_guard_pending_ret) > 0.0
                    and abs(raw_ret_pct - nav_guard_pending_ret)
                    <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
                )
            )
            if confirmed:
                nav_guard_reason = f"Tick NAV jump {raw_ret_pct:+.2f}% persisted; accepted"
                jump_exceeded = False
                nav_guard_pending = None
                nav_guard_pending_ret = None
            else:
                nav_guard_pending = ts_ms
                nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        elif not jump_exceeded:
            nav_guard_pending = None
            nav_guard_pending_ret = None
        if jump_exceeded:
            if nav_guard_pending is None:
                nav_guard_pending = ts_ms
            if nav_guard_pending_ret is None:
                nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
            nav_guard_triggered = True
            nav_guard_reason = (
                "Tick NAV jump non-finite"
                if not math.isfinite(raw_ret_pct)
                else f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded +/-{cfg.max_tick_nav_jump_pct:.1f}% guard"
            )
            state["nav_guard_triggers"] = as_int(state.get("nav_guard_triggers"), 0) + 1
            positions = positions_backup
            tick_mtm_usd = 0.0
            tick_funding_usd = 0.0

        # 3. Exits (cross-margin liquidation, max hold, time-stop, stop-z, mean reversion, cointegration/vol-jump)
        tick_idle_yield = 0.0
        if not nav_guard_triggered and cfg.enable_treasury_auto_sweep:
            tick_idle_yield = round(
                accrue_treasury_yield(prev_swept, eff_tier0_apr, idle_dt_hours),
                6,
            )
            if tick_idle_yield > 0.0:
                free_cash = round(free_cash + tick_idle_yield, 6)
        closed_this_tick: set[str] = set()
        opened_this_tick: list[str] = []
        if not nav_guard_triggered:
            # Settle any negative cross-margin locked shortfall against free_cash so locked_total >= 0.0
            # always holds and compute_treasury_auto_sweep preserves equity == free_cash + swept + locked.
            for p_settle in positions.values():
                m_locked = as_float(p_settle.get("margin_locked_usd"))
                if m_locked < 0.0:
                    free_cash = round(free_cash + m_locked, 4)
                    p_settle["margin_locked_usd"] = 0.0
            post_mtm_eq = free_cash + sum(as_float(p.get("margin_locked_usd")) for p in positions.values())
            net_coin_notional: dict[str, float] = {}
            for p in positions.values():
                ca_n = str(p.get("coin_a") or "").strip()
                cb_n = str(p.get("coin_b") or "").strip()
                sgn_a = 1.0 if as_float(p.get("sign_a"), 1.0) >= 0.0 else -1.0
                if ca_n:
                    net_coin_notional[ca_n] = net_coin_notional.get(ca_n, 0.0) + sgn_a * as_float(p.get("notional_a_usd"))
                if cb_n:
                    net_coin_notional[cb_n] = net_coin_notional.get(cb_n, 0.0) - sgn_a * as_float(p.get("notional_b_usd"))
            post_mtm_net_gross = sum(abs(v) for v in net_coin_notional.values())
            acct_liquidated = bool(positions) and post_mtm_net_gross > 0.0 and post_mtm_eq <= 0.025 * post_mtm_net_gross
            for pair_id in list(positions.keys()):
                pos = positions[pair_id]
                sig = sig_by_pair.get(pair_id) or {}
                v_stats = vol_stats_by_pair.get(pair_id) or {}
                z = sig.get("zscore")
                sign_a = as_float(pos.get("sign_a"), 1.0)
                ntl_a = as_float(pos.get("notional_a_usd"), cfg.slot_notional_usd)
                ntl_b = as_float(pos.get("notional_b_usd"), cfg.slot_notional_usd)
                leg_ntl = 0.5 * (ntl_a + ntl_b)
                exit_reason = ""
                is_voluntary_tp = False
                entry_hl = as_float(pos.get("entry_half_life_hours"))
                hours_held = as_float(pos.get("hours_held"))

                # Pre-compute ALO exit quote when enabled and live marks or L2 books exist
                ca = str(pos.get("coin_a") or "")
                cb_coin = str(pos.get("coin_b") or "")
                has_live_marks = marks.get(ca, 0.0) > 0.0 and marks.get(cb_coin, 0.0) > 0.0
                has_books = (
                    (l2_books is not None and ca in l2_books and cb_coin in l2_books)
                    or book_fetcher is not None
                )
                q_exit_a = q_exit_b = None
                eff_exit_bps_a = eff_exit_bps_b = cfg.one_way_cost_bps
                exit_slip_bps: list[float] = []
                if cfg.use_alo_maker and (has_live_marks or has_books):
                    close_side_a = "sell" if sign_a > 0 else "buy"
                    close_side_b = "buy" if sign_a > 0 else "sell"
                    q_exit_a, q_exit_b, eff_exit_bps_a, eff_exit_bps_b = _quote_alo_pair_legs(
                        ca,
                        cb_coin,
                        close_side_a,
                        close_side_b,
                        ntl_a,
                        ntl_b,
                        marks=marks,
                        hl_quotes=hl_q,
                        l2_books=l2_books,
                        book_fetcher=book_fetcher,
                        http_client=http_client,
                        live_marks_provided=(live_marks is not None),
                        info_url=info_url,
                        cfg=cfg,
                        ts_ms=ts_ms,
                        reduce_only=True,
                        l2_cache=l2_cache,
                        maker_fee_bps_by_coin=maker_fee_bps_by_coin,
                        out_slippage_bps=exit_slip_bps,
                    )
                    alo_exit_safe = bool(
                        q_exit_a.post_only_safe
                        and q_exit_b.post_only_safe
                        and q_exit_a.halt_reason is None
                        and q_exit_b.halt_reason is None
                    )
                    alo_exit_cost = ntl_a * (eff_exit_bps_a / 1e4) + ntl_b * (eff_exit_bps_b / 1e4)
                    alo_exit_slippage_usd = (
                        ntl_a * (exit_slip_bps[0] / 1e4) + ntl_b * (exit_slip_bps[1] / 1e4)
                        if len(exit_slip_bps) == 2
                        else 0.0
                    )
                elif cfg.use_alo_maker:
                    alo_exit_safe = False
                    alo_exit_cost = 2.0 * leg_ntl * (cfg.one_way_cost_bps / 1e4)
                    alo_exit_slippage_usd = 0.0
                else:
                    alo_exit_safe = True
                    alo_exit_cost = 2.0 * leg_ntl * (cfg.one_way_cost_bps / 1e4)
                    alo_exit_slippage_usd = 0.0

                avg_leg_ntl_chk = max(0.5 * (ntl_a + ntl_b), 1.0)
                net_pnl_bps = (as_float(pos.get("net_pnl_usd")) / avg_leg_ntl_chk) * 1e4
                gross_pnl_bps = (as_float(pos.get("cum_pair_pnl_usd")) / avg_leg_ntl_chk) * 1e4
                sigma_24h_bps_pos = max(
                    10.0,
                    as_float(sig.get("sigma_spread_24h"), as_float(pos.get("entry_spread_vol"), 0.015) * math.sqrt(24.0)) * 1e4,
                )
                if bool(pos.get("partial_tp_taken", False)) and cfg.mfe_trailing_stop_vol_mult > 0.0:
                    mfe_tr_now = opt_finite_float(pos.get("mfe_bps"))
                    if mfe_tr_now is not None:
                        dyn_trail_bps = mfe_tr_now - float(cfg.mfe_trailing_stop_vol_mult) * sigma_24h_bps_pos
                        cur_trail_bps = as_float(pos.get("trailing_stop_bps"), cfg.mfe_breakeven_stop_bps)
                        pos["trailing_stop_bps"] = round(
                            max(cur_trail_bps, float(cfg.mfe_breakeven_stop_bps), dyn_trail_bps),
                            2,
                        )
                eff_max_loss_bps = max(0.0, float(cfg.max_loss_bps))
                if eff_max_loss_bps > 0.0 and float(cfg.max_loss_spread_vol_mult) > 0.0:
                    ent_sv = as_float(pos.get("entry_spread_vol"), 0.0)
                    if ent_sv > 1e-8:
                        vol_stop = float(cfg.max_loss_spread_vol_mult) * ent_sv * 1e4
                        eff_max_loss_bps = max(eff_max_loss_bps, vol_stop)
                    if float(cfg.max_loss_vol_cap_bps) > 0.0:
                        eff_max_loss_bps = min(eff_max_loss_bps, float(cfg.max_loss_vol_cap_bps))
                if acct_liquidated:
                    exit_reason = "cross_margin_liquidation"
                elif hours_held >= cfg.max_hold_hours:
                    exit_reason = "max_hold"
                elif eff_max_loss_bps > 0.0 and net_pnl_bps <= -eff_max_loss_bps:
                    exit_reason = f"stop_loss_bps({net_pnl_bps:+.1f}bps)"
                elif cfg.time_stop_half_life_mult > 0.0 and entry_hl > 0.0 and hours_held > cfg.time_stop_half_life_mult * entry_hl:
                    exit_reason = f"time_stop({hours_held:.1f}h>{cfg.time_stop_half_life_mult:.1f}x{entry_hl:.1f}h)"
                elif z is not None and abs(float(z)) >= max(
                    cfg.stop_z,
                    as_float(pos.get("effective_stop_z"), cfg.stop_z),
                    (abs(as_float(pos.get("entry_z"), 0.0)) + float(cfg.min_stop_z_distance))
                    if (float(cfg.min_stop_z_distance) > 0.0 and abs(as_float(pos.get("entry_z"), 0.0)) > 0.0)
                    else 0.0,
                ):
                    exit_reason = f"stop_z({z:+.2f})"
                elif bool(pos.get("partial_tp_taken", False)) and net_pnl_bps <= as_float(pos.get("trailing_stop_bps"), cfg.mfe_breakeven_stop_bps):
                    be_bps = as_float(pos.get("trailing_stop_bps"), cfg.mfe_breakeven_stop_bps)
                    exit_reason = f"mfe_breakeven_stop({net_pnl_bps:+.1f}bps<={be_bps:+.1f}bps)"
                    is_voluntary_tp = net_pnl_bps > 0.0
                elif z is not None:
                    pos_net_fund_apr_pct = 0.0
                    if rates_h and cfg.pos_funding_apr_thresh > 0.0:
                        r_a_pos = float(rates_h.get(ca, 0.0))
                        r_b_pos = float(rates_h.get(cb_coin, 0.0))
                        net_f_h = ((-sign_a) * ntl_a * r_a_pos + sign_a * ntl_b * r_b_pos) / avg_leg_ntl_chk
                        pos_net_fund_apr_pct = net_f_h * 8760.0 * 100.0
                    eff_exit_z = (
                        float(cfg.pos_funding_exit_z)
                        if (cfg.pos_funding_apr_thresh > 0.0 and pos_net_fund_apr_pct >= float(cfg.pos_funding_apr_thresh))
                        else float(cfg.exit_z)
                    )
                    if (
                        cfg.enable_adaptive_hl_exit
                        and entry_hl > 0.0
                        and hours_held >= cfg.adaptive_hl_decay_start_mult * entry_hl
                    ):
                        decay_frac = min(
                            1.0,
                            (hours_held - cfg.adaptive_hl_decay_start_mult * entry_hl) / max(entry_hl, 6.0),
                        )
                        eff_exit_z = max(
                            eff_exit_z,
                            float(cfg.exit_z) + decay_frac * (float(cfg.adaptive_hl_max_exit_z) - float(cfg.exit_z)),
                        )
                    # When positive-carry asymmetric exit holds past zero (eff_exit_z < 0), require spread
                    # to reach -eff_exit_z (for sign_a > 0) or +eff_exit_z (for sign_a < 0) before TP.
                    if eff_exit_z < 0.0:
                        crossed_zero = (sign_a > 0 and float(z) >= -eff_exit_z) or (sign_a < 0 and float(z) <= eff_exit_z)
                        in_tp_band = crossed_zero
                    else:
                        crossed_zero = (sign_a > 0 and float(z) >= 0.0) or (sign_a < 0 and float(z) <= 0.0)
                        in_tp_band = (sign_a > 0 and float(z) >= -eff_exit_z) or (sign_a < 0 and float(z) <= eff_exit_z)
                    roe_ok = cfg.min_take_profit_roe_bps <= 0.0 or gross_pnl_bps >= cfg.min_take_profit_roe_bps or abs(float(z)) <= 0.1
                    if crossed_zero:
                        if not (cfg.use_alo_maker and not alo_exit_safe):
                            exit_reason = f"mean_reverted({z:+.2f})"
                            is_voluntary_tp = True
                    elif in_tp_band and roe_ok:
                        if not (cfg.use_alo_maker and not alo_exit_safe):
                            est_rt_cost = as_float(pos.get("cum_cost_usd")) + alo_exit_cost
                            gross_pnl_now = as_float(pos.get("cum_pair_pnl_usd"))
                            if cfg.min_tp_cost_mult <= 0.0 or gross_pnl_now > cfg.min_tp_cost_mult * est_rt_cost:
                                exit_reason = f"mean_reverted({z:+.2f})"
                                is_voluntary_tp = True

                if not exit_reason and cfg.enable_cointegration_break_exit and as_float(sig.get("std_log_ratio")) > 1e-8:
                    adf_cur = sig.get("adf_tstat")
                    hurst_cur = sig.get("hurst")
                    hl_cur = sig.get("half_life_hours")
                    hl_broken = hl_cur is None or cfg.max_half_life_hours <= 0.0 or float(hl_cur) > cfg.max_half_life_hours
                    if (
                        adf_cur is not None
                        and float(adf_cur) > cfg.exit_max_adf_tstat
                        and hurst_cur is not None
                        and float(hurst_cur) > cfg.exit_max_hurst
                        and hl_broken
                    ):
                        exit_reason = f"cointegration_break(adf={float(adf_cur):.2f},hurst={float(hurst_cur):.2f})"

                if not exit_reason and cfg.enable_vol_jump_exit:
                    recent_dv = as_float(v_stats.get("recent_diff_vol"))
                    base_dv = max(as_float(v_stats.get("base_diff_vol")), as_float(pos.get("entry_diff_vol")))
                    eff_vol_ratio = (
                        (recent_dv / base_dv)
                        if (base_dv > 1e-8 and recent_dv > 0.0)
                        else as_float(v_stats.get("vol_jump_ratio"), 1.0)
                    )
                    if eff_vol_ratio >= cfg.vol_jump_exit_mult:
                        exit_reason = f"vol_jump_stop(ratio={eff_vol_ratio:.2f}x)"

                cap_trimmed_this_tick = False
                eff_gross_cap_frac = cfg.effective_max_pair_gross_equity_frac
                eff_leg_cap_frac = cfg.effective_max_leg_equity_share
                if (
                    not exit_reason
                    and post_mtm_eq > 0.0
                    and (eff_gross_cap_frac > 0.0 or eff_leg_cap_frac > 0.0)
                ):
                    cur_gross = ntl_a + ntl_b
                    max_leg_ntl = max(ntl_a, ntl_b)
                    gross_ceiling = (eff_gross_cap_frac * post_mtm_eq) if eff_gross_cap_frac > 0.0 else float("inf")
                    leg_ceiling = (eff_leg_cap_frac * post_mtm_eq) if eff_leg_cap_frac > 0.0 else float("inf")
                    hyst_mult = 1.0 + max(0.005, float(cfg.cap_trim_hysteresis_frac))
                    if (cur_gross > gross_ceiling * hyst_mult) or (max_leg_ntl > leg_ceiling * hyst_mult):
                        scale_factor = min(
                            (gross_ceiling / cur_gross) if (cur_gross > 0.0 and math.isfinite(gross_ceiling)) else 1.0,
                            (leg_ceiling / max_leg_ntl) if (max_leg_ntl > 0.0 and math.isfinite(leg_ceiling)) else 1.0,
                        )
                        if scale_factor < 0.01:
                            exit_reason = "cap_trim_full_close"
                        elif scale_factor < 1.0:
                            keep_frac = min(1.0, scale_factor)
                            trim_frac = 1.0 - keep_frac
                            trim_ntl_a = ntl_a * trim_frac
                            trim_ntl_b = ntl_b * trim_frac
                            trim_leg_ntl = 0.5 * (trim_ntl_a + trim_ntl_b)
                            severe_breach = (cur_gross > gross_ceiling * 1.05) or (max_leg_ntl > leg_ceiling * 1.05)
                            if (not severe_breach) and trim_leg_ntl < max(0.0, float(cfg.cap_trim_min_notional_usd)):
                                trim_leg_ntl = 0.0
                        if not exit_reason and scale_factor < 1.0 and trim_leg_ntl > 0.0:
                            if cfg.use_alo_maker and (has_live_marks or has_books):
                                if alo_exit_safe:
                                    trim_exit_cost = alo_exit_cost * trim_frac
                                    trim_exit_slippage = alo_exit_slippage_usd * trim_frac
                                    trim_mode = "ALO"
                                    trim_tif = "Alo"
                                else:
                                    trim_exit_cost = 2.0 * trim_leg_ntl * (cfg.one_way_cost_bps / 1e4)
                                    trim_exit_slippage = 0.0
                                    trim_mode = "ALO_PROTECTIVE_FALLBACK"
                                    trim_tif = "Alo"
                            else:
                                trim_exit_cost = 2.0 * trim_leg_ntl * (cfg.one_way_cost_bps / 1e4)
                                trim_exit_slippage = 0.0
                                trim_mode = "TAKER"
                                trim_tif = "Ioc"
                            tick_costs_usd += trim_exit_cost
                            tick_slippage_usd += trim_exit_slippage
                            realized_margin = as_float(pos.get("margin_locked_usd")) * trim_frac
                            free_cash = round(free_cash + realized_margin - trim_exit_cost, 4)
                            trim_gross = as_float(pos.get("cum_pair_pnl_usd")) * trim_frac
                            trim_fund = as_float(pos.get("cum_funding_usd")) * trim_frac
                            trim_entry_cost = as_float(pos.get("cum_cost_usd")) * trim_frac
                            trim_entry_slip = as_float(pos.get("cum_slippage_usd")) * trim_frac
                            pos["notional_a_usd"] = round(ntl_a * keep_frac, 4)
                            pos["notional_b_usd"] = round(ntl_b * keep_frac, 4)
                            pos["margin_locked_usd"] = round(as_float(pos.get("margin_locked_usd")) - realized_margin, 4)
                            pos["cum_pair_pnl_usd"] = round(as_float(pos.get("cum_pair_pnl_usd")) - trim_gross, 4)
                            pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd")) - trim_fund, 4)
                            pos["cum_price_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - pos["cum_funding_usd"], 4)
                            pos["cum_cost_usd"] = round(as_float(pos.get("cum_cost_usd")) - trim_entry_cost, 4)
                            pos["cum_slippage_usd"] = round(as_float(pos.get("cum_slippage_usd")) - trim_entry_slip, 4)
                            pos["net_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - pos["cum_cost_usd"], 4)
                            pos["partial_realized_gross_pnl_usd"] = round(
                                as_float(pos.get("partial_realized_gross_pnl_usd")) + trim_gross, 4
                            )
                            pos["partial_realized_funding_usd"] = round(
                                as_float(pos.get("partial_realized_funding_usd")) + trim_fund, 4
                            )
                            pos["partial_realized_cost_usd"] = round(
                                as_float(pos.get("partial_realized_cost_usd")) + trim_entry_cost + trim_exit_cost, 4
                            )
                            pos["vol_scale"] = round(as_float(pos.get("vol_scale"), 1.0) * keep_frac, 4)
                            new_gross = pos["notional_a_usd"] + pos["notional_b_usd"]
                            cap_lbl = (
                                f"${gross_ceiling:.0f}"
                                if math.isfinite(gross_ceiling)
                                else f"leg=${leg_ceiling:.0f}"
                            )
                            trade_rows.append(
                                {
                                    "tick_ms": ts_ms,
                                    "observed_at_utc": obs_utc,
                                    "action": "PARTIAL_CLOSE",
                                    "pair": pair_id,
                                    "notional_usd": round(trim_leg_ntl, 2),
                                    "cost_usd": round(trim_exit_cost, 4),
                                    "slippage_usd": round(trim_exit_slippage, 4),
                                    "round_trip_cost_usd": round(trim_entry_cost + trim_exit_cost, 4),
                                    "hours_held": round(as_float(pos.get("hours_held")), 2),
                                    "final_net_pnl_usd": round(trim_gross - trim_entry_cost - trim_exit_cost, 4),
                                    "funding_pnl_usd": round(trim_fund, 4),
                                    "mae_bps": pos.get("mae_bps"),
                                    "mfe_bps": pos.get("mfe_bps"),
                                    "paid_back": trim_gross >= (trim_entry_cost + trim_exit_cost),
                                    "execution_mode": trim_mode,
                                    "tif": trim_tif,
                                    "exit_limit_px_a": round(float(q_exit_a.limit_px), 6) if q_exit_a is not None else None,
                                    "exit_limit_px_b": round(float(q_exit_b.limit_px), 6) if q_exit_b is not None else None,
                                    "reason": f"cap_trim(gross=${cur_gross:.0f}->${new_gross:.0f},cap={cap_lbl})",
                                }
                            )
                            cap_trimmed_this_tick = True

                if (
                    not exit_reason
                    and not cap_trimmed_this_tick
                    and cfg.enable_mfe_partial_tp
                    and not bool(pos.get("partial_tp_taken", False))
                ):
                    mfe_val = opt_finite_float(pos.get("mfe_bps"))
                    entry_z_val = as_float(pos.get("entry_z"))
                    mfe_hit = cfg.mfe_partial_tp_bps > 0.0 and mfe_val is not None and mfe_val >= cfg.mfe_partial_tp_bps
                    min_retrace_pnl = (
                        max(float(cfg.mfe_partial_retrace_min_pnl_bps), float(cfg.mfe_breakeven_stop_bps) + 5.0)
                        if cfg.mfe_partial_retrace_min_pnl_bps > 0.0
                        else 0.0
                    )
                    z_retrace_hit = (
                        cfg.mfe_partial_retrace_frac > 0.0
                        and z is not None
                        and abs(entry_z_val) > 1e-6
                        and (float(z) * entry_z_val) > 0.0
                        and abs(float(z)) <= (1.0 - cfg.mfe_partial_retrace_frac) * abs(entry_z_val)
                        and net_pnl_bps >= min_retrace_pnl
                        and net_pnl_bps > 0.0
                    )
                    if (mfe_hit or z_retrace_hit) and not (cfg.use_alo_maker and not alo_exit_safe):
                        frac = max(0.1, min(0.9, float(cfg.mfe_partial_realize_frac)))
                        rem_frac = 1.0 - frac
                        partial_leg_ntl = leg_ntl * frac
                        partial_exit_cost = (
                            (alo_exit_cost * frac)
                            if cfg.use_alo_maker
                            else (2.0 * partial_leg_ntl * (cfg.one_way_cost_bps / 1e4))
                        )
                        partial_exit_slippage = (alo_exit_slippage_usd * frac) if cfg.use_alo_maker else 0.0
                        tick_costs_usd += partial_exit_cost
                        tick_slippage_usd += partial_exit_slippage
                        realized_margin = as_float(pos.get("margin_locked_usd")) * frac
                        free_cash = round(free_cash + realized_margin - partial_exit_cost, 4)
                        partial_gross = as_float(pos.get("cum_pair_pnl_usd")) * frac
                        partial_fund = as_float(pos.get("cum_funding_usd")) * frac
                        partial_entry_cost = as_float(pos.get("cum_cost_usd")) * frac
                        pos["notional_a_usd"] = round(ntl_a * rem_frac, 4)
                        pos["notional_b_usd"] = round(ntl_b * rem_frac, 4)
                        pos["margin_locked_usd"] = round(as_float(pos.get("margin_locked_usd")) - realized_margin, 4)
                        pos["cum_pair_pnl_usd"] = round(as_float(pos.get("cum_pair_pnl_usd")) - partial_gross, 4)
                        pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd")) - partial_fund, 4)
                        pos["cum_price_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - pos["cum_funding_usd"], 4)
                        pos["cum_cost_usd"] = round(as_float(pos.get("cum_cost_usd")) - partial_entry_cost, 4)
                        pos["net_pnl_usd"] = round(pos["cum_pair_pnl_usd"] - pos["cum_cost_usd"], 4)
                        pos["partial_realized_gross_pnl_usd"] = round(
                            as_float(pos.get("partial_realized_gross_pnl_usd")) + partial_gross, 4
                        )
                        pos["partial_realized_funding_usd"] = round(
                            as_float(pos.get("partial_realized_funding_usd")) + partial_fund, 4
                        )
                        pos["partial_realized_cost_usd"] = round(
                            as_float(pos.get("partial_realized_cost_usd")) + partial_entry_cost + partial_exit_cost, 4
                        )
                        pos["partial_tp_taken"] = True
                        init_trail_bps = float(cfg.mfe_breakeven_stop_bps)
                        if cfg.mfe_trailing_stop_vol_mult > 0.0 and mfe_val is not None:
                            init_trail_bps = round(
                                max(init_trail_bps, mfe_val - float(cfg.mfe_trailing_stop_vol_mult) * sigma_24h_bps_pos),
                                2,
                            )
                        pos["trailing_stop_bps"] = init_trail_bps
                        trade_rows.append(
                            {
                                "tick_ms": ts_ms,
                                "observed_at_utc": obs_utc,
                                "action": "PARTIAL_CLOSE",
                                "pair": pair_id,
                                "notional_usd": round(partial_leg_ntl, 2),
                                "cost_usd": round(partial_exit_cost, 4),
                                "slippage_usd": round(partial_exit_slippage, 4),
                                "round_trip_cost_usd": round(partial_entry_cost + partial_exit_cost, 4),
                                "hours_held": round(as_float(pos.get("hours_held")), 2),
                                "final_net_pnl_usd": round(partial_gross - partial_entry_cost - partial_exit_cost, 4),
                                "funding_pnl_usd": round(partial_fund, 4),
                                "mae_bps": pos.get("mae_bps"),
                                "mfe_bps": pos.get("mfe_bps"),
                                "paid_back": partial_gross >= (partial_entry_cost + partial_exit_cost),
                                "execution_mode": "ALO" if cfg.use_alo_maker else "TAKER",
                                "tif": "Alo" if cfg.use_alo_maker else "Ioc",
                                "exit_limit_px_a": round(float(q_exit_a.limit_px), 6) if q_exit_a is not None else None,
                                "exit_limit_px_b": round(float(q_exit_b.limit_px), 6) if q_exit_b is not None else None,
                                "reason": f"mfe_partial_tp(mfe={mfe_val or 0.0:+.1f}bps,z={float(z) if z is not None else 0.0:+.2f})",
                            }
                        )

                if exit_reason:
                    if cfg.use_alo_maker and (alo_exit_safe or is_voluntary_tp):
                        exit_cost = alo_exit_cost
                        exit_slippage_usd = alo_exit_slippage_usd
                        exit_mode = "ALO"
                        exit_tif = "Alo"
                    else:
                        exit_cost = 2.0 * leg_ntl * (cfg.one_way_cost_bps / 1e4)
                        exit_slippage_usd = 0.0
                        exit_mode = "ALO_PROTECTIVE_FALLBACK" if cfg.use_alo_maker else "TAKER"
                        exit_tif = "Alo" if cfg.use_alo_maker else "Ioc"
                    tick_costs_usd += exit_cost
                    tick_slippage_usd += exit_slippage_usd
                    released = as_float(pos.get("margin_locked_usd")) - exit_cost
                    free_cash = round(free_cash + released, 4)
                    tot_cost = as_float(pos.get("cum_cost_usd")) + exit_cost
                    gross_pnl = as_float(pos.get("cum_pair_pnl_usd"))
                    whole_cum_funding = round(
                        as_float(pos.get("cum_funding_usd")) + as_float(pos.get("partial_realized_funding_usd")),
                        4,
                    )
                    whole_gross_pnl = gross_pnl + as_float(pos.get("partial_realized_gross_pnl_usd"))
                    whole_tot_cost = tot_cost + as_float(pos.get("partial_realized_cost_usd"))
                    whole_net_pnl = round(whole_gross_pnl - whole_tot_cost, 4)
                    paid_back = whole_gross_pnl >= whole_tot_cost
                    state["closed_pairs_count"] = int(state.get("closed_pairs_count", 0)) + 1
                    if paid_back:
                        state["payback_achieved_count"] = int(state.get("payback_achieved_count", 0)) + 1
                    trade_rows.append(
                        {
                            "tick_ms": ts_ms,
                            "observed_at_utc": obs_utc,
                            "action": "CLOSE",
                            "pair": pair_id,
                            "notional_usd": round(leg_ntl, 2),
                            "cost_usd": round(exit_cost, 4),
                            "slippage_usd": round(exit_slippage_usd, 4),
                            "round_trip_cost_usd": round(tot_cost, 4),
                            "hours_held": round(as_float(pos.get("hours_held")), 2),
                            "final_net_pnl_usd": round(gross_pnl - tot_cost, 4),
                            "funding_pnl_usd": round(as_float(pos.get("cum_funding_usd")), 4),
                            "mae_bps": pos.get("mae_bps"),
                            "mfe_bps": pos.get("mfe_bps"),
                            "paid_back": paid_back,
                            "execution_mode": exit_mode,
                            "tif": exit_tif,
                            "exit_limit_px_a": round(float(q_exit_a.limit_px), 6) if q_exit_a is not None else None,
                            "exit_limit_px_b": round(float(q_exit_b.limit_px), 6) if q_exit_b is not None else None,
                            "reason": exit_reason,
                        }
                    )
                    finalize_closed_position_timeline(
                        state_dir,
                        strategy_id="stat_arb_paper",
                        pair=pair_id,
                        pos=pos,
                        ts_ms=ts_ms,
                        exit_reason=exit_reason or "mean_reverted",
                        spot_1h_apr=opt_finite_float(pos.get("live_funding_apr_pct")),
                        cum_funding_usd=whole_cum_funding,
                        cum_fees_usd=round(whole_tot_cost, 4),
                        net_pnl_usd=whole_net_pnl,
                    )
                    del positions[pair_id]
                    closed_this_tick.add(pair_id)
                    if (
                        exit_reason.startswith("stop_z")
                        or exit_reason.startswith("stop_loss_bps")
                        or exit_reason.startswith("cointegration_break")
                        or exit_reason.startswith("vol_jump_stop")
                        or exit_reason.startswith(("time_stop", "cross_margin_liquidation", "mfe_breakeven_stop"))
                        or (exit_reason == "max_hold" and whole_net_pnl < 0)
                    ) and cfg.stop_cooldown_hours > 0.0:
                        pair_cooldowns_ms[pair_id] = ts_ms + int(cfg.stop_cooldown_hours * 3_600_000)

            # Prune expired cooldowns
            pair_cooldowns_ms = {k: v for k, v in pair_cooldowns_ms.items() if v > ts_ms}

            # 4. New Entries on |z| >= entry_z (skipped on intrahour exit_only risk/TP ticks)
            cur_eq = free_cash + sum(as_float(p.get("margin_locked_usd")) for p in positions.values())
            min_free = cur_eq * cfg.min_cash_buffer_share
            blacklisted_set = {str(p).strip().upper() for p in cfg.blacklisted_pairs if str(p).strip()}
            valid_14d_vols = sorted(
                float(sig_row.get("spread_vol_14d") or sig_row.get("std_log_ratio") or 0.0)
                for sig_row in signals
                if sig_row.get("pair") not in retired_open_pair_ids
                and float(sig_row.get("spread_vol_14d") or sig_row.get("std_log_ratio") or 0.0) > 1e-8
            )
            median_uni_vol = (
                float(np.median(valid_14d_vols))
                if valid_14d_vols
                else float(cfg.target_spread_vol)
            )
            ranked = (
                []
                if exit_only
                else sorted(
                    (s for s in signals if s["zscore"] is not None and s["pair"] not in retired_open_pair_ids),
                    key=lambda r: -abs(float(r["zscore"])),
                )
            )
            eff_entry_z = float(cfg.entry_z)
            if cfg.enable_vol_adaptive_entry_z:
                lo_z = max(0.5, float(cfg.vol_adaptive_entry_z_min))
                hi_z = max(lo_z, float(cfg.vol_adaptive_entry_z_max))
                eff_entry_z = max(
                    lo_z,
                    min(hi_z, float(cfg.entry_z) * math.sqrt(max(0.25, float(btc_vol_regime)))),
                )
            for s in ranked:
                if len(positions) >= cfg.max_slots:
                    break
                pair_id = s["pair"]
                z = float(s["zscore"])
                if pair_id in positions or pair_id in closed_this_tick or abs(z) < eff_entry_z:
                    continue
                if pair_id.strip().upper() in blacklisted_set:
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=0.0, reason="blacklisted_pair", detail=pair_id)
                    continue
                if hl_q and (cfg.min_pair_oi_usd > 0.0 or cfg.max_pair_impact_spread_bps > 0.0):
                    qa_liq = hl_q.get(s["coin_a"])
                    qb_liq = hl_q.get(s["coin_b"])
                    if qa_liq is not None and qb_liq is not None:
                        min_oi = min(as_float(getattr(qa_liq, "oi_usd", 0.0)), as_float(getattr(qb_liq, "oi_usd", 0.0)))
                        sp_a = opt_finite_float(getattr(qa_liq, "spread_bps", None))
                        sp_b = opt_finite_float(getattr(qb_liq, "spread_bps", None))
                        max_sp = max(sp_a or 0.0, sp_b or 0.0) if (sp_a is not None or sp_b is not None) else 0.0
                        if cfg.min_pair_oi_usd > 0.0 and min_oi < cfg.min_pair_oi_usd:
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=pair_id,
                                venue="hyperliquid",
                                apr_pct=0.0,
                                reason="min_oi",
                                detail=f"min_oi=${min_oi/1e6:.2f}M<${cfg.min_pair_oi_usd/1e6:.2f}M",
                            )
                            continue
                        if cfg.max_pair_impact_spread_bps > 0.0 and max_sp > cfg.max_pair_impact_spread_bps:
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=pair_id,
                                venue="hyperliquid",
                                apr_pct=0.0,
                                reason="l2_slippage",
                                detail=f"impact_sp={max_sp:.1f}bps>{cfg.max_pair_impact_spread_bps:.1f}bps",
                            )
                            continue
                if cfg.respect_hip3_off_hours and (
                    (":" in s["coin_a"] and is_hip3_underlying_off_hours(s["coin_a"].split(":", 1)[-1], ts_ms))
                    or (":" in s["coin_b"] and is_hip3_underlying_off_hours(s["coin_b"].split(":", 1)[-1], ts_ms))
                ):
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hip3", apr_pct=0.0, reason="hip3_off_hours", detail="underlying_off_hours")
                    continue
                cand_cluster = str(s.get("cluster") or pair_cluster(s["coin_a"], s["coin_b"]))
                if cfg.max_pairs_per_cluster > 0:
                    open_in_cluster = sum(
                        1
                        for op in positions.values()
                        if isinstance(op, dict)
                        and str(op.get("cluster") or pair_cluster(str(op.get("coin_a") or ""), str(op.get("coin_b") or "")))
                        == cand_cluster
                    )
                    if open_in_cluster >= cfg.max_pairs_per_cluster:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=pair_id,
                            venue="hyperliquid",
                            apr_pct=0.0,
                            reason="slot_cap",
                            detail=f"cluster_cap({cand_cluster}:{open_in_cluster}/{cfg.max_pairs_per_cluster})",
                        )
                        continue
                if cfg.max_pairs_per_coin > 0:
                    ca_u = str(s["coin_a"]).upper()
                    cb_u = str(s["coin_b"]).upper()
                    ca_cnt = sum(
                        1
                        for op in positions.values()
                        if isinstance(op, dict)
                        and (str(op.get("coin_a") or "").upper() == ca_u or str(op.get("coin_b") or "").upper() == ca_u)
                    )
                    cb_cnt = sum(
                        1
                        for op in positions.values()
                        if isinstance(op, dict)
                        and (str(op.get("coin_a") or "").upper() == cb_u or str(op.get("coin_b") or "").upper() == cb_u)
                    )
                    if ca_cnt >= cfg.max_pairs_per_coin or cb_cnt >= cfg.max_pairs_per_coin:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=pair_id,
                            venue="hyperliquid",
                            apr_pct=0.0,
                            reason="slot_cap",
                            detail=f"coin_cap({ca_u}:{ca_cnt},{cb_u}:{cb_cnt}/{cfg.max_pairs_per_coin})",
                        )
                        continue
                if cfg.min_take_profit_roe_bps > 0.0:
                    est_conv_bps = max(0.0, (abs(z) - cfg.exit_z) * float(s.get("std_log_ratio") or 0.0) * 1e4)
                    if est_conv_bps < cfg.min_take_profit_roe_bps:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=pair_id,
                            venue="hyperliquid",
                            apr_pct=0.0,
                            reason="roe_hurdle",
                            detail=f"est_conv={est_conv_bps:.1f}bps<{cfg.min_take_profit_roe_bps:.1f}",
                        )
                        continue
                if ts_ms < int(pair_cooldowns_ms.get(pair_id, 0) or 0):
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=0.0, reason="cooldown", detail=f"z={z:+.2f}")
                    continue
                eff_max_entry_z = (
                    max(cfg.max_entry_z, cfg.hook_confirmed_max_entry_z)
                    if (cfg.require_z_hook_confirmation and cfg.max_entry_z > 0.0 and cfg.hook_confirmed_max_entry_z > cfg.max_entry_z)
                    else cfg.max_entry_z
                )
                if eff_max_entry_z > 0.0 and abs(z) >= eff_max_entry_z:
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=0.0, reason="spread_gate", detail=f"max_z={z:+.2f}")
                    continue
                hook_extended_entry = bool(
                    cfg.require_z_hook_confirmation
                    and cfg.max_entry_z > 0.0
                    and cfg.hook_confirmed_max_entry_z > cfg.max_entry_z
                    and abs(z) >= cfg.max_entry_z
                )
                if cfg.enable_vol_normalized_drift_filter and cfg.max_drift_divergence_z > 0.0:
                    dz_val = s.get("drift_divergence_z")
                    if dz_val is not None:
                        if float(dz_val) > cfg.max_drift_divergence_z:
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=pair_id,
                                venue="hyperliquid",
                                apr_pct=0.0,
                                reason="drift_divergence",
                                detail=f"drift_z={float(dz_val):.2f}>{cfg.max_drift_divergence_z:.2f}",
                            )
                            continue
                    elif cfg.max_drift_divergence_ann_pct > 0.0:
                        dd_ann = s.get("drift_divergence_ann_pct")
                        if dd_ann is not None and float(dd_ann) > cfg.max_drift_divergence_ann_pct:
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=pair_id,
                                venue="hyperliquid",
                                apr_pct=0.0,
                                reason="drift_divergence",
                                detail=f"drift_diff={float(dd_ann):.1f}%>{cfg.max_drift_divergence_ann_pct:.1f}%",
                            )
                            continue
                elif cfg.max_drift_divergence_ann_pct > 0.0:
                    dd_ann = s.get("drift_divergence_ann_pct")
                    if dd_ann is not None and float(dd_ann) > cfg.max_drift_divergence_ann_pct:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=pair_id,
                            venue="hyperliquid",
                            apr_pct=0.0,
                            reason="drift_divergence",
                            detail=f"drift_diff={float(dd_ann):.1f}%>{cfg.max_drift_divergence_ann_pct:.1f}%",
                        )
                        continue
                z_hook_partial_probe = False
                z_hook_probe_frac = 1.0
                if cfg.require_z_hook_confirmation:
                    prev_z_sig = opt_finite_float(s.get("prev_zscore"))
                    eff_probe_frac = max(0.0, min(0.90, float(cfg.partial_entry_on_unconfirmed_z_hook_fraction)))
                    eff_probe_min_z = max(float(eff_entry_z), float(cfg.partial_entry_min_abs_z))
                    can_partial_probe = (
                        eff_probe_frac > 0.0
                        and (not hook_extended_entry)
                        and abs(z) >= eff_probe_min_z
                    )
                    if prev_z_sig is None or (prev_z_sig * z) <= 0.0:
                        if can_partial_probe:
                            z_hook_partial_probe = True
                            z_hook_probe_frac = eff_probe_frac
                        else:
                            record_gate_rejection(
                                state,
                                ts_ms=ts_ms,
                                symbol=pair_id,
                                venue="hyperliquid",
                                apr_pct=0.0,
                                reason="z_hook_unconfirmed",
                                detail=f"z={z:+.2f},prev={prev_z_sig}",
                            )
                            continue
                    else:
                        z_accel = abs(z) - abs(prev_z_sig)
                        if z_accel > float(cfg.max_entry_z_accel) + 1e-9:
                            if can_partial_probe:
                                z_hook_partial_probe = True
                                z_hook_probe_frac = eff_probe_frac
                            else:
                                record_gate_rejection(
                                    state,
                                    ts_ms=ts_ms,
                                    symbol=pair_id,
                                    venue="hyperliquid",
                                    apr_pct=0.0,
                                    reason="z_hook_unconfirmed",
                                    detail=f"z={z:+.2f},prev={prev_z_sig:+.2f},d|z|={z_accel:+.2f}>{cfg.max_entry_z_accel:.2f}",
                                )
                                continue
                if cfg.enable_breakout_divergence_filter and cfg.max_leg_breakout_z > 0.0:
                    b_za = float(s.get("breakout_z_a") or 0.0)
                    b_zb = float(s.get("breakout_z_b") or 0.0)
                    # Block fading any leg experiencing an adverse directional momentum or
                    # liquidation breakout (without requiring the hedge leg to be completely flat).
                    adverse_leg_breakout = (
                        (z > 0.0 and (b_za >= cfg.max_leg_breakout_z or b_zb <= -cfg.max_leg_breakout_z))
                        or (z < 0.0 and (b_za <= -cfg.max_leg_breakout_z or b_zb >= cfg.max_leg_breakout_z))
                    )
                    if adverse_leg_breakout:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=pair_id,
                            venue="hyperliquid",
                            apr_pct=0.0,
                            reason="momentum_breakout",
                            detail=f"leg_z=({b_za:+.2f},{b_zb:+.2f})",
                        )
                        continue
                hl_val = s.get("half_life_hours")
                if cfg.max_half_life_hours > 0.0:
                    if hl_val is None or float(hl_val) > cfg.max_half_life_hours or float(hl_val) < cfg.min_half_life_hours:
                        hl_detail = "hl=N/A (non-stationary)" if hl_val is None else f"hl={float(hl_val):.2f}h"
                        record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=0.0, reason="persistence", detail=hl_detail)
                        continue
                adf_val = s.get("adf_tstat")
                hurst_v = s.get("hurst")
                hedge_beta = max(0.5, min(2.0, as_float(s.get("hedge_beta"), 1.0))) if cfg.use_beta_neutral_sizing else 1.0
                # z < -entry_z -> A cheap vs B -> Long A / Short B (+1); z > +entry_z -> Short A / Long B (-1)
                sign_a = 1.0 if z < 0.0 else -1.0
                # Compute scale-invariant net funding APR before stationarity/sizing/margin check so prob overlay can use it causally
                w_a_beta = (2.0 / (1.0 + hedge_beta)) if cfg.use_beta_neutral_sizing else 1.0
                w_b_beta = ((2.0 * hedge_beta) / (1.0 + hedge_beta)) if cfg.use_beta_neutral_sizing else 1.0
                rate_a_ent = float(rates_h.get(s["coin_a"], 0.0)) if rates_h else 0.0
                rate_b_ent = float(rates_h.get(s["coin_b"], 0.0)) if rates_h else 0.0
                net_rate_h = (-sign_a) * w_a_beta * rate_a_ent + sign_a * w_b_beta * rate_b_ent
                net_fund_apr_pct = net_rate_h * 8760.0 * 100.0
                entry_reversion_prob: float | None = None
                entry_conf_scale = 1.0
                if cfg.enable_stationarity_filter or cfg.enable_reversion_prob_model:
                    prev_z_m = opt_finite_float(s.get("prev_zscore"))
                    z_acc_m = max(-3.0, min(3.0, abs(z) - abs(prev_z_m))) if prev_z_m is not None else 0.0
                    bza_m = float(s.get("breakout_z_a") or 0.0)
                    bzb_m = float(s.get("breakout_z_b") or 0.0)
                    adv_brk_m = max(-4.0, min(6.0, max(bza_m, -bzb_m) if z > 0.0 else max(-bza_m, bzb_m)))
                    feat_dict = {
                        "z_score": min(5.0, abs(z)),
                        "ou_half_life": min(168.0, max(2.0, float(hl_val))) if hl_val is not None else 168.0,
                        "half_life_change_24h": float(s.get("half_life_change_24h", 0.5)),
                        "adf_tstat": max(-8.0, min(2.0, float(adf_val))) if adf_val is not None else 0.0,
                        "hurst": max(0.0, min(1.0, float(hurst_v))) if hurst_v is not None else 0.55,
                        "spread_vol_ratio": max(0.2, min(5.0, float(s.get("vol_jump_ratio") or 1.0))),
                        "net_funding_apr": max(-100.0, min(100.0, net_fund_apr_pct)),
                        "btc_vol_regime": max(0.25, min(4.0, float(s.get("btc_vol_regime") or 1.0))),
                        "leg_breakout_z": adv_brk_m,
                        "z_accel": z_acc_m,
                        "drift_z": max(0.0, min(6.0, float(s["drift_divergence_z"]))) if s.get("drift_divergence_z") is not None else 1.0,
                    }
                    entry_reversion_prob = DEFAULT_REVERSION_PROB_MODEL.predict_probability(feat_dict)
                if cfg.enable_stationarity_filter:
                    adf_ok = adf_val is not None and float(adf_val) <= float(cfg.max_adf_tstat)
                    prob_ok = (
                        entry_reversion_prob is not None
                        and float(entry_reversion_prob) >= float(cfg.stationarity_min_reversion_prob)
                    )
                    if not (adf_ok and prob_ok):
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=pair_id,
                            venue="hyperliquid",
                            apr_pct=net_fund_apr_pct,
                            reason="persistence",
                            detail=f"stationarity_fail(adf={adf_val},prob={entry_reversion_prob})",
                        )
                        continue
                if s["px_a"] <= 0.0 or s["px_b"] <= 0.0:
                    continue
                spread_vol = as_float(s.get("std_log_ratio"))
                est_rt_bps = 0.0
                exp_gross_bps = max(0.0, abs(z) - cfg.exit_z) * spread_vol * 1e4 if spread_vol > 1e-8 else 0.0
                if cfg.min_tp_cost_mult > 0.0 and spread_vol > 1e-8:
                    est_ow_a = (
                        _effective_leg_maker_fee_bps(s["coin_a"], cfg, maker_fee_bps_by_coin)
                        if cfg.use_alo_maker
                        else cfg.one_way_cost_bps
                    )
                    est_ow_b = (
                        _effective_leg_maker_fee_bps(s["coin_b"], cfg, maker_fee_bps_by_coin)
                        if cfg.use_alo_maker
                        else cfg.one_way_cost_bps
                    )
                    # 2 legs * (entry + exit) = 2 * (one_way_a + one_way_b) per 1-leg notional, matching exit est_rt_cost
                    est_rt_bps = 2.0 * (est_ow_a + est_ow_b)
                    if exp_gross_bps <= cfg.min_tp_cost_mult * est_rt_bps:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=pair_id,
                            venue="hyperliquid",
                            apr_pct=0.0,
                            reason="roe_hurdle",
                            detail="edge_below_2x_rt_cost",
                        )
                        continue
                base_slot_ntl = (
                    round(cur_eq * cfg.slot_equity_frac, 4)
                    if cfg.slot_equity_frac > 0.0
                    else cfg.slot_notional_usd
                )
                vol_for_sizing = (
                    as_float(s.get("spread_vol_14d"), spread_vol)
                    if cfg.enable_vol_parity_sizing
                    else spread_vol
                )
                fallback_vol_scale = compute_vol_scaled_slot_scale(
                    vol_for_sizing,
                    cfg,
                    median_universe_vol=median_uni_vol if cfg.enable_vol_parity_sizing else None,
                )
                # Fallback when 24h diff-vol is unavailable: ``spread_vol`` is ``std_log_ratio``
                # (168h level std), NOT 1h diff std, so never scale it by sqrt(24).
                eff_sigma_24h = as_float(s.get("sigma_spread_24h"), 0.0)
                if eff_sigma_24h <= 1e-8:
                    eff_sigma_24h = spread_vol
                eff_slot_ntl, vol_scale = compute_vol_parity_notional_usd(
                    eff_sigma_24h,
                    cfg,
                    base_slot_ntl=base_slot_ntl,
                    fallback_vol_scale=fallback_vol_scale,
                    equity_usd=cur_eq,
                )
                if hook_extended_entry:
                    eff_slot_ntl = round(eff_slot_ntl * max(0.1, min(1.0, float(cfg.hook_extended_slot_scale))), 4)
                if z_hook_partial_probe:
                    eff_slot_ntl = round(eff_slot_ntl * z_hook_probe_frac, 4)
                if rates_h and (
                    cfg.require_non_negative_funding
                    or cfg.max_funding_drag_share > 0.0
                    or cfg.max_adverse_funding_apr_pct > 0.0
                ):
                    if cfg.require_non_negative_funding and net_fund_apr_pct < 0.0:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=pair_id,
                            venue="hyperliquid",
                            apr_pct=net_fund_apr_pct,
                            reason="roe_hurdle",
                            detail=f"neg_fund_apr={net_fund_apr_pct:.1f}%",
                        )
                        continue
                    if cfg.max_adverse_funding_apr_pct > 0.0 and net_fund_apr_pct < -cfg.max_adverse_funding_apr_pct:
                        record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=net_fund_apr_pct, reason="roe_hurdle", detail=f"fund_apr={net_fund_apr_pct:.1f}%")
                        continue
                    if cfg.max_funding_drag_share > 0.0 and net_rate_h < 0.0:
                        est_conv_bps = max(20.0, (abs(z) - cfg.exit_z) * spread_vol * 1e4)
                        horizon_h = min(cfg.max_hold_hours, float(hl_val or 24.0))
                        if abs(net_rate_h) * horizon_h * 1e4 > cfg.max_funding_drag_share * est_conv_bps:
                            record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=net_fund_apr_pct, reason="roe_hurdle", detail="funding_drag_share")
                            continue
                if (
                    rates_h
                    and net_rate_h < 0.0
                    and cfg.min_tp_cost_mult > 0.0
                    and spread_vol > 1e-8
                    and est_rt_bps > 0.0
                ):
                    est_fund_drag_bps = abs(net_rate_h) * min(cfg.max_hold_hours, float(hl_val or 24.0)) * 1e4
                    if (exp_gross_bps - est_fund_drag_bps) <= cfg.min_tp_cost_mult * est_rt_bps:
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=pair_id,
                            venue="hyperliquid",
                            apr_pct=net_fund_apr_pct,
                            reason="roe_hurdle",
                            detail=f"net_edge_after_funding={exp_gross_bps - est_fund_drag_bps:.1f}bps<={cfg.min_tp_cost_mult:.1f}x_rt",
                        )
                        continue

                # Wave-2 Pure-NumPy MeanReversionProbabilityModel overlay gate + confidence-proportional sizer
                if cfg.enable_reversion_prob_model:
                    assert entry_reversion_prob is not None
                    if entry_reversion_prob < float(cfg.reversion_prob_min_threshold):
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=pair_id,
                            venue="hyperliquid",
                            apr_pct=net_fund_apr_pct,
                            reason="persistence",
                            detail=f"reversion_prob={entry_reversion_prob:.3f}<{cfg.reversion_prob_min_threshold:.3f}",
                        )
                        continue
                    entry_conf_scale = DEFAULT_REVERSION_PROB_MODEL.confidence_size_multiplier(
                        entry_reversion_prob,
                        q_lo=cfg.reversion_prob_min_threshold,
                        q_hi=cfg.reversion_prob_hi_threshold,
                        min_scale=cfg.reversion_prob_min_scale,
                        max_scale=cfg.reversion_prob_max_scale,
                    )
                    eff_slot_ntl = eff_slot_ntl * entry_conf_scale
                    if cfg.min_slot_notional_usd > 0.0 and not hook_extended_entry and not z_hook_partial_probe:
                        eff_slot_ntl = max(float(cfg.min_slot_notional_usd), eff_slot_ntl)

                if cfg.max_slot_notional_usd > 0.0:
                    eff_slot_ntl = min(float(cfg.max_slot_notional_usd), eff_slot_ntl)
                eff_gross_cap_frac = cfg.effective_max_pair_gross_equity_frac
                eff_leg_cap_frac = cfg.effective_max_leg_equity_share
                if eff_gross_cap_frac > 0.0 and cur_eq > 0.0:
                    eff_slot_ntl = min(eff_slot_ntl, 0.5 * eff_gross_cap_frac * cur_eq)
                if eff_leg_cap_frac > 0.0 and cur_eq > 0.0:
                    eff_slot_ntl = min(eff_slot_ntl, eff_leg_cap_frac * cur_eq)
                eff_slot_ntl = round(eff_slot_ntl, 4)

                notional_a = round((2.0 * eff_slot_ntl) / (1.0 + hedge_beta), 4) if cfg.use_beta_neutral_sizing else eff_slot_ntl
                notional_b = round(hedge_beta * notional_a, 4) if cfg.use_beta_neutral_sizing else eff_slot_ntl
                if cur_eq > 0.0:
                    cap_ratio = 1.0
                    cur_pair_gross = notional_a + notional_b
                    cur_max_leg = max(notional_a, notional_b)
                    if eff_gross_cap_frac > 0.0 and cur_pair_gross > eff_gross_cap_frac * cur_eq:
                        cap_ratio = min(cap_ratio, (eff_gross_cap_frac * cur_eq) / cur_pair_gross)
                    if eff_leg_cap_frac > 0.0 and cur_max_leg > eff_leg_cap_frac * cur_eq:
                        cap_ratio = min(cap_ratio, (eff_leg_cap_frac * cur_eq) / cur_max_leg)
                    if cap_ratio < 1.0:
                        notional_a = round(notional_a * cap_ratio, 4)
                        notional_b = round(notional_b * cap_ratio, 4)
                        eff_slot_ntl = round(0.5 * (notional_a + notional_b), 4)
                vol_scale = round((0.5 * (notional_a + notional_b)) / max(base_slot_ntl, 1.0), 4)
                pair_margin = (notional_a + notional_b) / max(cfg.per_leg_leverage, 1.0)
                if free_cash - pair_margin < min_free:
                    record_gate_rejection(state, ts_ms=ts_ms, symbol=pair_id, venue="hyperliquid", apr_pct=0.0, reason="margin_cap", detail="free_cash_low")
                    continue

                q_ent_a = q_ent_b = None
                eff_bps_a = eff_bps_b = cfg.one_way_cost_bps
                ent_slip_bps: list[float] = []
                if cfg.use_alo_maker:
                    ent_side_a = "buy" if sign_a > 0 else "sell"
                    ent_side_b = "sell" if sign_a > 0 else "buy"
                    q_ent_a, q_ent_b, eff_bps_a, eff_bps_b = _quote_alo_pair_legs(
                        s["coin_a"],
                        s["coin_b"],
                        ent_side_a,
                        ent_side_b,
                        notional_a,
                        notional_b,
                        marks=marks,
                        hl_quotes=hl_q,
                        l2_books=l2_books,
                        book_fetcher=book_fetcher,
                        http_client=http_client,
                        live_marks_provided=(live_marks is not None),
                        info_url=info_url,
                        cfg=cfg,
                        ts_ms=ts_ms,
                        reduce_only=False,
                        l2_cache=l2_cache,
                        maker_fee_bps_by_coin=maker_fee_bps_by_coin,
                        out_slippage_bps=ent_slip_bps,
                    )
                    if not (
                        q_ent_a.post_only_safe
                        and q_ent_b.post_only_safe
                        and q_ent_a.halt_reason is None
                        and q_ent_b.halt_reason is None
                    ):
                        record_gate_rejection(
                            state,
                            ts_ms=ts_ms,
                            symbol=pair_id,
                            venue="hyperliquid",
                            apr_pct=0.0,
                            reason="alo_post_only_unsafe",
                            detail=f"{q_ent_a.halt_reason or ''}/{q_ent_b.halt_reason or ''}".strip("/"),
                        )
                        continue

                net_by_coin: dict[str, float] = {}
                for op in positions.values():
                    oa = str(op.get("coin_a") or "")
                    ob = str(op.get("coin_b") or "")
                    osign = as_float(op.get("sign_a"), 1.0)
                    if oa:
                        net_by_coin[oa] = net_by_coin.get(oa, 0.0) + osign * abs(as_float(op.get("notional_a_usd")))
                    if ob:
                        net_by_coin[ob] = net_by_coin.get(ob, 0.0) - osign * abs(as_float(op.get("notional_b_usd")))
                offset_a = min(notional_a, max(0.0, -sign_a * net_by_coin.get(s["coin_a"], 0.0)))
                offset_b = min(notional_b, max(0.0, sign_a * net_by_coin.get(s["coin_b"], 0.0)))
                fee_savings = round(offset_a * (eff_bps_a / 1e4) + offset_b * (eff_bps_b / 1e4), 4)
                entry_cost = max(0.0, notional_a - offset_a) * (eff_bps_a / 1e4) + max(0.0, notional_b - offset_b) * (eff_bps_b / 1e4)
                entry_slippage_usd = (
                    max(0.0, notional_a - offset_a) * (ent_slip_bps[0] / 1e4)
                    + max(0.0, notional_b - offset_b) * (ent_slip_bps[1] / 1e4)
                    if (cfg.use_alo_maker and len(ent_slip_bps) == 2)
                    else 0.0
                )
                if fee_savings > 0.0:
                    state["cum_netted_fee_savings_usd"] = round(as_float(state.get("cum_netted_fee_savings_usd")) + fee_savings, 4)
                tick_costs_usd += entry_cost
                tick_slippage_usd += entry_slippage_usd
                free_cash = round(free_cash - pair_margin - entry_cost, 4)
                v_stats_ent = vol_stats_by_pair.get(pair_id) or {}
                positions[pair_id] = {
                    "pair": pair_id,
                    "coin_a": s["coin_a"],
                    "coin_b": s["coin_b"],
                    "cluster": cand_cluster,
                    "sign_a": sign_a,
                    "direction": f"Long {s['coin_a']} / Short {s['coin_b']}" if sign_a > 0 else f"Short {s['coin_a']} / Long {s['coin_b']}",
                    "notional_a_usd": notional_a,
                    "notional_b_usd": notional_b,
                    "vol_scale": vol_scale,
                    "entry_spread_vol": round(spread_vol, 6),
                    "entry_diff_vol": round(as_float(v_stats_ent.get("entry_diff_vol")), 6),
                    "entry_hedge_beta": round(hedge_beta, 4),
                    "entry_hurst": round(float(hurst_v), 4) if hurst_v is not None else None,
                    "entry_adf_tstat": round(float(adf_val), 4) if adf_val is not None else None,
                    "entry_half_life_hours": round(float(hl_val), 2) if hl_val is not None else None,
                    "execution_mode": "ALO" if cfg.use_alo_maker else "TAKER",
                    "tif": "Alo" if cfg.use_alo_maker else "Ioc",
                    "entry_limit_px_a": round(float(q_ent_a.limit_px), 6) if q_ent_a is not None else None,
                    "entry_limit_px_b": round(float(q_ent_b.limit_px), 6) if q_ent_b is not None else None,
                    "used_l2_fallback": bool(q_ent_a.used_l2_fallback or q_ent_b.used_l2_fallback) if (q_ent_a and q_ent_b) else False,
                    "margin_locked_usd": round(pair_margin, 4),
                    "entry_px_a": s["px_a"],
                    "entry_px_b": s["px_b"],
                    "last_px_a": s["px_a"],
                    "last_px_b": s["px_b"],
                    "entry_z": round(z, 3),
                    "entry_reversion_prob": entry_reversion_prob,
                    "entry_conf_scale": entry_conf_scale,
                    "effective_stop_z": (
                        max(cfg.stop_z, round(abs(z) + max(float(cfg.min_stop_z_distance), 0.85 if hook_extended_entry else 0.0), 3))
                        if (hook_extended_entry or float(cfg.min_stop_z_distance) > 0.0)
                        else cfg.stop_z
                    ),
                    "hook_extended_entry": hook_extended_entry,
                    "z_hook_partial_probe": z_hook_partial_probe,
                    "partial_probe_fraction": round(z_hook_probe_frac, 4) if z_hook_partial_probe else 1.0,
                    "cum_cost_usd": round(entry_cost, 4),
                    "cum_slippage_usd": round(entry_slippage_usd, 4),
                    "cum_funding_usd": 0.0,
                    "cum_pair_pnl_usd": 0.0,
                    "cum_price_pnl_usd": 0.0,
                    "net_pnl_usd": round(-entry_cost, 4),
                    "hours_held": 0.0,
                    "opened_ms": ts_ms,
                    "last_accrual_ms": ts_ms,
                    "opened_at_utc": obs_utc,
                }
                opened_this_tick.append(pair_id)
                trade_rows.append(
                    {
                        "tick_ms": ts_ms,
                        "observed_at_utc": obs_utc,
                        "action": "OPEN",
                        "pair": pair_id,
                        "notional_usd": round(eff_slot_ntl, 2),
                        "vol_scale": vol_scale,
                        "cost_usd": round(entry_cost, 4),
                        "slippage_usd": round(entry_slippage_usd, 4),
                        "netted_fee_savings_usd": fee_savings,
                        "final_net_pnl_usd": round(-entry_cost, 4),
                        "paid_back": False,
                        "execution_mode": "ALO" if cfg.use_alo_maker else "TAKER",
                        "tif": "Alo" if cfg.use_alo_maker else "Ioc",
                        "entry_limit_px_a": round(float(q_ent_a.limit_px), 6) if q_ent_a is not None else None,
                        "entry_limit_px_b": round(float(q_ent_b.limit_px), 6) if q_ent_b is not None else None,
                        "used_l2_fallback": bool(q_ent_a.used_l2_fallback or q_ent_b.used_l2_fallback) if (q_ent_a and q_ent_b) else False,
                        "reason": (
                            f"z={z:+.2f},z_hook_partial_probe({z_hook_probe_frac:.0%})"
                            if z_hook_partial_probe
                            else f"z={z:+.2f}"
                        ),
                    }
                )
    finally:
        if own_client and http_client is not None:
            http_client.close()

    locked_total = sum(as_float(p.get("margin_locked_usd")) for p in positions.values())
    if cfg.enable_treasury_auto_sweep:
        sig_triggered = bool(opened_this_tick and prev_swept > 0.0)
        if nav_guard_triggered:
            equity_usd = round(prev_equity, 2)
            sweep = compute_treasury_auto_sweep(
                equity_usd,
                locked_total,
                len(positions),
                margin_buffer_share=cfg.treasury_margin_buffer_share,
                prev_swept_treasury_usd=prev_swept,
                lending_apr_pct=eff_tier0_apr,
                dt_hours=0.0,
                accrue_yield=False,
                signal_triggered=False,
            )
        else:
            equity_with_yield = free_cash + locked_total
            equity_usd = round(equity_with_yield, 2)
            sweep = compute_treasury_auto_sweep(
                equity_with_yield,
                locked_total,
                len(positions),
                margin_buffer_share=cfg.treasury_margin_buffer_share,
                prev_swept_treasury_usd=prev_swept,
                lending_apr_pct=eff_tier0_apr,
                dt_hours=0.0,
                accrue_yield=False,
                signal_triggered=sig_triggered,
            )
        state["equity_usd"] = equity_usd
        apply_treasury_auto_sweep_to_state(state, sweep, tick_idle_yield_usd=tick_idle_yield)
        if not nav_guard_triggered and free_cash < 0.0:
            state["free_cash_usd"] = round(free_cash, 2)
        eff_reserve_apr = round(eff_tier0_apr, 4)
    else:
        equity_usd = round(free_cash + locked_total, 2)
        state["equity_usd"] = equity_usd
        state["free_cash_usd"] = round(free_cash, 2)
        state["swept_treasury_usd"] = 0.0
        state["swept_to_treasury_usd"] = 0.0
        state["pooled_treasury_usd"] = 0.0
        state["in_centralized_treasury"] = False
        state["capital_pullback_on_signal"] = False
        state["capital_pulled_back_usd"] = 0.0
        eff_reserve_apr = 0.0

    swept_now_usd = round(max(0.0, as_float(state.get("swept_treasury_usd"))), 2)
    idle_cash_now_usd = round(max(0.0, as_float(state.get("free_cash_usd"))), 2)
    cum_reserve_yield_now = round(as_float(state.get("cum_idle_yield_usd")), 4)
    blended_reserve_apr = round((swept_now_usd / max(equity_usd, 1.0)) * eff_reserve_apr, 2) if equity_usd > 0.0 else 0.0
    open_clusters_list = sorted(
        {
            str(p.get("cluster") or pair_cluster(str(p.get("coin_a") or ""), str(p.get("coin_b") or "")))
            for p in positions.values()
            if isinstance(p, dict)
        }
    )

    gross_ntl = sum(as_float(p.get("notional_a_usd")) + as_float(p.get("notional_b_usd")) for p in positions.values())
    net_ntl = sum(
        as_float(p.get("sign_a"), 1.0) * (as_float(p.get("notional_a_usd")) - as_float(p.get("notional_b_usd")))
        for p in positions.values()
        if isinstance(p, dict)
    )
    net_delta_pct = round(net_ntl / max(equity_usd, 1.0) * 100.0, 3)

    ex_ante_beta_btc = 0.0
    if positions and equity_usd > 0.0:
        btc_series = [float(x) for x in (closes_map.get("BTC") or []) if as_float(x) > 0.0]
        if len(btc_series) >= 20:
            coin_net_ntl: dict[str, float] = {}
            for p in positions.values():
                if not isinstance(p, dict):
                    continue
                ca = str(p.get("coin_a") or "")
                cb = str(p.get("coin_b") or "")
                sa_sgn = as_float(p.get("sign_a"), 1.0)
                if ca:
                    coin_net_ntl[ca] = coin_net_ntl.get(ca, 0.0) + sa_sgn * as_float(p.get("notional_a_usd"))
                if cb:
                    coin_net_ntl[cb] = coin_net_ntl.get(cb, 0.0) - sa_sgn * as_float(p.get("notional_b_usd"))
            for coin, c_ntl in coin_net_ntl.items():
                if abs(c_ntl) <= 1e-6:
                    continue
                if coin == "BTC":
                    beta_c = 1.0
                else:
                    c_series = [float(x) for x in (closes_map.get(coin) or []) if as_float(x) > 0.0]
                    n_c = min(len(c_series), len(btc_series), 168)
                    if n_c >= 20:
                        c_arr = np.asarray(c_series[-n_c:], dtype=float)
                        b_sub = np.asarray(btc_series[-n_c:], dtype=float)
                        c_rets = np.diff(np.log(c_arr))
                        b_rets = np.diff(np.log(b_sub))
                        var_b = float(np.var(b_rets, ddof=1)) if len(b_rets) >= 2 else 0.0
                        if var_b > 1e-12:
                            cov_cb = float(np.cov(c_rets, b_rets, ddof=1)[0, 1])
                            beta_c = cov_cb / var_b if math.isfinite(cov_cb) else 1.0
                        else:
                            beta_c = 1.0
                    else:
                        beta_c = 1.0
                ex_ante_beta_btc += (c_ntl / max(equity_usd, 1.0)) * beta_c
            ex_ante_beta_btc = round(ex_ante_beta_btc, 4)

    tick_price_pnl_usd = tick_mtm_usd - tick_funding_usd
    new_cum_pair_pnl = round(as_float(state.get("cum_pair_pnl_usd")) + tick_mtm_usd, 4)
    new_cum_funding = round(as_float(state.get("cum_funding_usd")) + tick_funding_usd, 4)
    new_cum_price_pnl = round(new_cum_pair_pnl - new_cum_funding, 4)
    new_cum_costs = round(as_float(state.get("cum_costs_usd")) + tick_costs_usd, 4)
    new_last_tick_ms = prev_ms if (nav_guard_triggered or exit_only) else ts_ms
    new_last_risk_check_ms = (prev_risk_ms if nav_guard_triggered else ts_ms) if exit_only else prev_risk_ms
    start_cap_s = max(as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd), 1.0)
    gross_lev_now = round(gross_ntl / max(equity_usd, 1.0), 3)
    state.update(
        {
            "positions": positions,
            "pair_cooldowns_ms": pair_cooldowns_ms,
            "margin_locked_usd": round(locked_total, 2),
            "idle_cash_usd": idle_cash_now_usd,
            "tier0_reserve_usd": swept_now_usd,
            "unallocated_cash_usd": round(idle_cash_now_usd + swept_now_usd, 2),
            "reserve_apr_pct": eff_reserve_apr,
            "reserve_yield_usd": cum_reserve_yield_now,
            "idle_cash_yield_usd": cum_reserve_yield_now,
            "tick_reserve_yield_usd": round(tick_idle_yield, 6),
            "blended_portfolio_apr_pct": blended_reserve_apr,
            "cum_pair_pnl_usd": new_cum_pair_pnl,
            "cum_price_pnl_usd": new_cum_price_pnl,
            "cum_funding_usd": new_cum_funding,
            "cum_costs_usd": new_cum_costs,
            "cum_slippage_usd": round(as_float(state.get("cum_slippage_usd")) + tick_slippage_usd, 4),
            "net_delta_pct": net_delta_pct,
            "ex_ante_beta_btc": ex_ante_beta_btc,
            "last_tick_ms": new_last_tick_ms,
            "last_risk_check_ms": new_last_risk_check_ms,
            "last_idle_accrual_ms": prev_idle_ms if nav_guard_triggered else max(prev_idle_ms, ts_ms),
            "observed_at_utc": obs_utc,
            "nav_guard_pending_ms": nav_guard_pending if nav_guard_triggered else None,
            "nav_guard_pending_ret_pct": nav_guard_pending_ret if nav_guard_triggered else None,
            "last_clamped_ms": ts_ms if nav_guard_triggered else 0,
            "summary": {
                "strategy_id": "stat_arb_paper",
                "equity_usd": equity_usd,
                "starting_capital_usd": round(start_cap_s, 2),
                "return_pct": round((equity_usd / start_cap_s - 1.0) * 100.0, 4),
                "share_price": round(equity_usd / start_cap_s, 6),
                "open_pairs": len(positions),
                "gross_leverage": gross_lev_now,
                "net_delta_pct": net_delta_pct,
                "ex_ante_beta_btc": ex_ante_beta_btc,
                "cum_pair_pnl_usd": new_cum_pair_pnl,
                "cum_price_pnl_usd": new_cum_price_pnl,
                "cum_funding_usd": new_cum_funding,
                "cum_costs_usd": new_cum_costs,
                "reserve_yield_usd": cum_reserve_yield_now,
                "last_tick_ms": new_last_tick_ms,
                "last_risk_check_ms": new_last_risk_check_ms,
                "observed_at_utc": obs_utc,
                "exit_only": bool(exit_only),
            },
            "risk_telemetry": {
                "gross_leverage": gross_lev_now,
                "open_pairs": len(positions),
                "max_open_pairs": cfg.max_slots,
                "open_clusters": open_clusters_list,
                "idle_cash_usd": idle_cash_now_usd,
                "swept_treasury_usd": swept_now_usd,
                "reserve_apr_pct": eff_reserve_apr,
                "reserve_yield_usd": cum_reserve_yield_now,
                "net_delta_pct": net_delta_pct,
                "ex_ante_beta_btc": ex_ante_beta_btc,
                "nav_guard_triggered": nav_guard_triggered,
                "nav_guard_reason": nav_guard_reason,
            },
        }
    )

    equity_changed = abs(equity_usd - prev_equity) >= 0.01
    tick_rows_out: list[dict[str, Any]] = []
    if (not exit_only) or bool(trade_rows) or (equity_changed and not nav_guard_triggered):
        tick_rows_out.append(
            {
                "tick_ms": ts_ms,
                "observed_at_utc": obs_utc,
                "equity_usd": equity_usd,
                "free_cash_usd": as_float(state.get("free_cash_usd"), 0.0),
                "swept_treasury_usd": as_float(state.get("swept_treasury_usd"), 0.0),
                "tick_idle_yield_usd": round(tick_idle_yield, 6),
                "open_pairs": len(positions),
                "tick_mtm_usd": round(tick_mtm_usd, 4),
                "tick_price_pnl_usd": round(tick_price_pnl_usd, 4),
                "tick_funding_usd": round(tick_funding_usd, 4),
                "tick_costs_usd": round(tick_costs_usd, 4),
                "exit_only": bool(exit_only),
                "nav_guard_triggered": nav_guard_triggered,
            }
        )
    from hl_quant.hl_telemetry_diagnostics import stamp_strategy_tick_artifacts

    stamp_strategy_tick_artifacts(state, trade_rows, cfg=cfg, ts_ms=ts_ms, tick_rows=tick_rows_out)
    if tick_rows_out:
        _append_parquet(ticks_path, tick_rows_out)
    if trade_rows:
        _append_parquet(trades_path, trade_rows)
    if (not exit_only) or (not snap_path.is_file()):
        write_json_atomic(snap_path, {"observed_at_ms": ts_ms, "observed_at_utc": obs_utc, "signals": signals})
    write_json_atomic(state_path, state)
    return {"status": "ok", "state": state, "trades_this_tick": trade_rows, "signals": signals, "exit_only": bool(exit_only)}
