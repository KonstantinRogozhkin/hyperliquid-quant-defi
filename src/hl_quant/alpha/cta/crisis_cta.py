"""Pure-math Crisis-Alpha CTA signal & portfolio weighting engine.

Extracted from :mod:`hl_quant.hl_autopilot` as Strangler-Fig Iteration 1.
Strictly pure math (stdlib + NumPy + :mod:`hl_quant.domain.instruments`) with zero
network, storage, execution, API, or scheduler dependencies:

- Multi-horizon causal TSMOM (:func:`compute_tsmom_signal_with_zscore`,
  :func:`compute_tsmom_signal`) and causal Donchian breakout
  (:func:`compute_donchian_signal`);
- BTC DVOL / EMA regime gate (:func:`is_cta_regime_active`);
- Volatility-targeted low-turnover Crisis-CTA weights (:func:`compute_crisis_cta_weights`)
  including causal funding carry tilt, Citadel-style ``-3.0σ`` crowded-short squeeze
  haircut applied **after** per-asset weight clamping, oversold/rebound/trailing/Chandelier
  stops, Crypto vs. HIP-3 Growth Macro bucket split, and shrunk-covariance vol targeting.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Protocol

import numpy as np

from hl_quant.common.num import as_float
from hl_quant.domain.instruments import (
    KNOWN_HIP3_STANDARD_FEE_MARKETS,
    canonicalize_coin,
)

__all__ = [
    "CTA_UNIVERSE",
    "CTA_UNIVERSE_V2",
    "CTA_HIP3_GROWTH_MACRO_UNIVERSE",
    "CTA_UNIVERSE_V3",
    "CTA_HIP3_STANDARD_FEE_COINS",
    "CTA_ALT_COINS",
    "CrisisCtaConfig",
    "CrisisCtaRegimeConfigLike",
    "CrisisCtaConfigLike",
    "compute_tsmom_signal_with_zscore",
    "compute_tsmom_signal",
    "compute_donchian_signal",
    "_compute_donchian_signal",
    "is_cta_regime_active",
    "_is_cta_regime_active",
    "compute_crisis_cta_weights",
]

# --------------------------------------------------------------------------- CTA Universes

CTA_UNIVERSE: tuple[str, ...] = ("BTC", "ETH", "SOL", "HYPE", "PAXG")

CTA_UNIVERSE_V2: tuple[str, ...] = (
    "BTC",
    "ETH",
    "SOL",
    "HYPE",
    "PAXG",
    "DOGE",
    "LINK",
    "AAVE",
    "SUI",
    "AVAX",
    "TAO",
    "BNB",
    "XRP",
)

# 100% HIP-3 Growth Mode (0.30/0.90 bps) TradFi Macro commodities, FX & equity indices
# (excludes standard-fee xyz:GOLD since PAXG covers Gold, and excludes single-name tech equities).
CTA_HIP3_GROWTH_MACRO_UNIVERSE: tuple[str, ...] = (
    "xyz:SILVER",
    "xyz:CL",
    "xyz:BRENTOIL",
    "xyz:PLATINUM",
    "xyz:COPPER",
    "xyz:EUR",
    "xyz:JPY",
    "xyz:SP500",
    "xyz:XYZ100",
)

CTA_UNIVERSE_V3: tuple[str, ...] = CTA_UNIVERSE_V2 + CTA_HIP3_GROWTH_MACRO_UNIVERSE

CTA_HIP3_STANDARD_FEE_COINS: frozenset[str] = frozenset(
    canonicalize_coin(sym) for sym in KNOWN_HIP3_STANDARD_FEE_MARKETS
)

CTA_ALT_COINS: frozenset[str] = frozenset({"DOGE", "LINK", "AAVE", "SUI", "AVAX", "TAO", "BNB", "XRP"})


# --------------------------------------------------------------------------- Config Contracts


class CrisisCtaRegimeConfigLike(Protocol):
    """Structural config protocol for :func:`is_cta_regime_active`."""

    @property
    def enable_cta_regime_gate(self) -> bool: ...

    @property
    def cta_regime_min_btc_dvol(self) -> float: ...

    @property
    def cta_regime_ema_days(self) -> int: ...



class CrisisCtaConfigLike(Protocol):
    """Structural config protocol satisfied by both :class:`CrisisCtaConfig` and ``AutopilotConfig``."""

    @property
    def cta_target_ann_vol(self) -> float: ...

    @property
    def cta_max_leverage(self) -> float: ...

    @property
    def cta_max_asset_weight(self) -> float: ...

    @property
    def cta_weight_deadband(self) -> float: ...

    @property
    def cta_min_open_weight(self) -> float: ...

    @property
    def enable_cta_squeeze_guard(self) -> bool: ...

    @property
    def cta_squeeze_z_threshold(self) -> float: ...

    @property
    def cta_squeeze_funding_apr_threshold(self) -> float: ...

    @property
    def cta_squeeze_short_haircut(self) -> float: ...

    @property
    def cta_oversold_30d_ret_threshold(self) -> float: ...

    @property
    def cta_oversold_short_scale(self) -> float: ...

    @property
    def cta_rebound_vol_mult(self) -> float: ...

    @property
    def cta_short_min_ann_vol(self) -> float: ...

    @property
    def cta_short_confirm_z(self) -> float: ...

    @property
    def cta_short_trailing_stop_pct(self) -> float: ...

    @property
    def cta_tsmom_horizons(self) -> tuple[int, ...]: ...

    @property
    def cta_hip3_tsmom_horizons(self) -> tuple[int, ...]: ...

    @property
    def cta_hip3_macro_bucket_share(self) -> float: ...

    @property
    def cta_bucket_split_mode(self) -> str: ...

    @property
    def enable_cta_funding_carry_tilt(self) -> bool: ...

    @property
    def cta_carry_tilt_mode(self) -> str: ...

    @property
    def enable_cta_cov_vol_target(self) -> bool: ...

    @property
    def enable_cta_donchian_blend(self) -> bool: ...

    @property
    def cta_donchian_entry_days(self) -> int: ...

    @property
    def cta_donchian_exit_days(self) -> int: ...

    @property
    def cta_chandelier_atr_mult(self) -> float: ...

    @property
    def cta_low_vol_short_exempt_coins(self) -> tuple[str, ...]: ...

    @property
    def cta_disable_alt_longs(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class CrisisCtaConfig:
    """Standalone configuration mirroring all Crisis-CTA fields of ``AutopilotConfig``."""

    cta_target_ann_vol: float = 0.15
    cta_max_leverage: float = 1.5
    cta_max_asset_weight: float = 0.45
    cta_weight_deadband: float = 0.04
    cta_min_open_weight: float = 0.02
    enable_cta_squeeze_guard: bool = True
    cta_squeeze_z_threshold: float = -3.0
    cta_squeeze_funding_apr_threshold: float = -25.0
    cta_squeeze_short_haircut: float = 0.50
    cta_oversold_30d_ret_threshold: float = -0.20
    cta_oversold_short_scale: float = 0.50
    cta_rebound_vol_mult: float = 1.5
    cta_short_min_ann_vol: float = 0.0
    cta_short_confirm_z: float = 0.0
    cta_short_trailing_stop_pct: float = 0.0
    cta_tsmom_horizons: tuple[int, ...] = (10, 20, 40)
    cta_hip3_tsmom_horizons: tuple[int, ...] = (10, 20, 40, 60)
    cta_hip3_macro_bucket_share: float = 0.0
    cta_bucket_split_mode: str = "notional"
    enable_cta_funding_carry_tilt: bool = False
    cta_carry_tilt_mode: str = "asymmetric"
    enable_cta_cov_vol_target: bool = False
    enable_cta_donchian_blend: bool = False
    cta_donchian_entry_days: int = 7
    cta_donchian_exit_days: int = 3
    cta_chandelier_atr_mult: float = 0.0
    cta_low_vol_short_exempt_coins: tuple[str, ...] = ("PAXG",)
    enable_cta_regime_gate: bool = False
    cta_regime_min_btc_dvol: float = 75.0
    cta_regime_ema_days: int = 20
    cta_disable_alt_longs: bool = False


_DEFAULT_CTA_CONFIG = CrisisCtaConfig()


# --------------------------------------------------------------------------- Pure Signals & Regime Gate


def compute_tsmom_signal_with_zscore(
    closes: list[float],
    *,
    horizons: tuple[int, ...] = (10, 20, 40),
) -> tuple[float, float, float]:
    """Return ``(signal_in_minus1_plus1, ann_realized_vol, mean_zscore)`` from causal multi-horizon TSMOM."""
    arr = np.asarray([c for c in closes if math.isfinite(c) and c > 0], dtype=float)
    if len(arr) < 12:
        return 0.0, 0.50, 0.0
    rets = np.diff(np.log(arr))
    vol_win = min(20, len(rets))
    daily_vol = float(np.std(rets[-vol_win:], ddof=1)) if vol_win >= 2 else 0.03
    daily_vol = max(daily_vol, 0.005)
    ann_vol = daily_vol * math.sqrt(365.0)

    eff_horizons = [int(h) for h in (horizons or (10, 20, 40)) if int(h) >= 2 and len(arr) > int(h)]
    scores: list[float] = []
    z_vals: list[float] = []
    for h in eff_horizons:
        log_r = math.log(arr[-1] / arr[-1 - h])
        # Risk-adjusted momentum z-score mapped smoothly via tanh to [-1, +1]
        z = log_r / (daily_vol * math.sqrt(float(h)))
        z_vals.append(z)
        scores.append(math.tanh(0.8 * z))
    sig = float(np.mean(scores)) if scores else 0.0
    mean_z = float(np.mean(z_vals)) if z_vals else 0.0
    return round(sig, 4), round(ann_vol, 4), round(mean_z, 4)


def compute_tsmom_signal(closes: list[float]) -> tuple[float, float]:
    """Return ``(signal_in_minus1_plus1, ann_realized_vol)`` from causal 10d/20d/40d TSMOM."""
    sig, ann_vol, _ = compute_tsmom_signal_with_zscore(closes)
    return sig, ann_vol


def _compute_donchian_signal(
    arr: np.ndarray,
    *,
    prev_weight: float = 0.0,
    entry_days: int = 7,
    exit_days: int = 3,
) -> float:
    """Strictly causal Donchian channel breakout signal in ``[-1.0, +1.0]`` on completed daily closes."""
    e_d = max(2, int(entry_days))
    x_d = max(1, min(e_d, int(exit_days)))
    if len(arr) <= e_d + 1:
        return 0.0
    cur = float(arr[-1])
    entry_hi = float(np.max(arr[-(e_d + 1) : -1]))
    entry_lo = float(np.min(arr[-(e_d + 1) : -1]))
    exit_hi = float(np.max(arr[-(x_d + 1) : -1]))
    exit_lo = float(np.min(arr[-(x_d + 1) : -1]))
    if cur >= entry_hi and entry_hi > 0.0:
        return 1.0
    if cur <= entry_lo and entry_lo > 0.0:
        return -1.0
    if prev_weight > 1e-9 and cur > exit_lo:
        return 0.75
    if prev_weight < -1e-9 and cur < exit_hi:
        return -0.75
    return 0.0


compute_donchian_signal = _compute_donchian_signal


def _is_cta_regime_active(
    daily_closes: dict[str, list[float]] | None,
    *,
    cfg: CrisisCtaRegimeConfigLike = _DEFAULT_CTA_CONFIG,
    btc_dvol: float | None = None,
) -> bool:
    """Return True when CTA regime gate is disabled OR BTC DVOL > threshold OR BTC close < EMA."""
    if not cfg.enable_cta_regime_gate:
        return True
    if btc_dvol is not None and math.isfinite(float(btc_dvol)) and float(btc_dvol) > cfg.cta_regime_min_btc_dvol:
        return True
    btc_closes = (daily_closes or {}).get("BTC") or []
    arr = [float(x) for x in btc_closes if math.isfinite(as_float(x, float("nan"))) and float(x) > 0.0]
    span = max(2, int(cfg.cta_regime_ema_days))
    if len(arr) >= span:
        alpha = 2.0 / (span + 1.0)
        ema = sum(arr[:span]) / float(span)
        for px in arr[span:]:
            ema = alpha * px + (1.0 - alpha) * ema
        if arr[-1] < ema:
            return True
    return False


is_cta_regime_active = _is_cta_regime_active


# --------------------------------------------------------------------------- Crisis-CTA Weight Engine


def compute_crisis_cta_weights(
    daily_closes: dict[str, list[float]],
    *,
    prev_weights: dict[str, float] | None = None,
    cfg: CrisisCtaConfigLike = _DEFAULT_CTA_CONFIG,
    funding_apr_by_coin: dict[str, float] | None = None,
    live_marks: dict[str, float] | None = None,
    short_troughs: dict[str, float] | None = None,
    long_peaks: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute volatility-targeted low-turnover TSMOM (+ optional Donchian & Cov-VT) CTA weights."""
    prev = (
        {str(k): as_float(v, 0.0) for k, v in prev_weights.items()}
        if isinstance(prev_weights, dict)
        else {}
    )
    fund_map = dict(funding_apr_by_coin) if isinstance(funding_apr_by_coin, dict) else {}
    marks_map = dict(live_marks) if isinstance(live_marks, dict) else {}
    troughs_in = dict(short_troughs) if isinstance(short_troughs, dict) else {}
    peaks_in = dict(long_peaks) if isinstance(long_peaks, dict) else {}
    low_vol_exempt = {str(c).strip().upper() for c in cfg.cta_low_vol_short_exempt_coins if str(c).strip()}
    raw_weights: dict[str, float] = {}
    ann_vols: dict[str, float] = {}
    asset_details: dict[str, dict[str, Any]] = {}
    cur_px_map: dict[str, float] = {}
    daily_rets_by_coin: dict[str, np.ndarray] = {}
    n_valid = 0

    squeeze_coins: set[str] = set()
    oversold_coins: set[str] = set()
    rebound_coins: set[str] = set()
    trailing_stop_coins: set[str] = set()
    chandelier_stop_coins: set[str] = set()
    for coin, closes in sorted(daily_closes.items()):
        if not closes:
            continue
        arr = np.asarray([c for c in closes if math.isfinite(c) and c > 0], dtype=float)
        if len(arr) == 0:
            continue
        if len(arr) >= 2:
            daily_rets_by_coin[coin] = np.diff(np.log(arr))
        coin_horizons = (
            cfg.cta_hip3_tsmom_horizons
            if (":" in coin and cfg.cta_hip3_tsmom_horizons)
            else cfg.cta_tsmom_horizons
        )
        tsmom_sig, ann_vol, mean_z = compute_tsmom_signal_with_zscore(closes, horizons=coin_horizons)
        ann_vols[coin] = max(float(ann_vol), 0.05)
        prev_w_c = as_float(prev.get(coin), 0.0)
        donch_sig = (
            _compute_donchian_signal(
                arr,
                prev_weight=prev_w_c,
                entry_days=cfg.cta_donchian_entry_days,
                exit_days=cfg.cta_donchian_exit_days,
            )
            if cfg.enable_cta_donchian_blend
            else 0.0
        )
        sig = round(0.5 * tsmom_sig + 0.5 * donch_sig, 4) if cfg.enable_cta_donchian_blend else tsmom_sig
        daily_vol = max(ann_vol / math.sqrt(365.0), 0.005)
        live_px = as_float(marks_map.get(coin))
        cur_px = live_px if live_px > 0.0 else float(arr[-1])
        cur_px_map[coin] = cur_px
        ret_30d = ((float(arr[-1]) / float(arr[-31])) - 1.0) if len(arr) > 30 else 0.0
        ret_3d = math.log(cur_px / float(arr[-4])) if len(arr) > 3 else 0.0
        # Causal 14d ATR% proxy from completed daily closes for symmetric Chandelier trailing stops
        if len(arr) >= 3:
            abs_day_moves = np.abs(np.diff(arr[-min(len(arr), 15) :]) / np.maximum(arr[-min(len(arr), 15) : -1], 1e-12))
            atr_pct = max(daily_vol * 1.25, float(np.mean(abs_day_moves)) * 1.35)
        else:
            atr_pct = daily_vol * 1.25
        # Per-asset risk-parity contribution scaled toward cta_target_ann_vol
        raw_w = sig * (cfg.cta_target_ann_vol / max(ann_vol, 0.08))
        base_coin = coin.split(":", 1)[-1].upper()
        is_low_vol_exempt = (base_coin in low_vol_exempt) or (":" in coin)
        short_unconfirmed = False
        if raw_w < 0.0:
            if cfg.cta_short_min_ann_vol > 0.0 and (not is_low_vol_exempt) and ann_vol < cfg.cta_short_min_ann_vol:
                short_unconfirmed = True
            if cfg.cta_short_confirm_z != 0.0 and mean_z > cfg.cta_short_confirm_z:
                short_unconfirmed = True
            if short_unconfirmed:
                raw_w = 0.0
        if ":" in coin:
            dex_pref = coin.split(":", 1)[0].lower()
            f_apr_raw = fund_map.get(coin, fund_map.get(f"{dex_pref}:{base_coin}"))
        else:
            f_apr_raw = fund_map.get(coin, fund_map.get(base_coin))
        f_apr_val = as_float(f_apr_raw, float("nan"))
        carry_tilt_mult = 1.0
        if cfg.enable_cta_funding_carry_tilt and f_apr_raw is not None and math.isfinite(f_apr_val):
            if raw_w < 0.0 and f_apr_val > 15.0:
                carry_tilt_mult = 1.25
                raw_w *= carry_tilt_mult
            elif raw_w > 0.0 and f_apr_val > 40.0:
                carry_tilt_mult = 0.50
                raw_w *= carry_tilt_mult
            elif str(cfg.cta_carry_tilt_mode or "").strip().lower() == "symmetric":
                if raw_w > 0.0 and f_apr_val < -15.0:
                    carry_tilt_mult = 1.25
                    raw_w *= carry_tilt_mult
                elif raw_w < 0.0 and f_apr_val < -30.0:
                    carry_tilt_mult = 0.60
                    raw_w *= carry_tilt_mult
        squeeze_active = bool(
            cfg.enable_cta_squeeze_guard
            and raw_w < 0.0
            and mean_z <= cfg.cta_squeeze_z_threshold
            and f_apr_raw is not None
            and math.isfinite(f_apr_val)
            and f_apr_val <= cfg.cta_squeeze_funding_apr_threshold
        )
        oversold_active = bool(raw_w < 0.0 and len(arr) > 30 and ret_30d < cfg.cta_oversold_30d_ret_threshold)
        rebound_active = bool(
            raw_w < 0.0
            and len(arr) > 3
            and ret_3d > cfg.cta_rebound_vol_mult * daily_vol * math.sqrt(3.0)
        )
        prev_trough = as_float(troughs_in.get(coin))
        trough_px = min(prev_trough, cur_px) if prev_trough > 0.0 else cur_px
        prev_peak = as_float(peaks_in.get(coin))
        peak_px = max(prev_peak, cur_px) if prev_peak > 0.0 else cur_px
        trailing_stop_active = bool(
            prev_w_c < -1e-9
            and cfg.cta_short_trailing_stop_pct > 0.0
            and trough_px > 0.0
            and ((cur_px / trough_px) - 1.0) * 100.0 >= cfg.cta_short_trailing_stop_pct
        )
        chandelier_stop_active = False
        if cfg.cta_chandelier_atr_mult > 0.0 and atr_pct > 0.0:
            if prev_w_c < -1e-9 and trough_px > 0.0 and ((cur_px / trough_px) - 1.0) >= cfg.cta_chandelier_atr_mult * atr_pct:
                chandelier_stop_active = True
            elif prev_w_c > 1e-9 and peak_px > 0.0 and (1.0 - (cur_px / peak_px)) >= cfg.cta_chandelier_atr_mult * atr_pct:
                chandelier_stop_active = True
        if squeeze_active:
            squeeze_coins.add(coin)
        if oversold_active:
            oversold_coins.add(coin)
        if rebound_active:
            rebound_coins.add(coin)
        if trailing_stop_active:
            trailing_stop_coins.add(coin)
        if chandelier_stop_active:
            chandelier_stop_coins.add(coin)
        raw_weights[coin] = raw_w
        asset_details[coin] = {
            "coin": coin,
            "last_close": round(float(arr[-1]), 6),
            "tsmom_signal": tsmom_sig,
            "donchian_signal": donch_sig,
            "blended_signal": sig,
            "tsmom_zscore": mean_z,
            "ann_vol_pct": round(ann_vol * 100.0, 2),
            "atr_pct": round(atr_pct * 100.0, 3),
            "short_unconfirmed": short_unconfirmed,
            "squeeze_guard_active": squeeze_active,
            "oversold_guard_active": oversold_active,
            "rebound_guard_active": rebound_active,
            "trailing_stop_guard_active": trailing_stop_active,
            "chandelier_stop_guard_active": chandelier_stop_active,
            "carry_tilt_mult": carry_tilt_mult,
            "funding_apr_pct": round(f_apr_val, 2) if (f_apr_raw is not None and math.isfinite(f_apr_val)) else None,
        }
        n_valid += 1

    # Preserve any currently held CTA coin whose daily bars transiently failed to fetch
    held_missing = sorted(c for c, pw in prev.items() if abs(as_float(pw, 0.0)) > 1e-9 and c not in raw_weights)
    n_valid_eff = max(n_valid, len(set(raw_weights) | set(held_missing)))

    if n_valid_eff == 0:
        return {
            "weights": {},
            "gross_leverage": 0.0,
            "net_exposure": 0.0,
            "turnover": 0.0,
            "assets": {},
        }

    # Normalize across universe so equal-risk sum targets cta_target_ann_vol, capped cleanly;
    # apply crowded-short squeeze haircut AFTER per-asset cap so capped shorts actually de-risk.
    scale = 1.0 / math.sqrt(float(n_valid_eff))
    haircut = min(1.0, max(0.0, float(cfg.cta_squeeze_short_haircut)))
    oversold_scale = min(1.0, max(0.0, float(cfg.cta_oversold_short_scale)))
    target_w: dict[str, float] = {}
    max_allowed_abs_by_coin: dict[str, float] = {}
    for coin, rw in raw_weights.items():
        w = max(-cfg.cta_max_asset_weight, min(cfg.cta_max_asset_weight, rw * scale))
        cap_c = cfg.cta_max_asset_weight
        if coin in squeeze_coins and w < 0.0:
            w *= 1.0 - haircut
            cap_c *= 1.0 - haircut
        if coin in oversold_coins and w < 0.0:
            w *= oversold_scale
            cap_c *= oversold_scale
        if coin in rebound_coins and w < 0.0:
            w = 0.0
            cap_c = 0.0
        if coin in trailing_stop_coins and w < 0.0:
            w = 0.0
            cap_c = 0.0
        if coin in chandelier_stop_coins:
            w = 0.0
            cap_c = 0.0
        if cfg.cta_disable_alt_longs and coin.split(":", 1)[-1].upper() in CTA_ALT_COINS and w > 0.0:
            w = 0.0
            cap_c = 0.0
        target_w[coin] = w
        max_allowed_abs_by_coin[coin] = cap_c

    # Optional two-bucket Crypto / HIP-3 Macro split (notional legacy or vol-weighted risk_budget 70/30)
    hip3_bucket_share = float(cfg.cta_hip3_macro_bucket_share)
    split_mode = str(cfg.cta_bucket_split_mode or "notional").strip().lower()

    def _bucket_measure(c_name: str, w_val: float) -> float:
        if split_mode == "risk_budget":
            fallback_vol = 0.15 if ":" in c_name else 0.50
            return abs(w_val) * max(ann_vols.get(c_name, fallback_vol), 0.05)
        return abs(w_val)

    def _enforce_cta_bucket_split(weights_map: dict[str, float]) -> None:
        if not (0.0 < hip3_bucket_share < 1.0):
            return
        crypto_coins_act = [c for c, w_val in weights_map.items() if ":" not in c and abs(w_val) > 1e-9]
        hip3_coins_act = [c for c, w_val in weights_map.items() if ":" in c and abs(w_val) > 1e-9]
        if not (crypto_coins_act and hip3_coins_act):
            return
        crypto_gross = sum(_bucket_measure(c, weights_map[c]) for c in crypto_coins_act)
        hip3_gross = sum(_bucket_measure(c, weights_map[c]) for c in hip3_coins_act)
        tot_bucket_gross = crypto_gross + hip3_gross
        if not (crypto_gross > 1e-9 and hip3_gross > 1e-9 and tot_bucket_gross > 1e-9):
            return
        c_mult = (tot_bucket_gross * (1.0 - hip3_bucket_share)) / crypto_gross
        h_mult = (tot_bucket_gross * hip3_bucket_share) / hip3_gross
        for c in crypto_coins_act:
            cap_c = max_allowed_abs_by_coin.get(c, cfg.cta_max_asset_weight)
            weights_map[c] = max(-cap_c, min(cap_c, weights_map[c] * c_mult))
        for c in hip3_coins_act:
            cap_c = max_allowed_abs_by_coin.get(c, cfg.cta_max_asset_weight)
            weights_map[c] = max(-cap_c, min(cap_c, weights_map[c] * h_mult))
        # If per-asset capping constrained one bucket, scale down the other bucket to preserve the exact split
        post_c = sum(_bucket_measure(c, weights_map[c]) for c in crypto_coins_act)
        post_h = sum(_bucket_measure(c, weights_map[c]) for c in hip3_coins_act)
        if post_c > 1e-9 and post_h > 1e-9:
            max_h_for_c = post_c * (hip3_bucket_share / (1.0 - hip3_bucket_share))
            max_c_for_h = post_h * ((1.0 - hip3_bucket_share) / hip3_bucket_share)
            if post_h > max_h_for_c + 1e-9:
                trim_h = max_h_for_c / post_h
                for c in hip3_coins_act:
                    weights_map[c] *= trim_h
            elif post_c > max_c_for_h + 1e-9:
                trim_c = max_c_for_h / post_c
                for c in crypto_coins_act:
                    weights_map[c] *= trim_c

    _enforce_cta_bucket_split(target_w)

    # Optional covariance-adjusted portfolio vol-targeting (replaces 1/sqrt(N) under-leverage cleanly)
    cov_vol_target_applied = False
    ex_ante_port_ann_vol_pct: float | None = None
    if cfg.enable_cta_cov_vol_target:
        active_cov_coins = [
            c
            for c, w_val in sorted(target_w.items())
            if abs(w_val) > 1e-6 and len(daily_rets_by_coin.get(c, ())) >= 12
        ]
        if len(active_cov_coins) >= 2:
            win_len = min(40, min(len(daily_rets_by_coin[c]) for c in active_cov_coins))
            ret_mat = np.column_stack([daily_rets_by_coin[c][-win_len:] for c in active_cov_coins])
            if ret_mat.shape[0] >= 12 and np.all(np.isfinite(ret_mat)):
                sample_cov = np.cov(ret_mat, rowvar=False, ddof=1)
                if sample_cov.ndim == 2 and np.all(np.isfinite(sample_cov)):
                    diag_cov = np.diag(np.maximum(np.diag(sample_cov), 1e-8))
                    shrunk_cov = 0.70 * sample_cov + 0.30 * diag_cov
                    w_vec = np.array([target_w[c] for c in active_cov_coins], dtype=float)
                    port_var = float(w_vec @ shrunk_cov @ w_vec)
                    if math.isfinite(port_var) and port_var > 1e-12:
                        port_ann_vol = math.sqrt(port_var) * math.sqrt(365.0)
                        vt_mult = max(0.25, min(3.0, cfg.cta_target_ann_vol / max(port_ann_vol, 0.04)))
                        for c in active_cov_coins:
                            cap_c = max_allowed_abs_by_coin.get(c, cfg.cta_max_asset_weight)
                            target_w[c] = max(-cap_c, min(cap_c, target_w[c] * vt_mult))
                        # Reapply Crypto / HIP-3 Macro bucket split after covariance scaling & per-asset clipping
                        _enforce_cta_bucket_split(target_w)
                        w_post = np.array([target_w[c] for c in active_cov_coins], dtype=float)
                        post_vol = math.sqrt(max(0.0, float(w_post @ shrunk_cov @ w_post))) * math.sqrt(365.0)
                        ex_ante_port_ann_vol_pct = round(post_vol * 100.0, 2)
                        cov_vol_target_applied = True

    gross = sum(abs(w) for w in target_w.values()) + sum(abs(as_float(prev.get(c), 0.0)) for c in held_missing)
    if gross > cfg.cta_max_leverage and gross > 0 and target_w:
        avail_gross = max(0.0, cfg.cta_max_leverage - sum(abs(as_float(prev.get(c), 0.0)) for c in held_missing))
        cur_tw_gross = sum(abs(w) for w in target_w.values())
        if cur_tw_gross > avail_gross and cur_tw_gross > 0:
            f = avail_gross / cur_tw_gross
            target_w = {c: w * f for c, w in target_w.items()}

    # Apply CTA deadband vs previous weights to suppress micro-churn
    final_w: dict[str, float] = {}
    unchanged_coins: set[str] = set()
    turnover = 0.0
    for coin, tw in target_w.items():
        pw = as_float(prev.get(coin), 0.0)
        opens_flat = abs(pw) < 1e-9 and abs(tw) >= cfg.cta_min_open_weight
        closes_flat = abs(pw) >= 1e-9 and abs(tw) < cfg.cta_min_open_weight
        flips_sign = pw * tw < 0.0
        if closes_flat:
            final_w[coin] = 0.0
        elif abs(tw - pw) < cfg.cta_weight_deadband and not opens_flat and not flips_sign:
            final_w[coin] = pw
            unchanged_coins.add(coin)
        else:
            final_w[coin] = round(tw, 4)
        if cfg.cta_disable_alt_longs and coin.split(":", 1)[-1].upper() in CTA_ALT_COINS and final_w[coin] > 0.0:
            final_w[coin] = 0.0
            unchanged_coins.discard(coin)

    for coin in held_missing:
        pw = as_float(prev.get(coin), 0.0)
        final_w[coin] = pw
        unchanged_coins.add(coin)
        target_w[coin] = round(pw, 4)
        asset_details[coin] = {
            "coin": coin,
            "last_close": 0.0,
            "tsmom_signal": 0.0,
            "ann_vol_pct": 0.0,
        }

    # Deadband can keep stale (larger) weights alongside new ones; re-enforce the leverage cap.
    gross_db = sum(abs(w) for w in final_w.values())
    if gross_db > cfg.cta_max_leverage + 1e-9:
        f = cfg.cta_max_leverage / gross_db
        final_w = {c: round(w * f, 4) for c, w in final_w.items()}
        unchanged_coins.clear()

    per_coin_turnover: dict[str, float] = {}
    for coin, fw in final_w.items():
        pw = as_float(prev.get(coin), 0.0)
        if coin not in unchanged_coins:
            dw = abs(fw - pw)
            turnover += dw
            if dw > 1e-9:
                per_coin_turnover[coin] = round(dw, 6)
        asset_details[coin]["weight"] = round(fw, 4)
        asset_details[coin]["target_weight"] = round(target_w[coin], 4)

    out_weights = {
        c: (pw if c in unchanged_coins else fw)
        for c, fw in final_w.items()
        for pw in [as_float(prev.get(c), 0.0)]
        if abs(pw if c in unchanged_coins else fw) > 1e-9
    }
    updated_troughs: dict[str, float] = {}
    updated_peaks: dict[str, float] = {}
    for c, w_out in out_weights.items():
        c_px = cur_px_map.get(c) or as_float(marks_map.get(c))
        if w_out < -1e-9:
            prev_t = as_float(troughs_in.get(c))
            if c_px > 0.0:
                updated_troughs[c] = round(min(prev_t, c_px) if prev_t > 0.0 else c_px, 6)
            elif prev_t > 0.0:
                updated_troughs[c] = prev_t
        elif w_out > 1e-9:
            prev_p = as_float(peaks_in.get(c))
            if c_px > 0.0:
                updated_peaks[c] = round(max(prev_p, c_px) if prev_p > 0.0 else c_px, 6)
            elif prev_p > 0.0:
                updated_peaks[c] = prev_p
    gross_final = round(sum(abs(w) for w in out_weights.values()), 4)
    net_final = round(sum(out_weights.values()), 4)
    return {
        "weights": {c: round(w, 6) if c in unchanged_coins else w for c, w in out_weights.items()},
        "unchanged_coins": sorted(unchanged_coins),
        "short_troughs": updated_troughs,
        "long_peaks": updated_peaks,
        "cov_vol_target_applied": cov_vol_target_applied,
        "ex_ante_port_ann_vol_pct": ex_ante_port_ann_vol_pct,
        "gross_leverage": gross_final,
        "net_exposure": net_final,
        "turnover": round(turnover, 4),
        "per_coin_turnover": per_coin_turnover,
        "assets": asset_details,
    }
