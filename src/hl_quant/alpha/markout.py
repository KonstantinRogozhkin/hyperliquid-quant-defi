"""Pure-math empirical passive-fill adverse selection (markout) cost model.

Quantifies expected post-fill markout (toxic flow / adverse selection) for passive
maker fills across market tiers (majors, altcoins, HIP-3 builder-perps), horizons
(30s / 60s / arbitrary horizon), realized volatility, and top-of-book half-spread.

STRICT PURITY INVARIANT (ADR-003 Rule 8): zero I/O, network, filesystem, SQLite,
FastAPI, or venue adapter imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

_SQRT_30 = math.sqrt(30.0)
_SQRT_60 = math.sqrt(60.0)
_BASELINE_VOL_ANN_PCT = 60.0
_HIP3_DEX_PREFIXES: frozenset[str] = frozenset(
    {"XYZ", "IO", "PARA", "FLX", "VNTL", "KM", "HYNA"}
)


@dataclass(frozen=True, slots=True)
class MarkoutConfig:
    """Empirical passive-fill markout parameters anchored on Hyperliquid L2 fills."""

    horizon_s: int = 60
    major_30s_bps: float = 3.0
    major_60s_bps: float = 3.8
    alt_multiplier: float = 1.45
    hip3_multiplier: float = 1.65
    vol_scale_weight: float = 0.25
    spread_scale_weight: float = 0.20
    max_markout_bps: float = 25.0
    majors: frozenset[str] = frozenset({"BTC", "ETH", "SOL", "HYPE"})


@dataclass(frozen=True, slots=True)
class MarkoutEstimate:
    """Estimated adverse markout and effective passive execution cost in bps."""

    coin: str
    horizon_s: int
    adverse_markout_bps: float
    maker_fee_bps: float
    effective_passive_cost_bps: float
    tier: str


def classify_markout_tier(coin: str, *, config: MarkoutConfig | None = None) -> str:
    """Classify a symbol into ``'major'``, ``'hip3'``, or ``'alt'``."""
    cfg = config if config is not None else MarkoutConfig()
    raw = str(coin or "").strip().upper()
    if not raw:
        return "alt"

    if ":" in raw:
        prefix = raw.split(":", 1)[0].strip()
        if prefix in _HIP3_DEX_PREFIXES or bool(prefix):
            return "hip3"

    base = raw
    for suffix in ("-PERP", "-USD", "-USDC", "-USDT", "/USDC", "/USDT"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break

    majors_u = frozenset(m.strip().upper() for m in cfg.majors)
    if base in majors_u:
        return "major"
    if len(base) > 1 and base.startswith("U") and base[1:] in majors_u:
        return "major"
    return "alt"


def _base_major_markout_bps(horizon_s: int, cfg: MarkoutConfig) -> float:
    h_s = max(1, int(horizon_s))
    m30 = max(0.0, float(cfg.major_30s_bps))
    m60 = max(m30, float(cfg.major_60s_bps))
    if h_s == 30:
        return m30
    if h_s == 60:
        return m60
    if h_s < 30:
        return m30 * math.sqrt(h_s / 30.0)
    if h_s < 60:
        weight = (math.sqrt(h_s) - _SQRT_30) / (_SQRT_60 - _SQRT_30)
        return m30 + weight * (m60 - m30)
    return m60 * math.sqrt(h_s / 60.0)


def compute_passive_markout_cost_bps(
    coin: str,
    *,
    maker_fee_bps: float = 0.0,
    horizon_s: int = 60,
    realized_vol_ann_pct: float | None = None,
    half_spread_bps: float | None = None,
    config: MarkoutConfig | None = None,
) -> MarkoutEstimate:
    """Compute empirical passive adverse markout and effective passive cost (bps).

    Model:
        ``base = interp_sqrt(horizon_s; major_30s_bps, major_60s_bps) * tier_mult``
        ``vol_factor = clamp(1 + vol_scale_weight * (vol_ann_pct / 60 - 1), 0.5, 3.0)``
        ``spread_add = spread_scale_weight * max(0, half_spread_bps)``
        ``adverse_markout_bps = clamp(base * vol_factor + spread_add, 0, max_markout_bps)``
        ``effective_passive_cost_bps = maker_fee_bps + adverse_markout_bps``
    """
    cfg = config if config is not None else MarkoutConfig()
    coin_clean = str(coin or "").strip().upper()
    h_s = max(1, int(horizon_s if horizon_s is not None else cfg.horizon_s))
    tier = classify_markout_tier(coin_clean, config=cfg)

    if tier == "major":
        tier_mult = 1.0
    elif tier == "hip3":
        tier_mult = max(1.0, float(cfg.hip3_multiplier))
    else:
        tier_mult = max(1.0, float(cfg.alt_multiplier))

    base_bps = _base_major_markout_bps(h_s, cfg) * tier_mult

    vol_factor = 1.0
    if (
        realized_vol_ann_pct is not None
        and not isinstance(realized_vol_ann_pct, bool)
        and math.isfinite(float(realized_vol_ann_pct))
        and float(realized_vol_ann_pct) > 0.0
    ):
        vol_ratio = float(realized_vol_ann_pct) / _BASELINE_VOL_ANN_PCT
        vol_factor = 1.0 + max(0.0, float(cfg.vol_scale_weight)) * (vol_ratio - 1.0)
        vol_factor = max(0.5, min(3.0, vol_factor))

    spread_add_bps = 0.0
    if (
        half_spread_bps is not None
        and not isinstance(half_spread_bps, bool)
        and math.isfinite(float(half_spread_bps))
        and float(half_spread_bps) > 0.0
    ):
        spread_add_bps = max(0.0, float(cfg.spread_scale_weight)) * float(half_spread_bps)

    raw_markout = base_bps * vol_factor + spread_add_bps
    max_cap = max(0.0, float(cfg.max_markout_bps))
    adverse_bps = round(max(0.0, min(max_cap, raw_markout)), 4)

    fee = (
        float(maker_fee_bps)
        if (not isinstance(maker_fee_bps, bool) and math.isfinite(float(maker_fee_bps)))
        else 0.0
    )
    eff_cost = round(fee + adverse_bps, 4)

    return MarkoutEstimate(
        coin=coin_clean,
        horizon_s=h_s,
        adverse_markout_bps=adverse_bps,
        maker_fee_bps=round(fee, 4),
        effective_passive_cost_bps=eff_cost,
        tier=tier,
    )


__all__ = [
    "MarkoutConfig",
    "MarkoutEstimate",
    "classify_markout_tier",
    "compute_passive_markout_cost_bps",
]
