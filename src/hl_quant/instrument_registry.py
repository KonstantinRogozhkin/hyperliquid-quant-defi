"""Single Source of Truth (SSOT) for Hyperliquid instrument metadata, calendars, and factors.

Implements Architecture v2.1 (ADR-001) with zero new third-party dependencies and O(1)
frozenset/dict hot-path lookups (zero regex, zero I/O, zero locks on quoting hot paths):

- Canonical asset classification (:class:`AssetClass`) and HIP-3 Growth/Standard fee helpers;
- Canonical TradFi trading-session calendar (:class:`TradingSessionCalendar`), including the
  US 23x5 schedule boundary (2026-12-06 21:00 ET) and KRX local equity hours;
- :class:`InstrumentRegistry` with live HyperCore ``metaAndAssetCtxs`` and HIP-3 builder
  market ingestion, canonical symbol/alias resolution, unified fail-closed liquidity &
  eligibility gating (:class:`EligibilityPolicy`), and atomic JSON persistence;
- :class:`FactorStore` & :func:`compute_rolling_btc_betas` for strictly causal closed-bar
  1h OLS BTC betas, realized ``sigma_1s_bps``, impact/BBO spreads (never coercing missing
  ``impact_spread_bps`` to ``0.0``), and L2 depth metrics.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from enum import Enum
import json
import math
from pathlib import Path
import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

# --------------------------------------------------------------------------- Canonical Constants

MS_PER_HOUR = 3_600_000
HIP3_GROWTH_MAKER_FEE_BPS: float = 0.30
DEFAULT_HYPERCORE_MAKER_FEE_BPS: float = 1.5
DEFAULT_HYPERCORE_TAKER_FEE_BPS: float = 4.5


class AssetClass(str, Enum):
    """Canonical asset-class taxonomy shared across MM, HIP-3, XS, Autopilot, and ExecutionCore."""

    CRYPTO = "CRYPTO"
    US_EQUITY = "US_EQUITY"
    KRX_EQUITY = "KRX_EQUITY"
    INDEX = "INDEX"
    COMMODITY = "COMMODITY"
    PRE_IPO = "PRE_IPO"
    FX = "FX"


# HIP-3 builder markets known to run on Standard fee tier (deployerFeeScale=1.0 -> 3.0/9.0 bps, NOT Growth Mode)
KNOWN_HIP3_STANDARD_FEE_MARKETS: frozenset[str] = frozenset(
    {"XYZ:GOLD", "XYZ:MSTR", "XYZ:STRC", "XYZ:PURRDAT", "MKTS:BVIV"}
)

CRYPTO_24X7_BASES: frozenset[str] = frozenset(
    {
        "BTC",
        "ETH",
        "SOL",
        "HYPE",
        "XRP",
        "DOGE",
        "SUI",
        "ARB",
        "OP",
        "AVAX",
        "LINK",
        "PAXG",
        "BNB",
        "TAO",
    }
)

# Native crypto perps (no ":" prefix) and these HIP-3 crypto / crypto-proxy bases remain
# guarded by Deribit BTC DVOL; non-crypto TradFi equities/indices/commodities/FX/pre-IPO
# (e.g. xyz:CRCL, io:SKHX, para:SP500, xyz:SP500, xyz:XYZ100, xyz:NVDA, xyz:SILVER, io:ANTH) do not.
CRYPTO_DVOL_SENSITIVE_HIP3_BASES: frozenset[str] = frozenset(
    {
        "BTC",
        "ETH",
        "SOL",
        "HYPE",
        "XRP",
        "DOGE",
        "SUI",
        "ARB",
        "OP",
        "AVAX",
        "LINK",
        "PAXG",
        "MSTR",
        "COIN",
        "STRC",
    }
)

KRX_EQUITY_BASES: frozenset[str] = frozenset(
    {"SKHX", "SKHY", "SMSN", "HYNIX", "SAMSUNG", "000660", "005930"}
)

PRE_IPO_BASES: frozenset[str] = frozenset({"SPCX", "ANT", "ANTH"})

COMMODITY_24X7_BASES: frozenset[str] = frozenset(
    {
        "GOLD",
        "SILVER",
        "XAU",
        "XAG",
        "BRENTOIL",
        "BRENT",
        "NATGAS",
        "WTI",
        "CL",
        "COPPER",
        "PLATINUM",
    }
)

COMMODITY_AND_PREIPO_24X7_BASES: frozenset[str] = COMMODITY_24X7_BASES | PRE_IPO_BASES

FX_BASES: frozenset[str] = frozenset({"EUR", "JPY", "GBP", "AUD", "CHF", "CAD", "DXY"})

INDEX_BASES: frozenset[str] = frozenset(
    {"SP500", "XYZ100", "USTECH", "US500", "BVIV", "EWY", "EWT"}
)

HIP3_NON_US_EQUITY_BASES: frozenset[str] = (
    CRYPTO_24X7_BASES
    | KRX_EQUITY_BASES
    | COMMODITY_AND_PREIPO_24X7_BASES
    | FX_BASES
    | INDEX_BASES
)

LIGHTER_RWA_BASE_ALIASES: dict[str, str] = {
    "XAU": "GOLD",
    "XAG": "SILVER",
    "SKHY": "SKHX",
    "SKHYNIX": "SKHX",
    "BRENTOIL": "BRENT",
}

VARIATIONAL_RWA_BASE_ALIASES: dict[str, str] = {
    "XAU": "GOLD",
    "XAG": "SILVER",
    "US500": "SP500",
    "SPX": "SP500",
    "NDX": "XYZ100",
    "SKHY": "SKHX",
    "SKHYNIX": "SKHX",
    "BRENTOIL": "BRENT",
}


# --------------------------------------------------------------------------- Safe Parsing Helpers


def _f(val: object, default: float = 0.0) -> float:
    if isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def _opt_f(val: object) -> float | None:
    if val is None or isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return None
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _int_safe(val: object, default: int = 0) -> int:
    if val is None or isinstance(val, bool) or type(val).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    try:
        return int(x)
    except (TypeError, ValueError, OverflowError):
        return default


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- O(1) Classification & Fee Helpers


def canonicalize_coin(raw: str) -> str:
    """Return canonical Hyperliquid symbol preserving kilo prefixes (``kPEPE``) and HIP-3 ``dex:BASE``."""
    s = str(raw or "").strip()
    if not s:
        return ""
    if ":" in s:
        dex_part, base_part = s.split(":", 1)
        dex = dex_part.strip().lower()
        base = base_part.strip().upper()
        return f"{dex}:{base}" if dex and base else s
    if len(s) > 1 and s[0] == "k" and s[1].isupper():
        return "k" + s[1:].upper()
    return s.upper()


def cex_symbol(coin: str) -> str:
    """Map Hyperliquid perp symbol to CEX USDT linear perp symbol (``kPEPE`` -> ``1000PEPEUSDT``)."""
    c = str(coin or "").strip()
    if len(c) > 1 and c.startswith("k") and c[1].isupper():
        return f"1000{c[1:].upper()}USDT"
    return f"{c}USDT"


def is_hip3_growth_market(coin: str, *, growth_mode: bool | None = None) -> bool:
    """Return True only for HIP-3 builder markets confirmed (or expected) to run in Growth Mode (0.30 bps maker).

    Native HyperCore symbols (no ``:`` prefix) always return False, even when ``growth_mode=True``.
    When ``growth_mode`` metadata from live ``metaAndAssetCtxs`` is passed for a HIP-3 market, it is
    authoritative. Otherwise falls back to rejecting known Standard-fee HIP-3 markets.
    """
    c = str(coin or "").strip()
    if ":" not in c:
        return False
    if growth_mode is not None:
        return bool(growth_mode)
    return c.upper() not in KNOWN_HIP3_STANDARD_FEE_MARKETS


def is_crypto_dvol_sensitive_coin(coin: str) -> bool:
    """Return True when ``coin`` is crypto or a crypto-proxy equity sensitive to Deribit BTC DVOL."""
    c = str(coin or "").strip()
    if not c or ":" not in c:
        return True
    base = c.split(":", 1)[-1].strip().upper()
    return base in CRYPTO_DVOL_SENSITIVE_HIP3_BASES


def is_hip3_us_equity(coin: str) -> bool:
    """Return True for HIP-3 single-name US equity perp tickers (e.g. ``xyz:NVDA``, ``xyz:TSLA``)."""
    c = str(coin or "").strip()
    if ":" not in c:
        return False
    base = c.split(":", 1)[-1].strip().upper()
    return bool(base) and base not in HIP3_NON_US_EQUITY_BASES


def classify_asset_class(coin: str) -> AssetClass:
    """Classify a HyperCore or HIP-3 perp symbol into its canonical :class:`AssetClass`."""
    c = str(coin or "").strip()
    if not c or ":" not in c:
        return AssetClass.CRYPTO
    base = c.split(":", 1)[-1].strip().upper()
    if not base or base in CRYPTO_24X7_BASES:
        return AssetClass.CRYPTO
    if base in KRX_EQUITY_BASES:
        return AssetClass.KRX_EQUITY
    if base in FX_BASES:
        return AssetClass.FX
    if base in INDEX_BASES:
        return AssetClass.INDEX
    if base in PRE_IPO_BASES:
        return AssetClass.PRE_IPO
    if base in COMMODITY_AND_PREIPO_24X7_BASES:
        return AssetClass.COMMODITY
    return AssetClass.US_EQUITY


def compute_hip3_builder_fees_bps(*, is_growth: bool, fee_scale: float) -> tuple[float, float]:
    """Return ``(taker_bps, maker_bps)`` per Hyperliquid HIP-3 ``deployerFeeScale`` & Growth Mode spec."""
    fs = max(0.0, float(fee_scale))
    scale_mult = (1.0 + fs) if fs <= 1.0 else (2.0 * fs)
    taker_bps = round((0.45 if is_growth else 4.5) * scale_mult, 2)
    maker_bps = round((0.15 if is_growth else 1.5) * scale_mult, 2)
    return taker_bps, maker_bps


# --------------------------------------------------------------------------- Trading Session Calendar


class TradingSessionCalendar:
    """Canonical TradFi market-session calendar (US 23x5 + legacy ET schedule & KRX local hours)."""

    NY_TZ = ZoneInfo("America/New_York")
    SEOUL_TZ = ZoneInfo("Asia/Seoul")
    US_23X5_START_ET = datetime(2026, 12, 6, 21, 0, tzinfo=NY_TZ)

    @staticmethod
    def classify_ny_tradfi_session(ts_ms: int) -> str:
        """Classify timestamp into US equity market session (America/New_York).

        Supports both the legacy pre-Dec 6, 2026 schedule and the US 23x5 schedule
        starting 2026-12-06 21:00 ET (Sun 21:00 ET – Fri 20:00 ET, with a daily
        Mon–Thu 20:00–21:00 ET ``US_MAINTENANCE`` pause).
        """
        dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=TradingSessionCalendar.NY_TZ)
        hm = dt.hour * 60 + dt.minute
        if dt < TradingSessionCalendar.US_23X5_START_ET:
            if dt.weekday() >= 5:
                return "US_WEEKEND"
            if 9 * 60 + 30 <= hm < 16 * 60:
                return "NY_REGULAR"
            if 4 * 60 <= hm < 9 * 60 + 30:
                return "US_PREMARKET"
            if 16 * 60 <= hm < 20 * 60:
                return "US_AFTERHOURS"
            return "US_OVERNIGHT"

        wd = dt.weekday()
        if (wd == 4 and hm >= 20 * 60) or wd == 5 or (wd == 6 and hm < 21 * 60):
            return "US_WEEKEND"
        if wd == 6:
            return "US_OVERNIGHT"
        if 9 * 60 + 30 <= hm < 16 * 60:
            return "NY_REGULAR"
        if 4 * 60 <= hm < 9 * 60 + 30:
            return "US_PREMARKET"
        if 16 * 60 <= hm < 20 * 60:
            return "US_AFTERHOURS"
        if 20 * 60 <= hm < 21 * 60:
            return "US_MAINTENANCE"
        return "US_OVERNIGHT"

    @staticmethod
    def is_hip3_underlying_off_hours(
        base_symbol: str,
        ts_ms: int,
        ny_session: str | None = None,
    ) -> bool:
        """Return True when the underlying primary exchange for ``base_symbol`` is closed/off-hours.

        Accepts either a prefixed HIP-3 symbol (``xyz:NVDA``, ``io:SKHX``) or a bare base
        symbol (``NVDA``, ``SKHX``).
        """
        raw = str(base_symbol or "").strip()
        sym = raw.split(":", 1)[-1].strip().upper() if ":" in raw else raw.upper()
        if sym in CRYPTO_24X7_BASES or sym in COMMODITY_AND_PREIPO_24X7_BASES:
            return False
        if sym in KRX_EQUITY_BASES:
            dt_kr = datetime.fromtimestamp(ts_ms / 1000.0, tz=TradingSessionCalendar.SEOUL_TZ)
            if dt_kr.weekday() >= 5:
                return True
            hm_kr = dt_kr.hour * 60 + dt_kr.minute
            return not (9 * 60 <= hm_kr < 15 * 60 + 30)
        sess = ny_session or TradingSessionCalendar.classify_ny_tradfi_session(ts_ms)
        return sess in ("US_OVERNIGHT", "US_WEEKEND", "US_MAINTENANCE")


NY_TZ = TradingSessionCalendar.NY_TZ
SEOUL_TZ = TradingSessionCalendar.SEOUL_TZ
US_23X5_START_ET = TradingSessionCalendar.US_23X5_START_ET
classify_ny_tradfi_session = TradingSessionCalendar.classify_ny_tradfi_session
is_hip3_underlying_off_hours = TradingSessionCalendar.is_hip3_underlying_off_hours


# --------------------------------------------------------------------------- Instrument Registry


@dataclass(frozen=True, slots=True)
class FeeTier:
    """Maker/taker fee tier metadata for a HyperCore or HIP-3 instrument."""

    is_growth: bool = False
    deployer_fee_scale: float = 0.0
    maker_fee_bps: float = DEFAULT_HYPERCORE_MAKER_FEE_BPS
    taker_fee_bps: float = DEFAULT_HYPERCORE_TAKER_FEE_BPS


@dataclass(frozen=True, slots=True)
class EligibilityPolicy:
    """Fail-closed liquidity, fee-tier, and trading-session eligibility policy."""

    min_oi_usd: float = 10_000_000.0
    min_day_vol_usd: float = 10_000_000.0
    max_impact_spread_bps: float = 12.0
    require_impact_spread: bool = True
    allow_hip3: bool = True
    hip3_growth_only: bool = False
    block_off_hours_tradfi: bool = False
    blacklist: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    """Canonical immutable instrument specification stored in :class:`InstrumentRegistry`."""

    symbol: str
    dex: str | None = None
    base_symbol: str = ""
    asset_class: AssetClass = AssetClass.CRYPTO
    is_crypto_dvol_sensitive: bool = True
    is_us_equity: bool = False
    growth_mode: bool = False
    deployer_fee_scale: float = 0.0
    maker_fee_bps: float = DEFAULT_HYPERCORE_MAKER_FEE_BPS
    taker_fee_bps: float = DEFAULT_HYPERCORE_TAKER_FEE_BPS
    only_isolated: bool = False
    sz_decimals: int = 4
    max_leverage: int = 20
    oi_usd: float = 0.0
    day_vol_usd: float = 0.0
    impact_spread_bps: float | None = None
    is_delisted: bool = False
    is_eligible: bool = True
    ineligible_reason: str | None = None

    @property
    def fee_tier(self) -> FeeTier:
        return FeeTier(
            is_growth=self.growth_mode,
            deployer_fee_scale=self.deployer_fee_scale,
            maker_fee_bps=self.maker_fee_bps,
            taker_fee_bps=self.taker_fee_bps,
        )

    def to_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        doc["asset_class"] = self.asset_class.value
        return doc

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> InstrumentSpec:
        sym = canonicalize_coin(str(raw.get("symbol") or ""))
        raw_ac = raw.get("asset_class")
        try:
            ac = AssetClass(str(raw_ac)) if raw_ac is not None else classify_asset_class(sym)
        except ValueError:
            ac = classify_asset_class(sym)
        dex_raw = raw.get("dex")
        dex = str(dex_raw).strip().lower() if dex_raw not in (None, "") else (
            sym.split(":", 1)[0] if ":" in sym else None
        )
        base_raw = str(raw.get("base_symbol") or "").strip()
        base = base_raw.upper() if base_raw else (sym.split(":", 1)[-1].upper() if ":" in sym else sym)
        return cls(
            symbol=sym,
            dex=dex,
            base_symbol=base,
            asset_class=ac,
            is_crypto_dvol_sensitive=bool(
                raw["is_crypto_dvol_sensitive"]
                if "is_crypto_dvol_sensitive" in raw
                else is_crypto_dvol_sensitive_coin(sym)
            ),
            is_us_equity=bool(
                raw["is_us_equity"] if "is_us_equity" in raw else is_hip3_us_equity(sym)
            ),
            growth_mode=bool(raw.get("growth_mode", False)),
            deployer_fee_scale=_f(raw.get("deployer_fee_scale"), 0.0),
            maker_fee_bps=_f(raw.get("maker_fee_bps"), DEFAULT_HYPERCORE_MAKER_FEE_BPS),
            taker_fee_bps=_f(raw.get("taker_fee_bps"), DEFAULT_HYPERCORE_TAKER_FEE_BPS),
            only_isolated=bool(raw.get("only_isolated", False)),
            sz_decimals=max(0, _int_safe(raw.get("sz_decimals"), 4)),
            max_leverage=max(1, _int_safe(raw.get("max_leverage"), 20)),
            oi_usd=max(0.0, _f(raw.get("oi_usd"), 0.0)),
            day_vol_usd=max(0.0, _f(raw.get("day_vol_usd"), 0.0)),
            impact_spread_bps=_opt_f(raw.get("impact_spread_bps")),
            is_delisted=bool(raw.get("is_delisted", False)),
            is_eligible=bool(raw.get("is_eligible", True)),
            ineligible_reason=str(raw["ineligible_reason"]) if raw.get("ineligible_reason") else None,
        )


def _extract_impact_spread_bps(ctx: Mapping[str, Any], *, mark_px: float | None = None) -> float | None:
    """Extract impact spread in bps from a context mapping; NEVER coerce missing values to 0.0."""
    if "impact_spread_bps" in ctx:
        return _opt_f(ctx.get("impact_spread_bps"))
    imp = ctx.get("impactPxs")
    if isinstance(imp, Sequence) and not isinstance(imp, (str, bytes)) and len(imp) >= 2:
        bid = _opt_f(imp[0])
        ask = _opt_f(imp[1])
        if bid is not None and ask is not None and bid > 0.0 and ask >= bid:
            ref = mark_px if (mark_px is not None and mark_px > 0.0) else 0.5 * (bid + ask)
            if ref > 0.0:
                return round(((ask - bid) / ref) * 1e4, 3)
    return None


def _synthesize_spec(
    symbol: str,
    *,
    growth_mode: bool | None = None,
    deployer_fee_scale: float | None = None,
) -> InstrumentSpec:
    canon = canonicalize_coin(symbol)
    is_hip3 = ":" in canon
    if is_hip3:
        dex, base = canon.split(":", 1)
        gm = is_hip3_growth_market(canon, growth_mode=growth_mode)
        fs = 1.0 if deployer_fee_scale is None else max(0.0, float(deployer_fee_scale))
        taker_bps, maker_bps = compute_hip3_builder_fees_bps(is_growth=gm, fee_scale=fs)
    else:
        dex = None
        base = canon
        gm = False
        fs = 0.0
        taker_bps = DEFAULT_HYPERCORE_TAKER_FEE_BPS
        maker_bps = DEFAULT_HYPERCORE_MAKER_FEE_BPS
    return InstrumentSpec(
        symbol=canon,
        dex=dex,
        base_symbol=base,
        asset_class=classify_asset_class(canon),
        is_crypto_dvol_sensitive=is_crypto_dvol_sensitive_coin(canon),
        is_us_equity=is_hip3_us_equity(canon),
        growth_mode=gm,
        deployer_fee_scale=fs,
        maker_fee_bps=maker_bps,
        taker_fee_bps=taker_bps,
        only_isolated=is_hip3,
    )


def _iter_hypercore_ctx_items(ctxs: Any) -> Iterable[tuple[str, Mapping[str, Any], Mapping[str, Any] | None]]:
    """Yield ``(raw_symbol, ctx_dict, universe_row_or_none)`` from dict or raw ``metaAndAssetCtxs``."""
    if isinstance(ctxs, Mapping):
        for raw_sym, ctx in ctxs.items():
            if isinstance(ctx, Mapping):
                yield str(raw_sym), ctx, None
        return
    if (
        isinstance(ctxs, Sequence)
        and not isinstance(ctxs, (str, bytes))
        and len(ctxs) == 2
        and isinstance(ctxs[0], Mapping)
        and isinstance(ctxs[0].get("universe"), Sequence)
        and isinstance(ctxs[1], Sequence)
    ):
        for u_row, ctx in zip(ctxs[0]["universe"], ctxs[1], strict=False):
            if isinstance(u_row, Mapping) and isinstance(ctx, Mapping):
                raw_sym = str(u_row.get("name") or "").strip()
                if raw_sym:
                    yield raw_sym, ctx, u_row


class InstrumentRegistry:
    """O(1) dictionary-backed Single Source of Truth for HyperCore & HIP-3 instruments."""

    def __init__(self, *, default_policy: EligibilityPolicy | None = None) -> None:
        self._specs: dict[str, InstrumentSpec] = {}
        self._default_policy: EligibilityPolicy = default_policy or EligibilityPolicy()

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, symbol: object) -> bool:
        if not isinstance(symbol, str):
            return False
        return symbol in self._specs or canonicalize_coin(symbol) in self._specs

    def get(self, symbol: str) -> InstrumentSpec | None:
        spec = self._specs.get(symbol)
        if spec is not None:
            return spec
        canon = canonicalize_coin(symbol)
        return self._specs.get(canon) if canon else None

    def resolve(self, symbol: str) -> InstrumentSpec:
        """Return registered :class:`InstrumentSpec`, or synthesize a canonical one if not yet ingested."""
        existing = self.get(symbol)
        if existing is not None:
            return existing
        return _synthesize_spec(symbol)

    def register(self, spec: InstrumentSpec) -> InstrumentSpec:
        canon = canonicalize_coin(spec.symbol)
        if not canon:
            raise ValueError("InstrumentSpec.symbol must be non-empty")
        stored = spec if spec.symbol == canon else replace(spec, symbol=canon)
        self._specs[canon] = stored
        return stored

    def all_specs(self) -> dict[str, InstrumentSpec]:
        return dict(self._specs)

    def _evaluate_spec_eligibility(
        self,
        spec: InstrumentSpec,
        *,
        policy: EligibilityPolicy,
        ts_ms: int | None = None,
    ) -> tuple[bool, str | None]:
        if not spec.symbol:
            return False, "invalid_symbol"
        if policy.blacklist:
            bl = {canonicalize_coin(b).upper() for b in policy.blacklist} | {
                str(b).strip().upper() for b in policy.blacklist
            }
            if spec.symbol.upper() in bl or spec.base_symbol.upper() in bl:
                return False, "blacklisted"
        if spec.is_delisted:
            return False, "delisted"
        is_hip3 = spec.dex is not None
        if is_hip3 and not policy.allow_hip3:
            return False, "hip3_not_allowed"
        if is_hip3 and policy.hip3_growth_only and not spec.growth_mode:
            return False, "hip3_standard_fee_only"
        if policy.min_oi_usd > 0.0 and spec.oi_usd < policy.min_oi_usd:
            return False, f"oi<{policy.min_oi_usd / 1e6:.0f}M"
        if policy.min_day_vol_usd > 0.0 and spec.day_vol_usd < policy.min_day_vol_usd:
            return False, f"vol<{policy.min_day_vol_usd / 1e6:.0f}M"
        imp = spec.impact_spread_bps
        if policy.require_impact_spread and (imp is None or (not math.isfinite(imp)) or imp < 0.0):
            return False, "missing_impact_spread"
        if imp is not None:
            if (not math.isfinite(imp)) or imp < 0.0:
                return False, "invalid_impact_spread"
            if policy.max_impact_spread_bps > 0.0 and imp > policy.max_impact_spread_bps:
                return False, f"impact>{policy.max_impact_spread_bps:.1f}bp"
        if policy.block_off_hours_tradfi and is_hip3:
            eff_ts = int(ts_ms if ts_ms is not None else time.time() * 1000)
            if is_hip3_underlying_off_hours(spec.base_symbol, eff_ts):
                return False, "tradfi_off_hours"
        return True, None

    def evaluate_eligibility(
        self,
        symbol: str,
        *,
        policy: EligibilityPolicy | None = None,
        ts_ms: int | None = None,
    ) -> tuple[bool, str | None]:
        """Evaluate ``symbol`` against ``policy`` (fail-closed on missing liquidity/impact spread)."""
        pol = policy or self._default_policy
        canon = canonicalize_coin(symbol)
        if not canon:
            return False, "invalid_symbol"
        spec = self.get(canon)
        if spec is None:
            spec = _synthesize_spec(canon)
        return self._evaluate_spec_eligibility(spec, policy=pol, ts_ms=ts_ms)

    def ingest_hypercore_ctxs(
        self,
        ctxs: Any,
        *,
        policy: EligibilityPolicy | None = None,
        ts_ms: int | None = None,
    ) -> int:
        """Ingest normalized ``live_ctxs`` dict or raw Hyperliquid ``metaAndAssetCtxs`` response."""
        pol = policy or self._default_policy
        count = 0
        for raw_sym, ctx, u_row in _iter_hypercore_ctx_items(ctxs):
            canon = canonicalize_coin(raw_sym)
            if not canon:
                continue
            mark_px = _opt_f(ctx.get("mark_px") if "mark_px" in ctx else ctx.get("markPx"))
            if "oi_usd" in ctx:
                oi_usd = max(0.0, _f(ctx.get("oi_usd"), 0.0))
            else:
                oi_coins = max(0.0, _f(ctx.get("openInterest"), 0.0))
                oi_usd = oi_coins * (mark_px if mark_px is not None and mark_px > 0.0 else 0.0)
            day_vol_usd = max(
                0.0,
                _f(ctx.get("day_vol_usd") if "day_vol_usd" in ctx else ctx.get("dayNtlVlm"), 0.0),
            )
            imp_bps = _extract_impact_spread_bps(ctx, mark_px=mark_px)

            meta_src: Mapping[str, Any] = u_row if u_row is not None else ctx
            is_delisted = bool(meta_src.get("isDelisted") or ctx.get("is_delisted") or ctx.get("isDelisted"))
            only_isolated = bool(meta_src.get("onlyIsolated") or ctx.get("only_isolated") or (":" in canon))
            sz_decimals = max(
                0,
                _int_safe(
                    meta_src.get("szDecimals") if "szDecimals" in meta_src else ctx.get("sz_decimals"),
                    4,
                ),
            )
            max_leverage = max(
                1,
                _int_safe(
                    meta_src.get("maxLeverage") if "maxLeverage" in meta_src else ctx.get("max_leverage"),
                    20,
                ),
            )
            raw_gm = meta_src.get("growthMode") if "growthMode" in meta_src else ctx.get("growth_mode")
            gm_opt: bool | None = None
            if raw_gm is not None:
                if isinstance(raw_gm, str):
                    gm_opt = raw_gm.strip().lower() == "enabled"
                else:
                    gm_opt = bool(raw_gm)
            fs_opt = _opt_f(
                meta_src.get("deployerFeeScale")
                if "deployerFeeScale" in meta_src
                else ctx.get("deployer_fee_scale")
            )
            base_spec = _synthesize_spec(canon, growth_mode=gm_opt, deployer_fee_scale=fs_opt)
            spec = replace(
                base_spec,
                only_isolated=only_isolated,
                sz_decimals=sz_decimals,
                max_leverage=max_leverage,
                oi_usd=oi_usd,
                day_vol_usd=day_vol_usd,
                impact_spread_bps=imp_bps,
                is_delisted=is_delisted,
            )
            ok, reason = self._evaluate_spec_eligibility(spec, policy=pol, ts_ms=ts_ms)
            self._specs[canon] = replace(spec, is_eligible=ok, ineligible_reason=reason)
            count += 1
        return count

    def ingest_hip3_markets(
        self,
        markets: Iterable[Any],
        *,
        policy: EligibilityPolicy | None = None,
        ts_ms: int | None = None,
    ) -> int:
        """Ingest HIP-3 builder markets (``Hip3BuilderMarket`` objects or equivalent dicts)."""
        pol = policy or self._default_policy
        count = 0
        for item in markets:
            if isinstance(item, Mapping):
                get_v = item.get
            else:
                def get_v(key: str, default: Any = None, _obj: Any = item) -> Any:
                    return getattr(_obj, key, default)

            raw_sym = str(get_v("full_symbol") or get_v("symbol") or "").strip()
            dex_raw = str(get_v("dex") or "").strip().lower()
            base_raw = str(get_v("base_symbol") or "").strip().upper()
            if not raw_sym and dex_raw and base_raw:
                raw_sym = f"{dex_raw}:{base_raw}"
            canon = canonicalize_coin(raw_sym)
            if not canon:
                continue

            gm_raw = get_v("growth_mode")
            gm_opt = bool(gm_raw) if gm_raw is not None else None
            fs_val = _opt_f(get_v("deployer_fee_scale"))
            base_spec = _synthesize_spec(canon, growth_mode=gm_opt, deployer_fee_scale=fs_val)

            est_maker = _opt_f(get_v("est_maker_fee_bps"))
            if est_maker is None:
                est_maker = _opt_f(get_v("maker_fee_bps"))
            est_taker = _opt_f(get_v("est_taker_fee_bps"))
            if est_taker is None:
                est_taker = _opt_f(get_v("taker_fee_bps"))

            spec = replace(
                base_spec,
                dex=dex_raw or base_spec.dex,
                base_symbol=base_raw or base_spec.base_symbol,
                maker_fee_bps=est_maker if est_maker is not None else base_spec.maker_fee_bps,
                taker_fee_bps=est_taker if est_taker is not None else base_spec.taker_fee_bps,
                only_isolated=bool(get_v("only_isolated", True)),
                sz_decimals=max(0, _int_safe(get_v("sz_decimals"), base_spec.sz_decimals)),
                max_leverage=max(1, _int_safe(get_v("max_leverage"), base_spec.max_leverage)),
                oi_usd=max(0.0, _f(get_v("oi_usd"), 0.0)),
                day_vol_usd=max(0.0, _f(get_v("day_vol_usd"), 0.0)),
                impact_spread_bps=_opt_f(get_v("impact_spread_bps")),
                is_delisted=bool(get_v("is_delisted", False)),
            )
            ok, reason = self._evaluate_spec_eligibility(spec, policy=pol, ts_ms=ts_ms)
            self._specs[canon] = replace(spec, is_eligible=ok, ineligible_reason=reason)
            count += 1
        return count

    def filter_eligible_coins(
        self,
        coins: Iterable[str],
        *,
        policy: EligibilityPolicy | None = None,
        ts_ms: int | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        """Partition ``coins`` into ``(eligible_list, rejected_reason_map)`` using ``policy``."""
        eligible: list[str] = []
        rejected: dict[str, str] = {}
        for raw in coins:
            c = str(raw or "").strip()
            if not c:
                continue
            ok, reason = self.evaluate_eligibility(c, policy=policy, ts_ms=ts_ms)
            if ok:
                eligible.append(c)
            else:
                rejected[c] = reason or "ineligible"
        return eligible, rejected

    def active_universe(
        self,
        *,
        asset_classes: Iterable[AssetClass | str] | None = None,
        hip3_only: bool = False,
        growth_only: bool = False,
    ) -> list[str]:
        """Return sorted list of currently eligible, non-delisted symbols matching optional filters."""
        allowed_ac: set[AssetClass] | None = None
        if asset_classes is not None:
            allowed_ac = {
                ac if isinstance(ac, AssetClass) else AssetClass(str(ac))
                for ac in asset_classes
            }
        out: list[str] = []
        for sym, spec in self._specs.items():
            if not spec.is_eligible or spec.is_delisted:
                continue
            if hip3_only and spec.dex is None:
                continue
            if growth_only and not (spec.dex is not None and spec.growth_mode):
                continue
            if allowed_ac is not None and spec.asset_class not in allowed_ac:
                continue
            out.append(sym)
        return sorted(out)

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "count": len(self._specs),
            "instruments": {sym: self._specs[sym].to_dict() for sym in sorted(self._specs)},
        }

    @classmethod
    def from_snapshot_dict(cls, doc: Mapping[str, Any]) -> InstrumentRegistry:
        reg = cls()
        raw_insts = doc.get("instruments")
        if isinstance(raw_insts, Mapping):
            for sym, raw_spec in raw_insts.items():
                if not isinstance(raw_spec, Mapping):
                    continue
                payload = dict(raw_spec)
                if not payload.get("symbol"):
                    payload["symbol"] = sym
                spec = InstrumentSpec.from_dict(payload)
                if spec.symbol:
                    reg._specs[spec.symbol] = spec
        return reg

    def save_json(self, path: Path) -> None:
        _atomic_write_json(Path(path), self.to_snapshot_dict())

    @classmethod
    def load_json(cls, path: Path) -> InstrumentRegistry:
        p = Path(path)
        if not p.is_file():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            return cls()
        return cls.from_snapshot_dict(raw)


# --------------------------------------------------------------------------- Causal Rolling BTC Betas & FactorStore


def _extract_closed_hourly_closes(
    candles: Sequence[Mapping[str, Any]],
    *,
    now_ms: int,
) -> list[tuple[int, float]]:
    """Return sorted ``(open_ms, close_px)`` strictly for closed hourly bars <= ``now_ms``."""
    cur_hour_floor = (int(now_ms) // MS_PER_HOUR) * MS_PER_HOUR
    pts: dict[int, float] = {}
    for bar in candles:
        if not isinstance(bar, Mapping):
            continue
        t_open = _int_safe(bar.get("t") if "t" in bar else bar.get("ts_ms"), 0)
        t_close = _int_safe(bar.get("T"), t_open + MS_PER_HOUR - 1)
        px = _f(bar.get("c") if "c" in bar else bar.get("close"), 0.0)
        if t_open <= 0 or px <= 0.0:
            continue
        if t_open >= cur_hour_floor and t_close > now_ms:
            continue
        pts[t_open] = px
    return sorted(pts.items(), key=lambda x: x[0])


def compute_rolling_btc_betas(
    candles_by_coin: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    coins: Iterable[str],
    *,
    now_ms: int,
    beta_lookback_hours: int = 168,
) -> dict[str, float]:
    """Compute strictly causal trailing 1h rolling OLS BTC betas for ``coins`` from closed candles."""
    if not candles_by_coin:
        return {}
    btc_series = _extract_closed_hourly_closes(candles_by_coin.get("BTC") or [], now_ms=now_ms)
    btc_ret_by_ts: dict[int, float] = {}
    for i in range(1, len(btc_series)):
        t_prev, p_prev = btc_series[i - 1]
        t_cur, p_cur = btc_series[i]
        if t_cur - t_prev == MS_PER_HOUR and p_prev > 0.0 and p_cur > 0.0:
            btc_ret_by_ts[t_cur] = math.log(p_cur / p_prev)
    if len(btc_ret_by_ts) < 24:
        return {}

    lb_beta = max(48, int(beta_lookback_hours))
    out: dict[str, float] = {}
    for coin in coins:
        if coin == "BTC":
            out["BTC"] = 1.0
            continue
        series = _extract_closed_hourly_closes(candles_by_coin.get(coin) or [], now_ms=now_ms)
        if len(series) < 26:
            continue
        coin_rets: list[tuple[int, float]] = []
        for i in range(1, len(series)):
            t_p, p_p = series[i - 1]
            t_c, p_c = series[i]
            if t_c - t_p == MS_PER_HOUR and p_p > 0.0 and p_c > 0.0:
                coin_rets.append((t_c, math.log(p_c / p_p)))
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
                out[coin] = max(0.0, min(3.0, cov_xy / var_x))
            else:
                out[coin] = 1.0
    return out


@dataclass(frozen=True, slots=True)
class FactorSnapshot:
    """Canonical point-in-time risk & microstructure factor snapshot for one instrument."""

    symbol: str
    ts_ms: int = 0
    rolling_beta_btc: float | None = None
    sigma_1s_bps: float | None = None
    impact_spread_bps: float | None = None
    bbo_spread_bps: float | None = None
    top5_depth_usd: float | None = None
    depth_5k_ok: bool | None = None
    depth_25k_ok: bool | None = None
    l2_slip_5k_bps: float | None = None
    l2_slip_25k_bps: float | None = None
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> FactorSnapshot:
        sym = canonicalize_coin(str(raw.get("symbol") or ""))
        return cls(
            symbol=sym,
            ts_ms=max(0, _int_safe(raw.get("ts_ms"), 0)),
            rolling_beta_btc=_opt_f(raw.get("rolling_beta_btc")),
            sigma_1s_bps=_opt_f(raw.get("sigma_1s_bps")),
            impact_spread_bps=_opt_f(raw.get("impact_spread_bps")),
            bbo_spread_bps=_opt_f(raw.get("bbo_spread_bps")),
            top5_depth_usd=_opt_f(raw.get("top5_depth_usd")),
            depth_5k_ok=bool(raw["depth_5k_ok"]) if raw.get("depth_5k_ok") is not None else None,
            depth_25k_ok=bool(raw["depth_25k_ok"]) if raw.get("depth_25k_ok") is not None else None,
            l2_slip_5k_bps=_opt_f(raw.get("l2_slip_5k_bps")),
            l2_slip_25k_bps=_opt_f(raw.get("l2_slip_25k_bps")),
            source=str(raw.get("source") or ""),
        )


_FACTOR_FLOAT_FIELDS: frozenset[str] = frozenset(
    {
        "rolling_beta_btc",
        "sigma_1s_bps",
        "impact_spread_bps",
        "bbo_spread_bps",
        "top5_depth_usd",
        "l2_slip_5k_bps",
        "l2_slip_25k_bps",
    }
)
_FACTOR_BOOL_FIELDS: frozenset[str] = frozenset({"depth_5k_ok", "depth_25k_ok"})


class FactorStore:
    """In-memory O(1) store for canonical risk & microstructure factors with atomic JSON persistence."""

    def __init__(self) -> None:
        self._snapshots: dict[str, FactorSnapshot] = {}

    def __len__(self) -> int:
        return len(self._snapshots)

    def __contains__(self, symbol: object) -> bool:
        if not isinstance(symbol, str):
            return False
        return symbol in self._snapshots or canonicalize_coin(symbol) in self._snapshots

    def get(self, symbol: str) -> FactorSnapshot | None:
        snap = self._snapshots.get(symbol)
        if snap is not None:
            return snap
        canon = canonicalize_coin(symbol)
        return self._snapshots.get(canon) if canon else None

    def all_snapshots(self) -> dict[str, FactorSnapshot]:
        return dict(self._snapshots)

    def update(self, symbol: str, **fields: Any) -> FactorSnapshot:
        """Merge ``fields`` into the instrument's :class:`FactorSnapshot` without clobbering untouched fields."""
        canon = canonicalize_coin(symbol)
        if not canon:
            raise ValueError("FactorStore.update requires a non-empty symbol")
        prev = self._snapshots.get(canon) or FactorSnapshot(symbol=canon)
        patch: dict[str, Any] = {}
        for k, v in fields.items():
            if k == "ts_ms":
                if v is not None:
                    patch["ts_ms"] = max(0, _int_safe(v, prev.ts_ms))
            elif k == "source":
                if v is not None:
                    patch["source"] = str(v)
            elif k in _FACTOR_FLOAT_FIELDS:
                patch[k] = _opt_f(v)
            elif k in _FACTOR_BOOL_FIELDS:
                patch[k] = None if v is None else bool(v)
            else:
                raise TypeError(f"Unknown FactorSnapshot field: {k!r}")
        updated = replace(prev, **patch)
        self._snapshots[canon] = updated
        return updated

    def get_beta(self, symbol: str, default: float = 1.0) -> float:
        snap = self.get(symbol)
        if snap is not None and snap.rolling_beta_btc is not None and math.isfinite(snap.rolling_beta_btc):
            return float(snap.rolling_beta_btc)
        return float(default)

    def get_sigma_1s_bps(self, symbol: str) -> float | None:
        snap = self.get(symbol)
        if snap is not None and snap.sigma_1s_bps is not None and math.isfinite(snap.sigma_1s_bps):
            return float(snap.sigma_1s_bps)
        return None

    def refresh_btc_betas(
        self,
        candles_by_coin: Mapping[str, Sequence[Mapping[str, Any]]] | None,
        coins: Iterable[str],
        *,
        now_ms: int,
        beta_lookback_hours: int = 168,
    ) -> dict[str, float]:
        """Compute rolling BTC OLS betas once, cache them in this store, and return the mapping."""
        betas = compute_rolling_btc_betas(
            candles_by_coin,
            coins,
            now_ms=now_ms,
            beta_lookback_hours=beta_lookback_hours,
        )
        for coin, beta_val in betas.items():
            self.update(
                coin,
                ts_ms=now_ms,
                rolling_beta_btc=float(beta_val),
                source="rolling_ols_btc",
            )
        return betas

    def ingest_ctxs(self, ctxs: Any, *, now_ms: int) -> int:
        """Ingest impact/BBO spread and L2 depth fields from HyperCore ``live_ctxs`` or ``metaAndAssetCtxs``."""
        count = 0
        for raw_sym, ctx, _u_row in _iter_hypercore_ctx_items(ctxs):
            canon = canonicalize_coin(raw_sym)
            if not canon:
                continue
            mark_px = _opt_f(ctx.get("mark_px") if "mark_px" in ctx else ctx.get("markPx"))
            imp_bps = _extract_impact_spread_bps(ctx, mark_px=mark_px)
            fields: dict[str, Any] = {
                "ts_ms": now_ms,
                "impact_spread_bps": imp_bps,
                "source": "hypercore_ctxs",
            }
            if "bbo_spread_bps" in ctx or "spread_bps" in ctx:
                fields["bbo_spread_bps"] = _opt_f(
                    ctx.get("bbo_spread_bps") if "bbo_spread_bps" in ctx else ctx.get("spread_bps")
                )
            if "top5_depth_usd" in ctx:
                fields["top5_depth_usd"] = _opt_f(ctx.get("top5_depth_usd"))
            if "depth_5k_ok" in ctx:
                fields["depth_5k_ok"] = None if ctx.get("depth_5k_ok") is None else bool(ctx.get("depth_5k_ok"))
            if "depth_25k_ok" in ctx:
                fields["depth_25k_ok"] = None if ctx.get("depth_25k_ok") is None else bool(ctx.get("depth_25k_ok"))
            if "l2_slip_5k_bps" in ctx:
                fields["l2_slip_5k_bps"] = _opt_f(ctx.get("l2_slip_5k_bps"))
            if "l2_slip_25k_bps" in ctx:
                fields["l2_slip_25k_bps"] = _opt_f(ctx.get("l2_slip_25k_bps"))
            self.update(canon, **fields)
            count += 1
        return count

    def ingest_mm_calibration(
        self,
        calibration_doc: Mapping[str, Any],
        *,
        now_ms: int | None = None,
    ) -> int:
        """Ingest ``sigma_1s_bps`` and book spread metrics from ``hl_mm_calibration/calibration.json``."""
        if not isinstance(calibration_doc, Mapping):
            return 0
        nested = calibration_doc.get("by_coin") or calibration_doc.get("calibrations")
        entries: Mapping[str, Any] = nested if isinstance(nested, Mapping) else calibration_doc
        count = 0
        for raw_sym, entry in entries.items():
            if not isinstance(entry, Mapping):
                continue
            canon = canonicalize_coin(str(entry.get("coin") or raw_sym))
            if not canon:
                continue
            sig_1s = _opt_f(
                entry.get("empirical_sigma_1s_bps")
                if "empirical_sigma_1s_bps" in entry
                else (
                    entry.get("ewma_sigma_1s_bps")
                    if "ewma_sigma_1s_bps" in entry
                    else entry.get("sigma_1s_bps")
                )
            )
            bbo_sp = _opt_f(
                entry.get("median_book_spread_bps")
                if "median_book_spread_bps" in entry
                else entry.get("bbo_spread_bps")
            )
            top5_d = _opt_f(
                entry.get("top5_depth_usd")
                if "top5_depth_usd" in entry
                else entry.get("median_top5_depth_usd")
            )
            if sig_1s is None and bbo_sp is None and top5_d is None:
                continue
            eff_ts = (
                int(now_ms)
                if now_ms is not None
                else max(0, _int_safe(entry.get("observed_at_ms"), 0))
            )
            patch: dict[str, Any] = {"ts_ms": eff_ts, "source": "mm_calibration"}
            if sig_1s is not None:
                patch["sigma_1s_bps"] = sig_1s
            if bbo_sp is not None:
                patch["bbo_spread_bps"] = bbo_sp
            if top5_d is not None:
                patch["top5_depth_usd"] = top5_d
            self.update(canon, **patch)
            count += 1
        return count

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "count": len(self._snapshots),
            "factors": {sym: self._snapshots[sym].to_dict() for sym in sorted(self._snapshots)},
        }

    @classmethod
    def from_snapshot_dict(cls, doc: Mapping[str, Any]) -> FactorStore:
        store = cls()
        raw_factors = doc.get("factors")
        if isinstance(raw_factors, Mapping):
            for sym, raw_snap in raw_factors.items():
                if not isinstance(raw_snap, Mapping):
                    continue
                payload = dict(raw_snap)
                if not payload.get("symbol"):
                    payload["symbol"] = sym
                snap = FactorSnapshot.from_dict(payload)
                if snap.symbol:
                    store._snapshots[snap.symbol] = snap
        return store

    def save_json(self, path: Path) -> None:
        _atomic_write_json(Path(path), self.to_snapshot_dict())

    @classmethod
    def load_json(cls, path: Path) -> FactorStore:
        p = Path(path)
        if not p.is_file():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            return cls()
        return cls.from_snapshot_dict(raw)
