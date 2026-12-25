"""Single Source of Truth (SSOT) for Hyperliquid instrument metadata and trading calendars.

Pure domain module (zero network, database, or framework dependencies) providing O(1)
frozenset/dict hot-path lookups (zero regex, zero I/O, zero locks on quoting hot paths):

- Canonical asset classification (:class:`AssetClass`) and HIP-3 Growth/Standard fee helpers;
- Canonical TradFi trading-session calendar (:class:`TradingSessionCalendar`), including the
  US 23x5 schedule boundary (2026-12-06 21:00 ET) and KRX local equity hours;
- :class:`InstrumentRegistry` with live HyperCore ``metaAndAssetCtxs`` and HIP-3 builder
  market ingestion, canonical symbol/alias resolution, unified fail-closed liquidity &
  eligibility gating (:class:`EligibilityPolicy`), and atomic JSON persistence.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from enum import Enum
from functools import lru_cache
import json
import math
from pathlib import Path
import time
from typing import Any
from zoneinfo import ZoneInfo

from hl_quant.common.num import as_float, as_int, opt_finite_float

# Legacy private aliases kept for backward-compatible re-exports
# (canonical implementations live in ``hl_quant.common``).
_f = as_float
_opt_f = opt_finite_float
_int_safe = as_int

__all__ = [
    "MS_PER_HOUR",
    "HIP3_GROWTH_MAKER_FEE_BPS",
    "DEFAULT_HYPERCORE_MAKER_FEE_BPS",
    "DEFAULT_HYPERCORE_TAKER_FEE_BPS",
    "AssetClass",
    "KNOWN_HIP3_STANDARD_FEE_MARKETS",
    "CRYPTO_24X7_BASES",
    "CRYPTO_DVOL_SENSITIVE_HIP3_BASES",
    "KRX_EQUITY_BASES",
    "SSE_EQUITY_BASES",
    "HKEX_EQUITY_BASES",
    "TSE_EQUITY_BASES",
    "ASIA_EQUITY_BASES",
    "PRE_IPO_BASES",
    "COMMODITY_24X7_BASES",
    "COMMODITY_AND_PREIPO_24X7_BASES",
    "FX_BASES",
    "INDEX_BASES",
    "HIP3_NON_US_EQUITY_BASES",
    "LIGHTER_RWA_BASE_ALIASES",
    "VARIATIONAL_RWA_BASE_ALIASES",
    "HIP3_CROSS_BUILDER_BASE_ALIASES",
    "canonicalize_coin",
    "canonicalize_hip3_base",
    "cex_symbol",
    "is_hip3_growth_market",
    "is_crypto_dvol_sensitive_coin",
    "is_hip3_us_equity",
    "classify_asset_class",
    "compute_hip3_builder_fees_bps",
    "TradingSessionCalendar",
    "NY_TZ",
    "SEOUL_TZ",
    "US_23X5_START_ET",
    "classify_ny_tradfi_session",
    "is_hip3_underlying_off_hours",
    "hip3_pair_session_base",
    "FeeTier",
    "EligibilityPolicy",
    "InstrumentSpec",
    "InstrumentRegistry",
]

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

# SKHY is not here: it is the Nasdaq ADS of SK hynix (one tenth of the Seoul share, trading since 2026-07-10).
KRX_EQUITY_BASES: frozenset[str] = frozenset(
    {"SKHX", "SMSN", "HYNIX", "SAMSUNG", "000660", "005930"}
)

# Stocks of Shanghai, Hong Kong and Tokyo (listings: docs.trade.xyz specification index). The HIP-3 book has seen pairs
# of UNITREE, CXMT, SHEIN, MINIMAX, ZHIPU and KIOXIA.
SSE_EQUITY_BASES: frozenset[str] = frozenset({"UNITREE", "CXMT", "GIGADEV", "CAMBRICON", "AMEC"})
HKEX_EQUITY_BASES: frozenset[str] = frozenset({"SHEIN", "MINIMAX", "ZHIPU", "TENCENT"})
TSE_EQUITY_BASES: frozenset[str] = frozenset({"KIOXIA", "SOFTBANK", "IBIDEN", "ADVANTEST"})

ASIA_EQUITY_BASES: frozenset[str] = KRX_EQUITY_BASES | SSE_EQUITY_BASES | HKEX_EQUITY_BASES | TSE_EQUITY_BASES

# Companies with no listing yet: their perps have no closed exchange to wait for. Remove a ticker on its first day of
# trading. SPCX (2026-06-12) and ANT / ANTH (2026-11-19) are Nasdaq stocks and follow the US session.
PRE_IPO_BASES: frozenset[str] = frozenset({"OAI", "OPENAI"})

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

HIP3_CROSS_BUILDER_BASE_ALIASES: dict[str, str] = {
    "ANTH": "ANT",
    "XAU": "GOLD",
    "XAG": "SILVER",
    "US500": "SP500",
    "US100": "XYZ100",
    "USTECH": "XYZ100",
    "BRENT": "BRENTOIL",
    "CRUDEOIL": "WTI",
    "CL": "WTI",
    "SKHY": "SKHX",
    "SPACEX": "SPCX",
    "OPENAI": "OAI",
}


def canonicalize_hip3_base(raw_base: str) -> str:
    """Normalize a HIP-3 builder base ticker to its canonical cross-builder symbol."""
    u = str(raw_base or "").strip().upper()
    return HIP3_CROSS_BUILDER_BASE_ALIASES.get(u, u)


# --------------------------------------------------------------------------- Safe Parsing Helpers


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


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _easter_sunday(year: int) -> date:
    """Gregorian Easter (anonymous algorithm); Good Friday is the only movable NYSE holiday tied to it."""
    a, b, c = year % 19, year // 100, year % 100
    d, e, f = b // 4, b % 4, (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return date(year, month, day + 1)


@lru_cache(maxsize=64)
def nyse_holidays(year: int) -> frozenset[date]:
    """Full-day NYSE closures of ``year``, as observed (NYSE rule 7.2)."""

    def observed(day: date) -> date:
        return day - timedelta(days=1) if day.weekday() == 5 else day + timedelta(days=1) if day.weekday() == 6 else day

    last_may_monday = date(year, 5, 31) - timedelta(days=date(year, 5, 31).weekday())
    days = {
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday
        _easter_sunday(year) - timedelta(days=2),  # Good Friday
        last_may_monday,  # Memorial Day
        observed(date(year, 6, 19)),  # Juneteenth
        observed(date(year, 7, 4)),  # Independence Day
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        observed(date(year, 12, 25)),  # Christmas
    }
    # New Year's Day on a Saturday is not observed: the Friday before it closes the accounting year.
    if date(year, 1, 1).weekday() != 5:
        days.add(observed(date(year, 1, 1)))
    return frozenset(days)


@lru_cache(maxsize=64)
def nyse_early_closes(year: int) -> frozenset[date]:
    """Days the NYSE closes at 13:00 ET (late trading ends at 17:00 ET)."""
    days = {_nth_weekday(year, 11, 3, 4) + timedelta(days=1)}  # the day after Thanksgiving
    for eve in (date(year, 7, 3), date(year, 12, 24)):
        if eve.weekday() <= 3:  # Mon-Thu: the holiday itself falls on a weekday
            days.add(eve)
    return frozenset(days)


# Weekday closures of the Korea Exchange: public holidays with their substitute days and the last weekday of the year.
# The lunar ones cannot be computed, so each year is copied from the exchange's own list once it is out
# (global.krx.co.kr, Market Closing(Holiday), read 2026-12-24). An election or a temporary public holiday is
# announced only weeks ahead: add it here when it is.
KRX_HOLIDAYS: frozenset[date] = frozenset(
    {
        date(2026, 12, 25),
        date(2026, 12, 31),  # year-end closing
        date(2027, 1, 1),
        date(2027, 2, 8),  # Seollal is Sunday, Feb 7
        date(2027, 2, 9),  # substitute for Seollal
        date(2027, 3, 1),
        date(2027, 5, 3),  # substitute for Labour Day
        date(2027, 5, 5),
        date(2027, 5, 13),  # Buddha's Birthday
        date(2027, 7, 19),  # substitute for Constitution Day
        date(2027, 8, 16),  # substitute for Liberation Day
        date(2027, 9, 14),  # Chuseok, three days
        date(2027, 9, 15),
        date(2027, 9, 16),
        date(2027, 10, 4),  # substitute for National Foundation Day
        date(2027, 10, 11),  # substitute for Hangul Day
        date(2027, 12, 27),  # substitute for Christmas
        date(2027, 12, 31),  # year-end closing
    }
)


# Weekday closures of the Shanghai Stock Exchange in 2027, from its notice of 2026-12-23 (joint with Shenzhen and
# Beijing). Add the next year when its notice is out, usually in December.
SSE_HOLIDAYS: frozenset[date] = frozenset(
    {
        date(2027, 1, 1),
        date(2027, 2, 5),  # Spring Festival, February 5-13
        *(date(2027, 2, day) for day in range(8, 13)),
        date(2027, 4, 5),  # Qingming
        date(2027, 5, 3),  # Labour Day, May 1-5
        date(2027, 5, 4),
        date(2027, 5, 5),
        date(2027, 6, 9),  # Dragon Boat
        date(2027, 9, 15),  # Mid-Autumn
        date(2027, 10, 1),  # National Day, October 1-7
        *(date(2027, 10, day) for day in range(4, 8)),
    }
)


# Weekday closures of the Hong Kong exchange: its circular CT/077/26 for 2027 and Christmas 2026. On the eves below it
# trades in the morning only. The circular for the next year comes out in June.
HKEX_HOLIDAYS: frozenset[date] = frozenset(
    {
        date(2026, 12, 25),
        date(2027, 1, 1),
        date(2027, 2, 8),  # Lunar New Year
        date(2027, 2, 9),
        date(2027, 3, 26),  # Good Friday
        date(2027, 3, 29),  # Easter Monday
        date(2027, 4, 5),  # Ching Ming
        date(2027, 5, 13),  # Buddha's Birthday
        date(2027, 6, 9),  # Tuen Ng
        date(2027, 7, 1),  # HKSAR Establishment Day
        date(2027, 9, 16),  # after Mid-Autumn
        date(2027, 10, 1),  # National Day
        date(2027, 10, 8),  # Chung Yeung
        date(2027, 12, 27),  # after Christmas
    }
)
HKEX_HALF_DAYS: frozenset[date] = frozenset(
    {date(2026, 12, 31), date(2027, 2, 5), date(2027, 12, 24), date(2027, 12, 31)}
)


# Weekday closures of the Tokyo Stock Exchange: the national holidays (list of the Cabinet Office) and December 31.
TSE_HOLIDAYS: frozenset[date] = frozenset(
    {
        date(2026, 12, 31),
        date(2027, 1, 1),
        date(2027, 1, 11),  # Coming of Age Day
        date(2027, 2, 11),  # National Foundation Day
        date(2027, 2, 23),  # Emperor's Birthday
        date(2027, 3, 22),  # substitute for the Vernal Equinox
        date(2027, 4, 29),  # Showa Day
        date(2027, 5, 3),  # Golden Week
        date(2027, 5, 4),
        date(2027, 5, 5),
        date(2027, 7, 19),  # Marine Day
        date(2027, 8, 11),  # Mountain Day
        date(2027, 9, 20),  # Respect for the Aged Day
        date(2027, 9, 23),  # Autumnal Equinox
        date(2027, 10, 11),  # Sports Day
        date(2027, 11, 3),  # Culture Day
        date(2027, 11, 23),  # Labour Thanksgiving Day
        date(2027, 12, 31),
    }
)

# Tickers of each Asian exchange, its time zone, weekday closures and trading minutes of the local day.
_ASIA_EXCHANGES: tuple[tuple[frozenset[str], ZoneInfo, frozenset[date], tuple[tuple[int, int], ...]], ...] = (
    (KRX_EQUITY_BASES, ZoneInfo("Asia/Seoul"), KRX_HOLIDAYS, ((9 * 60, 15 * 60 + 30),)),
    (SSE_EQUITY_BASES, ZoneInfo("Asia/Shanghai"), SSE_HOLIDAYS, ((9 * 60 + 30, 11 * 60 + 30), (13 * 60, 15 * 60))),
    (HKEX_EQUITY_BASES, ZoneInfo("Asia/Hong_Kong"), HKEX_HOLIDAYS, ((9 * 60 + 30, 12 * 60), (13 * 60, 16 * 60))),
    (TSE_EQUITY_BASES, ZoneInfo("Asia/Tokyo"), TSE_HOLIDAYS, ((9 * 60, 11 * 60 + 30), (12 * 60 + 30, 15 * 60 + 30))),
)


class TradingSessionCalendar:
    """Canonical TradFi market-session calendar (US 23x5 + legacy ET schedule, local hours of the Asian exchanges)."""

    NY_TZ = ZoneInfo("America/New_York")
    SEOUL_TZ = ZoneInfo("Asia/Seoul")
    US_23X5_START_ET = datetime(2026, 12, 6, 21, 0, tzinfo=NY_TZ)

    @staticmethod
    def classify_ny_tradfi_session(ts_ms: int) -> str:
        """Classify timestamp into US equity market session (America/New_York).

        Supports both the legacy pre-Dec 6, 2026 schedule and the US 23x5 schedule
        starting 2026-12-06 21:00 ET (Sun 21:00 ET – Fri 20:00 ET, with a daily
        Mon–Thu 20:00–21:00 ET ``US_MAINTENANCE`` pause). NYSE holidays read as ``US_WEEKEND``; an early
        close ends the regular session at 13:00 ET and late trading at 17:00 ET.
        """
        dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=TradingSessionCalendar.NY_TZ)
        hm = dt.hour * 60 + dt.minute
        # The overnight session that opens in the evening belongs to the next trading day.
        trade_day = dt.date() + timedelta(days=1) if hm >= 20 * 60 else dt.date()
        if trade_day in nyse_holidays(trade_day.year):
            return "US_WEEKEND"
        # Before the holiday-day session reopens (21:00 ET) the market is still shut.
        if hm >= 20 * 60 and hm < 21 * 60 and dt.date() in nyse_holidays(dt.year):
            return "US_WEEKEND"
        if dt.date() in nyse_early_closes(dt.year) and hm >= 13 * 60:
            return "US_AFTERHOURS" if hm < 17 * 60 else "US_WEEKEND"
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
        for bases, tz, holidays, sessions in _ASIA_EXCHANGES:
            if sym not in bases:
                continue
            local = datetime.fromtimestamp(ts_ms / 1000.0, tz=tz)
            if local.weekday() >= 5 or local.date() in holidays:
                return True
            if bases is HKEX_EQUITY_BASES and local.date() in HKEX_HALF_DAYS:
                sessions = sessions[:1]
            minute = local.hour * 60 + local.minute
            return not any(start <= minute < end for start, end in sessions)
        sess = ny_session or TradingSessionCalendar.classify_ny_tradfi_session(ts_ms)
        return sess in ("US_OVERNIGHT", "US_WEEKEND", "US_MAINTENANCE")


NY_TZ = TradingSessionCalendar.NY_TZ
SEOUL_TZ = TradingSessionCalendar.SEOUL_TZ
US_23X5_START_ET = TradingSessionCalendar.US_23X5_START_ET
classify_ny_tradfi_session = TradingSessionCalendar.classify_ny_tradfi_session
is_hip3_underlying_off_hours = TradingSessionCalendar.is_hip3_underlying_off_hours


def hip3_pair_session_base(base_symbol: str, *leg_symbols: str) -> str:
    """Ticker whose exchange governs a cross-venue pair: its base, or ``SKHY`` for a pair of the SK hynix ADS.

    Both the Seoul share and the Nasdaq ADS carry the base ``SKHX``. The legs of a pair quote one security (their marks
    agree within 10%), so one readable leg is enough: a Lighter leg is a market number, not a ticker.
    """
    tickers = {str(leg or "").split(":", 1)[-1].strip().upper().removesuffix("-PERP") for leg in leg_symbols}
    return "SKHY" if "SKHY" in tickers else str(base_symbol or "").strip().upper()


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
            deployer_fee_scale=as_float(raw.get("deployer_fee_scale"), 0.0),
            maker_fee_bps=as_float(raw.get("maker_fee_bps"), DEFAULT_HYPERCORE_MAKER_FEE_BPS),
            taker_fee_bps=as_float(raw.get("taker_fee_bps"), DEFAULT_HYPERCORE_TAKER_FEE_BPS),
            only_isolated=bool(raw.get("only_isolated", False)),
            sz_decimals=max(0, as_int(raw.get("sz_decimals"), 4)),
            max_leverage=max(1, as_int(raw.get("max_leverage"), 20)),
            oi_usd=max(0.0, as_float(raw.get("oi_usd"), 0.0)),
            day_vol_usd=max(0.0, as_float(raw.get("day_vol_usd"), 0.0)),
            impact_spread_bps=opt_finite_float(raw.get("impact_spread_bps")),
            is_delisted=bool(raw.get("is_delisted", False)),
            is_eligible=bool(raw.get("is_eligible", True)),
            ineligible_reason=str(raw["ineligible_reason"]) if raw.get("ineligible_reason") else None,
        )


def _extract_impact_spread_bps(ctx: Mapping[str, Any], *, mark_px: float | None = None) -> float | None:
    """Extract impact spread in bps from a context mapping; NEVER coerce missing values to 0.0."""
    if "impact_spread_bps" in ctx:
        return opt_finite_float(ctx.get("impact_spread_bps"))
    imp = ctx.get("impactPxs")
    if isinstance(imp, Sequence) and not isinstance(imp, (str, bytes)) and len(imp) >= 2:
        bid = opt_finite_float(imp[0])
        ask = opt_finite_float(imp[1])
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
            mark_px = opt_finite_float(ctx.get("mark_px") if "mark_px" in ctx else ctx.get("markPx"))
            if "oi_usd" in ctx:
                oi_usd = max(0.0, as_float(ctx.get("oi_usd"), 0.0))
            else:
                oi_coins = max(0.0, as_float(ctx.get("openInterest"), 0.0))
                oi_usd = oi_coins * (mark_px if mark_px is not None and mark_px > 0.0 else 0.0)
            day_vol_usd = max(
                0.0,
                as_float(ctx.get("day_vol_usd") if "day_vol_usd" in ctx else ctx.get("dayNtlVlm"), 0.0),
            )
            imp_bps = _extract_impact_spread_bps(ctx, mark_px=mark_px)

            meta_src: Mapping[str, Any] = u_row if u_row is not None else ctx
            is_delisted = bool(meta_src.get("isDelisted") or ctx.get("is_delisted") or ctx.get("isDelisted"))
            only_isolated = bool(meta_src.get("onlyIsolated") or ctx.get("only_isolated") or (":" in canon))
            sz_decimals = max(
                0,
                as_int(
                    meta_src.get("szDecimals") if "szDecimals" in meta_src else ctx.get("sz_decimals"),
                    4,
                ),
            )
            max_leverage = max(
                1,
                as_int(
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
            fs_opt = opt_finite_float(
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
            mapping_item = item if isinstance(item, Mapping) else None

            def get_v(
                key: str, default: Any = None, _m: Mapping[str, Any] | None = mapping_item, _obj: Any = item
            ) -> Any:
                return _m.get(key, default) if _m is not None else getattr(_obj, key, default)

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
            fs_val = opt_finite_float(get_v("deployer_fee_scale"))
            base_spec = _synthesize_spec(canon, growth_mode=gm_opt, deployer_fee_scale=fs_val)

            est_maker = opt_finite_float(get_v("est_maker_fee_bps"))
            if est_maker is None:
                est_maker = opt_finite_float(get_v("maker_fee_bps"))
            est_taker = opt_finite_float(get_v("est_taker_fee_bps"))
            if est_taker is None:
                est_taker = opt_finite_float(get_v("taker_fee_bps"))

            spec = replace(
                base_spec,
                dex=dex_raw or base_spec.dex,
                base_symbol=base_raw or base_spec.base_symbol,
                maker_fee_bps=est_maker if est_maker is not None else base_spec.maker_fee_bps,
                taker_fee_bps=est_taker if est_taker is not None else base_spec.taker_fee_bps,
                only_isolated=bool(get_v("only_isolated", True)),
                sz_decimals=max(0, as_int(get_v("sz_decimals"), base_spec.sz_decimals)),
                max_leverage=max(1, as_int(get_v("max_leverage"), base_spec.max_leverage)),
                oi_usd=max(0.0, as_float(get_v("oi_usd"), 0.0)),
                day_vol_usd=max(0.0, as_float(get_v("day_vol_usd"), 0.0)),
                impact_spread_bps=opt_finite_float(get_v("impact_spread_bps")),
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

    @classmethod
    def load_json(cls, path: Path) -> InstrumentRegistry:
        """Deprecated read-only alias of :func:`hl_quant.storage.snapshots.load_instrument_registry`.

        Kept for ``scripts/ops/run_hl_low_latency_runner.py``; new code loads through ``storage``.
        """
        p = Path(path)
        if not p.is_file():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            return cls()
        return cls.from_snapshot_dict(raw)
