"""Hyperliquid HIP-3 Builder-Perps Scanner & Cross-Builder L2 Arbitrage Engine.

100% read-only analytics over public Hyperliquid Info API (`perpDexs`, `metaAndAssetCtxs`,
`l2Book`) for permissionless HIP-3 builder perpetual DEXs (`xyz`, `io`, `para`, `mkts`, etc.):

1. **Zero-Bridge Cross-Builder Arbitrage** (`xyz` vs `io` vs `para`):
   - Matches identical underlying equities/commodities/indices across builders on HyperCore L1
     (e.g. `xyz:NVDA` vs `io:NVDA`, `xyz:NBIS` vs `io:NBIS`, `xyz:SKHX` vs `io:SKHX`).
   - Fetches real L2 orderbooks on BOTH builder DEXs and computes exact VWAP slippage and
     executable basis at `$5k` and `$25k` clips (no cross-chain bridge drag!).
   - Flags `onlyIsolated` margin constraints explicitly.
2. **24/7 TradFi Equities & Commodities Basis / Funding Monitor (`xyz:*`)**:
   - Tracks mark-vs-oracle basis (bps), hourly funding APR, open interest, and 24h volume on
     liquid Trade.xyz markets (`xyz:NVDA`, `xyz:SP500`, `xyz:XYZ100`, `xyz:GOLD`, `xyz:SOXL`).
   - Classifies the live New York TradFi session (`NY_REGULAR`, `US_PREMARKET`, `US_AFTERHOURS`,
     `US_MAINTENANCE`, `US_OVERNIGHT`, `US_WEEKEND`) to highlight weekend/maintenance/overnight
     oracle-freeze funding & basis dislocations (including the US 23x5 schedule from 2026-12-06 21:00 ET).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import html
import math
import time
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from hl_quant import cross_dex_scanner as cds

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
HOURS_PER_YEAR = 8760.0
NY_TZ = ZoneInfo("America/New_York")
SEOUL_TZ = ZoneInfo("Asia/Seoul")
US_23X5_START_ET = datetime(2026, 12, 6, 21, 0, tzinfo=NY_TZ)
KRX_EQUITY_BASES: frozenset[str] = frozenset({"SKHX", "SMSN", "HYNIX", "SAMSUNG", "000660", "005930"})
CRYPTO_24X7_BASES: frozenset[str] = frozenset(
    {"BTC", "ETH", "SOL", "HYPE", "XRP", "DOGE", "SUI", "ARB", "OP", "AVAX", "LINK", "PAXG"}
)
COMMODITY_AND_PREIPO_24X7_BASES: frozenset[str] = frozenset(
    {
        "GOLD",
        "SILVER",
        "XAU",
        "XAG",
        "SPCX",
        "ANT",
        "ANTH",
        "BRENTOIL",
        "BRENT",
        "NATGAS",
        "WTI",
        "CL",
        "COPPER",
        "PLATINUM",
    }
)


@dataclass(frozen=True, slots=True)
class Hip3BuilderMarket:
    dex: str
    dex_full_name: str
    full_symbol: str  # e.g. "xyz:NVDA"
    base_symbol: str  # e.g. "NVDA"
    mark_px: float
    oracle_px: float
    basis_vs_oracle_bps: float
    funding_rate_h: float
    funding_apr_pct: float
    day_vol_usd: float
    oi_usd: float
    only_isolated: bool
    max_leverage: int
    growth_mode: bool = False
    deployer_fee_scale: float = 1.0
    est_taker_fee_bps: float = 4.5
    est_maker_fee_bps: float = 1.5
    last_growth_change_time: str | None = None
    growth_mode_lock_days_left: float | None = None
    funding_interval_h: float = 1.0
    next_funding_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Hip3CrossBuilderOpp:
    base_symbol: str
    short_symbol: str  # builder leg with higher funding (receive funding by shorting)
    long_symbol: str  # builder leg with lower funding
    short_dex: str
    long_dex: str
    short_apr_pct: float
    long_apr_pct: float
    spread_apr_pct: float
    mark_basis_bps: float  # (short_mark - long_mark) / long_mark * 1e4 (positive = favorable)
    short_vol_usd: float
    long_vol_usd: float
    short_oi_usd: float
    long_oi_usd: float
    any_only_isolated: bool
    both_growth_mode: bool = False
    oracle_divergence_bps: float = 0.0  # |short_oracle - long_oracle| / long_oracle * 1e4
    oracle_risk_warning: bool = False  # True when deployer oracles diverge > 15 bps
    est_rt_maker_fee_bps: float = 6.0
    est_rt_taker_fee_bps: float = 18.0
    exec_basis_5k_bps: float | None = None
    l2_slip_5k_bps: float | None = None
    l2_slip_25k_bps: float | None = None
    depth_5k_ok: bool = False
    depth_25k_ok: bool = False
    payback_hours_5k: float | None = None
    payback_hours_5k_taker: float | None = None
    independent_dex_margin: bool = True  # HIP-3 DEXs clear & margin independently (no cross-DEX netting)
    net_apr_split_margin_pct: float | None = None  # Effective APR on total equity when margin is split 50/50 across 2 DEXs
    min_growth_lock_days_left: float | None = None  # Min remaining days of 30d Growth Mode cooldown

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Hip3ScannerSnapshot:
    observed_at_ms: int
    ny_session: str  # NY_REGULAR, US_PREMARKET, US_AFTERHOURS, US_MAINTENANCE, US_OVERNIGHT, US_WEEKEND
    builders_discovered: int
    active_markets_count: int
    total_hip3_day_vol_usd: float
    cross_builder_opps: list[Hip3CrossBuilderOpp]
    top_tradfi_markets: list[Hip3BuilderMarket]

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_at_ms": self.observed_at_ms,
            "ny_session": self.ny_session,
            "builders_discovered": self.builders_discovered,
            "active_markets_count": self.active_markets_count,
            "total_hip3_day_vol_usd": self.total_hip3_day_vol_usd,
            "cross_builder_opps": [o.to_dict() for o in self.cross_builder_opps],
            "top_tradfi_markets": [m.to_dict() for m in self.top_tradfi_markets],
        }


def _f(v: object, default: float = 0.0) -> float:
    if isinstance(v, bool) or type(v).__name__ in ("bool", "bool_"):
        return default
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def compute_growth_mode_lock_days_left(
    change_time_iso: str | None,
    *,
    now_ms: int | None = None,
    cooldown_days: float = 30.0,
) -> float | None:
    """Compute remaining days in HIP-3's 30-day Growth Mode / fee-scale cooldown window."""
    if not change_time_iso:
        return None
    try:
        raw = str(change_time_iso).strip().replace("Z", "+00:00")
        # Truncate nanoseconds to microseconds for Python fromisoformat
        if "." in raw:
            head, tail = raw.split(".", 1)
            tz_part = ""
            for sep in ("+", "-"):
                if sep in tail:
                    frac, tz_part = tail.split(sep, 1)
                    tz_part = sep + tz_part
                    break
            else:
                frac = tail
            raw = f"{head}.{frac[:6]}{tz_part}"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now_dt = datetime.fromtimestamp((now_ms if now_ms is not None else time.time() * 1000) / 1000.0, tz=timezone.utc)
        elapsed_days = (now_dt - dt).total_seconds() / 86400.0
        return round(max(0.0, cooldown_days - elapsed_days), 1)
    except Exception:
        return None


def classify_ny_tradfi_session(ts_ms: int) -> str:
    """Classify timestamp into US equity market session (America/New_York).

    Supports both the legacy pre-Dec 6, 2026 schedule and the US 23x5 schedule
    starting 2026-12-06 21:00 ET (Sun 21:00 ET – Fri 20:00 ET, with a daily
    Mon–Thu 20:00–21:00 ET ``US_MAINTENANCE`` pause).
    """
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=NY_TZ)
    hm = dt.hour * 60 + dt.minute
    if dt < US_23X5_START_ET:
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


def is_hip3_underlying_off_hours(base_symbol: str, ts_ms: int, ny_session: str | None = None) -> bool:
    """Return True when the underlying primary exchange for ``base_symbol`` is closed/off-hours."""
    sym = str(base_symbol or "").strip().upper()
    if sym in CRYPTO_24X7_BASES or sym in COMMODITY_AND_PREIPO_24X7_BASES:
        return False
    if sym in KRX_EQUITY_BASES:
        dt_kr = datetime.fromtimestamp(ts_ms / 1000.0, tz=SEOUL_TZ)
        if dt_kr.weekday() >= 5:
            return True
        hm_kr = dt_kr.hour * 60 + dt_kr.minute
        return not (9 * 60 <= hm_kr < 15 * 60 + 30)
    sess = ny_session or classify_ny_tradfi_session(ts_ms)
    return sess in ("US_OVERNIGHT", "US_WEEKEND", "US_MAINTENANCE")


def compute_hip3_builder_fees_bps(*, is_growth: bool, fee_scale: float) -> tuple[float, float]:
    """Return ``(taker_bps, maker_bps)`` per Hyperliquid HIP-3 deployerFeeScale & Growth Mode spec."""
    fs = max(0.0, float(fee_scale))
    scale_mult = (1.0 + fs) if fs <= 1.0 else (2.0 * fs)
    taker_bps = round((0.45 if is_growth else 4.5) * scale_mult, 2)
    maker_bps = round((0.15 if is_growth else 1.5) * scale_mult, 2)
    return taker_bps, maker_bps


def fetch_hip3_builders_and_markets(
    client: httpx.Client,
    *,
    info_url: str = HL_INFO_URL,
    min_day_vol_usd: float = 0.0,
    dex_names: Sequence[str] | None = None,
    deadline_mono: float | None = None,
) -> tuple[int, list[Hip3BuilderMarket]]:
    """Discover HIP-3 builder DEXs via ``perpDexs`` (or query explicit ``dex_names``) and collect active markets."""
    builders: list[tuple[str, str]] = []
    if dex_names is not None:
        raw_names: Sequence[str] = (dex_names,) if isinstance(dex_names, str) else dex_names
        seen_dex: set[str] = set()
        for raw_dex in raw_names:
            name = str(raw_dex or "").strip()
            if name and name not in seen_dex:
                seen_dex.add(name)
                builders.append((name, name))
        if not builders:
            return 0, []
    else:
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            return 0, []
        r = client.post(info_url, json={"type": "perpDexs"})
        r.raise_for_status()
        raw_dexs = r.json() or []
        for item in raw_dexs:
            if isinstance(item, dict) and item.get("name"):
                builders.append((str(item["name"]), str(item.get("fullName") or item["name"])))

    markets: list[Hip3BuilderMarket] = []
    for dex_name, full_name in builders:
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            break
        try:
            rm = client.post(info_url, json={"type": "metaAndAssetCtxs", "dex": dex_name})
            if rm.status_code != 200:
                continue
            payload = rm.json()
            if not isinstance(payload, list) or len(payload) < 2:
                continue
            meta, ctxs = payload[0], payload[1]
            for u, x in zip((meta or {}).get("universe") or [], ctxs or [], strict=False):
                if u.get("isDelisted"):
                    continue
                full_sym = str(u.get("name") or "").strip()
                if not full_sym:
                    continue
                base = full_sym.split(":", 1)[-1].upper()
                mark = _f(x.get("markPx"))
                ora = _f(x.get("oraclePx")) if _f(x.get("oraclePx")) > 0 else mark
                if mark <= 0:
                    continue
                vol = _f(x.get("dayNtlVlm"))
                if vol < min_day_vol_usd:
                    continue
                oi = _f(x.get("openInterest")) * mark
                fund_h = _f(x.get("funding"))
                basis_bps = ((mark - ora) / ora * 1e4) if ora > 0 else 0.0
                only_iso = bool(u.get("onlyIsolated")) or str(u.get("marginMode") or "") in ("strictIsolated", "noCross")
                is_growth = str(u.get("growthMode") or "").lower() == "enabled"
                fee_scale = max(0.0, _f(u.get("deployerFeeScale"), 1.0))
                last_gm_ts = u.get("lastGrowthModeChangeTime") or u.get("lastFeeScaleChangeTime")
                gm_lock_left = compute_growth_mode_lock_days_left(str(last_gm_ts)) if (is_growth and last_gm_ts) else None
                # HIP-3 fee schedule: scale_mult = (1 + s) for s <= 1 else 2*s; Growth Mode cuts base by 90%
                taker_bps, maker_bps = compute_hip3_builder_fees_bps(is_growth=is_growth, fee_scale=fee_scale)
                markets.append(
                    Hip3BuilderMarket(
                        dex=dex_name,
                        dex_full_name=full_name,
                        full_symbol=full_sym,
                        base_symbol=base,
                        mark_px=mark,
                        oracle_px=ora,
                        basis_vs_oracle_bps=round(basis_bps, 2),
                        funding_rate_h=fund_h,
                        funding_apr_pct=round(fund_h * HOURS_PER_YEAR * 100.0, 2),
                        day_vol_usd=round(vol, 2),
                        oi_usd=round(oi, 2),
                        only_isolated=only_iso,
                        max_leverage=int(u.get("maxLeverage") or 0),
                        growth_mode=is_growth,
                        deployer_fee_scale=fee_scale,
                        est_taker_fee_bps=taker_bps,
                        est_maker_fee_bps=maker_bps,
                        last_growth_change_time=str(last_gm_ts) if last_gm_ts else None,
                        growth_mode_lock_days_left=gm_lock_left,
                    )
                )
        except Exception:
            continue
    return len(builders), markets


_LIGHTER_RWA_BASE_ALIASES: dict[str, str] = {
    "XAU": "GOLD",
    "XAG": "SILVER",
    "SKHY": "SKHX",
    "SKHYNIX": "SKHX",
    "BRENTOIL": "BRENT",
}

_VARIATIONAL_RWA_BASE_ALIASES: dict[str, str] = {
    "XAU": "GOLD",
    "XAG": "SILVER",
    "US500": "SP500",
    "SPX": "SP500",
    "NDX": "XYZ100",
    "SKHY": "SKHX",
    "SKHYNIX": "SKHX",
    "BRENTOIL": "BRENT",
}


def fetch_variational_rwa_as_hip3_markets(
    client: httpx.Client,
    *,
    hip3_bases: set[str] | None = None,
    min_day_vol_usd: float = 0.0,
) -> list[Hip3BuilderMarket]:
    """Fetch Variational Omni RWA/TradFi perps (0.00 bps explicit RFQ fee) mapped onto HIP-3 base symbols.

    Pairs Variational RWA contracts (``XAU->GOLD``, ``XAG->SILVER``, ``US500->SP500``, ``QQQ``,
    US equities) against HIP-3 Growth Mode legs while keeping independent venue margin, strict
    ``oracle_divergence_bps <= 15 bps`` checks, and equity off-hours protection intact.
    """
    try:
        var_quotes = cds.fetch_variational_quotes(client)
    except Exception:
        return []
    out: list[Hip3BuilderMarket] = []
    target_bases = {b.strip().upper() for b in hip3_bases if b.strip()} if hip3_bases else None
    for raw_coin, q in var_quotes.items():
        if not (math.isfinite(q.mark_px) and q.mark_px > 0.0 and math.isfinite(q.funding_apr_pct)):
            continue
        if q.oracle_px is None or (not math.isfinite(q.oracle_px)) or q.oracle_px <= 0.0:
            continue
        if q.day_vol_usd < min_day_vol_usd:
            continue
        sym_u = str(raw_coin or "").strip().upper()
        if not sym_u:
            continue
        cand_bases = [sym_u]
        alias = _VARIATIONAL_RWA_BASE_ALIASES.get(sym_u)
        if alias and alias not in cand_bases:
            cand_bases.append(alias)
        matched_base: str | None = None
        if target_bases is not None:
            for cb in cand_bases:
                if cb in target_bases:
                    matched_base = cb
                    break
            if matched_base is None:
                continue
        else:
            matched_base = alias or sym_u
        oracle_px = float(q.oracle_px)
        basis_vs_oracle_bps = round((float(q.mark_px) - oracle_px) / oracle_px * 1e4, 2)
        out.append(
            Hip3BuilderMarket(
                dex="variational",
                dex_full_name="Variational Omni RWA",
                full_symbol=f"variational:{q.raw_symbol}",
                base_symbol=matched_base,
                mark_px=float(q.mark_px),
                oracle_px=oracle_px,
                basis_vs_oracle_bps=basis_vs_oracle_bps,
                funding_rate_h=float(q.funding_rate_h),
                funding_apr_pct=round(float(q.funding_apr_pct), 2),
                day_vol_usd=round(float(q.day_vol_usd), 2),
                oi_usd=round(float(q.oi_usd), 2),
                only_isolated=False,
                max_leverage=10,
                growth_mode=True,  # Variational Omni charges 0.00 bps explicit fee (RFQ spread modeled in L2)
                deployer_fee_scale=0.0,
                est_taker_fee_bps=0.0,
                est_maker_fee_bps=0.0,
                last_growth_change_time=None,
                growth_mode_lock_days_left=None,
                funding_interval_h=float(q.funding_interval_h or 8.0),
                next_funding_ms=q.next_funding_ms,
            )
        )
    return out


def fetch_lighter_rwa_as_hip3_markets(
    client: httpx.Client,
    *,
    hip3_bases: set[str] | None = None,
    min_day_vol_usd: float = 0.0,
) -> list[Hip3BuilderMarket]:
    """Fetch Lighter RWA/TradFi perps (0.00 bps Standard fee) mapped onto HIP-3 base symbols.

    Reuses ``cross_dex_scanner.fetch_lighter_quotes`` so Lighter RWA contracts (``NVDA``, ``TSLA``,
    ``MU``, ``AAPL``, ``COIN``, ``WTI``, ``XAU->GOLD``, ``XAG->SILVER``, ``SKHY->SKHX``) can
    pair directly against HIP-3 Growth Mode legs (``0.30 bps`` HL + ``0.00 bps`` Lighter =
    ``0.60 bps`` round-trip maker!) while retaining independent-venue margin and strict
    mark/oracle-divergence checks inside ``scan_hip3_cross_builder_arb``.
    """
    try:
        lt_quotes = cds.fetch_lighter_quotes(client)
    except Exception:
        return []
    out: list[Hip3BuilderMarket] = []
    target_bases = {b.strip().upper() for b in hip3_bases if b.strip()} if hip3_bases else None
    for raw_coin, q in lt_quotes.items():
        if not (math.isfinite(q.mark_px) and q.mark_px > 0.0 and math.isfinite(q.funding_apr_pct)):
            continue
        # Require a real upstream index/oracle price; never substitute mark_px,
        # otherwise oracle-divergence guards in scan_hip3_cross_builder_arb become blind.
        if q.oracle_px is None or (not math.isfinite(q.oracle_px)) or q.oracle_px <= 0.0:
            continue
        if q.day_vol_usd < min_day_vol_usd:
            continue
        sym_u = str(raw_coin or "").strip().upper()
        if not sym_u:
            continue
        cand_bases = [sym_u]
        alias = _LIGHTER_RWA_BASE_ALIASES.get(sym_u)
        if alias and alias not in cand_bases:
            cand_bases.append(alias)
        matched_base: str | None = None
        if target_bases is not None:
            for cb in cand_bases:
                if cb in target_bases:
                    matched_base = cb
                    break
            if matched_base is None:
                continue
        else:
            matched_base = alias or sym_u
        oracle_px = float(q.oracle_px)
        basis_vs_oracle_bps = round((float(q.mark_px) - oracle_px) / oracle_px * 1e4, 2)
        out.append(
            Hip3BuilderMarket(
                dex="lighter",
                dex_full_name="Lighter RWA Perp",
                full_symbol=f"lighter:{q.raw_symbol}",
                base_symbol=matched_base,
                mark_px=float(q.mark_px),
                oracle_px=oracle_px,
                basis_vs_oracle_bps=basis_vs_oracle_bps,
                funding_rate_h=float(q.funding_rate_h),
                funding_apr_pct=round(float(q.funding_apr_pct), 2),
                day_vol_usd=round(float(q.day_vol_usd), 2),
                oi_usd=round(float(q.oi_usd), 2),
                only_isolated=False,
                max_leverage=10,
                growth_mode=True,  # Lighter Standard is 0.00 bps maker/taker (<= HIP-3 Growth Mode 0.30/0.90 bps)
                deployer_fee_scale=0.0,
                est_taker_fee_bps=0.0,
                est_maker_fee_bps=0.0,
                last_growth_change_time=None,
                growth_mode_lock_days_left=None,
                funding_interval_h=float(q.funding_interval_h or 8.0),
                next_funding_ms=q.next_funding_ms,
            )
        )
    return out


def scan_hip3_cross_builder_arb(
    markets: list[Hip3BuilderMarket],
    *,
    min_leg_vol_usd: float = 200_000.0,
    min_spread_apr_pct: float = 10.0,
    per_leg_leverage: float = 2.0,
    round_trip_fee_bps: float = 6.0,  # 2 legs × 2 sides × 1.5 bps Tier-0 maker (zero bridge!)
    book_fetcher: Any = None,
    enrich_top_n: int = 12,
) -> list[Hip3CrossBuilderOpp]:
    """Identify same-chain HIP-3 cross-builder funding arbitrage pairs and verify L2 VWAP depth."""
    by_base: dict[str, list[Hip3BuilderMarket]] = {}
    for m in markets:
        if (
            m.day_vol_usd >= min_leg_vol_usd
            and math.isfinite(m.mark_px)
            and m.mark_px > 0.0
            and math.isfinite(m.oracle_px)
            and m.oracle_px > 0.0
            and math.isfinite(m.funding_apr_pct)
        ):
            by_base.setdefault(m.base_symbol, []).append(m)

    prelim: list[Hip3CrossBuilderOpp] = []
    candidates_by_base: dict[str, list[Hip3CrossBuilderOpp]] = {}
    for base, legs in by_base.items():
        if len(legs) < 2:
            continue
        legs_sorted = sorted(legs, key=lambda x: -x.funding_apr_pct)
        pair_cands: list[tuple[tuple[bool, float, float], Hip3CrossBuilderOpp]] = []
        for i, hi in enumerate(legs_sorted):
            for lo in legs_sorted[i + 1 :]:
                if hi.dex == lo.dex:
                    continue
                # Guard symbol collision: mark prices must agree within 10%
                if not (0.90 <= hi.mark_px / lo.mark_px <= 1.10):
                    continue
                spread = hi.funding_apr_pct - lo.funding_apr_pct
                if spread < min_spread_apr_pct:
                    continue
                mark_basis = (hi.mark_px - lo.mark_px) / lo.mark_px * 1e4
                ora_valid = (
                    math.isfinite(hi.oracle_px)
                    and hi.oracle_px > 0.0
                    and math.isfinite(lo.oracle_px)
                    and lo.oracle_px > 0.0
                )
                ora_div_bps = (abs(hi.oracle_px - lo.oracle_px) / lo.oracle_px * 1e4) if ora_valid else 0.0
                rt_maker = round(2.0 * (hi.est_maker_fee_bps + lo.est_maker_fee_bps), 2)
                rt_taker = round(2.0 * (hi.est_taker_fee_bps + lo.est_taker_fee_bps), 2)
                locks = [d for d in (hi.growth_mode_lock_days_left, lo.growth_mode_lock_days_left) if d is not None]
                min_lock = min(locks) if locks else None
                net_apr_split = round(spread * per_leg_leverage / 2.0, 2)
                rank_key = (ora_div_bps <= 25.0, round(spread, 6), min(hi.day_vol_usd, lo.day_vol_usd))
                cand_opp = Hip3CrossBuilderOpp(
                    base_symbol=base,
                    short_symbol=hi.full_symbol,
                    long_symbol=lo.full_symbol,
                    short_dex=hi.dex,
                    long_dex=lo.dex,
                    short_apr_pct=hi.funding_apr_pct,
                    long_apr_pct=lo.funding_apr_pct,
                    spread_apr_pct=round(spread, 2),
                    mark_basis_bps=round(mark_basis, 2),
                    short_vol_usd=hi.day_vol_usd,
                    long_vol_usd=lo.day_vol_usd,
                    short_oi_usd=hi.oi_usd,
                    long_oi_usd=lo.oi_usd,
                    any_only_isolated=bool(hi.only_isolated or lo.only_isolated),
                    both_growth_mode=bool(hi.growth_mode and lo.growth_mode),
                    oracle_divergence_bps=round(ora_div_bps, 2),
                    oracle_risk_warning=ora_div_bps > 15.0,
                    est_rt_maker_fee_bps=rt_maker,
                    est_rt_taker_fee_bps=rt_taker,
                    independent_dex_margin=True,
                    net_apr_split_margin_pct=net_apr_split,
                    min_growth_lock_days_left=min_lock,
                )
                pair_cands.append((rank_key, cand_opp))
        if pair_cands:
            pair_cands.sort(key=lambda t: t[0], reverse=True)
            candidates_by_base[base] = [c for _, c in pair_cands]
            prelim.append(pair_cands[0][1])

    prelim.sort(key=lambda o: (-o.spread_apr_pct, -min(o.short_vol_usd, o.long_vol_usd)))
    if book_fetcher is None:
        return prelim

    book_cache: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}

    def _cached_book(sym: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        if sym not in book_cache:
            book_cache[sym] = book_fetcher(sym)
        return book_cache[sym]

    def _enrich_pair(opp: Hip3CrossBuilderOpp) -> Hip3CrossBuilderOpp:
        sb, sa = _cached_book(opp.short_symbol)
        lb, la = _cached_book(opp.long_symbol)
        eb5, sl5, ok5 = cds.compute_executable_cross_dex_entry_bps(sb, sa, lb, la, short_hl=True, clip_usd=5_000.0)
        _, sl25, ok25 = cds.compute_executable_cross_dex_entry_bps(sb, sa, lb, la, short_hl=True, clip_usd=25_000.0)
        if not ok5:
            eb5 = None
            sl5 = None
        if not ok25:
            sl25 = None
        be_h: float | None = None
        be_h_taker: float | None = None
        if ok5 and sl5 is not None and eb5 is not None:
            rt_m = opp.est_rt_maker_fee_bps if opp.est_rt_maker_fee_bps > 0 else round_trip_fee_bps
            mark_credit = cds.credited_entry_basis_bps(eb5, opp.mark_basis_bps)
            credit = (
                max(0.0, mark_credit - abs(float(opp.oracle_divergence_bps))) if mark_credit > 0 else mark_credit
            )
            one_way_m = 0.5 * rt_m
            one_way_t = 0.5 * opp.est_rt_taker_fee_bps
            credit_m = min(max(credit, -50.0), one_way_m)
            credit_t = min(max(credit, -50.0), one_way_t)
            net_cost_m = max(1.0, rt_m + sl5 - credit_m)
            net_cost_t = max(1.0, opp.est_rt_taker_fee_bps + sl5 - credit_t)
            hourly_bps = opp.spread_apr_pct / (HOURS_PER_YEAR * 100.0) * 1e4
            if hourly_bps > 1e-9:
                be_h = round(net_cost_m / hourly_bps, 1)
                be_h_taker = round(net_cost_t / hourly_bps, 1)
        return Hip3CrossBuilderOpp(
            base_symbol=opp.base_symbol,
            short_symbol=opp.short_symbol,
            long_symbol=opp.long_symbol,
            short_dex=opp.short_dex,
            long_dex=opp.long_dex,
            short_apr_pct=opp.short_apr_pct,
            long_apr_pct=opp.long_apr_pct,
            spread_apr_pct=opp.spread_apr_pct,
            mark_basis_bps=opp.mark_basis_bps,
            short_vol_usd=opp.short_vol_usd,
            long_vol_usd=opp.long_vol_usd,
            short_oi_usd=opp.short_oi_usd,
            long_oi_usd=opp.long_oi_usd,
            any_only_isolated=opp.any_only_isolated,
            both_growth_mode=opp.both_growth_mode,
            oracle_divergence_bps=opp.oracle_divergence_bps,
            oracle_risk_warning=opp.oracle_risk_warning,
            est_rt_maker_fee_bps=opp.est_rt_maker_fee_bps,
            est_rt_taker_fee_bps=opp.est_rt_taker_fee_bps,
            exec_basis_5k_bps=eb5,
            l2_slip_5k_bps=sl5,
            l2_slip_25k_bps=sl25,
            depth_5k_ok=ok5,
            depth_25k_ok=ok25,
            payback_hours_5k=be_h,
            payback_hours_5k_taker=be_h_taker,
            independent_dex_margin=opp.independent_dex_margin,
            net_apr_split_margin_pct=opp.net_apr_split_margin_pct,
            min_growth_lock_days_left=opp.min_growth_lock_days_left,
        )

    enriched: list[Hip3CrossBuilderOpp] = []
    for idx, opp in enumerate(prelim):
        if idx >= enrich_top_n:
            enriched.append(opp)
            continue
        cands = candidates_by_base.get(opp.base_symbol) or [opp]
        enriched_cands = [_enrich_pair(c) for c in cands]
        best_enriched = max(
            enriched_cands,
            key=lambda c: (
                bool(c.depth_5k_ok),
                not bool(c.oracle_risk_warning),
                c.spread_apr_pct,
                -(c.l2_slip_5k_bps if c.l2_slip_5k_bps is not None else 1e9),
            ),
        )
        enriched.append(best_enriched)
    enriched.sort(key=lambda o: (-int(bool(o.depth_5k_ok)), -o.spread_apr_pct, -min(o.short_vol_usd, o.long_vol_usd)))
    return enriched


def run_hip3_builder_scan(
    client: httpx.Client | None = None,
    *,
    min_leg_vol_usd: float = 200_000.0,
    min_spread_apr_pct: float = 10.0,
    top_tradfi_n: int = 12,
    info_url: str = HL_INFO_URL,
) -> Hip3ScannerSnapshot:
    """Run full live read-only HIP-3 builder & cross-builder L2 arbitrage scan."""
    now_ms = int(time.time() * 1000)
    own = client is None
    c = client or httpx.Client(timeout=20.0)
    try:
        n_builders, markets = fetch_hip3_builders_and_markets(c, info_url=info_url, min_day_vol_usd=0.0)
        tot_vol = sum(m.day_vol_usd for m in markets)

        def _fetch_book(sym: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            return cds.fetch_dex_l2_book(c, "hyperliquid", sym, info_url=info_url)

        opps = scan_hip3_cross_builder_arb(
            markets,
            min_leg_vol_usd=min_leg_vol_usd,
            min_spread_apr_pct=min_spread_apr_pct,
            book_fetcher=_fetch_book,
            enrich_top_n=12,
        )
        top_tradfi = sorted(
            [m for m in markets if m.day_vol_usd >= 5_000_000.0],
            key=lambda m: (-abs(m.funding_apr_pct) if abs(m.funding_apr_pct) >= 15.0 else 0.0, -m.day_vol_usd),
        )[:top_tradfi_n]
    finally:
        if own:
            c.close()

    return Hip3ScannerSnapshot(
        observed_at_ms=now_ms,
        ny_session=classify_ny_tradfi_session(now_ms),
        builders_discovered=n_builders,
        active_markets_count=len(markets),
        total_hip3_day_vol_usd=round(tot_vol, 2),
        cross_builder_opps=opps,
        top_tradfi_markets=top_tradfi,
    )


# --------------------------------------------------------------------------- Reporting


def format_hip3_arb_markdown(snap: Hip3ScannerSnapshot) -> str:
    ts = datetime.fromtimestamp(snap.observed_at_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    obs_ny = datetime.fromtimestamp(snap.observed_at_ms / 1000, tz=NY_TZ)
    if obs_ny >= US_23X5_START_ET:
        ny_session_line = (
            f"- **Сессия Wall Street (NY, 23x5):** `{snap.ny_session}` "
            "(главная зона паузы оракула — `US_WEEKEND` Пт 20:00–Вс 21:00 ET и `US_MAINTENANCE` 20:00–21:00 ET Пн–Чт)."
        )
    else:
        ny_session_line = (
            f"- **Сессия Wall Street (NY):** `{snap.ny_session}` "
            "(вне `NY_REGULAR` оракул акций стоит/замедляется; с 6 дек 2026 21:00 ET переход на 23x5 с паузой `US_MAINTENANCE` 20:00–21:00 ET)."
        )
    lines = [
        f"# Hyperliquid HIP-3 Builder-Perps & Кросс-билдер Арбитраж ({ts})",
        "",
        f"- **Охват HIP-3:** `{snap.builders_discovered}` билдер-DEX (`xyz`, `io`, `para`, `mkts` и др.), `{snap.active_markets_count}` активных рынков, суммарный оборот **${snap.total_hip3_day_vol_usd/1e9:,.2f}B / 24ч**.",
        ny_session_line,
        "- **Преимущество и риски кросс-билдер арба:** обе ноги на HyperCore L1 (**нулевой риск моста**); в **`Growth Mode`** базовый тейкер падает до `0.45–0.90 б.п.` (мейкер `0.15–0.30 б.п.`, но вклад объёма в L1 API-квоту снижен на `-90%` -> `1 req / 10 USDC`), а **`Oracle Div`** защищает от сбоя оракула деплоера (кейс SK Hynix `28 Jul 2026`). **Важно:** каждый HIP-3 DEX (`xyz` / `io`) имеет независимое маржирование (без кросс-неттинга) и право деплоера на `haltTrading` — держите раздельный буфер маржи на обеих площадках.",
        "",
        "## 1. Внутрибиржевой кросс-билдер арбитраж HIP-3 (L2 VWAP `$5k / $25k` · Growth Mode & Oracle Guard)",
        "",
        "| Тикер | Short / Long (HIP-3) | Спред APR | Growth | Oracle Div | Exec Basis $5k | Slip $5k / $25k | Окуп. Maker / Taker | Изол. |",
        "|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for o in snap.cross_builder_opps[:12]:
        eb = f"{o.exec_basis_5k_bps:+.1f} б.п." if o.exec_basis_5k_bps is not None else "—"
        s5 = f"{o.l2_slip_5k_bps:.1f}" if o.l2_slip_5k_bps is not None else "—"
        s25 = f"{o.l2_slip_25k_bps:.1f}" if o.l2_slip_25k_bps is not None else "—"
        be_m = f"{o.payback_hours_5k:.0f}ч" if o.payback_hours_5k is not None else "—"
        be_t = f"{o.payback_hours_5k_taker:.0f}ч" if o.payback_hours_5k_taker is not None else "—"
        gm = "⚡ GM" if o.both_growth_mode else "Std"
        od_txt = f"⚠️ {o.oracle_divergence_bps:.1f} б.п." if o.oracle_risk_warning else f"{o.oracle_divergence_bps:.1f} б.п."
        iso = "⚠️ Iso" if o.any_only_isolated else "Cross"
        lines.append(
            f"| **{o.base_symbol}** | `S {o.short_symbol}` / `L {o.long_symbol}` | **+{o.spread_apr_pct:.1f}%** | "
            f"{gm} | {od_txt} | {eb} | {s5} / {s25} б.п. | {be_m} / {be_t} | {iso} |"
        )
    if not snap.cross_builder_opps:
        lines.append("| — | Нет кросс-билдер спредов ≥ 10% APR | — | — | — | — | — | — | — |")

    lines += [
        "",
        "## 2. Топ 24/7 TradFi-рынков HIP-3 (Базис к оракулу, Growth Mode и фандинг)",
        "",
        "| Рынок | Mark / Oracle | Базис к оракулу | Фандинг APR | Growth / Taker | Объём 24ч | OI | Режим |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for m in snap.top_tradfi_markets:
        iso = "onlyIsolated" if m.only_isolated else f"cross:{m.max_leverage}x"
        gm_txt = f"⚡ GM ({m.est_taker_fee_bps:.2f}bp)" if m.growth_mode else f"Std ({m.est_taker_fee_bps:.1f}bp)"
        lines.append(
            f"| **{m.full_symbol}** | {m.mark_px:,.4g} / {m.oracle_px:,.4g} | **{m.basis_vs_oracle_bps:+.1f} б.п.** | "
            f"**{m.funding_apr_pct:+.1f}%** | {gm_txt} | ${m.day_vol_usd/1e6:,.1f}M | ${m.oi_usd/1e6:,.1f}M | `{iso}` |"
        )
    return "\n".join(lines) + "\n"


def format_hip3_arb_telegram_rich_html(snap: Hip3ScannerSnapshot) -> str:
    ts = datetime.fromtimestamp(snap.observed_at_ms / 1000, tz=timezone.utc).strftime("%d.%m %H:%M UTC")
    rows = [
        '<tr><th align="left">Тикер</th><th align="left">Ноги HIP-3</th><th align="right">Спред APR</th><th align="right">Slip $5k</th><th align="right">Окуп.</th></tr>'
    ]
    for o in snap.cross_builder_opps[:6]:
        s5 = f"{o.l2_slip_5k_bps:.1f} б.п." if o.l2_slip_5k_bps is not None else "—"
        be = f"{o.payback_hours_5k:.0f}ч" if o.payback_hours_5k is not None else "—"
        rows.append(
            "<tr>"
            f'<td align="left"><b>{html.escape(o.base_symbol)}</b></td>'
            f'<td align="left">S {html.escape(o.short_dex)} / L {html.escape(o.long_dex)}</td>'
            f'<td align="right"><b>+{o.spread_apr_pct:.1f}%</b></td>'
            f'<td align="right">{s5}</td>'
            f'<td align="right">{be}</td>'
            "</tr>"
        )
    return (
        f"<h1>🏛️ HIP-3 Builder-Perps &amp; Кросс-билдер Арб · {html.escape(ts)}</h1>"
        f"<p><b>Билдеров:</b> {snap.builders_discovered} ({snap.active_markets_count} рынков, "
        f"${snap.total_hip3_day_vol_usd/1e9:,.2f}B/24ч) · Сессия NY: <code>{html.escape(snap.ny_session)}</code></p>"
        f'<table bordered striped>{"".join(rows)}</table>'
        "<footer>100% read-only · внутрибиржевой арбитраж HyperCore L1 без риска мостов</footer>"
    )
