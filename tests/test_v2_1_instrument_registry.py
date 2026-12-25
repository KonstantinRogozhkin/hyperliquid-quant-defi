"""Comprehensive tests for Architecture v2.1 InstrumentRegistry, FactorStore, and consumer delegations."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Any

import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_xs_meta_combiner as xsmc
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant import universe_selection as us
from hl_quant.storage.snapshots import (
    load_factor_store,
    load_instrument_registry,
    save_factor_store,
    save_instrument_registry,
)
from hl_quant.instrument_registry import (
    AssetClass,
    COMMODITY_AND_PREIPO_24X7_BASES,
    CRYPTO_24X7_BASES,
    CRYPTO_DVOL_SENSITIVE_HIP3_BASES,
    EligibilityPolicy,
    FactorSnapshot,
    FactorStore,
    HIP3_GROWTH_MAKER_FEE_BPS,
    HIP3_NON_US_EQUITY_BASES,
    InstrumentRegistry,
    InstrumentSpec,
    KNOWN_HIP3_STANDARD_FEE_MARKETS,
    KRX_EQUITY_BASES,
    LIGHTER_RWA_BASE_ALIASES,
    MS_PER_HOUR,
    TradingSessionCalendar,
    VARIATIONAL_RWA_BASE_ALIASES,
    canonicalize_coin,
    cex_symbol,
    classify_asset_class,
    classify_ny_tradfi_session,
    compute_hip3_builder_fees_bps,
    compute_rolling_btc_betas,
    is_crypto_dvol_sensitive_coin,
    is_hip3_growth_market,
    is_hip3_underlying_off_hours,
    is_hip3_us_equity,
)


def _et_ms(year: int, month: int, day: int, hour: int, minute: int) -> int:
    dt = datetime(year, month, day, hour, minute, tzinfo=TradingSessionCalendar.NY_TZ)
    return int(dt.timestamp() * 1000)


def _kst_ms(year: int, month: int, day: int, hour: int, minute: int) -> int:
    dt = datetime(year, month, day, hour, minute, tzinfo=TradingSessionCalendar.SEOUL_TZ)
    return int(dt.timestamp() * 1000)


def _make_hourly_candles(
    start_ms: int,
    n_hours: int,
    closes: list[float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n_hours):
        t_open = start_ms + i * MS_PER_HOUR
        px = closes[i]
        rows.append(
            {
                "t": t_open,
                "T": t_open + MS_PER_HOUR - 1,
                "o": px,
                "h": px * 1.005,
                "l": px * 0.995,
                "c": px,
                "v": 1000.0,
            }
        )
    return rows


# --------------------------------------------------------------------------- Classification & Helpers


def test_canonicalize_and_cex_symbol() -> None:
    assert canonicalize_coin("btc") == "BTC"
    assert canonicalize_coin("  ETH ") == "ETH"
    assert canonicalize_coin("kPEPE") == "kPEPE"
    assert canonicalize_coin("kSHIB") == "kSHIB"
    assert canonicalize_coin("kFloki") == "kFLOKI"
    assert canonicalize_coin("XYZ:nvda") == "xyz:NVDA"
    assert canonicalize_coin("MKTS:bviv") == "mkts:BVIV"
    assert canonicalize_coin("") == ""

    assert cex_symbol("BTC") == "BTCUSDT"
    assert cex_symbol("kPEPE") == "1000PEPEUSDT"
    assert cex_symbol("kSHIB") == "1000SHIBUSDT"
    assert cex_symbol("kFloki") == "1000FLOKIUSDT"


def test_is_hip3_growth_market_exact_semantics() -> None:
    # Native perps are NEVER HIP-3 growth markets even if growth_mode=True
    assert is_hip3_growth_market("BTC") is False
    assert is_hip3_growth_market("BTC", growth_mode=True) is False
    assert is_hip3_growth_market("ETH", growth_mode=True) is False

    # Known Standard-fee HIP-3 markets
    for sym in ("xyz:GOLD", "XYZ:MSTR", "xyz:STRC", "xyz:PURRDAT", "mkts:BVIV"):
        assert is_hip3_growth_market(sym) is False

    # Growth-mode HIP-3 markets
    assert is_hip3_growth_market("xyz:NVDA") is True
    assert is_hip3_growth_market("io:NVDA") is True
    assert is_hip3_growth_market("xyz:SILVER") is True

    # Authoritative live metadata override for HIP-3 markets
    assert is_hip3_growth_market("xyz:NVDA", growth_mode=False) is False
    assert is_hip3_growth_market("xyz:GOLD", growth_mode=True) is True


def test_is_crypto_dvol_sensitive_coin_exact_matrix() -> None:
    for sym in ("BTC", "ETH", "HYPE", "xyz:MSTR", "xyz:COIN", "xyz:STRC", "xyz:BTC", ""):
        assert is_crypto_dvol_sensitive_coin(sym) is True, f"expected True for {sym!r}"

    for sym in (
        "xyz:CRCL",
        "io:SKHX",
        "para:SP500",
        "xyz:SP500",
        "xyz:XYZ100",
        "xyz:NVDA",
        "xyz:SILVER",
        "io:ANTH",
        "xyz:EUR",
    ):
        assert is_crypto_dvol_sensitive_coin(sym) is False, f"expected False for {sym!r}"


def test_asset_class_and_us_equity_classification() -> None:
    assert classify_asset_class("BTC") is AssetClass.CRYPTO
    assert classify_asset_class("xyz:BTC") is AssetClass.CRYPTO
    assert classify_asset_class("xyz:NVDA") is AssetClass.US_EQUITY
    assert classify_asset_class("io:TSLA") is AssetClass.US_EQUITY
    assert classify_asset_class("io:SKHX") is AssetClass.KRX_EQUITY
    assert classify_asset_class("xyz:SMSN") is AssetClass.KRX_EQUITY
    assert classify_asset_class("xyz:SP500") is AssetClass.INDEX
    assert classify_asset_class("xyz:XYZ100") is AssetClass.INDEX
    assert classify_asset_class("mkts:BVIV") is AssetClass.INDEX
    assert classify_asset_class("xyz:GOLD") is AssetClass.COMMODITY
    assert classify_asset_class("xyz:SILVER") is AssetClass.COMMODITY
    assert classify_asset_class("xyz:CL") is AssetClass.COMMODITY
    assert classify_asset_class("io:OAI") is AssetClass.PRE_IPO
    # Nasdaq listings: SPCX since 2026-06-12, SKHY (ADS) since 2026-07-10, ANT since 2026-11-19
    for listed in ("xyz:SPCX", "xyz:SKHY", "xyz:ANT", "io:ANTH"):
        assert classify_asset_class(listed) is AssetClass.US_EQUITY
    assert classify_asset_class("xyz:EUR") is AssetClass.FX
    assert classify_asset_class("xyz:JPY") is AssetClass.FX

    assert is_hip3_us_equity("xyz:NVDA") is True
    assert is_hip3_us_equity("xyz:TSLA") is True
    assert is_hip3_us_equity("BTC") is False
    assert is_hip3_us_equity("xyz:SP500") is False
    assert is_hip3_us_equity("xyz:GOLD") is False
    assert is_hip3_us_equity("io:SKHX") is False
    assert is_hip3_us_equity("io:OAI") is False
    assert is_hip3_us_equity("io:ANTH") is True
    assert is_hip3_us_equity("xyz:EUR") is False


def test_compute_hip3_builder_fees_bps() -> None:
    assert compute_hip3_builder_fees_bps(is_growth=False, fee_scale=0.0) == (4.5, 1.5)
    assert compute_hip3_builder_fees_bps(is_growth=False, fee_scale=0.5) == (6.75, 2.25)
    assert compute_hip3_builder_fees_bps(is_growth=False, fee_scale=1.0) == (9.0, 3.0)
    assert compute_hip3_builder_fees_bps(is_growth=False, fee_scale=2.0) == (18.0, 6.0)
    assert compute_hip3_builder_fees_bps(is_growth=True, fee_scale=1.0) == (0.9, 0.3)
    assert HIP3_GROWTH_MAKER_FEE_BPS == 0.30


# --------------------------------------------------------------------------- Trading Session Calendar


def test_trading_session_calendar_23x5_and_off_hours() -> None:
    # Legacy schedule before 2026-12-06 21:00 ET
    assert classify_ny_tradfi_session(_et_ms(2026, 12, 4, 10, 0)) == "NY_REGULAR"
    assert classify_ny_tradfi_session(_et_ms(2026, 12, 4, 20, 30)) == "US_OVERNIGHT"
    assert classify_ny_tradfi_session(_et_ms(2026, 12, 6, 20, 59)) == "US_WEEKEND"

    # 23x5 schedule boundary: Sun 2026-12-06 21:00 ET
    assert classify_ny_tradfi_session(_et_ms(2026, 12, 6, 21, 0)) == "US_OVERNIGHT"
    assert classify_ny_tradfi_session(_et_ms(2026, 12, 7, 4, 0)) == "US_PREMARKET"
    assert classify_ny_tradfi_session(_et_ms(2026, 12, 7, 9, 30)) == "NY_REGULAR"
    assert classify_ny_tradfi_session(_et_ms(2026, 12, 7, 16, 0)) == "US_AFTERHOURS"
    assert classify_ny_tradfi_session(_et_ms(2026, 12, 7, 20, 0)) == "US_MAINTENANCE"
    assert classify_ny_tradfi_session(_et_ms(2026, 12, 7, 21, 0)) == "US_OVERNIGHT"
    assert classify_ny_tradfi_session(_et_ms(2026, 12, 11, 20, 0)) == "US_WEEKEND"

    # Off-hours accepts both bare BASE and prefixed dex:BASE
    sun_ms = _et_ms(2026, 12, 6, 12, 0)
    assert is_hip3_underlying_off_hours("GOLD", sun_ms) is False
    assert is_hip3_underlying_off_hours("xyz:GOLD", sun_ms) is False
    assert is_hip3_underlying_off_hours("io:OAI", sun_ms) is False
    assert is_hip3_underlying_off_hours("io:ANTH", sun_ms) is True
    assert is_hip3_underlying_off_hours("xyz:BTC", sun_ms) is False
    assert is_hip3_underlying_off_hours("NVDA", sun_ms) is True
    assert is_hip3_underlying_off_hours("xyz:NVDA", sun_ms) is True

    # KRX local equity hours: Mon 10:00 KST open, Mon 16:00 KST closed
    krx_open = _kst_ms(2026, 12, 7, 10, 0)
    krx_closed = _kst_ms(2026, 12, 7, 16, 0)
    assert is_hip3_underlying_off_hours("SKHX", krx_open) is False
    assert is_hip3_underlying_off_hours("io:SKHX", krx_open) is False
    assert is_hip3_underlying_off_hours("SKHX", krx_closed) is True
    assert is_hip3_underlying_off_hours("io:SKHX", krx_closed) is True


# --------------------------------------------------------------------------- InstrumentRegistry


def test_instrument_registry_hypercore_and_hip3_eligibility(tmp_path: Path) -> None:
    reg = InstrumentRegistry()

    # Ingest normalized dict ctxs — including WLFI with missing impact spread (must NOT coerce None -> 0.0!)
    n_ingested = reg.ingest_hypercore_ctxs(
        {
            "BTC": {"mark_px": 90_000.0, "oi_usd": 500_000_000.0, "day_vol_usd": 900_000_000.0, "impact_spread_bps": 1.2},
            "ETH": {"mark_px": 3_000.0, "oi_usd": 200_000_000.0, "day_vol_usd": 400_000_000.0, "impact_spread_bps": 2.4},
            "WLFI": {"mark_px": 0.25, "oi_usd": 20_000_000.0, "day_vol_usd": 25_000_000.0, "impact_spread_bps": None},
            "WIDE": {"mark_px": 1.0, "oi_usd": 30_000_000.0, "day_vol_usd": 30_000_000.0, "impact_spread_bps": 18.5},
            "ILLIQ": {"mark_px": 2.0, "oi_usd": 2_000_000.0, "day_vol_usd": 20_000_000.0, "impact_spread_bps": 3.0},
            "OLD": {
                "mark_px": 1.0,
                "oi_usd": 50_000_000.0,
                "day_vol_usd": 50_000_000.0,
                "impact_spread_bps": 2.0,
                "is_delisted": True,
            },
        }
    )
    assert n_ingested == 6
    assert reg.get("WLFI") is not None
    assert reg.get("WLFI").impact_spread_bps is None  # type: ignore[union-attr]
    assert reg.get("WLFI").is_eligible is False  # type: ignore[union-attr]
    assert reg.get("WLFI").ineligible_reason == "missing_impact_spread"  # type: ignore[union-attr]

    eligible, rejected = reg.filter_eligible_coins(["BTC", "ETH", "WLFI", "WIDE", "ILLIQ", "OLD"])
    assert eligible == ["BTC", "ETH"]
    assert rejected["WLFI"] == "missing_impact_spread"
    assert rejected["WIDE"].startswith("impact>")
    assert rejected["ILLIQ"].startswith("oi<")
    assert rejected["OLD"] == "delisted"

    # Raw metaAndAssetCtxs ingestion
    raw_meta = [
        {"universe": [{"name": "SOL", "szDecimals": 2, "maxLeverage": 20}]},
        [{"markPx": "180.0", "openInterest": "100000", "dayNtlVlm": "50000000", "impactPxs": ["179.95", "180.05"]}],
    ]
    assert reg.ingest_hypercore_ctxs(raw_meta) == 1
    sol = reg.get("SOL")
    assert sol is not None and sol.is_eligible is True and sol.sz_decimals == 2
    assert sol.impact_spread_bps is not None and sol.impact_spread_bps > 0.0

    # HIP-3 markets ingestion (growth vs standard fee + off-hours tradfi gate)
    hip3_policy = EligibilityPolicy(
        min_oi_usd=1_000_000.0,
        min_day_vol_usd=1_000_000.0,
        require_impact_spread=False,
        hip3_growth_only=True,
        block_off_hours_tradfi=True,
    )
    sun_ms = _et_ms(2026, 12, 6, 12, 0)
    reg.ingest_hip3_markets(
        [
            hip3.Hip3BuilderMarket(
                dex="xyz",
                dex_full_name="Trade.xyz",
                full_symbol="xyz:NVDA",
                base_symbol="NVDA",
                mark_px=140.0,
                oracle_px=140.0,
                basis_vs_oracle_bps=0.0,
                funding_rate_h=0.0001,
                funding_apr_pct=87.6,
                day_vol_usd=20_000_000.0,
                oi_usd=15_000_000.0,
                only_isolated=True,
                max_leverage=10,
                growth_mode=True,
                deployer_fee_scale=1.0,
                est_taker_fee_bps=0.9,
                est_maker_fee_bps=0.3,
            ),
            {
                "full_symbol": "xyz:GOLD",
                "dex": "xyz",
                "base_symbol": "GOLD",
                "oi_usd": 20_000_000.0,
                "day_vol_usd": 30_000_000.0,
                "growth_mode": False,
                "deployer_fee_scale": 1.0,
            },
            {
                "full_symbol": "xyz:SILVER",
                "dex": "xyz",
                "base_symbol": "SILVER",
                "oi_usd": 15_000_000.0,
                "day_vol_usd": 25_000_000.0,
                "growth_mode": True,
                "deployer_fee_scale": 1.0,
            },
        ],
        policy=hip3_policy,
        ts_ms=sun_ms,
    )
    assert reg.get("xyz:NVDA").is_eligible is False  # type: ignore[union-attr]
    assert reg.get("xyz:NVDA").ineligible_reason == "tradfi_off_hours"  # type: ignore[union-attr]
    assert reg.get("xyz:GOLD").ineligible_reason == "hip3_standard_fee_only"  # type: ignore[union-attr]
    assert reg.get("xyz:SILVER").is_eligible is True  # type: ignore[union-attr]

    # Active universe filters
    assert reg.active_universe(asset_classes=[AssetClass.COMMODITY]) == ["xyz:SILVER"]
    assert reg.active_universe(hip3_only=True, growth_only=True) == ["xyz:SILVER"]
    assert reg.active_universe(asset_classes=[AssetClass.CRYPTO]) == ["BTC", "ETH", "SOL"]

    # Resolve unseen symbol synthesizes canonical InstrumentSpec
    unseen = reg.resolve("XYZ:tsla")
    assert unseen.symbol == "xyz:TSLA"
    assert unseen.asset_class is AssetClass.US_EQUITY
    assert unseen.is_us_equity is True
    assert unseen.is_crypto_dvol_sensitive is False
    assert unseen.growth_mode is True
    assert unseen.maker_fee_bps == 0.3

    # Atomic JSON save/load preserves None impact_spread_bps and all fields
    snap_path = tmp_path / "registry.json"
    save_instrument_registry(reg, snap_path)
    loaded = load_instrument_registry(snap_path)
    assert InstrumentRegistry.load_json(snap_path).all_specs() == loaded.all_specs()  # deprecated compat alias
    assert len(loaded) == len(reg)
    assert loaded.get("WLFI") is not None
    assert loaded.get("WLFI").impact_spread_bps is None  # type: ignore[union-attr]
    assert loaded.get("xyz:SILVER") == reg.get("xyz:SILVER")
    assert loaded.register(InstrumentSpec(symbol="kPEPE", oi_usd=50e6, day_vol_usd=50e6, impact_spread_bps=2.0)).symbol == "kPEPE"


# --------------------------------------------------------------------------- FactorStore & Rolling BTC Betas


def test_compute_rolling_btc_betas_causal_and_matches_xsec(tmp_path: Path) -> None:
    base_ms = 1_760_000_000_000 - (1_760_000_000_000 % MS_PER_HOUR)
    n_bars = 80
    btc_closes = [50_000.0]
    eth_closes = [2_500.0]
    for i in range(1, n_bars):
        r_btc = 0.01 * math.sin(i * 0.45) + 0.002 * ((-1) ** i)
        btc_closes.append(btc_closes[-1] * math.exp(r_btc))
        # True beta = 1.5
        eth_closes.append(eth_closes[-1] * math.exp(1.5 * r_btc))

    # Add an in-progress bar at the end with huge anomalous move — MUST be excluded causally!
    now_ms = base_ms + (n_bars - 1) * MS_PER_HOUR + 1_200_000  # 20 min into bar n_bars-1
    btc_candles = _make_hourly_candles(base_ms, n_bars, btc_closes)
    eth_candles = _make_hourly_candles(base_ms, n_bars, eth_closes)
    eth_candles[-1]["c"] = eth_candles[-2]["c"] * 5.0  # in-progress future bar

    candles = {"BTC": btc_candles, "ETH": eth_candles}
    betas = compute_rolling_btc_betas(candles, ["BTC", "ETH"], now_ms=now_ms, beta_lookback_hours=168)
    legacy = xsec._compute_coin_btc_betas(candles, ["BTC", "ETH"], now_ms=now_ms, beta_lookback_hours=168)
    assert betas == legacy
    assert betas["BTC"] == 1.0
    assert math.isclose(betas["ETH"], 1.5, rel_tol=1e-6)

    # FactorStore refresh + ctxs + calibration merge without clobbering
    store = FactorStore()
    refreshed = store.refresh_btc_betas(candles, ["BTC", "ETH"], now_ms=now_ms)
    assert refreshed == betas
    assert math.isclose(store.get_beta("ETH"), 1.5, rel_tol=1e-6)
    assert store.get_beta("UNKNOWN", default=0.75) == 0.75

    store.ingest_ctxs(
        {
            "ETH": {"mark_px": 2500.0, "impact_spread_bps": 2.8, "bbo_spread_bps": 0.9, "top5_depth_usd": 120_000.0},
            "WLFI": {"mark_px": 0.25, "impact_spread_bps": None},
        },
        now_ms=now_ms,
    )
    eth_snap = store.get("ETH")
    assert eth_snap is not None
    assert math.isclose(eth_snap.rolling_beta_btc or 0.0, 1.5, rel_tol=1e-6)
    assert eth_snap.impact_spread_bps == 2.8
    assert store.get("WLFI").impact_spread_bps is None  # type: ignore[union-attr]

    cal_count = store.ingest_mm_calibration(
        {
            "xyz:NVDA": {
                "coin": "xyz:NVDA",
                "empirical_sigma_1s_bps": 1.85,
                "median_book_spread_bps": 2.1,
                "observed_at_ms": now_ms,
            }
        }
    )
    assert cal_count == 1
    assert store.get_sigma_1s_bps("xyz:NVDA") == 1.85
    assert isinstance(store.get("xyz:NVDA"), FactorSnapshot)

    # Atomic save/load round-trip
    f_path = tmp_path / "factors.json"
    save_factor_store(store, f_path)
    loaded = load_factor_store(f_path)
    assert len(loaded) == len(store)
    assert loaded.get("WLFI").impact_spread_bps is None  # type: ignore[union-attr]
    assert loaded.get_sigma_1s_bps("xyz:NVDA") == 1.85
    assert math.isclose(loaded.get_beta("ETH"), 1.5, rel_tol=1e-6)


# --------------------------------------------------------------------------- Wiring & Meta-Combiner Integration


def test_consumer_delegations_are_canonical() -> None:
    # hl_mm_avellaneda_stoikov O(1) direct aliases
    assert mm.is_hip3_growth_market is is_hip3_growth_market
    assert mm.is_crypto_dvol_sensitive_coin is is_crypto_dvol_sensitive_coin
    assert mm._is_hip3_us_equity_ticker is is_hip3_us_equity
    assert mm._KNOWN_HIP3_STANDARD_FEE_MARKETS is KNOWN_HIP3_STANDARD_FEE_MARKETS
    assert mm._CRYPTO_DVOL_SENSITIVE_HIP3_BASES is CRYPTO_DVOL_SENSITIVE_HIP3_BASES
    assert mm._HIP3_NON_US_EQUITY_BASES is HIP3_NON_US_EQUITY_BASES

    # hl_hip3_builder_arb re-exports
    assert hip3.KRX_EQUITY_BASES is KRX_EQUITY_BASES
    assert hip3.CRYPTO_24X7_BASES is CRYPTO_24X7_BASES
    assert hip3.COMMODITY_AND_PREIPO_24X7_BASES is COMMODITY_AND_PREIPO_24X7_BASES
    assert hip3.classify_ny_tradfi_session is classify_ny_tradfi_session
    assert hip3.is_hip3_underlying_off_hours is is_hip3_underlying_off_hours
    assert hip3.compute_hip3_builder_fees_bps is compute_hip3_builder_fees_bps
    assert hip3._LIGHTER_RWA_BASE_ALIASES is LIGHTER_RWA_BASE_ALIASES
    assert hip3._VARIATIONAL_RWA_BASE_ALIASES is VARIATIONAL_RWA_BASE_ALIASES

    # universe_selection & hl_autopilot
    assert us.cex_symbol is cex_symbol
    assert ap.CTA_HIP3_STANDARD_FEE_COINS == frozenset(
        {"xyz:GOLD", "xyz:MSTR", "xyz:STRC", "xyz:PURRDAT", "mkts:BVIV"}
    )


def test_xs_meta_combiner_computes_btc_betas_once_via_factor_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Meta-combiner must compute rolling BTC betas ONCE per tick and match un-cached results."""
    base_ms = 1_760_000_000_000 - (1_760_000_000_000 % MS_PER_HOUR)
    n_hours = 200
    now_ms = base_ms + n_hours * MS_PER_HOUR + 60_000
    coins = ["BTC", "ETH", "SOL", "HYPE", "XRP", "DOGE", "SUI", "AVAX", "LINK", "ARB"]

    btc_closes = [60_000.0]
    for i in range(1, n_hours):
        btc_closes.append(btc_closes[-1] * math.exp(0.006 * math.sin(i * 0.27)))

    candles: dict[str, list[dict[str, Any]]] = {"BTC": _make_hourly_candles(base_ms, n_hours, btc_closes)}
    live_ctxs: dict[str, dict[str, Any]] = {
        "BTC": {
            "mark_px": btc_closes[-1],
            "oracle_px": btc_closes[-1],
            "oi_usd": 500_000_000.0,
            "day_vol_usd": 900_000_000.0,
            "funding_hourly": 0.00001,
            "impact_spread_bps": 1.2,
        }
    }
    funding_by_coin: dict[str, list[dict[str, Any]]] = {
        "BTC": [{"time": base_ms + i * MS_PER_HOUR, "fundingRate": 0.00001} for i in range(n_hours)]
    }
    for idx, coin in enumerate(coins[1:], start=1):
        beta_true = 0.8 + 0.1 * idx
        closes = [100.0 * idx]
        for i in range(1, n_hours):
            r_btc = math.log(btc_closes[i] / btc_closes[i - 1])
            idio = 0.004 * math.cos(i * 0.31 + idx)
            closes.append(closes[-1] * math.exp(beta_true * r_btc + idio))
        candles[coin] = _make_hourly_candles(base_ms, n_hours, closes)
        live_ctxs[coin] = {
            "mark_px": closes[-1],
            "oracle_px": closes[-1] * (1.0 + 0.0001 * (idx - 4)),
            "oi_usd": 50_000_000.0,
            "day_vol_usd": 60_000_000.0,
            "funding_hourly": 0.00001 * (idx - 4),
            "impact_spread_bps": 2.5,
        }
        funding_by_coin[coin] = [
            {"time": base_ms + i * MS_PER_HOUR, "fundingRate": 0.00001 * ((i + idx) % 5 - 2)}
            for i in range(n_hours)
        ]

    beta_calls = 0
    orig_fn = compute_rolling_btc_betas

    def _counting_betas(*args: Any, **kwargs: Any) -> dict[str, float]:
        nonlocal beta_calls
        beta_calls += 1
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr("hl_quant.instrument_registry.compute_rolling_btc_betas", _counting_betas)
    monkeypatch.setattr("hl_quant.hl_xsec_alpha_paper.compute_rolling_btc_betas", _counting_betas)

    res = xsmc.run_xs_meta_combiner_tick(
        data_root=tmp_path,
        now_ms=now_ms,
        live_ctxs=live_ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding_by_coin,
        force_rebalance=True,
    )
    assert beta_calls == 1
    assert res["state"]["factor_store_betas_count"] == len(coins)

    # Verify plan_xsec_alpha_tick_intents with precomputed_betas matches without precomputed_betas
    w_cached, meta_cached = xsec.compute_xsec_target_weights(
        live_ctxs=live_ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding_by_coin,
        now_ms=now_ms,
        cfg=xsec.XSecAlphaConfig(),
        precomputed_betas=orig_fn(candles, coins, now_ms=now_ms, beta_lookback_hours=168),
    )
    w_plain, meta_plain = xsec.compute_xsec_target_weights(
        live_ctxs=live_ctxs,
        candles_by_coin=candles,
        funding_by_coin=funding_by_coin,
        now_ms=now_ms,
        cfg=xsec.XSecAlphaConfig(),
    )
    assert w_cached == w_plain
    assert meta_cached["eligible_count"] == meta_plain["eligible_count"]
