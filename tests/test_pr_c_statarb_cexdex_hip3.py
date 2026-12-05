"""Regression tests for PR C: Stat-Arb OOS pairs, Binance real OI, CEXxDEX adaptive gates/ROE exit, HIP-3 oracle/half-life/concave slicing/telemetry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant import cex_perp_public as cex
from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_cex_dex_paper as cdx
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_stat_arb_paper as sa


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _deep_book(mid: float, half_spread_bps: float = 1.0, level_usd: float = 20_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    bids: list[tuple[float, float]] = []
    asks: list[tuple[float, float]] = []
    for lvl in range(5):
        bp = mid * (1.0 - (half_spread_bps + lvl * 0.5) / 1e4)
        ap = mid * (1.0 + (half_spread_bps + lvl * 0.5) / 1e4)
        bids.append((bp, level_usd / bp))
        asks.append((ap, level_usd / ap))
    return bids, asks


def test_stat_arb_oos_validated_pair_expansion_and_exclusions() -> None:
    """DEFAULT_PAIRS adds the 5 walk-forward-validated HyperCore pairs while keeping negative-OOS & HIP-3 pairs excluded."""
    expected_new = {("ETH", "SOL"), ("SOL", "AVAX"), ("INJ", "TIA"), ("WLD", "FET"), ("FET", "RENDER")}
    pair_set = set(sa.DEFAULT_PAIRS)
    assert expected_new.issubset(pair_set)
    assert len(sa.DEFAULT_PAIRS) == 18
    assert sa.COIN_CLUSTERS["INJ"] == "cosmos_l1"
    assert sa.COIN_CLUSTERS["TIA"] == "cosmos_l1"
    # Known negative-OOS / toxic pairs remain excluded
    for excluded in (("HYPE", "SOL"), ("PENDLE", "ENA"), ("LINK", "AAVE"), ("APT", "SEI"), ("WIF", "kBONK")):
        assert excluded not in pair_set


def test_binance_live_quotes_populates_cached_real_oi_and_falls_back_gracefully() -> None:
    """fetch_binance_live_quotes fetches /fapi/v1/openInterest with 300s cache and handles 404/error cleanly."""
    oi_calls: list[str] = []
    oi_timeouts: list[float] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/fapi/v1/premiumIndex"):
            return httpx.Response(
                200,
                json=[
                    {
                        "symbol": "TESTUSDT",
                        "markPrice": "2.0",
                        "lastFundingRate": "0.0005",  # 5 bps / 8h -> 54.75% APR
                        "nextFundingTime": 1_796_331_600_000,
                    },
                    {
                        "symbol": "FAILUSDT",
                        "markPrice": "10.0",
                        "lastFundingRate": "0.0004",  # 43.8% APR
                        "nextFundingTime": 1_796_331_600_000,
                    },
                ],
            )
        if path.endswith("/fapi/v1/fundingInfo"):
            return httpx.Response(200, json=[{"symbol": "TESTUSDT", "fundingIntervalHours": 8}])
        if path.endswith("/fapi/v1/ticker/24hr"):
            return httpx.Response(
                200,
                json=[
                    {"symbol": "TESTUSDT", "quoteVolume": "25000000"},
                    {"symbol": "FAILUSDT", "quoteVolume": "12000000"},
                ],
            )
        if path.endswith("/fapi/v1/ticker/bookTicker"):
            return httpx.Response(200, json=[])
        if path.endswith("/fapi/v1/openInterest"):
            sym = request.url.params.get("symbol", "")
            oi_calls.append(sym)
            t_ext = request.extensions.get("timeout") or {}
            if isinstance(t_ext, dict) and t_ext.get("read") is not None:
                oi_timeouts.append(float(t_ext["read"]))
            if sym == "TESTUSDT":
                return httpx.Response(200, json={"symbol": "TESTUSDT", "openInterest": "3500000"})
            return httpx.Response(404, json={"code": -1121, "msg": "Invalid symbol"})
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport, timeout=20.0) as client:
        q1 = cex.fetch_binance_live_quotes(client, oi_budget_sec=0.6)
        assert q1["TEST"].oi_usd == pytest.approx(7_000_000.0)
        assert q1["FAIL"].oi_usd == 0.0
        assert oi_calls.count("TESTUSDT") == 1
        # Every OI request must be capped by remaining oi_budget_sec (<= 0.6s), NOT the caller's 20s timeout!
        assert oi_timeouts and all(t <= 0.65 for t in oi_timeouts)
        # Second call within TTL uses cached TESTUSDT OI without hitting /openInterest again for TESTUSDT
        q2 = cex.fetch_binance_live_quotes(client, oi_budget_sec=0.6)
        assert q2["TEST"].oi_usd == pytest.approx(7_000_000.0)
        assert oi_calls.count("TESTUSDT") == 1


def test_cex_dex_adaptive_book_mark_div_and_persistent_4h_squeeze(tmp_path: Path) -> None:
    """Adaptive book_mark_div admits 7.5 bps div on 500% APR spread while blocking 25% APR; persistent 4h squeeze passes while 8h stays blocked."""
    ts_ms = 1_796_329_200_000  # 20:20 UTC
    state_dir = tmp_path / "hl_cex_dex_paper"
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 25_000.0,
            "free_cash_usd": 25_000.0,
            "last_tick_ms": ts_ms - 1_800_000,
            "positions": {},
            "spread_streaks": {
                "HIGH@bybit:short_hl": {"n": 3, "first_ms": ts_ms - 7_200_000, "last_inc_ms": ts_ms - 1_800_000},
                "LOW@bybit:short_hl": {"n": 3, "first_ms": ts_ms - 7_200_000, "last_inc_ms": ts_ms - 1_800_000},
                "SQ4H@bybit:long_hl": {"n": 3, "first_ms": ts_ms - 7_200_000, "last_inc_ms": ts_ms - 1_800_000},
                "SQ4HT@bybit:long_hl": {"n": 3, "first_ms": ts_ms - 7_200_000, "last_inc_ms": ts_ms - 1_800_000},
                "SQ8H@bybit:long_hl": {"n": 3, "first_ms": ts_ms - 7_200_000, "last_inc_ms": ts_ms - 1_800_000},
            },
            "spread_ewma": {
                "HIGH@bybit:short_hl": 500.0,
                "LOW@bybit:short_hl": 25.0,
                "SQ4H@bybit:long_hl": 180.0,
                "SQ4HT@bybit:long_hl": 180.0,
                "SQ8H@bybit:long_hl": 180.0,
            },
        },
    )
    # 500% APR -> 24h carry = 137 bps -> 25% = 34 bps -> capped at 15 bps ceiling (allows 7.5 bps div)
    # 25% APR -> 24h carry = 6.85 bps -> 25% = 1.7 bps -> stays at 5.0 bps static cap (blocks 7.5 bps div)
    hl_quotes = {
        "HIGH": cds.DexMarketQuote(dex="hyperliquid", coin="HIGH", raw_symbol="HIGH", mark_px=100.0, funding_rate_h=0.00060, funding_apr_pct=525.6, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=1.0, next_funding_ms=ts_ms + 2_400_000),
        "LOW": cds.DexMarketQuote(dex="hyperliquid", coin="LOW", raw_symbol="LOW", mark_px=100.0, funding_rate_h=0.00004, funding_apr_pct=35.04, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=1.0, next_funding_ms=ts_ms + 2_400_000),
        "SQ4H": cds.DexMarketQuote(dex="hyperliquid", coin="SQ4H", raw_symbol="SQ4H", mark_px=100.0, funding_rate_h=-0.00030, funding_apr_pct=-262.8, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=1.0, next_funding_ms=ts_ms + 2_400_000),
        "SQ4HT": cds.DexMarketQuote(dex="hyperliquid", coin="SQ4HT", raw_symbol="SQ4HT", mark_px=100.0, funding_rate_h=-0.00030, funding_apr_pct=-262.8, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=1.0, next_funding_ms=ts_ms + 2_400_000),
        "SQ8H": cds.DexMarketQuote(dex="hyperliquid", coin="SQ8H", raw_symbol="SQ8H", mark_px=100.0, funding_rate_h=-0.00030, funding_apr_pct=-262.8, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=1.0, next_funding_ms=ts_ms + 2_400_000),
    }
    cex_quotes = {
        "bybit": {
            "HIGH": cds.DexMarketQuote(dex="bybit", coin="HIGH", raw_symbol="HIGHUSDT", mark_px=100.0, funding_rate_h=0.00002, funding_apr_pct=17.52, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=4.0, next_funding_ms=ts_ms + 3_600_000),
            "LOW": cds.DexMarketQuote(dex="bybit", coin="LOW", raw_symbol="LOWUSDT", mark_px=100.0, funding_rate_h=0.00001, funding_apr_pct=8.76, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=4.0, next_funding_ms=ts_ms + 3_600_000),
            "SQ4H": cds.DexMarketQuote(dex="bybit", coin="SQ4H", raw_symbol="SQ4HUSDT", mark_px=100.08, funding_rate_h=-0.00005, funding_apr_pct=-43.8, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=4.0, next_funding_ms=ts_ms + 12_600_000),  # +8 bps mark basis (>5 bps)
            "SQ4HT": cds.DexMarketQuote(dex="bybit", coin="SQ4HT", raw_symbol="SQ4HTUSDT", mark_px=100.0, funding_rate_h=-0.00005, funding_apr_pct=-43.8, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=4.0, next_funding_ms=ts_ms + 5_400_000),  # 0 bps basis, 1.5h <= 2.5h to CEX settle
            "SQ8H": cds.DexMarketQuote(dex="bybit", coin="SQ8H", raw_symbol="SQ8HUSDT", mark_px=100.08, funding_rate_h=-0.00005, funding_apr_pct=-43.8, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=8.0, next_funding_ms=ts_ms + 5_400_000),
        }
    }

    def _book_fn(venue: str, sym: str, coin: str = "") -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        c = coin or sym.replace("USDT", "")
        if c in ("HIGH", "LOW"):
            # HL mid 100.075 vs CEX mid 100.0 -> book_mid_basis = +7.5 bps vs mark_basis = 0.0 bps -> 7.5 bps div
            return _deep_book(100.075 if venue == "hyperliquid" else 100.0)
        if c in ("SQ4H", "SQ8H"):
            return _deep_book(100.0 if venue == "hyperliquid" else 100.08)
        return _deep_book(100.0)

    cfg = cdx.CexDexPaperConfig(
        entry_apr_pct=20.0,
        max_slots=6,
        slot_notional_usd=2_500.0,
        child_clip_usd=2_500.0,
        min_persistence_ticks=2,
        min_streak_spacing_hours=0.2,
        max_book_mark_divergence_bps=5.0,
        enable_adaptive_book_mark_div=True,
        max_adaptive_book_mark_div_bps=15.0,
        allow_persistent_4h_squeeze=True,
        min_roe_excess_over_reserve_apr_pct=0.0,
        max_single_cex_venue_share=1.0,
        use_ewma_entry_gate=True,
        require_funding_interval_match_on_squeeze=True,
        min_tick_interval_ms=600_000,
    )
    res = cdx.run_cex_dex_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=ts_ms,
        hl_quotes=hl_quotes,
        cex_quotes_by_venue=cex_quotes,
        book_fetcher=_book_fn,
    )
    pos = res["state"]["positions"]
    assert "HIGH" in pos
    assert "LOW" not in pos
    assert "SQ4H" in pos
    assert "SQ4HT" in pos
    assert "SQ8H" not in pos


def test_cex_dex_underwater_roe_exit_and_streak_reset(tmp_path: Path) -> None:
    """Underwater ROE exit resets streak on nonqualifying ticks and exits only after consecutive qualifying ticks."""
    t0 = 1_796_250_000_000
    t1 = t0 + int(15.0 * 3_600_000)  # 15h held (>= 12h min)
    t2 = t1 + int(0.6 * 3_600_000)
    t3 = t2 + int(0.6 * 3_600_000)
    state_dir = tmp_path / "hl_cex_dex_uw"
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 25_000.0,
            "free_cash_usd": 23_750.0,
            "last_tick_ms": t1 - 1_800_000,
            "positions": {
                "TRAPPED": {
                    "coin": "TRAPPED",
                    "cex_venue": "bybit",
                    "cex_symbol": "TRAPPEDUSDT",
                    "short_hl": True,
                    "hl_sign": -1.0,
                    "cex_sign": 1.0,
                    "hl_notional_usd": 2_500.0,
                    "cex_notional_usd": 2_500.0,
                    "margin_locked_usd": 1_250.0,  # 2x capital efficiency -> 1.5% spread = 3% ROE << 11% Tier-0
                    "hl_margin_usd": 625.0,
                    "cex_margin_usd": 625.0,
                    "entry_hl_px": 100.0,
                    "entry_cex_px": 100.0,
                    "last_hl_px": 100.0,
                    "last_cex_px": 100.0,
                    "entry_spread_apr_pct": 40.0,
                    "ewma_spread_apr_pct": 1.5,
                    "opened_ms": t0,
                    "hours_held": 14.5,
                    "cum_funding_usd": 5.0,
                    "cum_cost_usd": 2.0,
                    "payback_achieved": True,
                }
            },
        },
    )
    cfg = cdx.CexDexPaperConfig(
        exit_apr_pct=-5.0,
        ewma_exit_apr_pct=-5.0,
        exit_ewma_half_life_hours=0.5,
        exit_confirm_ticks=2,
        min_streak_spacing_hours=0.4,
        enable_underwater_roe_exit=True,
        underwater_roe_exit_min_hold_hours=12.0,
        underwater_roe_exit_gap_apr_pct=3.0,
        underwater_roe_exit_cost_mult=1.5,
        reserve_benchmark_apr_pct=11.0,
        use_maker_fees=True,
        use_hl_maker_fee=True,
        hl_maker_fee_bps=1.0,
        cex_maker_fee_bps=1.0,
        rebalance_drag_bps=0.5,
        enforce_cex_settlement_clock=False,
        min_tick_interval_ms=600_000,
    )

    def _quotes(hl_apr: float) -> tuple[dict[str, cds.DexMarketQuote], dict[str, dict[str, cds.DexMarketQuote]]]:
        hl_h = hl_apr / (cds.HOURS_PER_YEAR * 100.0)
        return (
            {"TRAPPED": cds.DexMarketQuote(dex="hyperliquid", coin="TRAPPED", raw_symbol="TRAPPED", mark_px=100.0, funding_rate_h=hl_h, funding_apr_pct=hl_apr, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=1.0, next_funding_ms=t3 + 3_600_000)},
            {"bybit": {"TRAPPED": cds.DexMarketQuote(dex="bybit", coin="TRAPPED", raw_symbol="TRAPPEDUSDT", mark_px=100.0, funding_rate_h=0.0, funding_apr_pct=0.0, day_vol_usd=20_000_000.0, oi_usd=20_000_000.0, spread_bps=1.0, funding_interval_h=8.0, next_funding_ms=t3 + 18_000_000)}},
        )

    # Tick 1 (qualifying: low ROE ~3% < 11%-3%): streak advances to 1, stays open
    hq1, cq1 = _quotes(1.5)
    r1 = cdx.run_cex_dex_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t1, hl_quotes=hq1, cex_quotes_by_venue=cq1, book_fetcher=lambda *_: _deep_book(100.0), exit_only=True)
    assert "TRAPPED" in r1["state"]["positions"]
    assert r1["state"]["positions"]["TRAPPED"]["underwater_roe_streak"]["n"] == 1

    # Tick 2 (nonqualifying: spread recovers to +12% -> EWMA ~7.4% -> ROE ~14.8% > 11%): streak MUST reset!
    hq2, cq2 = _quotes(12.0)
    r2 = cdx.run_cex_dex_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t2, hl_quotes=hq2, cex_quotes_by_venue=cq2, book_fetcher=lambda *_: _deep_book(100.0), exit_only=True)
    assert "TRAPPED" in r2["state"]["positions"]
    assert "underwater_roe_streak" not in r2["state"]["positions"]["TRAPPED"]

    # Tick 3 (drops back low to -4% -> EWMA ~1.0% -> ROE ~2% < 8%: streak restarts at 1, does NOT exit early!)
    hq3, cq3 = _quotes(-4.0)
    r3 = cdx.run_cex_dex_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t3, hl_quotes=hq3, cex_quotes_by_venue=cq3, book_fetcher=lambda *_: _deep_book(100.0), exit_only=True)
    assert "TRAPPED" in r3["state"]["positions"]
    assert r3["state"]["positions"]["TRAPPED"]["underwater_roe_streak"]["n"] == 1

    # Tick 4 (second consecutive qualifying tick -> exits cleanly with underwater_roe_exit)
    t4 = t3 + int(0.6 * 3_600_000)
    r4 = cdx.run_cex_dex_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t4, hl_quotes=hq3, cex_quotes_by_venue=cq3, book_fetcher=lambda *_: _deep_book(100.0), exit_only=True)
    assert "TRAPPED" not in r4["state"]["positions"]
    trades_df = pd.read_parquet(state_dir / "trades.parquet")
    close_tr = trades_df[trades_df["action"] == "CLOSE"]
    assert len(close_tr) == 1
    assert str(close_tr.iloc[0]["reason"]).startswith("underwater_roe_exit(")


def test_hip3_short_sample_half_life_shrinkage_concave_slicing_and_gate_telemetry(tmp_path: Path) -> None:
    """HIP-3 curbs 6-sample Kendall bias, deploys full slot via concave slices on deep books (and falls back on thin books), and logs silent skip gates."""
    # 1. Half-life cold-sample shrinkage + uncentered zero-origin AR(1) shelf behavior:
    # A sign-flipping / zero-collapsing series has tiny uncentered persistence (<= 1.0h),
    # whereas min_samples=16 and shrink_short_samples=True shrink smoothly toward the prior.
    # Meanwhile a persistently positive oscillating carry shelf (40%/25%) no longer falsely collapses to 0.5h.
    flip_6 = [
        (1_000_000 + i * 1_800_000, 40.0 if i % 2 == 0 else -15.0)
        for i in range(6)
    ]
    hl_legacy = hp.estimate_carry_half_life_hours(flip_6, spread_apr=35.0, ewma_apr=35.0, default_half_life_hours=72.0, min_samples=6)
    hl_cold16 = hp.estimate_carry_half_life_hours(flip_6, spread_apr=35.0, ewma_apr=35.0, default_half_life_hours=72.0, min_samples=16, shrink_short_samples=True)
    assert hl_legacy <= 1.0
    assert hl_cold16 >= 60.0

    flip_16 = [
        (1_000_000 + i * 1_800_000, 40.0 if i % 2 == 0 else -15.0)
        for i in range(16)
    ]
    hl_raw16 = hp.estimate_carry_half_life_hours(flip_16, spread_apr=35.0, ewma_apr=35.0, default_half_life_hours=72.0, min_samples=16, shrink_short_samples=False)
    hl_shrunk16 = hp.estimate_carry_half_life_hours(flip_16, spread_apr=35.0, ewma_apr=35.0, default_half_life_hours=72.0, min_samples=16, shrink_short_samples=True)
    assert hl_raw16 <= 1.0
    assert hl_shrunk16 > 20.0

    shelf_16 = [
        (1_000_000 + i * 1_800_000, 40.0 if i % 2 == 0 else 25.0)
        for i in range(16)
    ]
    hl_shelf16 = hp.estimate_carry_half_life_hours(shelf_16, spread_apr=35.0, ewma_apr=35.0, default_half_life_hours=72.0, min_samples=16, shrink_short_samples=False, entry_apr_pct=20.0)
    assert hl_shelf16 >= 20.0

    # 2. Concave slicing deploys full $5,000 slot on deep book, falls back to $1,750 on thin book, and logs silent skip gates
    ts_ms = 1_796_314_200_000  # Thursday 2026-12-03 16:10 UTC (NY regular session)
    state_dir = tmp_path / "hl_hip3_paper"
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 25_000.0,
            "free_cash_usd": 25_000.0,
            "last_tick_ms": ts_ms - 1_800_000,
            "positions": {},
            "clean_streaks": {
                "DEEP:xyz:DEEP->flx:DEEP": {"n": 2, "first_ms": ts_ms - 7_200_000, "last_inc_ms": ts_ms - 1_800_000},
                "THIN:xyz:THIN->flx:THIN": {"n": 2, "first_ms": ts_ms - 7_200_000, "last_inc_ms": ts_ms - 1_800_000},
                "ORABLOCK:xyz:ORABLOCK->flx:ORABLOCK": {"n": 2, "first_ms": ts_ms - 7_200_000, "last_inc_ms": ts_ms - 1_800_000},
            },
            "spread_ewma": {
                "DEEP:xyz:DEEP->flx:DEEP": 65.0,
                "THIN:xyz:THIN->flx:THIN": 65.0,
                "ORABLOCK:xyz:ORABLOCK->flx:ORABLOCK": 65.0,
            },
        },
    )

    def _mk_mkt(sym: str, base: str, dex: str, fund_apr: float, ora_px: float = 100.0) -> hip3.Hip3BuilderMarket:
        fh = fund_apr / (cds.HOURS_PER_YEAR * 100.0)
        return hip3.Hip3BuilderMarket(
            dex=dex,
            dex_full_name=dex,
            full_symbol=sym,
            base_symbol=base,
            mark_px=100.0,
            oracle_px=ora_px,
            basis_vs_oracle_bps=(100.0 - ora_px) / ora_px * 1e4,
            funding_rate_h=fh,
            funding_apr_pct=fund_apr,
            day_vol_usd=5_000_000.0,
            oi_usd=2_000_000.0,
            only_isolated=False,
            max_leverage=10,
            growth_mode=True,
        )

    markets = [
        _mk_mkt("xyz:DEEP", "DEEP", "xyz", 75.0, 100.0),
        _mk_mkt("flx:DEEP", "DEEP", "flx", 10.0, 100.02),  # 2 bps oracle div
        _mk_mkt("xyz:THIN", "THIN", "xyz", 75.0, 100.0),
        _mk_mkt("flx:THIN", "THIN", "flx", 10.0, 100.02),
        _mk_mkt("xyz:ORABLOCK", "ORABLOCK", "xyz", 75.0, 100.0),
        _mk_mkt("flx:ORABLOCK", "ORABLOCK", "flx", 10.0, 100.12),  # 12 bps oracle div > 8.5 bps cap -> silent gate logged!
    ]

    def _hip3_book(sym: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        if "DEEP" in sym:
            return _deep_book(100.0, half_spread_bps=1.0, level_usd=25_000.0)  # $125k top-5 depth -> feasible concave slices
        return _deep_book(100.0, half_spread_bps=1.0, level_usd=500.0)  # $2.5k top-5 depth -> infeasible for $5k -> falls back to $1,750

    cfg = hp.Hip3PaperConfig(
        entry_apr_pct=20.0,
        max_slots=4,
        slot_notional_usd=5_000.0,
        child_clip_usd=1_750.0,
        enable_concave_child_slicing=True,
        max_oracle_div_bps=8.5,
        max_median_oracle_div_bps=8.5,
        min_clean_streak=2,
        min_streak_spacing_hours=0.2,
        block_off_hours_entries=False,
        min_roe_excess_over_reserve_apr_pct=0.0,
        half_life_min_samples=16,
        shrink_short_half_life=True,
        use_passive_alo=False,
        min_tick_interval_ms=600_000,
    )
    res = hp.run_hip3_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=ts_ms,
        markets=markets,
        book_fetcher=_hip3_book,
    )
    pos = res["state"]["positions"]
    assert "DEEP" in pos
    assert pos["DEEP"]["leg_notional_usd"] == pytest.approx(5_000.0)
    # Sliced IOC entry must incorporate concave_impact_bps (~1.8 bps on $125k depth), not only 0 bps child book slip
    assert float(pos["DEEP"]["entry_l2_slip_bps"]) >= 1.5
    assert "THIN" in pos
    assert pos["THIN"]["leg_notional_usd"] == pytest.approx(1_750.0)
    assert "ORABLOCK" not in pos
    ora_rej = [
        r for r in (res["state"].get("recent_gate_rejections") or [])
        if r.get("symbol") == "ORABLOCK" and r.get("reason_raw") == "oracle_div"
    ]
    assert len(ora_rej) >= 1
