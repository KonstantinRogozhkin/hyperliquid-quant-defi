"""Regression tests for Carry, Stat-Arb, HIP-3 & Boros activation audit fixes."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import hl_boros_fixed_funding as bff
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_micro_alpha_paper as ma
from hl_quant import hl_stat_arb_paper as sa


def _make_hip3_market(
    dex: str,
    base: str,
    *,
    mark_px: float,
    oracle_px: float,
    funding_apr_pct: float,
    oi_usd: float = 2_000_000.0,
    day_vol_usd: float = 1_000_000.0,
    growth_mode: bool = True,
    only_isolated: bool = False,
) -> hip3.Hip3BuilderMarket:
    return hip3.Hip3BuilderMarket(
        dex=dex,
        dex_full_name=dex,
        full_symbol=f"{dex}:{base}",
        base_symbol=base,
        mark_px=mark_px,
        oracle_px=oracle_px,
        basis_vs_oracle_bps=(mark_px - oracle_px) / oracle_px * 1e4 if oracle_px > 0 else 0.0,
        funding_rate_h=funding_apr_pct / (hip3.HOURS_PER_YEAR * 100.0),
        funding_apr_pct=funding_apr_pct,
        day_vol_usd=day_vol_usd,
        oi_usd=oi_usd,
        only_isolated=only_isolated,
        max_leverage=10.0,
        growth_mode=growth_mode,
        deployer_fee_scale=1.0,
        est_taker_fee_bps=0.90 if growth_mode else 4.5,
        est_maker_fee_bps=0.30 if growth_mode else 1.5,
    )


# --------------------------------------------------------------------------- 1. HIP-3 half-life shelf fixes


def test_hip3_persistent_shelf_below_min_samples_and_shrinkage_not_crushed_by_6h_prior() -> None:
    """Verified multi-hour persistent carry (e.g. NBIS 13h, SOXL 24h, BRENTOIL 21h) must not collapse to 6.0h."""
    t0 = 1_796_600_000_000
    # NBIS-like live series: 13 samples over 15.5h, every print >= 21% APR, mean ~35%
    nbis_vals = [40.4, 28.3, 36.5, 23.3, 21.2, 21.1, 29.7, 59.8, 26.6, 35.6, 33.4, 37.2, 35.6]
    nbis_hist = [[t0 + i * int(1.29 * 3_600_000), v] for i, v in enumerate(nbis_vals)]
    hl_nbis = hp.estimate_carry_half_life_hours(
        nbis_hist,
        spread_apr=35.6,
        ewma_apr=35.4,
        default_half_life_hours=6.0,
        min_samples=16,
        shrink_short_samples=True,
        entry_apr_pct=20.0,
    )
    assert hl_nbis >= 30.0
    assert hl_nbis / 12.2 >= 2.5

    # Strengthening persistent carry (ewma < 0.75 * spread_apr) must not be penalized to 4.0h
    soxl_hist = [[t0 + i * 2 * 3_600_000, 30.0 if i < 12 else 125.0] for i in range(13)]
    hl_soxl = hp.estimate_carry_half_life_hours(
        soxl_hist,
        spread_apr=125.0,
        ewma_apr=69.8,
        default_half_life_hours=6.0,
        min_samples=16,
        shrink_short_samples=True,
        entry_apr_pct=20.0,
    )
    assert hl_soxl >= 24.0

    # 16..23 sample persistent shelf (BRENTOIL-like) must not be dragged down by 6.0h prior shrinkage
    brent_hist = [[t0 + i * int(1.2 * 3_600_000), 48.0 if i % 2 == 0 else 36.0] for i in range(18)]
    hl_brent = hp.estimate_carry_half_life_hours(
        brent_hist,
        spread_apr=42.0,
        ewma_apr=45.0,
        default_half_life_hours=6.0,
        min_samples=16,
        shrink_short_samples=True,
        entry_apr_pct=20.0,
    )
    assert hl_brent >= 35.0

    # Truly decaying / sign-flipping series STILL collapses to short half-life
    flip_hist = [[t0 + i * 3_600_000, 55.0 if i % 2 == 0 else -12.0] for i in range(16)]
    hl_flip = hp.estimate_carry_half_life_hours(
        flip_hist,
        spread_apr=25.0,
        ewma_apr=22.0,
        default_half_life_hours=6.0,
        min_samples=16,
        shrink_short_samples=False,
        entry_apr_pct=20.0,
    )
    assert hl_flip <= 2.0


def test_hip3_paper_unblocks_persistent_nbis_while_upholding_oracle_and_off_hours_guards(tmp_path: Path) -> None:
    """Persistent NBIS opens with split-margin accounting, while >15 bps oracle div & off-hours remain blocked."""
    # Thu 2026-12-03 16:00 UTC (11:00 ET US RTH)
    ts_rth = int(datetime(2026, 12, 3, 16, 0, tzinfo=timezone.utc).timestamp() * 1000)
    nbis_key = "NBIS:xyz:NBIS->io:NBIS"
    hist = [[ts_rth - int((13 - i) * 1.25 * 3_600_000), 35.0 + (i % 3) * 4.0] for i in range(13)]
    state_dir = tmp_path / "hip3"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 50_000.0,
                "equity_usd": 50_000.0,
                "last_tick_ms": ts_rth - 3_600_000,
                "positions": {},
                "clean_streaks": {
                    nbis_key: {"n": 2, "first_ms": ts_rth - 7_200_000, "last_inc_ms": ts_rth - 3_600_000}
                },
                "ewma_apr_by_key": {nbis_key: 36.0},
                "apr_history_by_key": {nbis_key: hist},
            }
        ),
        encoding="utf-8",
    )
    mkts = [
        _make_hip3_market("xyz", "NBIS", mark_px=100.05, oracle_px=100.00, funding_apr_pct=40.0),
        _make_hip3_market("io", "NBIS", mark_px=100.00, oracle_px=100.00, funding_apr_pct=4.0),
        # Oracle divergence = 25 bps > 15 bps hard guard -> MUST be blocked
        _make_hip3_market("xyz", "DRAM", mark_px=100.25, oracle_px=100.25, funding_apr_pct=65.0),
        _make_hip3_market("io", "DRAM", mark_px=100.00, oracle_px=100.00, funding_apr_pct=5.0),
    ]

    def _book(sym: str):
        if sym == "xyz:NBIS":
            return ([(100.04, 500.0)], [(100.06, 500.0)])
        if sym == "io:NBIS":
            return ([(99.99, 500.0)], [(100.01, 500.0)])
        if sym == "xyz:DRAM":
            return ([(100.24, 500.0)], [(100.26, 500.0)])
        return ([(99.99, 500.0)], [(100.01, 500.0)])

    cfg = hp.Hip3PaperConfig(
        allowed_dexes=("xyz", "io"),
        require_growth_mode=True,
        default_expected_half_life_hours=6.0,
        half_life_min_samples=16,
        shrink_short_half_life=True,
        min_half_life_to_breakeven_ratio=2.5,
        credit_entry_basis_in_breakeven=False,
        funding_mean_reversion_discount=0.35,
        alo_adverse_selection_half_spread_mult=0.5,
        min_clean_streak=2,
        min_streak_spacing_hours=1.0,
        max_oracle_div_bps=8.5,
        max_median_oracle_div_bps=8.5,
        block_off_hours_entries=True,
    )
    res = hp.run_hip3_paper_tick(None, state_dir=state_dir, cfg=cfg, now_ms=ts_rth, markets=mkts, book_fetcher=_book)
    positions = res["state"]["positions"]
    assert "NBIS" in positions
    assert "DRAM" not in positions
    # Split-margin invariant: margin_locked == 2 * leg_notional / per_leg_leverage
    pos = positions["NBIS"]
    assert pos["margin_locked_usd"] == pytest.approx(2.0 * pos["leg_notional_usd"] / cfg.per_leg_leverage, abs=0.05)

    # Off-hours guard invariant (US_WEEKEND Saturday 14:00 UTC) must still block new equity entry
    ts_wknd = int(datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc).timestamp() * 1000)
    state_dir_wknd = tmp_path / "hip3_wknd"
    res_wknd = hp.run_hip3_paper_tick(
        None, state_dir=state_dir_wknd, cfg=cfg, now_ms=ts_wknd, markets=mkts[:2], book_fetcher=_book
    )
    assert res_wknd["state"]["positions"] == {}


# --------------------------------------------------------------------------- 2. Boros cross-venue EWMA contamination fix


def test_boros_scanner_does_not_stamp_hl_ewma_onto_non_hl_venues() -> None:
    """run_boros_fixed_funding_scan must not write hl_ewma_72h_floating_apr_pct onto Lighter/Bybit/KuCoin markets."""
    now_ms = int(time.time() * 1000)

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/apis/v1/assets" in url:
            return httpx.Response(200, json={"results": [{"tokenId": 1, "symbol": "WBTC", "usdPrice": 50000.0}]})
        if "/apis/v1/markets" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "marketId": 229,
                            "tokenId": 1,
                            "imData": {"name": "Hyperliquid BTC 25 Dec 2026", "symbol": "HYPERLIQUID-BTC-25DEC2026", "maturity": 1798156800},
                            "metadata": {"underlyingSymbol": "BTC", "isSpreadMarket": False, "fundingRateSymbol": "HYPERLIQUID-BTC"},
                            "data": {"timeToMaturity": 17 * 86400, "markApr": 0.077, "midApr": 0.077, "bestBid": 0.077, "bestAsk": 0.078, "floatingApr": 0.02, "notionalOI": 50.0, "volume24h": 10.0},
                        },
                        {
                            "marketId": 239,
                            "tokenId": 1,
                            "imData": {"name": "Lighter BTC 25 Dec 2026", "symbol": "LIGHTER-BTC-25DEC2026", "maturity": 1798156800},
                            "metadata": {"underlyingSymbol": "BTC", "isSpreadMarket": False, "fundingRateSymbol": "LIGHTER-BTC"},
                            "data": {"timeToMaturity": 17 * 86400, "markApr": 0.070, "midApr": 0.070, "bestBid": 0.0687, "bestAsk": 0.0728, "floatingApr": -0.0088, "notionalOI": 25.0, "volume24h": 8.0},
                        },
                    ]
                },
            )
        if "api.hyperliquid.xyz/info" in url:
            body = json.loads(request.content.decode("utf-8"))
            if body.get("type") == "fundingHistory":
                return httpx.Response(
                    200,
                    json=[{"time": now_ms - (24 - i) * 3_600_000, "fundingRate": "0.00001"} for i in range(24)],
                )
            return httpx.Response(200, json=[{"universe": []}, []])
        return httpx.Response(200, json=[])

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        snap = bff.run_boros_fixed_funding_scan(
            client,
            include_lighter_comparison=False,
            include_gate_comparison=False,
            include_funding_ewma=True,
            include_orderbook_vwap=False,
        )
    by_id = {m.market_id: m for m in snap.markets}
    assert by_id[229].hl_ewma_72h_floating_apr_pct is not None
    assert by_id[239].hl_ewma_72h_floating_apr_pct is None
    assert by_id[239].ewma_72h_floating_apr_pct is None


def test_boros_paper_ignores_stale_hl_ewma_on_lighter_self_heals_and_opens_short_yu(tmp_path: Path) -> None:
    """Lighter-BTC ignores stale hl_ewma_72h contamination, self-heals state, opens Short YU, and logs finite edge."""
    t0 = int(datetime(2026, 12, 7, 20, 0, tzinfo=timezone.utc).timestamp() * 1000)
    state_dir = tmp_path / "boros"
    state_dir.mkdir(parents=True, exist_ok=True)
    # Seed legacy state with HL-contaminated EWMA (8.5914) on Lighter-BTC market 239
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 25_000.0,
                "equity_usd": 25_000.0,
                "last_tick_ms": t0 - 3_600_000,
                "positions": {},
                "floating_ewma_by_market": {
                    "239": {"val": 8.5914, "last_ms": t0 - 3_600_000, "samples": 2},
                },
            }
        ),
        encoding="utf-8",
    )

    lighter_btc = {
        "market_id": 239,
        "name": "Lighter BTC 25 Dec 2026",
        "symbol": "LIGHTER-BTC-25DEC2026",
        "underlying": "BTC",
        "venue": "lighter",
        "is_spread_market": False,
        "is_hyperliquid": False,
        "is_actionable": True,
        "collateral_symbol": "WBTC",
        "days_to_maturity": 17.0,
        "mark_apr_pct": 7.03,
        "mid_apr_pct": 7.07,
        "best_bid_apr_pct": 6.87,
        "best_ask_apr_pct": 7.28,
        "floating_apr_pct": -0.88,
        "ewma_72h_floating_apr_pct": None,
        "ewma_14d_floating_apr_pct": None,
        # Stale contaminated field from older snapshot on disk
        "hl_ewma_72h_floating_apr_pct": 8.5914,
        "safe_margin_ratio": 0.025,
        "notional_oi": 1_256_835.0,
        "volume_24h": 421_447.0,
    }
    hl_eth_no_edge = {
        "market_id": 128,
        "name": "Hyperliquid ETH 25 Dec 2026",
        "symbol": "HYPERLIQUID-ETH-25DEC2026",
        "underlying": "ETH",
        "venue": "hyperliquid",
        "is_spread_market": False,
        "is_hyperliquid": True,
        "is_actionable": True,
        "collateral_symbol": "WETH",
        "days_to_maturity": 17.0,
        "mark_apr_pct": 7.25,
        "mid_apr_pct": 7.25,
        "best_bid_apr_pct": 7.24,
        "best_ask_apr_pct": 7.26,
        "floating_apr_pct": 7.32,
        "ewma_14d_floating_apr_pct": 5.64,
        "safe_margin_ratio": 0.025,
        "notional_oi": 10_000_000.0,
        "volume_24h": 1_000_000.0,
    }

    assert bp._extract_external_ewma_float(lighter_btc, is_spread_row=False, prefer_14d=True) is None
    assert bp._extract_external_ewma_float(hl_eth_no_edge, is_spread_row=False, prefer_14d=True) == pytest.approx(5.64)

    cfg = bp.BorosPaperConfig(
        max_slots=4,
        slot_notional_usd=10_000.0,
        min_days_to_maturity=10.0,
        max_days_to_maturity=60.0,
        min_entry_edge_apr_pct=6.0,
        min_spread_apr_pct=1.0,
        max_payback_ttm_share=0.35,
        use_term_ewma_exit_reference=True,
        allow_spot_fallback_when_ewma_cold=False,
        prefer_ewma_14d=True,
        use_market_cost_model=True,
        use_maker_entry_order=True,
        use_limit_exit_order=True,
        use_market_margin_ratio=True,
        include_perp_hedge_cost=False,
        scale_boros_fee_by_ttm=True,
        reserve_tier0_apr_pct=6.94,
    )

    # Tick 1: self-heals contaminated EWMA back to Lighter's -0.88% (samples=1, warming up)
    res1 = bp.run_boros_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        snapshot={"observed_at_ms": t0, "markets": [lighter_btc, hl_eth_no_edge]},
    )
    ew_239 = res1["state"]["floating_ewma_by_market"]["239"]
    assert ew_239["val"] == pytest.approx(-0.88, abs=1e-3)
    assert ew_239["source"] == "internal"
    assert ew_239["samples"] == 1
    # Ensure HL-ETH rejection logs finite edge instead of -inf%
    hl_eth_rej = [r for r in res1["state"]["recent_gate_rejections"] if r["symbol"] == "HYPERLIQUID-ETH-25DEC2026"]
    assert hl_eth_rej and "-inf" not in hl_eth_rej[-1]["detail"]

    # Tick 2 (+1h): Lighter-BTC reaches samples=2 with clean EWMA=-0.88% and opens Short YU (+7.75% edge)
    t1 = t0 + 3_600_000
    res2 = bp.run_boros_paper_tick(
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        snapshot={"observed_at_ms": t1, "markets": [lighter_btc, hl_eth_no_edge]},
    )
    assert "239" in res2["state"]["positions"]
    assert res2["state"]["positions"]["239"]["side"] == "short_yu"
    assert "128" not in res2["state"]["positions"]


# --------------------------------------------------------------------------- 3. Stat-Arb CLI envvar & guard invariants


def test_stat_arb_cli_honors_stationarity_min_rev_prob_envvar(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """run_hl_stat_arb_paper_tick.py directly honors HL_STAT_ARB_STATIONARITY_MIN_REV_PROB."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts/analytics/run_hl_stat_arb_paper_tick.py"
    spec = importlib.util.spec_from_file_location("run_hl_stat_arb_paper_tick_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    captured: dict[str, sa.StatArbPaperConfig] = {}

    def _fake_tick(*_args, cfg: sa.StatArbPaperConfig, **_kwargs):
        captured["cfg"] = cfg
        return {"status": "ok", "state": {"equity_usd": 100_000.0, "positions": {}}, "trades_this_tick": []}

    monkeypatch.setattr(mod.sa, "run_stat_arb_paper_tick", _fake_tick)
    monkeypatch.setenv("HL_STAT_ARB_STATIONARITY_MIN_REV_PROB", "0.52")
    runner = CliRunner()
    result = runner.invoke(mod.app, ["--state-dir", str(tmp_path / "sa")])
    assert result.exit_code == 0, result.output
    assert captured["cfg"].stationarity_min_reversion_prob == pytest.approx(0.52)


def test_stat_arb_gross_equity_cap_preserved_with_high_target_risk_usd() -> None:
    """max_pair_gross_equity_frac=0.25 strictly caps pair leg notional even with target_risk_usd=1900."""
    cfg = sa.StatArbPaperConfig(
        target_risk_usd=1900.0,
        slot_equity_frac=0.18,
        max_vol_scale=1.25,
        max_pair_gross_equity_frac=0.25,
    )
    ntl, _scale = sa.compute_vol_parity_notional_usd(
        0.025, cfg, base_slot_ntl=18_000.0, equity_usd=100_000.0
    )
    assert ntl == pytest.approx(12_500.0)


# --------------------------------------------------------------------------- 4. Micro-Alpha safety guards preserved


def test_micro_alpha_preserves_wide_spread_cap_and_settlement_entry_window(tmp_path: Path) -> None:
    """hl_micro_alpha_paper continues rejecting wide spreads (>25 bps) and off-window timestamps."""
    # :56:00 UTC inside entry window -> wide spread (42 bps > 25 bps) MUST reject
    ts_in_win = int(datetime(2026, 12, 7, 20, 56, 0, tzinfo=timezone.utc).timestamp() * 1000)
    snap = {
        "observed_at_ms": ts_in_win,
        "funding_micro": [
            {
                "coin": "AZTEC",
                "mark_px": 1.0,
                "funding_hourly_bps": 4.0,
                "funding_apr_pct": 350.0,
                "open_interest_usd": 5_000_000.0,
                "net_capture_5m_bps": 12.0,
                "net_capture_1m_bps": 10.0,
                "residual_vol_18m_bps": 30.0,
            }
        ],
        "clusters": [],
    }
    cfg = ma.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        enable_economic_spread_gate=True,
        settlement_max_spread_bps=25.0,
        settlement_spread_ev_mult=2.0,
        enable_oi_scaled_clip_gate=True,
        enable_adaptive_l2_clip=True,
        h2_bounce_enabled=False,
    )
    res_wide = ma.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "ma_wide",
        cfg=cfg,
        now_ms=ts_in_win,
        snapshot=snap,
        live_marks={"AZTEC": 1.0},
        live_funding_hourly_bps={"AZTEC": 4.0},
        live_oi_usd={"AZTEC": 5_000_000.0},
        live_bbo_spread_bps={"AZTEC": 42.0},
    )
    assert res_wide["state"]["settlement_positions"] == {}
    assert any(r["reason_raw"] == "wide_spread_hard_cap" for r in res_wide["state"]["recent_gate_rejections"])

    # :15:00 UTC outside :54:00..:59:45 window (idle, H2 bounce off) -> stays flat with zero false timing_gate spam
    ts_out_win = int(datetime(2026, 12, 7, 20, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    res_out = ma.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "ma_out",
        cfg=cfg,
        now_ms=ts_out_win,
        snapshot={**snap, "observed_at_ms": ts_out_win},
        live_marks={"AZTEC": 1.0},
        live_funding_hourly_bps={"AZTEC": 4.0},
        live_oi_usd={"AZTEC": 5_000_000.0},
        live_bbo_spread_bps={"AZTEC": 2.0},
    )
    assert res_out["state"]["settlement_positions"] == {}
    assert not any(r["reason_raw"] == "post_settlement_window" for r in res_out["state"]["recent_gate_rejections"])
