from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest
from typer.testing import CliRunner

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_boros_fixed_funding as bff
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_hip3_builder_arb as hip3_arb
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import scheduler as sched
from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.hl_telemetry_diagnostics import build_trades_payload

ROOT = Path(__file__).resolve().parents[1]


def _load_cli_app(rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.app


# ---------------------------------------------------------------------------
# Track C1: HIP-3 lighter:* zombie live-quote unwind & missing_streak spacing
# ---------------------------------------------------------------------------


def test_hip3_disabled_lighter_zombie_unwinds_at_live_quote_and_spaces_missing_streak(tmp_path: Path) -> None:
    """Open lighter:* positions still fetch live quotes & unwind with venue_disabled_policy when enable_lighter_rwa=False; missing_streak respects spacing."""
    t0 = 1_796_000_000_000
    st_dir = tmp_path / "hl_hip3_paper"
    st_dir.mkdir(parents=True, exist_ok=True)
    # Seed an existing legacy open position holding a lighter:* leg
    init_state = {
        "starting_capital_usd": 50_000.0,
        "equity_usd": 50_000.0,
        "hwm_equity_usd": 50_000.0,
        "last_tick_ms": t0,
        "positions": {
            "NVDA": {
                "base_symbol": "NVDA",
                "short_dex": "xyz",
                "long_dex": "lighter",
                "short_symbol": "xyz:NVDA",
                "long_symbol": "lighter:NVDA",
                "leg_notional_usd": 5_000.0,
                "notional_usd": 5_000.0,
                "margin_locked_usd": 2_500.0,
                "entry_short_px": 150.0,
                "entry_long_px": 150.0,
                "last_short_px": 150.0,
                "last_long_px": 150.0,
                "entry_spread_apr_pct": 25.0,
                "last_spread_apr_pct": 25.0,
                "opened_ms": t0 - 3_600_000,
                "hours_held": 1.0,
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
                "cum_cost_usd": 3.0,
                "missing_quote_ticks": 0,
                "low_spread_streak": 0,
            }
        },
    }
    (st_dir / "state.json").write_text(json.dumps(init_state), encoding="utf-8")

    # Live xyz market + live Lighter quote (price moved to 153 -> +$100 MTM on long lighter leg!)
    xyz_nvda = hip3_arb.Hip3BuilderMarket(
        dex="xyz",
        dex_full_name="xyz",
        full_symbol="xyz:NVDA",
        base_symbol="NVDA",
        mark_px=150.0,
        oracle_px=150.0,
        basis_vs_oracle_bps=0.0,
        funding_rate_h=0.00003,
        funding_apr_pct=26.28,
        day_vol_usd=10_000_000.0,
        oi_usd=5_000_000.0,
        only_isolated=False,
        max_leverage=10,
        growth_mode=True,
    )
    lighter_nvda = hip3_arb.Hip3BuilderMarket(
        dex="lighter",
        dex_full_name="lighter",
        full_symbol="lighter:NVDA",
        base_symbol="NVDA",
        mark_px=153.0,
        oracle_px=153.0,
        basis_vs_oracle_bps=0.0,
        funding_rate_h=0.0,
        funding_apr_pct=0.0,
        day_vol_usd=5_000_000.0,
        oi_usd=2_000_000.0,
        only_isolated=False,
        max_leverage=10,
        growth_mode=False,
    )
    cfg = hp.Hip3PaperConfig(
        enable_lighter_rwa=False,
        min_tick_interval_ms=0,
        min_streak_spacing_hours=4.0,
    )
    res = hp.run_hip3_paper_tick(
        None,
        state_dir=st_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        markets=[xyz_nvda, lighter_nvda],
        book_fetcher=lambda _sym: ([(150.0, 1000.0)], [(150.02, 1000.0)]),
    )
    assert "NVDA" not in res["state"]["positions"]
    close_rows = [t for t in res["trades"] if t.get("action") == "CLOSE"]
    assert len(close_rows) == 1
    assert close_rows[0]["exit_reason"] == "venue_disabled_policy"
    # Live MTM (+$100 on long lighter leg from 150->153) was realized at live prices, not zero!
    assert float(close_rows[0].get("basis_pnl_usd") or close_rows[0].get("net_pnl_usd") or 0.0) > 80.0

    # Cross-DEX missing_streak spacing: 2 ticks 30m apart with min_streak_spacing_hours=4.0 must NOT close at missing_ticks>=2
    cd_dir = tmp_path / "hl_cross_dex_missing"
    cd_dir.mkdir(parents=True, exist_ok=True)
    cd_state = {
        "starting_capital_usd": 50_000.0,
        "equity_usd": 50_000.0,
        "hwm_equity_usd": 50_000.0,
        "last_tick_ms": t0,
        "positions": {
            "SOL": {
                "coin": "SOL",
                "other_dex": "aster",
                "other_symbol": "SOLUSDT",
                "short_hl": False,
                "direction": "Long HL / Short Aster",
                "hl_sign": -1.0,
                "leg_notional_usd": 5_000.0,
                "notional_usd": 5_000.0,
                "hl_margin_usd": 2_000.0,
                "other_margin_usd": 2_000.0,
                "margin_locked_usd": 4_000.0,
                "entry_hl_px": 150.0,
                "entry_other_px": 150.0,
                "last_hl_px": 150.0,
                "last_other_px": 150.0,
                "opened_ms": t0 - 3_600_000,
                "hours_held": 1.0,
                "cum_funding_usd": 0.0,
                "cum_basis_mtm_usd": 0.0,
                "cum_cost_usd": 3.0,
                "entry_spread_apr_pct": 30.0,
                "live_spread_apr_pct": 30.0,
                "missing_quote_ticks": 0,
            }
        },
    }
    (cd_dir / "state.json").write_text(json.dumps(cd_state), encoding="utf-8")
    cd_cfg = cdp.CrossDexPaperConfig(
        max_missing_ticks=2,
        min_streak_spacing_hours=4.0,
        min_tick_interval_ms=0,
        enable_aster=True,
    )
    hl_only = {"SOL": cds.DexMarketQuote("hyperliquid", "SOL", "SOL", 150.0, 0.0, 0.0, 5e7, 5e7, 1.0)}
    # Aster venue is online (has BTC quote), only SOL quote is missing
    aster_online = {"BTC": cds.DexMarketQuote("aster", "BTC", "BTCUSDT", 50_000.0, 0.0, 0.0, 5e7, 5e7, 1.0)}
    r_m1 = cdp.run_cross_dex_paper_tick(None, state_dir=cd_dir, cfg=cd_cfg, now_ms=t0 + 1_800_000, hl_quotes=hl_only, lighter_quotes={}, aster_quotes=aster_online)
    assert "SOL" in r_m1["state"]["positions"]
    assert r_m1["state"]["positions"]["SOL"]["missing_quote_ticks"] == 1
    # 30 minutes later (< 4h spacing): missing_quote_ticks must NOT increment to 2 and prematurely close!
    r_m2 = cdp.run_cross_dex_paper_tick(None, state_dir=cd_dir, cfg=cd_cfg, now_ms=t0 + 3_600_000, hl_quotes=hl_only, lighter_quotes={}, aster_quotes=aster_online)
    assert "SOL" in r_m2["state"]["positions"]
    assert r_m2["state"]["positions"]["SOL"]["missing_quote_ticks"] == 1
    # 5 hours later (>= 4h spacing): increments to 2 and closes cleanly
    r_m3 = cdp.run_cross_dex_paper_tick(None, state_dir=cd_dir, cfg=cd_cfg, now_ms=t0 + 6 * 3_600_000, hl_quotes=hl_only, lighter_quotes={}, aster_quotes=aster_online)
    assert "SOL" not in r_m3["state"]["positions"]


# ---------------------------------------------------------------------------
# Track C2: MM Unstarvation + Deribit BTC DVOL > 60 MM-Only Guard
# ---------------------------------------------------------------------------


def test_mm_deribit_btc_dvol_guard_and_hip3_growth_fee_floor(tmp_path: Path) -> None:
    """Deribit BTC DVOL fetches/fails-open cleanly, widens 2x & cuts inv cap 0.25x above 60, halts above 75; HIP-3 Growth avoids double fee-subtraction."""
    t_now = 1_796_400_000_000

    # 1. Deribit DVOL fetch & fail-open
    def ok_handler(req: httpx.Request) -> httpx.Response:
        assert "get_volatility_index_data" in str(req.url)
        rows = [[t_now - (24 - h) * 3_600_000, 50.0, 52.0, 49.0, 50.0 + (15.0 if h == 24 else 0.0)] for h in range(25)]
        return httpx.Response(200, json={"result": {"data": rows}})

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as c_ok:
        dvol, ratio = mm.fetch_deribit_btc_dvol(c_ok, now_ms=t_now, cache_ttl_s=0.0)
    assert dvol == pytest.approx(65.0)
    assert ratio == pytest.approx(65.0 / 50.0, abs=1e-3)

    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(500))) as c_err:
        dvol_err, ratio_err = mm.fetch_deribit_btc_dvol(c_err, now_ms=t_now, cache_ttl_s=0.0)
    assert dvol_err is None and ratio_err is None

    # 2. compute_as_quotes DVOL regimes (crypto-proxy xyz:MSTR is BTC DVOL-sensitive; TradFi xyz:SILVER is decoupled)
    book = mm.L2BookSnapshot(
        coin="xyz:MSTR",
        observed_ms=t_now,
        best_bid=29.99,
        best_ask=30.01,
        bid_sz1=500.0,
        ask_sz1=500.0,
        imbalance5=0.0,
        mid_px=30.0,
        microprice=30.0,
        book_spread_bps=6.67,
    )
    spec = mm.AssetSpec(coin="xyz:MSTR", sz_decimals=2, max_leverage=10, growth_mode=True)
    params = mm.ASParams.mm_v31_hip3_growth(
        require_book_half_spread_ge_calibrated=False,
        max_inventory_usd=1_000.0,
        base_order_usd=100.0,
        clamp_to_bbo=False,
    )
    q_norm = mm.compute_as_quotes(book, spec, inventory_sz=10.0, sigma_tau_bps=4.0, params=params, btc_dvol=None)
    assert q_norm.halt_reason is None
    assert q_norm.bid_px is not None and q_norm.ask_px is not None

    # At dvol=65 (>60): max_inv shrinks from $1,000 -> $250, so $300 existing long (10 * $30) triggers reduce-only unwind + 2x spread!
    q_warn = mm.compute_as_quotes(book, spec, inventory_sz=10.0, sigma_tau_bps=4.0, params=params, btc_dvol=65.0)
    assert q_warn.halt_reason is None
    assert q_warn.bid_px is None and q_warn.ask_reduce_only is True
    q_warn_flat = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=params, btc_dvol=65.0)
    q_norm_flat = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=params, btc_dvol=45.0)
    assert q_warn_flat.half_spread_bps == pytest.approx(2.0 * q_norm_flat.half_spread_bps, rel=0.05)

    # At dvol=78 (>75): full MM halt on crypto-proxy xyz:MSTR, while TradFi commodity xyz:SILVER keeps quoting cleanly
    q_halt = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=params, btc_dvol=78.0)
    assert q_halt.halt_reason is not None and q_halt.halt_reason.startswith("btc_dvol_halt:")
    assert q_halt.bid_px is None and q_halt.ask_px is None
    silver_book = mm.L2BookSnapshot(
        coin="xyz:SILVER",
        observed_ms=t_now,
        best_bid=29.99,
        best_ask=30.01,
        bid_sz1=500.0,
        ask_sz1=500.0,
        imbalance5=0.0,
        mid_px=30.0,
        microprice=30.0,
        book_spread_bps=6.67,
    )
    silver_spec = mm.AssetSpec(coin="xyz:SILVER", sz_decimals=2, max_leverage=10, growth_mode=True)
    q_silver = mm.compute_as_quotes(silver_book, silver_spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=params, btc_dvol=78.0)
    assert q_silver.halt_reason is None and q_silver.bid_px is not None and q_silver.ask_px is not None

    # 3. HIP-3 Growth calibration floor avoids double fee subtraction when cal_coin["maker_fee_bps"] == 0.30
    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_payload = {
        "xyz:SILVER": {
            "coin": "xyz:SILVER",
            "calibration_ok": True,
            "observed_at_ms": t_now - 60_000,
            "implied_min_half_spread_bps": 2.30,  # already calibrated at 0.30 bps Growth fee!
            "maker_fee_bps": 0.30,
            "adverse_term_bps": 2.00,
            "empirical_sigma_tau_bps": 3.0,
            "kappa": 0.5,
        }
    }
    (cal_dir / "calibration.json").write_text(json.dumps(cal_payload), encoding="utf-8")
    snap = {"xyz:SILVER": ([(29.997, 500.0)], [(30.003, 500.0)])}  # 2.0 bps full book spread (1.0 bps half < 2.55 cal floor)
    res_mm = mm.run_mm_paper_queue_tick(
        tmp_path,
        coins=("xyz:SILVER",),
        snapshots=snap,
        params=params,
        now_ms=t_now,
        growth_mode_by_coin={"xyz:SILVER": True},
        btc_dvol=48.0,
        btc_dvol_24h_ratio=1.02,
    )
    s_ag = res_mm["summaries"]["xyz:SILVER"]
    assert s_ag.get("halt_reason") is None and s_ag.get("pause_reason") is None  # NOT starved by compressed_book_spread!
    # Must be >= 2.30 + 0.25 = 2.55 (no spurious -1.20 double-subtraction down to 1.10!)
    assert s_ag["avg_half_spread_bps"] >= 2.55 - 1e-6
    assert res_mm["btc_dvol"] == pytest.approx(48.0)

    # Scheduler wires --no-require-book-half-spread-ge-calibrated while CLI parses cleanly
    jobs = {j.name: j for j in sched.build_job_specs()}
    mm_cmd = jobs["mm_paper_queue"].build_command(ROOT, tmp_path, False)
    assert "--no-require-book-half-spread-ge-calibrated" in mm_cmd
    assert CliRunner().invoke(_load_cli_app("scripts/analytics/run_hl_mm_paper_tick.py"), ["--help"]).exit_code == 0


# ---------------------------------------------------------------------------
# Track C3: Pendle Boros Sandbox 9-Bug Repair (True IM, Solo CEX, L2, HTM, Doctor INV-05)
# ---------------------------------------------------------------------------


def test_boros_true_im_l2_orderbook_asym_gating_telemetry_and_doctor_inv05(tmp_path: Path) -> None:
    """Verify true on-chain Boros IM, collateral_usd_px L2 VWAP, A2-Asym venue/slot/HYPE caps, continuous settleFee, trade telemetry, and INV-05."""
    t0 = 1_796_000_000_000

    # 1. True on-chain Boros IM formula + solo CEX scan filter + L2 VWAP (collateral_usd_px convention!)
    raw_hl_btc = {
        "marketId": 241,
        "tokenId": 3,
        "imData": {"name": "Hyperliquid BTC 25 Dec 2026", "symbol": "HYPERLIQUID-BTC-25DEC2026", "maturity": 1_798_156_800, "marginFloor": 0.06},
        "config": {"kIM": "645161290322580645", "tThresh": 604800, "takerFee": "500000000000000"},  # 5 bps
        "extConfig": {"settleFeeRate": "1000000000000000"},  # 0.10%/yr
        "metadata": {"underlyingSymbol": "BTC", "fundingRateSymbol": "hl-btc", "maxLeverage": 1.55, "isSpreadMarket": False},
        "data": {
            "timeToMaturity": 30 * 86_400,
            "markApr": 0.08,
            "midApr": 0.08,
            "bestBid": 0.079,
            "bestAsk": 0.081,
            "floatingApr": 0.11,
            "notionalOI": 6_000_000.0,
            "volume24h": 1_200_000.0,
            "assetMarkPrice": 50_000.0,
        },
    }
    raw_gate_eth = {
        "marketId": 228,
        "tokenId": 2,  # WETH collateral ($2,500)
        "imData": {"name": "Gate ETHUSDT 25 Dec 2026", "symbol": "GATE-ETHUSDT-25DEC2026", "maturity": 1_798_156_800, "marginFloor": 0.06},
        "config": {"kIM": "645161290322580645", "tThresh": 604800, "takerFee": "500000000000000"},
        "extConfig": {"settleFeeRate": "1000000000000000"},
        "metadata": {"underlyingSymbol": "ETH", "fundingRateSymbol": "gate-eth", "maxLeverage": 1.55, "isSpreadMarket": False},
        "data": {
            "timeToMaturity": 30 * 86_400,
            "markApr": 0.09,
            "midApr": 0.09,
            "bestBid": 0.092,
            "bestAsk": 0.094,
            "floatingApr": 0.06,
            "notionalOI": 500.0,  # 500 WETH = $1.25M OI (>= $500k)
            "volume24h": 100.0,   # 100 WETH = $250k vol (>= $50k)
            "assetMarkPrice": 2_500.0,
        },
    }
    raw_thin_okx = {
        **raw_gate_eth,
        "marketId": 299,
        "imData": {"name": "OKX SOLUSDT 25 Dec 2026", "symbol": "OKX-SOLUSDT-25DEC2026", "maturity": 1_798_156_800, "marginFloor": 0.06},
        "metadata": {"underlyingSymbol": "SOL", "fundingRateSymbol": "okx-sol", "maxLeverage": 1.55, "isSpreadMarket": False},
        "data": {**raw_gate_eth["data"], "notionalOI": 50.0, "volume24h": 5.0},  # $125k OI < $500k -> filtered out!
    }

    def boros_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/apis/v1/assets" in url:
            return httpx.Response(200, json={"results": [{"tokenId": 2, "symbol": "WETH", "usdPrice": 2500.0}, {"tokenId": 3, "symbol": "USDT0", "usdPrice": 1.0}]})
        if "/apis/v1/markets/order-book" in url:
            # For USDT0 (id=241): sz=30,000 * 1e18 -> $30k at collateral_usd_px=$1 (if mistakenly using assetMarkPrice=$50k would distort!)
            # For WETH (id=228): sz=12 * 1e18 -> $30k at collateral_usd_px=$2,500
            mid_param = int(req.url.params.get("marketId") or 0)
            sz_raw = str(int((30_000 if mid_param == 241 else 12) * 1e18))
            return httpx.Response(200, json={"long": {"ia": [800], "sz": [sz_raw]}, "short": {"ia": [810], "sz": [sz_raw]}})
        if "/apis/v1/markets" in url:
            return httpx.Response(200, json={"results": [raw_hl_btc, raw_gate_eth, raw_thin_okx]})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(boros_handler)) as c:
        snap = bff.run_boros_fixed_funding_scan(
            c,
            include_lighter_comparison=False,
            include_gate_comparison=False,
            include_funding_ewma=False,
            include_solo_cex_markets=True,
            include_orderbook_vwap=True,
        )
    by_id = {m.market_id: m for m in snap.markets}
    assert 241 in by_id and 228 in by_id and 299 in by_id
    assert by_id[228].is_actionable is True
    # Thin solo CEX market (<$500k OI) is retained in snapshot for live valuation of open positions, but marked non-actionable for new entries!
    assert by_id[299].is_actionable is False
    m_btc = by_id[241]
    assert m_btc.venue == "hyperliquid"
    assert m_btc.taker_fee_bps == pytest.approx(5.0)
    assert m_btc.settle_fee_apr_pct == pytest.approx(0.10)
    assert m_btc.safe_margin_ratio is not None and 0.025 <= m_btc.safe_margin_ratio < 0.08
    assert m_btc.bid_vwap_25k_apr_pct == pytest.approx(8.0)
    assert m_btc.ask_vwap_25k_apr_pct == pytest.approx(8.1)
    assert m_btc.l2_half_spread_apr_pct == pytest.approx(0.05)

    # 2. Asymmetric venue gating, HYPE $10k cap, continuous settleFee, HTM maturity + telemetry + INV-05
    cfg = bp.BorosPaperConfig(
        starting_capital_usd=25_000.0,
        max_slots=4,
        max_hl_slots=2,
        max_cex_slots=2,
        slot_notional_usd=25_000.0,
        hype_max_slot_notional_usd=10_000.0,
        min_days_to_maturity=10.0,
        max_days_to_maturity=60.0,
        min_entry_edge_apr_pct=1.5,
        cex_min_entry_edge_apr_pct=1.0,
        min_spread_apr_pct=1.0,
        base_edge_apr_pct=1.0,
        jump_buffer_apr_pct=0.25,
        max_payback_ttm_share=0.35,
        min_locked_roe_excess_over_tier0_pct=3.0,
        reserve_tier0_apr_pct=7.0,
        hold_to_maturity=True,
        enable_roll_down_exit=False,
        enable_underwater_legacy_exit=False,
        allow_spread_markets=False,
        block_cex_long_yu=True,
        prefer_ewma_14d=True,
        use_term_ewma_exit_reference=True,
        use_market_margin_ratio=True,
        use_market_cost_model=True,
        enable_settle_fee_accrual=True,
        use_maker_entry_order=True,
        use_limit_exit_order=True,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
    )
    snap_markets = [
        # Spread market -> MUST be rejected (allow_spread_markets=False)
        {
            "market_id": 242, "venue": "spread", "symbol": "HL-GATE-ETH", "name": "HL - Gate ETH", "underlying": "ETH",
            "is_spread_market": True, "is_hyperliquid": True, "days_to_maturity": 30.0, "is_actionable": True,
            "mark_apr_pct": 3.0, "best_bid_apr_pct": 2.9, "best_ask_apr_pct": 3.1, "floating_apr_pct": 12.0,
            "ewma_14d_floating_apr_pct": 12.0, "safe_margin_ratio": 0.03,
        },
        # Solo CEX Long YU candidate (ask 4% < float 9%) -> MUST be blocked (block_cex_long_yu=True)
        {
            "market_id": 251, "venue": "binance", "symbol": "BINANCE-ETH-DEC", "name": "Binance ETH", "underlying": "ETH",
            "is_spread_market": False, "is_hyperliquid": False, "days_to_maturity": 30.0, "is_actionable": True,
            "mark_apr_pct": 4.0, "best_bid_apr_pct": 3.9, "best_ask_apr_pct": 4.0, "floating_apr_pct": 9.0,
            "ewma_14d_floating_apr_pct": 9.0, "safe_margin_ratio": 0.03,
        },
        # Solo CEX Short YU candidate (bid 9.5% > float 6.0% -> edge 3.5%) -> OPENS at $25,000!
        {
            "market_id": 228, "venue": "gate", "symbol": "GATE-ETH-DEC", "name": "Gate ETH", "underlying": "ETH",
            "is_spread_market": False, "is_hyperliquid": False, "days_to_maturity": 30.0, "is_actionable": True,
            "mark_apr_pct": 9.5, "best_bid_apr_pct": 9.5, "best_ask_apr_pct": 9.7, "floating_apr_pct": 6.0,
            "ewma_14d_floating_apr_pct": 6.0, "safe_margin_ratio": 0.035, "collateral_symbol": "WETH",
            "taker_fee_bps": 5.0, "settle_fee_apr_pct": 0.10, "l2_half_spread_apr_pct": 0.10,
        },
        # HL HYPE Long YU candidate (ask 6.0% < float 11.0% -> edge 5.0%) -> OPENS capped at $10,000!
        {
            "market_id": 245, "venue": "hyperliquid", "symbol": "HL-HYPE-DEC", "name": "Hyperliquid HYPE", "underlying": "HYPE",
            "is_spread_market": False, "is_hyperliquid": True, "days_to_maturity": 30.0, "is_actionable": True,
            "mark_apr_pct": 6.0, "best_bid_apr_pct": 5.8, "best_ask_apr_pct": 6.0, "floating_apr_pct": 11.0,
            "ewma_14d_floating_apr_pct": 11.0, "safe_margin_ratio": 0.03, "collateral_symbol": "USDT0",
            "taker_fee_bps": 5.0, "settle_fee_apr_pct": 0.10, "l2_half_spread_apr_pct": 0.10,
        },
    ]
    b_dir = tmp_path / "hl_boros_paper"
    r0 = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t0, snapshot={"observed_at_ms": t0, "markets": snap_markets})
    pos = r0["state"]["positions"]
    assert set(pos.keys()) == {"228", "245"}
    assert pos["228"]["side"] == "short_yu" and pos["228"]["notional_usd"] == pytest.approx(25_000.0)
    assert pos["245"]["side"] == "long_yu" and pos["245"]["notional_usd"] == pytest.approx(10_000.0)
    assert "spread_market_disabled" in (r0["state"].get("boros_gate_rejections_detail") or {})

    # Advance 28 days (only 2 days left before expiry): settles continuous settle_fee AND passes Doctor INV-05!
    t_near = t0 + 28 * 86_400_000
    snap_near = [{**m, "days_to_maturity": 2.0} for m in snap_markets]
    r_near = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t_near, snapshot={"observed_at_ms": t_near, "markets": snap_near})
    assert set(r_near["state"]["positions"].keys()) == {"228", "245"}
    assert r_near["state"]["positions"]["228"]["cum_settle_fee_usd"] > 0.0

    # Doctor INV-05 check on open HTM positions in their final 2 days: must PASS using hours_to_maturity_at_entry!
    invariants, _, _ = evaluate_system_invariants(tmp_path, now_ms=t_near)
    inv05 = next(x for x in invariants if x["id"] == "INV-05")
    assert inv05["status"] == "PASS", inv05

    # Settle at maturity -> verify explicit telemetry fields & entry_spread_apr == entry_edge_apr_pct (not entry_fixed_apr_pct!)
    t_mat = t0 + 30 * 86_400_000
    snap_mat = [{**m, "days_to_maturity": 0.0} for m in snap_markets]
    r_mat = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t_mat, snapshot={"observed_at_ms": t_mat, "markets": snap_mat})
    assert r_mat["state"]["positions"] == {}
    closed_rows = [t for t in r_mat["trades"] if t["action"] == "CLOSE"]
    assert len(closed_rows) == 2
    for row in closed_rows:
        assert row["reason"] == "maturity_settlement"
        assert "funding_pnl_usd" in row and "basis_pnl_usd" in row and "settle_fee_usd" in row
        assert row["entry_spread_apr_pct"] == pytest.approx(row["entry_edge_apr_pct"])
        assert row["entry_spread_apr_pct"] != pytest.approx(row["entry_fixed_apr_pct"])
        assert row["hours_to_maturity_at_entry"] == pytest.approx(720.0)

    # build_trades_payload must report entry_spread_apr == entry_edge_apr_pct (NOT entry_fixed_apr_pct!)
    tr_payload = build_trades_payload(tmp_path, strategy="boros_paper", status="closed")
    by_sym = {t["pair"]: t for t in tr_payload["trades"]}
    assert by_sym["GATE-ETH-DEC"]["entry_spread_apr"] == pytest.approx(3.5, abs=0.05)
    assert by_sym["HL-HYPE-DEC"]["entry_spread_apr"] == pytest.approx(5.0, abs=0.05)

    # Verify scheduler wires A2-Asym Boros flags + 15-trade sandbox gate & CLI parses cleanly
    jobs = {j.name: j for j in sched.build_job_specs()}
    br_cmd = jobs["boros_paper"].build_command(ROOT, tmp_path, False)
    assert "--no-roll-down-exit" in br_cmd and "--no-underwater-legacy-exit" in br_cmd
    assert "--no-allow-spread-markets" in br_cmd and "--block-cex-long-yu" in br_cmd
    assert "--slot-notional-usd" in br_cmd and "25000" in br_cmd
    assert "--hype-max-slot-notional-usd" in br_cmd and "10000" in br_cmd
    assert CliRunner().invoke(_load_cli_app("scripts/analytics/run_hl_boros_paper_tick.py"), ["--help"]).exit_code == 0
    assert isinstance(pd.read_parquet(b_dir / "trades.parquet"), pd.DataFrame)


def test_pr138_codex_regressions_nav_guard_settle_fee_cex_retention_and_ws_dvol_refresh(tmp_path: Path) -> None:
    """PR #138 Codex regressions: NAV guard rolls back settle fees, thin CEX quotes stay valued without missing_quote, and persistent WS refreshes DVOL."""
    import asyncio
    import time

    t0 = 1_796_000_000_000

    # 1 & 2. Open solo CEX position, verify OI drop below $500k keeps live valuation without missing_quote,
    # and verify NAV guard rollback resets tick_costs_usd (no double-charged settle fees).
    cfg = bp.BorosPaperConfig(
        starting_capital_usd=25_000.0,
        max_slots=4,
        max_hl_slots=2,
        max_cex_slots=2,
        slot_notional_usd=25_000.0,
        min_days_to_maturity=10.0,
        max_days_to_maturity=60.0,
        min_entry_edge_apr_pct=1.5,
        cex_min_entry_edge_apr_pct=1.0,
        min_spread_apr_pct=1.0,
        base_edge_apr_pct=1.0,
        jump_buffer_apr_pct=0.25,
        max_payback_ttm_share=0.35,
        min_locked_roe_excess_over_tier0_pct=3.0,
        reserve_tier0_apr_pct=7.0,
        hold_to_maturity=True,
        enable_roll_down_exit=False,
        enable_underwater_legacy_exit=False,
        allow_spread_markets=False,
        block_cex_long_yu=True,
        prefer_ewma_14d=True,
        use_term_ewma_exit_reference=True,
        use_market_margin_ratio=True,
        use_market_cost_model=True,
        enable_settle_fee_accrual=True,
        use_maker_entry_order=True,
        use_limit_exit_order=True,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
        max_missing_ticks=2,
        max_tick_nav_jump_pct=2.0,
    )
    mkt_open = {
        "market_id": 228, "venue": "gate", "symbol": "GATE-ETH-DEC", "name": "Gate ETH", "underlying": "ETH",
        "is_spread_market": False, "is_hyperliquid": False, "days_to_maturity": 30.0, "is_actionable": True,
        "notional_oi": 1_200_000.0, "volume_24h": 250_000.0,
        "mark_apr_pct": 9.5, "best_bid_apr_pct": 9.5, "best_ask_apr_pct": 9.7, "floating_apr_pct": 6.0,
        "ewma_14d_floating_apr_pct": 6.0, "safe_margin_ratio": 0.035, "collateral_symbol": "USDT0",
        "taker_fee_bps": 5.0, "settle_fee_apr_pct": 0.50, "l2_half_spread_apr_pct": 0.10,
    }
    mkt_thin_new = {
        **mkt_open, "market_id": 299, "symbol": "OKX-SOL-DEC", "venue": "okx", "underlying": "SOL",
        "is_actionable": True, "notional_oi": 100_000.0, "volume_24h": 10_000.0,  # below CEX floor!
    }
    b_dir = tmp_path / "hl_boros_codex"
    r0 = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t0, snapshot={"observed_at_ms": t0, "markets": [mkt_open, mkt_thin_new]})
    assert set(r0["state"]["positions"].keys()) == {"228"}  # 299 rejected by solo-CEX floor

    # Now market 228 OI dips below $500k (is_actionable=False) for 4 consecutive ticks: must stay open & valued, never missing_quote!
    mkt_dipped = {**mkt_open, "is_actionable": False, "notional_oi": 200_000.0, "volume_24h": 20_000.0}
    for k in range(1, 5):
        tk = t0 + k * 3_600_000
        rk = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=tk, snapshot={"observed_at_ms": tk, "markets": [mkt_dipped]})
        assert "228" in rk["state"]["positions"]
        assert rk["state"]["positions"]["228"]["missing_ticks"] == 0

    eq_before_jump = rk["state"]["equity_usd"]
    costs_before_jump = rk["state"]["cum_costs_usd"]

    # Inject huge bogus mark_apr spike that trips NAV guard (> 2% jump): tick_costs_usd (settle fee) MUST roll back!
    t_jump = t0 + 5 * 3_600_000
    mkt_jump = {**mkt_dipped, "mark_apr_pct": 150.0}
    r_jump = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t_jump, snapshot={"observed_at_ms": t_jump, "markets": [mkt_jump]})
    assert r_jump["state"]["nav_guard_triggered"] is True
    assert r_jump["tick"]["tick_costs_usd"] == pytest.approx(0.0)
    assert r_jump["state"]["cum_costs_usd"] == pytest.approx(costs_before_jump)
    assert r_jump["state"]["equity_usd"] == pytest.approx(eq_before_jump)

    # 3. Persistent WS loop refreshes BTC DVOL via btc_dvol_refresher mid-session!
    ws_root = tmp_path / "ws_dvol_refresh"
    cal_dir = ws_root / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "xyz:MSTR": {
                    "coin": "xyz:MSTR",
                    "calibration_ok": True,
                    "observed_at_ms": t0 - 60_000,
                    "implied_min_half_spread_bps": 2.0,
                    "maker_fee_bps": 0.30,
                    "adverse_term_bps": 1.70,
                    "empirical_sigma_tau_bps": 3.0,
                    "kappa": 0.5,
                }
            }
        ),
        encoding="utf-8",
    )
    refresh_calls = {"n": 0}

    def _dvol_refresher() -> tuple[float | None, float | None]:
        refresh_calls["n"] += 1
        return (80.0, 1.35)

    def _msg_stream():
        yield {
            "channel": "l2Book",
            "data": {"coin": "xyz:MSTR", "time": t0, "levels": [[{"px": "29.99", "sz": "500"}], [{"px": "30.01", "sz": "500"}]]},
        }
        time.sleep(0.08)
        yield {
            "channel": "l2Book",
            "data": {"coin": "xyz:MSTR", "time": t0 + 500, "levels": [[{"px": "29.99", "sz": "500"}], [{"px": "30.01", "sz": "500"}]]},
        }

    ws_params = mm.ASParams.mm_v31_hip3_growth(require_book_half_spread_ge_calibrated=False)
    res_ws = asyncio.run(
        mm.run_mm_paper_ws_loop(
            ws_root,
            coins=("xyz:MSTR",),
            params=ws_params,
            ws_messages=_msg_stream(),
            growth_mode_by_coin={"xyz:MSTR": True},
            btc_dvol=45.0,
            btc_dvol_24h_ratio=1.0,
            btc_dvol_refresher=_dvol_refresher,
            dvol_refresh_sec=0.05,
        )
    )
    assert refresh_calls["n"] >= 1
    assert res_ws["btc_dvol"] == pytest.approx(80.0)
    assert str(res_ws["summaries"]["xyz:MSTR"]["halt_reason"]).startswith("btc_dvol_halt:")


def test_pr138_round2_ewma14_open_pos_dvol_queue_cap_and_boros_settle_fee_telemetry(tmp_path: Path) -> None:
    """PR #138 round-2 Codex regressions: prefer_ewma_14d persists for open Boros positions, queue sim honors reduced DVOL inv cap, and closed Boros telemetry reconciles settle_fee_usd."""
    t0 = 1_796_000_000_000

    # 1 & 3. Open Boros position with BOTH ewma_72h (2.0%) and ewma_14d (11.5%) + continuous settle_fee:
    # next tick must keep ewma_14d (11.5%) on the open position, AND maturity close must report
    # round_trip_cost_usd including settle_fee_usd so gross_alpha - round_trip_cost_usd == net_pnl_usd!
    cfg_b = bp.BorosPaperConfig(
        starting_capital_usd=25_000.0,
        max_slots=2,
        slot_notional_usd=25_000.0,
        min_days_to_maturity=10.0,
        max_days_to_maturity=60.0,
        min_entry_edge_apr_pct=1.5,
        min_spread_apr_pct=1.0,
        base_edge_apr_pct=1.0,
        jump_buffer_apr_pct=0.25,
        max_payback_ttm_share=0.35,
        min_locked_roe_excess_over_tier0_pct=3.0,
        reserve_tier0_apr_pct=7.0,
        hold_to_maturity=True,
        enable_roll_down_exit=False,
        enable_underwater_legacy_exit=False,
        prefer_ewma_14d=True,
        use_term_ewma_exit_reference=True,
        use_market_margin_ratio=True,
        use_market_cost_model=True,
        enable_settle_fee_accrual=True,
        use_maker_entry_order=True,
        use_limit_exit_order=True,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
    )
    mkt_both = {
        "market_id": 241, "venue": "hyperliquid", "symbol": "HL-BTC-DEC", "name": "Hyperliquid BTC", "underlying": "BTC",
        "is_spread_market": False, "is_hyperliquid": True, "days_to_maturity": 30.0, "is_actionable": True,
        "mark_apr_pct": 6.0, "best_bid_apr_pct": 5.9, "best_ask_apr_pct": 6.0, "floating_apr_pct": 11.5,
        "ewma_72h_floating_apr_pct": 2.0, "ewma_14d_floating_apr_pct": 11.5,
        "safe_margin_ratio": 0.03, "collateral_symbol": "USDT0",
        "taker_fee_bps": 5.0, "settle_fee_apr_pct": 0.10, "l2_half_spread_apr_pct": 0.05,
    }
    b_dir = tmp_path / "hl_boros_paper"
    r_open = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg_b, now_ms=t0, snapshot={"observed_at_ms": t0, "markets": [mkt_both]})
    assert "241" in r_open["state"]["positions"]
    # Advance 10 days: open position MUST still track 14d EWMA (11.5%), NOT revert to 72h (2.0%)!
    t1 = t0 + 10 * 86_400_000
    r_mid = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg_b, now_ms=t1, snapshot={"observed_at_ms": t1, "markets": [{**mkt_both, "days_to_maturity": 20.0}]})
    assert r_mid["state"]["positions"]["241"]["ewma_floating_apr_pct"] == pytest.approx(11.5)
    # Close at maturity (entry_cost=0 on USDT0 maker, exit_cost=0 at maturity, ONLY settle_fee_usd > 0!)
    t2 = t0 + 30 * 86_400_000
    r_cls = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg_b, now_ms=t2, snapshot={"observed_at_ms": t2, "markets": [{**mkt_both, "days_to_maturity": 0.0}]})
    cls_row = next(tr for tr in r_cls["trades"] if tr["action"] == "CLOSE")
    assert cls_row["settle_fee_usd"] > 0.0
    assert cls_row["round_trip_cost_usd"] == pytest.approx(cls_row["settle_fee_usd"], abs=1e-4)

    tr_tel = build_trades_payload(tmp_path, strategy="boros_paper", status="closed")["trades"][0]
    assert tr_tel["round_trip_cost_usd"] == pytest.approx(cls_row["settle_fee_usd"], abs=1e-3)
    assert tr_tel["costs_breakdown_usd"]["settle_fee"] == pytest.approx(cls_row["settle_fee_usd"], abs=1e-3)
    assert tr_tel["gross_alpha_usd"] - tr_tel["round_trip_cost_usd"] == pytest.approx(tr_tel["net_pnl_usd"], abs=1e-2)

    # 2. Queue simulator enforces DVOL 0.25x inventory reduction on fills:
    # max_inventory_usd=$1,000, DVOL=65 -> reduced cap=$250.
    # (a) Starting at $300 long: downward sweep must NOT buy more (dec.bid_px is None)!
    # (b) Starting at $200 long: downward sweep buys at most $50 (capped at reduced $250, not $300)!
    mm_root = tmp_path / "mm_dvol_queue"
    cal_dir = mm_root / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps(
            {
                "xyz:MSTR": {
                    "coin": "xyz:MSTR",
                    "calibration_ok": True,
                    "observed_at_ms": t0 - 60_000,
                    "implied_min_half_spread_bps": 2.0,
                    "maker_fee_bps": 0.30,
                    "adverse_term_bps": 1.70,
                    "empirical_sigma_tau_bps": 3.0,
                    "kappa": 0.5,
                }
            }
        ),
        encoding="utf-8",
    )
    q_dir = mm_root / "hl_mm_paper_queue"
    q_dir.mkdir(parents=True, exist_ok=True)
    q_params = mm.ASParams.mm_v31_hip3_growth(
        require_book_half_spread_ge_calibrated=False,
        max_inventory_usd=1_000.0,
        base_order_usd=100.0,
        clamp_to_bbo=False,
    )
    # MSTR, not SILVER: the BTC DVOL cap applies only to crypto-sensitive HIP-3 coins.
    # Case (a): pre-existing $300 long > $250 DVOL cap -> downward sweep (-15 bps) MUST NOT fill bid!
    (q_dir / "summary.json").write_text(
        json.dumps({"observed_at_ms": t0, "summaries": {"xyz:MSTR": {"inventory_usd": 300.0, "last_mid_px": 30.0, "observed_at_ms": t0}}}),
        encoding="utf-8",
    )
    res_a = mm.run_mm_paper_queue_tick(
        mm_root,
        coins=("xyz:MSTR",),
        snapshots={"xyz:MSTR": ([(29.945, 500.0)], [(29.965, 500.0)])},  # -15 bps downward sweep
        params=q_params,
        out_subdir="hl_mm_paper_queue",
        now_ms=t0 + 5_000,
        growth_mode_by_coin={"xyz:MSTR": True},
        btc_dvol=65.0,
    )
    assert res_a["summaries"]["xyz:MSTR"]["inventory_usd"] == pytest.approx(300.0)
    assert res_a["summaries"]["xyz:MSTR"]["fills_count"] == 0

    # Case (b): pre-existing $200 long < $250 DVOL cap -> downward sweep (-15 bps) fills at most $50 -> capped at $250!
    (q_dir / "summary.json").write_text(
        json.dumps({"observed_at_ms": t0, "summaries": {"xyz:MSTR": {"inventory_usd": 200.0, "last_mid_px": 30.0, "observed_at_ms": t0}}}),
        encoding="utf-8",
    )
    res_b = mm.run_mm_paper_queue_tick(
        mm_root,
        coins=("xyz:MSTR",),
        snapshots={"xyz:MSTR": ([(29.945, 500.0)], [(29.965, 500.0)])},
        params=q_params,
        out_subdir="hl_mm_paper_queue",
        now_ms=t0 + 5_000,
        growth_mode_by_coin={"xyz:MSTR": True},
        btc_dvol=65.0,
    )
    assert res_b["summaries"]["xyz:MSTR"]["inventory_usd"] <= 250.0 + 1e-6


def test_pr138_round3_cex_short_interval_14d_ewma_full_window_and_okx_pagination() -> None:
    """PR #138 round-3 Codex regression: 1h-interval CEX funding fetches full 336h window (Gate single call + OKX pagination) and suppresses truncated 14d EWMAs."""
    t_end = 1_796_400_000  # seconds
    # Build 360 hourly records: steady 8.76% APR (0.00001/h) except a 1-bar spike (100% APR) at T-47h
    # (which would seed a truncated 48-row window at ~77% APR instead of ~9% APR!)
    gate_360 = []
    for h in range(360):
        ts_s = t_end - (359 - h) * 3_600
        rate = 0.000114 if h == (360 - 48) else 0.000010  # ~100% APR spike vs 8.76% APR baseline
        gate_360.append({"t": ts_s, "r": str(rate)})

    seen_gate_limits: list[int] = []

    def gate_handler(req: httpx.Request) -> httpx.Response:
        lim = int(req.url.params.get("limit") or 48)
        seen_gate_limits.append(lim)
        # Return most recent `lim` rows (like Gate API)
        return httpx.Response(200, json=list(reversed(gate_360[-lim:])))

    with httpx.Client(transport=httpx.MockTransport(gate_handler)) as c_gate:
        ew72, ew7d, ew14d = bff.fetch_cex_funding_ewma_14d_apr_pct(c_gate, "gate", "ETH")
    # Wave-4 PR 4 extends lookback to 3*tau (1008h), capped at Gate's 1000-row API limit
    assert seen_gate_limits == [1000]
    assert ew72 is not None and ew7d is not None and ew14d is not None
    # With full 360h history, the single 1h spike does NOT dominate the 14d EWMA (~9%, NOT ~77%!)
    assert 8.0 <= ew14d <= 10.5

    # OKX pagination (max 100/page) paginates across 4 pages via `after` to cover 336h on 1h contracts
    okx_360_desc = [
        {"fundingTime": str((t_end - h * 3_600) * 1_000), "fundingRate": str(0.000114 if h == 47 else 0.000010)}
        for h in range(360)
    ]
    okx_pages = {"n": 0}

    def okx_handler(req: httpx.Request) -> httpx.Response:
        okx_pages["n"] += 1
        lim = int(req.url.params.get("limit") or 100)
        after = req.url.params.get("after")
        pool = okx_360_desc if after is None else [r for r in okx_360_desc if int(r["fundingTime"]) < int(after)]
        return httpx.Response(200, json={"code": "0", "data": pool[:lim]})

    with httpx.Client(transport=httpx.MockTransport(okx_handler)) as c_okx:
        o72, o7d, o14d = bff.fetch_cex_funding_ewma_14d_apr_pct(c_okx, "okx", "ETH")
    assert okx_pages["n"] == 4
    assert o72 is not None and o7d is not None and o14d is not None
    assert 8.0 <= o14d <= 10.5

    # Truncated 48h history (e.g. brand-new 1h listing) MUST NOT publish a misleading 14d EWMA!
    short_48 = gate_360[-48:]
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=short_48))) as c_short:
        s72, s7d, s14d = bff.fetch_cex_funding_ewma_14d_apr_pct(c_short, "gate", "NEWCOIN")
    assert s72 is not None
    assert s7d is None and s14d is None


def test_pr138_round4_live_exit_l2_spread_and_maturity_coin_hedge_unwind(tmp_path: Path) -> None:
    """PR #138 round-4 Codex regressions: early exits price live L2 spread from current snapshot, and coin-margined HTM positions pay hedge-unwind fee at maturity."""
    t0 = 1_796_000_000_000

    # 1. Early exit uses widened live l2_half_spread_apr_pct (1.0 vs 0.1 at entry)
    cfg_early = bp.BorosPaperConfig(
        starting_capital_usd=25_000.0,
        max_slots=2,
        slot_notional_usd=25_000.0,
        min_days_to_maturity=10.0,
        max_days_to_maturity=60.0,
        min_entry_edge_apr_pct=1.5,
        min_spread_apr_pct=1.0,
        base_edge_apr_pct=1.0,
        jump_buffer_apr_pct=0.25,
        max_payback_ttm_share=0.35,
        min_locked_roe_excess_over_tier0_pct=3.0,
        reserve_tier0_apr_pct=7.0,
        hold_to_maturity=False,
        exit_edge_apr_pct=-1.0,
        exit_confirm_ticks=1,
        require_exit_beats_cost=False,
        use_term_ewma_exit_reference=False,
        use_market_margin_ratio=True,
        use_market_cost_model=True,
        enable_settle_fee_accrual=False,
        use_maker_entry_order=True,
        use_limit_exit_order=False,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
    )
    mkt_entry = {
        "market_id": 241, "venue": "hyperliquid", "symbol": "HL-BTC-DEC", "name": "Hyperliquid BTC", "underlying": "BTC",
        "is_spread_market": False, "is_hyperliquid": True, "days_to_maturity": 30.0, "is_actionable": True,
        "mark_apr_pct": 6.0, "best_bid_apr_pct": 5.9, "best_ask_apr_pct": 6.0, "floating_apr_pct": 12.0,
        "safe_margin_ratio": 0.04, "collateral_symbol": "USDT0",
        "taker_fee_bps": 5.0, "settle_fee_apr_pct": 0.10, "l2_half_spread_apr_pct": 0.10,
    }
    d_early = tmp_path / "boros_early_l2"
    r0 = bp.run_boros_paper_tick(state_dir=d_early, cfg=cfg_early, now_ms=t0, snapshot={"observed_at_ms": t0, "markets": [mkt_entry]})
    assert "241" in r0["state"]["positions"]
    # 10 days later (20d left): L2 half-spread widens 10x from 0.10 -> 1.00 APR pct AND edge inverts to trigger early exit
    t_ex = t0 + 10 * 86_400_000
    mkt_wide_exit = {**mkt_entry, "days_to_maturity": 20.0, "floating_apr_pct": 1.0, "mark_apr_pct": 5.5, "l2_half_spread_apr_pct": 1.00}
    r_ex = bp.run_boros_paper_tick(state_dir=d_early, cfg=cfg_early, now_ms=t_ex, snapshot={"observed_at_ms": t_ex, "markets": [mkt_wide_exit]})
    cls_early = next(tr for tr in r_ex["trades"] if tr["action"] == "CLOSE")
    # At 20d TTM, taker_leg = 5*(20/365)=0.274 bps + l2_half = 1.0*(20/365)*100=5.479 bps -> ~5.753 bps * $25k = $14.38
    # (vs stale entry l2_half=0.10 which would have charged only ~$2.05!)
    assert cls_early["cost_usd"] == pytest.approx(25_000.0 * ((5.0 + 100.0) * (20.0 / 365.0)) * 1e-4, rel=0.02)
    assert cls_early["cost_usd"] > 12.0

    # 2. Coin-margined (WETH) HTM position pays the closing 4.5 * mr bps hedge-unwind fee at maturity settlement
    cfg_htm = bp.BorosPaperConfig(
        starting_capital_usd=25_000.0,
        max_slots=2,
        slot_notional_usd=25_000.0,
        min_days_to_maturity=10.0,
        max_days_to_maturity=60.0,
        min_entry_edge_apr_pct=1.0,
        min_spread_apr_pct=1.0,
        base_edge_apr_pct=1.0,
        jump_buffer_apr_pct=0.25,
        max_payback_ttm_share=0.35,
        min_locked_roe_excess_over_tier0_pct=3.0,
        reserve_tier0_apr_pct=7.0,
        hold_to_maturity=True,
        enable_roll_down_exit=False,
        enable_underwater_legacy_exit=False,
        use_term_ewma_exit_reference=False,
        use_market_margin_ratio=True,
        use_market_cost_model=True,
        enable_settle_fee_accrual=False,
        use_maker_entry_order=True,
        use_limit_exit_order=True,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
    )
    mkt_weth = {
        "market_id": 228, "venue": "gate", "symbol": "GATE-ETH-DEC", "name": "Gate ETH", "underlying": "ETH",
        "is_spread_market": False, "is_hyperliquid": False, "days_to_maturity": 30.0, "is_actionable": True,
        "notional_oi": 1_200_000.0, "volume_24h": 250_000.0,
        "mark_apr_pct": 9.5, "best_bid_apr_pct": 9.5, "best_ask_apr_pct": 9.7, "floating_apr_pct": 5.0,
        "safe_margin_ratio": 0.04, "collateral_symbol": "WETH",
        "taker_fee_bps": 5.0, "settle_fee_apr_pct": 0.10, "l2_half_spread_apr_pct": 0.10,
    }
    d_weth = tmp_path / "boros_weth_mat"
    r_w0 = bp.run_boros_paper_tick(state_dir=d_weth, cfg=cfg_htm, now_ms=t0, snapshot={"observed_at_ms": t0, "markets": [mkt_weth]})
    expected_leg_usd = 25_000.0 * (4.5 * 0.04) * 1e-4  # $0.45 each way ($0.90 RT for 9 bps on $1,000 WETH collateral)
    assert r_w0["trades"][0]["cost_usd"] == pytest.approx(expected_leg_usd, abs=1e-4)
    t_mat = t0 + 30 * 86_400_000
    r_wm = bp.run_boros_paper_tick(state_dir=d_weth, cfg=cfg_htm, now_ms=t_mat, snapshot={"observed_at_ms": t_mat, "markets": [{**mkt_weth, "days_to_maturity": 0.0}]})
    cls_weth = next(tr for tr in r_wm["trades"] if tr["action"] == "CLOSE")
    assert cls_weth["reason"] == "maturity_settlement"
    assert cls_weth["cost_usd"] == pytest.approx(expected_leg_usd, abs=1e-4)
    assert cls_weth["round_trip_cost_usd"] == pytest.approx(2.0 * expected_leg_usd, abs=1e-4)
