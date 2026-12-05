"""Regression tests for PR #127: Boros, Spot+Perp, Stat-Arb v2, Micro-Alpha, and Cross-DEX fixes."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_fixed_funding as bff
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_micro_alpha_paper as ma
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_stat_arb_paper as sa
from hl_quant.scheduler import build_job_specs
from scripts.analytics import run_hl_boros_paper_tick as boros_cli
from scripts.analytics import run_hl_cross_dex_paper_tick as cross_dex_cli
from scripts.analytics import run_hl_micro_alpha_paper_tick as micro_cli
from scripts.analytics import run_hl_spot_perp_paper_tick as spot_perp_cli
from scripts.analytics import run_hl_stat_arb_paper_tick as stat_arb_cli


# ---------------------------------------------------------------------------
# 1. Boros: is_gate_spread fix, real kIM/maxLeverage margin, HTM exit & Autopilot gate
# ---------------------------------------------------------------------------


def test_boros_solo_gate_market_is_not_misclassified_as_spread_and_parses_margin() -> None:
    raw_solo_gate = {
        "marketId": 227,
        "imData": {
            "name": "Gate BTCUSDT 25 Dec 2026",
            "symbol": "GATE-BTCUSDT-25DEC2026",
            "maturity": 1_798_156_800,
            "marginFloor": 0.06,
        },
        "config": {"kIM": "645161290322580645"},
        "metadata": {
            "underlyingSymbol": "BTC",
            "fundingRateSymbol": "gate-btc",
            "maxLeverage": 1.55,
            "isSpreadMarket": False,
        },
        "data": {
            "timeToMaturity": 1_728_000,
            "markApr": 0.055,
            "midApr": 0.055,
            "bestBid": 0.054,
            "bestAsk": 0.056,
            "floatingApr": -0.1691,
            "notionalOI": 500_000.0,
            "volume24h": 200_000.0,
        },
    }
    parsed = bff.parse_boros_market(
        raw_solo_gate,
        hl_quotes={"BTC": cds.DexMarketQuote("hyperliquid", "BTC", "BTC", 90_000.0, 0.00001, 10.95, 1e9, 1e9, 1.0)},
        gate_quotes={"BTC": -16.91},
    )
    assert parsed is not None
    assert parsed.is_spread_market is False
    assert parsed.is_hyperliquid is False
    assert parsed.floating_reference_source == "boros_api"
    assert parsed.spread_floating_apr_pct is None
    assert parsed.max_leverage == pytest.approx(1.55)
    # Wave-3 on-chain Boros IM formula: max(|markApr|, marginFloor) * max(TTM_yr, tThresh_yr) * kIM -> 3x floored at 2.5%
    assert parsed.safe_margin_ratio == pytest.approx(0.025, abs=1e-4)
    assert parsed.est_margin_ratio == pytest.approx(0.025, abs=1e-4)
    assert parsed.venue == "gate"
    assert bp._is_spread_market_row(parsed.to_dict()) is False

    # True HL-Gate spread market MUST still classify as spread
    raw_hl_gate_spread = {
        "marketId": 243,
        "imData": {
            "name": "Hyperliquid BTC - Gate BTCUSDT 25 Dec 2026",
            "symbol": "HYPERLIQUID-BTC-GATE-BTCUSDT-25DEC2026",
            "maturity": 1_798_156_800,
        },
        "config": {"kIM": "645161290322580645"},
        "metadata": {
            "underlyingSymbol": "BTC",
            "fundingRateSymbol": "hl-gate-btc",
            "maxLeverage": 1.55,
            "isSpreadMarket": True,
        },
        "data": {
            "timeToMaturity": 1_728_000,
            "markApr": 0.026,
            "bestBid": 0.024,
            "bestAsk": 0.028,
            "floatingApr": 0.1095,
            "notionalOI": 5_000_000.0,
            "volume24h": 1_000_000.0,
        },
    }
    parsed_spr = bff.parse_boros_market(
        raw_hl_gate_spread,
        hl_quotes={"BTC": cds.DexMarketQuote("hyperliquid", "BTC", "BTC", 90_000.0, 0.0000125, 10.95, 1e9, 1e9, 1.0)},
        gate_quotes={"BTC": -10.0},
    )
    assert parsed_spr is not None
    assert parsed_spr.is_spread_market is True
    assert parsed_spr.floating_reference_source == "hl_minus_gate_live"
    assert parsed_spr.floating_apr_pct == pytest.approx(20.95, abs=0.05)
    assert bp._is_spread_market_row(parsed_spr.to_dict()) is True

    # Heuristic fallback when explicit_flag is None still distinguishes solo Gate vs HL-Gate
    assert bff.is_boros_spread_market_meta(explicit_flag=None, name="Gate ETHUSDT 25 Dec", symbol="GATE-ETHUSDT") is False
    assert bff.is_boros_spread_market_meta(explicit_flag=None, name="Hyperliquid ETH - Gate ETHUSDT", symbol="HL-GATE-ETH") is True


def test_boros_use_market_margin_ratio_blocks_inflated_roe_and_matches_trade_id(tmp_path: Path) -> None:
    t0 = 1_796_000_000_000
    mkt_moderate_edge = {
        "market_id": 128,
        "name": "Hyperliquid ETH 25 Dec 2026",
        "symbol": "HYPERLIQUID-ETH-25DEC2026",
        "underlying": "ETH",
        "is_spread_market": False,
        "is_hyperliquid": True,
        "days_to_maturity": 25.0,
        "mark_apr_pct": 5.0,
        "best_bid_apr_pct": 4.9,
        "best_ask_apr_pct": 5.0,
        "floating_apr_pct": 11.0,
        "ewma_72h_floating_apr_pct": 11.0,
        "is_actionable": True,
        "max_leverage": 1.55,
        "est_margin_ratio": 0.6452,
    }
    snap = {"observed_at_ms": t0, "markets": [mkt_moderate_edge]}

    # At fixed 0.25 margin ratio: edge=6% -> ROE=24% >= Tier0(8)+3=11% -> OPENS
    cfg_fixed = bp.BorosPaperConfig(
        use_market_margin_ratio=False,
        collateral_margin_ratio=0.25,
        reserve_tier0_apr_pct=8.0,
        min_locked_roe_excess_over_tier0_pct=3.0,
        use_term_ewma_exit_reference=True,
        min_spread_apr_pct=4.0,
        min_entry_edge_apr_pct=4.0,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
        use_maker_entry_order=True,
    )
    res_fixed = bp.run_boros_paper_tick(state_dir=tmp_path / "fixed", cfg=cfg_fixed, now_ms=t0, snapshot=snap)
    assert "128" in res_fixed["state"]["positions"]
    assert res_fixed["state"]["positions"]["128"]["collateral_posted_usd"] == pytest.approx(1_250.0)
    open_tid = res_fixed["trades"][0]["trade_id"]
    assert open_tid and "~128:" in open_tid

    # Close at maturity and confirm OPEN & CLOSE share exact trade_id
    snap_mat = {"observed_at_ms": t0 + 25 * 86_400_000, "markets": [{**mkt_moderate_edge, "days_to_maturity": 0.0}]}
    res_close = bp.run_boros_paper_tick(
        state_dir=tmp_path / "fixed", cfg=cfg_fixed, now_ms=t0 + 25 * 86_400_000, snapshot=snap_mat
    )
    assert res_close["trades"][0]["action"] == "CLOSE"
    assert res_close["trades"][0]["trade_id"] == open_tid

    # With real Boros margin ratio (0.6452): edge=6% -> ROE=9.30% < 11.0% -> REJECTED!
    cfg_real = bp.BorosPaperConfig(
        use_market_margin_ratio=True,
        collateral_margin_ratio=0.25,
        reserve_tier0_apr_pct=8.0,
        min_locked_roe_excess_over_tier0_pct=3.0,
        use_term_ewma_exit_reference=True,
        min_spread_apr_pct=4.0,
        min_entry_edge_apr_pct=4.0,
        scale_boros_fee_by_ttm=True,
        include_perp_hedge_cost=False,
        use_maker_entry_order=True,
    )
    res_real = bp.run_boros_paper_tick(state_dir=tmp_path / "real", cfg=cfg_real, now_ms=t0, snapshot=snap)
    assert res_real["state"]["positions"] == {}
    assert "locked_roe_below_tier0_hurdle" in (res_real["state"].get("boros_gate_rejections_detail") or {})


def test_boros_cli_defaults_and_autopilot_min_closed_trades_gate() -> None:
    sig = inspect.signature(boros_cli.main)
    assert sig.parameters["underwater_require_nonpositive_edge"].default.default is True
    assert sig.parameters["use_market_margin_ratio"].default.default is True

    # Autopilot keeps unproven / unprofitable boros_paper at 0% when boros_min_closed_trades=10
    base_sleeves: dict[str, dict[str, Any]] = {
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 105_000.0,
            "starting_capital_usd": 100_000.0,
            "apr_pct": 20.0,
            "positions_count": 3,
            "deployed_frac": 0.6,
            "returns": [0.001, 0.002, 0.001, 0.0015, 0.001, 0.002],
        },
        "boros_paper": {
            "active": True,
            "equity_usd": 24_800.0,
            "starting_capital_usd": 25_000.0,
            "apr_pct": 18.0,
            "positions_count": 2,
            "deployed_frac": 0.5,
            "closed_pairs_count": 4,
            "returns": [0.0005, -0.001, 0.0004, -0.0005, 0.0003, -0.0002],
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 5.5},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    cfg = ap.AutopilotConfig(boros_min_closed_trades=10)
    w_unproven = ap.compute_autopilot_target_weights(base_sleeves, cta_active=False, cfg=cfg)
    assert w_unproven["boros_paper"] == 0.0

    # Even with >= 10 closed trades, underwater equity <= starting_capital stays 0%
    underwater_12 = {
        **base_sleeves,
        "boros_paper": {**base_sleeves["boros_paper"], "closed_pairs_count": 12, "equity_usd": 24_900.0},
    }
    w_underwater = ap.compute_autopilot_target_weights(underwater_12, cta_active=False, cfg=cfg)
    assert w_underwater["boros_paper"] == 0.0

    # Once >= 10 closed trades AND profitable equity > starting_capital -> eligible!
    proven = {
        **base_sleeves,
        "boros_paper": {
            **base_sleeves["boros_paper"],
            "closed_pairs_count": 12,
            "equity_usd": 26_500.0,
            "returns": [0.001, 0.0012, 0.0008, 0.0011, 0.0009, 0.001],
        },
    }
    w_proven = ap.compute_autopilot_target_weights(proven, cta_active=False, cfg=cfg)
    assert w_proven["boros_paper"] > 0.0


# ---------------------------------------------------------------------------
# 2. Spot+Perp: reserve_opportunity_cost requires payback + ALO maker fee floor + streak spacing
# ---------------------------------------------------------------------------


def test_spot_perp_alo_maker_fee_floor_and_reserve_opp_cost_payback_guard(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        spot_maker_fee_bps=4.0,
        perp_maker_fee_bps=1.5,
        alo_urgency=0.0,
        enforce_alo_maker_fee_floor=True,
    )
    wide_book = ([(99.8, 10_000.0)], [(100.2, 10_000.0)])
    q = spa._quote_spot_perp_alo_legs(
        base_symbol="HYPE",
        spot_pair="@107",
        direction="forward",
        is_exit=False,
        notional_usd=5_000.0,
        spot_mid_px=100.0,
        perp_mark_px=100.0,
        spot_book=wide_book,
        perp_book=wide_book,
        cfg=cfg,
        now_ms=1_796_000_000_000,
    )
    # Never artificially 0.0 bps: floored at spot_maker_fee_bps + perp_maker_fee_bps = 5.5 bps
    assert q["effective_cost_bps"] >= 5.5 - 1e-9

    # CLI default min_streak_spacing_hours == 3.0
    sig = inspect.signature(spot_perp_cli.main)
    assert sig.parameters["min_streak_spacing_hours"].default.default == pytest.approx(3.0)

    # Verify reserve_opportunity_cost does NOT fire before payback_achieved=True
    t0 = 1_796_000_000_000
    cur_funding_h = {"v": 60.0 / 100.0 / 8760.0}

    def handler(req: httpx.Request) -> httpx.Response:
        body = req.read().decode("utf-8")
        if "vaultDetails" in body:
            return httpx.Response(200, json={"apr": 0.14, "followers": [], "maxDistributable": 1_000_000.0})
        if "metaAndAssetCtxs" in body and "spotMeta" not in body:
            return httpx.Response(
                200,
                json=[
                    {"universe": [{"name": "HYPE", "maxLeverage": 10, "onlyIsolated": False}]},
                    [{"markPx": "20.0", "oraclePx": "20.0", "funding": str(cur_funding_h["v"]), "dayNtlVlm": "500000000", "openInterest": "1000000"}],
                ],
            )
        if "spotMetaAndAssetCtxs" in body:
            return httpx.Response(
                200,
                json=[
                    {"tokens": [{"index": 0, "name": "USDC"}, {"index": 1, "name": "HYPE"}], "universe": [{"name": "@107", "tokens": [1, 0]}]},
                    [{"coin": "@107", "midPx": "20.0", "dayNtlVlm": "100000000"}],
                ],
            )
        if "l2Book" in body:
            return httpx.Response(200, json={"levels": [[{"px": "19.998", "sz": "50000"}], [{"px": "20.002", "sz": "50000"}]]})
        if "spotClearinghouseState" in body:
            return httpx.Response(200, json={"balances": []})
        return httpx.Response(200, json={})

    sp_cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        exit_confirm_ticks=1,
        min_hold_hours_before_soft_exit=16.0,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=True,
        include_hlp_in_capital_hurdle=True,
        enable_treasury_auto_sweep=True,
        tier0_lending_apr_pct=12.0,
        enable_passive_underwater_roe_exit=False,
        enable_two_tier_exit_hysteresis=False,
        enable_boros_fixed_lock=False,
        use_alo_maker_execution=False,
        enforce_half_life_gate=False,
        enforce_pre_settlement_ewma_filter=False,
        require_7d_funding_stability=False,
        exit_apr_pct=-10.0,
        ewma_exit_apr_pct=-20.0,
        min_streak_spacing_hours=0.0,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res1 = spa.run_spot_perp_paper_tick(client, state_dir=tmp_path / "sp", cfg=sp_cfg, now_ms=t0)
        assert "HYPE" in res1["state"]["positions"]
        # Drop funding to 4% APR (below Tier-0 12% hurdle), keep payback_achieved=False -> MUST HOLD
        st_path = tmp_path / "sp" / "state.json"
        st = json.loads(st_path.read_text())
        st["positions"]["HYPE"]["payback_achieved"] = False
        st["positions"]["HYPE"]["cum_funding_usd"] = 0.0
        st["positions"]["HYPE"]["cum_cost_usd"] = 250.0
        st_path.write_text(json.dumps(st))

        cur_funding_h["v"] = 4.0 / 100.0 / 8760.0
        res2 = spa.run_spot_perp_paper_tick(client, state_dir=tmp_path / "sp", cfg=sp_cfg, now_ms=t0 + 30 * 3_600_000)
        assert "HYPE" in res2["state"]["positions"]

        # Once payback_achieved=True -> reserve_opportunity_cost CAN exit
        st = json.loads(st_path.read_text())
        st["positions"]["HYPE"]["payback_achieved"] = True
        st["positions"]["HYPE"]["cum_funding_usd"] = 400.0
        st_path.write_text(json.dumps(st))
        res3 = spa.run_spot_perp_paper_tick(client, state_dir=tmp_path / "sp", cfg=sp_cfg, now_ms=t0 + 60 * 3_600_000)
        assert "HYPE" not in res3["state"]["positions"]
        assert any("reserve_opportunity_cost" in str(t.get("reason", "")) for t in res3["trades_this_tick"])


# ---------------------------------------------------------------------------
# 3. Stat-Arb v2: require_non_negative_funding gate & CLI options
# ---------------------------------------------------------------------------


def test_stat_arb_require_non_negative_funding_and_cli_flags(tmp_path: Path) -> None:
    sig = inspect.signature(stat_arb_cli.main)
    assert "entry_z" in sig.parameters
    assert "require_non_negative_funding" in sig.parameters

    # Build a synthetic mean-reverting spread series for ETH/SOL where ETH is cheap (z < -2.2 -> Long ETH / Short SOL)
    import math

    t0 = 1_796_000_000_000
    n_bars = 80
    eth_closes: list[float] = []
    sol_closes: list[float] = []
    for i in range(n_bars):
        # Stationary spread around ratio 1.0, then sudden -2.6 sigma dip in ETH on final bar
        wiggle = 0.008 * math.sin(i * 0.9)
        sol_px = 100.0
        eth_px = 100.0 * math.exp(wiggle)
        if i == n_bars - 1:
            eth_px = 100.0 * math.exp(-0.0145)
        eth_closes.append(eth_px)
        sol_closes.append(sol_px)

    cfg_gate = sa.StatArbPaperConfig(
        entry_z=2.0,
        max_entry_z=4.0,
        min_half_life_hours=0.0,
        max_half_life_hours=0.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        use_alo_maker=False,
        min_take_profit_roe_bps=0.0,
        min_tp_cost_mult=0.0,
        max_drift_divergence_ann_pct=0.0,
        require_non_negative_funding=True,
    )
    # Long ETH / Short SOL: negative net funding when ETH funding (+20% APR) > SOL funding (0% APR) -> REJECTED!
    with httpx.Client() as client:
        res_neg = sa.run_stat_arb_paper_tick(
            client,
            state_dir=tmp_path / "sa_neg",
            cfg=cfg_gate,
            now_ms=t0,
            pairs=(("ETH", "SOL"),),
            candle_closes={"ETH": eth_closes, "SOL": sol_closes},
            live_marks={"ETH": eth_closes[-1], "SOL": 100.0},
            funding_rates_h={"ETH": 20.0 / 100.0 / 8760.0, "SOL": 0.0},
        )
    assert res_neg["state"]["positions"] == {}
    assert any(
        "neg_fund_apr=" in str(r.get("detail", ""))
        for r in (res_neg["state"].get("recent_gate_rejections") or [])
    )

    # Positive net funding when SOL funding (+20% APR) > ETH funding (0% APR) -> OPENS!
    with httpx.Client() as client:
        res_pos = sa.run_stat_arb_paper_tick(
            client,
            state_dir=tmp_path / "sa_pos",
            cfg=cfg_gate,
            now_ms=t0,
            pairs=(("ETH", "SOL"),),
            candle_closes={"ETH": eth_closes, "SOL": sol_closes},
            live_marks={"ETH": eth_closes[-1], "SOL": 100.0},
            funding_rates_h={"ETH": 0.0, "SOL": 20.0 / 100.0 / 8760.0},
        )
    assert "ETH/SOL" in res_pos["state"]["positions"]


# ---------------------------------------------------------------------------
# 4. Micro-Alpha: asymmetric positive funding threshold (+25% pos vs 50% neg)
# ---------------------------------------------------------------------------


def test_micro_alpha_asymmetric_positive_funding_threshold(tmp_path: Path) -> None:
    ts_ms = (1_770_000_000_000 // 3_600_000) * 3_600_000 + 56 * 60_000
    snap = {
        "observed_at_ms": ts_ms,
        "funding_micro": [
            {
                "coin": "SOL",
                "mark_px": 100.0,
                "open_interest_usd": 50_000_000.0,
                "funding_hourly_bps": 30.0 / 87.6,  # +30% APR -> passes >= 25% positive floor
                "receiver_side": "short",
                "net_capture_1m_bps": 12.0,
                "net_capture_5m_bps": 14.0,
                "beta_btc": 1.2,
            },
            {
                "coin": "AVAX",
                "mark_px": 25.0,
                "open_interest_usd": 50_000_000.0,
                "funding_hourly_bps": -30.0 / 87.6,  # -30% APR -> rejected by 50% abs floor
                "receiver_side": "long",
                "net_capture_1m_bps": 12.0,
                "net_capture_5m_bps": 14.0,
                "beta_btc": 1.2,
            },
            {
                "coin": "LINK",
                "mark_px": 15.0,
                "open_interest_usd": 50_000_000.0,
                "funding_hourly_bps": 20.0 / 87.6,  # +20% APR -> rejected by 25% pos floor
                "receiver_side": "short",
                "net_capture_1m_bps": 12.0,
                "net_capture_5m_bps": 14.0,
                "beta_btc": 1.1,
            },
        ],
        "liq_walls": [],
    }
    cfg = ma.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        settlement_min_abs_apr_pct=50.0,
        settlement_min_pos_apr_pct=25.0,
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_beta_hedge=True,
    )
    res = ma.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "ma_asym",
        cfg=cfg,
        now_ms=ts_ms,
        snapshot=snap,
        live_marks={"SOL": 100.0, "AVAX": 25.0, "LINK": 15.0, "BTC": 90_000.0},
        live_funding_hourly_bps={"SOL": 30.0 / 87.6, "AVAX": -30.0 / 87.6, "LINK": 20.0 / 87.6},
    )
    assert set(res["state"]["settlement_positions"].keys()) == {"SOL"}
    sig = inspect.signature(micro_cli.main)
    assert "settlement_min_pos_apr_pct" in sig.parameters


# ---------------------------------------------------------------------------
# 5. Cross-DEX: Paradex (0 bps) & dYdX v4 (0 bps maker / 1 bps taker) + scheduler wiring
# ---------------------------------------------------------------------------


def _dex_q(dex: str, coin: str, raw: str, mark: float, apr: float) -> cds.DexMarketQuote:
    return cds.DexMarketQuote(
        dex=dex,
        coin=coin,
        raw_symbol=raw,
        mark_px=mark,
        funding_rate_h=apr / 100.0 / cds.HOURS_PER_YEAR,
        funding_apr_pct=apr,
        day_vol_usd=30_000_000.0,
        oi_usd=40_000_000.0,
        spread_bps=1.0,
    )


def test_cross_dex_paradex_and_dydx_fees_open_accrual_and_telegram(tmp_path: Path) -> None:
    cfg = cdp.CrossDexPaperConfig(
        min_persistence_ticks=1,
        min_streak_spacing_hours=0.0,
        entry_apr_pct=25.0,
        require_7d_hl_funding_stability=False,
        use_passive_alo=False,
        entry_mode="taker",
        enable_maker_first_legging=False,
        enable_paradex=True,
        enable_dydx=True,
        paradex_fee_bps=0.0,
        paradex_maker_fee_bps=0.0,
        dydx_fee_bps=1.0,
        dydx_maker_fee_bps=0.0,
        min_half_life_to_breakeven_ratio=0.0,
        min_roe_excess_over_reserve_apr_pct=0.0,
    )
    assert cfg.other_fee_bps("paradex", is_maker=False) == pytest.approx(0.0)
    assert cfg.other_fee_bps("paradex", is_maker=True) == pytest.approx(0.0)
    assert cfg.other_fee_bps("dydx", is_maker=False) == pytest.approx(1.0)
    assert cfg.other_fee_bps("dydx", is_maker=True) == pytest.approx(0.0)

    def flat_book(_dex: str, _raw: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        return [(99.99, 10_000.0)], [(100.01, 10_000.0)]

    t0 = 1_796_000_000_000
    with httpx.Client() as client:
        res1 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "cd_multi",
            cfg=cfg,
            now_ms=t0,
            hl_quotes={
                "SOL": _dex_q("hyperliquid", "SOL", "SOL", 100.0, 50.0),
                "ETH": _dex_q("hyperliquid", "ETH", "ETH", 100.0, 55.0),
            },
            lighter_quotes={},
            extended_quotes={},
            paradex_quotes={"SOL": _dex_q("paradex", "SOL", "SOL-USD-PERP", 100.0, 5.0)},
            dydx_quotes={"ETH": _dex_q("dydx", "ETH", "ETH-USD", 100.0, 5.0)},
            book_fetcher=flat_book,
        )
    positions = res1["state"]["positions"]
    assert positions["SOL"]["other_dex"] == "paradex"
    assert positions["ETH"]["other_dex"] == "dydx"
    assert res1["markets_scanned"]["paradex"] == 1
    assert res1["markets_scanned"]["dydx"] == 1

    tg_html = cdp.format_cross_dex_paper_telegram_rich_html(res1)
    assert "PDX" in tg_html
    assert "DYDX" in tg_html

    # Accrue 4h funding cleanly on both Paradex and dYdX positions
    with httpx.Client() as client:
        res2 = cdp.run_cross_dex_paper_tick(
            client,
            state_dir=tmp_path / "cd_multi",
            cfg=cfg,
            now_ms=t0 + 4 * 3_600_000,
            hl_quotes={
                "SOL": _dex_q("hyperliquid", "SOL", "SOL", 100.0, 50.0),
                "ETH": _dex_q("hyperliquid", "ETH", "ETH", 100.0, 55.0),
            },
            lighter_quotes={},
            extended_quotes={},
            paradex_quotes={"SOL": _dex_q("paradex", "SOL", "SOL-USD-PERP", 100.0, 5.0)},
            dydx_quotes={"ETH": _dex_q("dydx", "ETH", "ETH-USD", 100.0, 5.0)},
            book_fetcher=flat_book,
        )
    assert res2["state"]["positions"]["SOL"]["cum_funding_usd"] > 0.0
    assert res2["state"]["positions"]["ETH"]["cum_funding_usd"] > 0.0


def test_scheduler_wires_pr127_production_flags(tmp_path: Path) -> None:
    jobs = {j.name: j for j in build_job_specs()}
    br_cmd = jobs["boros_paper"].build_command(Path("/app"), tmp_path, False)
    sp_cmd = jobs["spot_perp_paper"].build_command(Path("/app"), tmp_path, False)
    sa_cmd = jobs["stat_arb_paper"].build_command(Path("/app"), tmp_path, False)
    ma_cmd = jobs["micro_alpha_paper"].build_command(Path("/app"), tmp_path, False)
    cd_cmd = jobs["cross_dex_paper"].build_command(Path("/app"), tmp_path, False)
    ap_cmd = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)

    assert "--underwater-require-nonpositive-edge" in br_cmd
    assert "--use-market-margin-ratio" in br_cmd
    assert "--min-streak-spacing-hours" in sp_cmd and "1.0" in sp_cmd
    assert "--enforce-alo-maker-fee-floor" in sp_cmd
    assert "--entry-z" in sa_cmd and "2.2" in sa_cmd
    assert "--target-risk-usd" in sa_cmd and "1900" in sa_cmd
    assert "--no-enable-hip3-growth-pairs" in sa_cmd
    assert "--require-non-negative-funding" in sa_cmd
    assert "--max-adverse-funding-apr-pct" in sa_cmd and "5.0" in sa_cmd
    assert "--settlement-min-pos-apr-pct" in ma_cmd and "50.0" in ma_cmd
    assert "--settlement-short-positive-funding-only" in ma_cmd
    assert "--no-h2-bounce-enabled" in ma_cmd
    assert "--no-enable-paradex" in cd_cmd
    assert "--no-enable-dydx" in cd_cmd
    assert "--boros-min-closed-trades" in ap_cmd and "15" in ap_cmd

    # Cross-DEX CLI defaults
    sig = inspect.signature(cross_dex_cli.main)
    assert sig.parameters["enable_paradex"].default.default is True
    assert sig.parameters["enable_dydx"].default.default is True
    assert CliRunner().invoke(cross_dex_cli.app, ["--help"]).exit_code == 0
