"""Regression tests for P0-P2 quantitative audit & yield optimization remediation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cxp
from hl_quant import hl_cross_dex_paper as cdp
from hl_quant import hl_micro_alpha_paper as mapaper
from hl_quant import hl_payback as pb
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant import hl_testnet_executor as ex


def _ts_h(hours: int) -> int:
    return 1_764_000_000_000 + hours * 3_600_000


def test_boros_edge_payback_and_dedup(tmp_path: Path) -> None:
    cfg = bp.BorosPaperConfig(
        min_entry_edge_apr_pct=15.0,
        max_payback_ttm_share=0.30,
        min_days_to_maturity=7.0,
    )
    snap = {
        "observed_at_ms": _ts_h(0),
        "markets": [
            {
                "market_id": "btc-low-edge",
                "symbol": "BTC",
                "underlying": "BTC",
                "is_actionable": True,
                "days_to_maturity": 23.0,
                "floating_apr_pct": 10.0,
                "best_ask_apr_pct": 5.0,  # edge = 5% < 15%
                "best_bid_apr_pct": 4.0,
                "mark_apr_pct": 5.0,
            },
            {
                "market_id": "eth-slow-payback",
                "symbol": "ETH",
                "underlying": "ETH",
                "is_actionable": True,
                "days_to_maturity": 10.0,
                "floating_apr_pct": 25.0,
                "best_ask_apr_pct": 9.0,  # edge = 16% -> payback = 0.19/(0.16/365) = 4.33d > 0.30 * 10d
                "best_bid_apr_pct": 8.0,
                "mark_apr_pct": 9.0,
            },
            {
                "market_id": "sol-good-1",
                "symbol": "SOL",
                "underlying": "SOL",
                "is_actionable": True,
                "days_to_maturity": 30.0,
                "floating_apr_pct": 40.0,
                "best_ask_apr_pct": 10.0,  # edge = 30% -> payback = 2.31d <= 9.0d
                "best_bid_apr_pct": 9.0,
                "mark_apr_pct": 10.0,
            },
            {
                "market_id": "sol-good-dup",
                "symbol": "SOL",  # duplicate symbol in same tick must be skipped
                "underlying": "SOL",
                "is_actionable": True,
                "days_to_maturity": 30.0,
                "floating_apr_pct": 38.0,
                "best_ask_apr_pct": 10.0,
                "best_bid_apr_pct": 9.0,
                "mark_apr_pct": 10.0,
            },
        ],
    }
    res = bp.run_boros_paper_tick(state_dir=tmp_path / "boros", cfg=cfg, now_ms=_ts_h(0), snapshot=snap)
    positions = res["state"]["positions"]
    assert list(positions.keys()) == ["sol-good-1"]


def test_micro_alpha_settlement_timeout_even_when_snapshot_stale(tmp_path: Path) -> None:
    sdir = tmp_path / "micro"
    sdir.mkdir(parents=True, exist_ok=True)
    t0 = _ts_h(0)
    # Pre-seed an open :00 settlement position opened 30 minutes ago
    state = {
        "starting_capital_usd": 25_000.0,
        "equity_usd": 25_000.0,
        "last_tick_ms": t0,
        "positions": {},
        "settlement_positions": {
            "KPEPE": {
                "coin": "KPEPE",
                "side": "short",
                "notional_usd": 4_000.0,
                "entry_mark_px": 0.01,
                "funding_hourly_bps": 2.0,
                "opened_ms": t0,
                "opened_snap_ms": t0,
                "exit_horizon_min": 5,
            }
        },
        "snapshot_observed_at_ms": t0,
    }
    (sdir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    stale_snap = {"observed_at_ms": t0, "clusters": [], "funding_micro": []}
    cfg = mapaper.MicroAlphaPaperConfig(settlement_max_hold_minutes=20.0, min_tick_interval_ms=60_000)
    res = mapaper.run_micro_alpha_paper_tick(
        state_dir=sdir,
        cfg=cfg,
        now_ms=t0 + 25 * 60_000,
        snapshot=stale_snap,
    )
    assert res["state"]["settlement_positions"] == {}
    assert any(t["reason"] == "settlement_max_hold_timeout" for t in res["trades"])


def test_payback_go_live_gate_excludes_zero_weight_sandboxes() -> None:
    strategies = [
        {
            "strategy_id": "autopilot",
            "starting_capital_usd": 250_000.0,
            "current_equity_usd": 250_500.0,
            "net_delta_pct": 0.2,
            "net_carry_per_day_usd": 50.0,
        }
    ]
    closed_summary = [
        {"strategy_id": "stat_arb_paper", "closed_count": 6, "paid_back_count": 5},
        {"strategy_id": "boros_paper", "closed_count": 5, "paid_back_count": 0},
        {"strategy_id": "micro_alpha_paper", "closed_count": 3, "paid_back_count": 0},
    ]
    deals = [
        {"_ts_ms": _ts_h(i), "strategy_id": "stat_arb_paper", "paid_back": i < 5} for i in range(6)
    ] + [
        {"_ts_ms": _ts_h(10 + i), "strategy_id": "boros_paper", "paid_back": False} for i in range(5)
    ] + [
        {"_ts_ms": _ts_h(20 + i), "strategy_id": "micro_alpha_paper", "paid_back": False} for i in range(3)
    ]
    gate = pb._build_go_live_gate(
        strategies,
        closed_summary,
        [{"strategy_id": "autopilot", "days_observed": 15.0, "fee_to_carry_ratio": 0.1}],
        {"attribution": {"real_alo_fill_rate_pct": 90.0, "total_fills": 50}, "worker_status": {"jobs": [{"state": "ok"}]}},
        rolling_paper_deals=deals,
        excluded_strategy_ids=pb.SANDBOX_PAPER_STRATEGY_IDS,
    )
    c_hit = next(c for c in gate["criteria"] if c["id"] == "closed_hit_rate")
    assert c_hit["window_paid"] == 5
    assert c_hit["window_closed"] == 6
    assert c_hit["passed"] is True


def test_stat_arb_blacklist_hard_loss_stop_and_roe_hurdle(tmp_path: Path) -> None:
    n = 60
    eth = [3000.0 * (1.0 + 0.005 * np.sin(i / 3.0)) for i in range(n - 1)] + [2910.0]
    btc = [90000.0 * (1.0 + 0.001 * np.cos(i / 4.0)) for i in range(n - 1)] + [90000.0]
    hype = [20.0 * (1.0 + 0.005 * np.sin(i / 3.0)) for i in range(n - 1)] + [18.0]
    sol = [150.0 for _ in range(n - 1)] + [150.0]
    cfg = sa.StatArbPaperConfig(
        blacklisted_pairs=("HYPE/SOL",),
        max_loss_bps=150.0,
        min_take_profit_roe_bps=18.0,
        stop_cooldown_hours=24.0,
    )
    res = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa",
        cfg=cfg,
        now_ms=_ts_h(0),
        pairs=(("HYPE", "SOL"), ("ETH", "BTC")),
        candle_closes={"ETH": eth, "BTC": btc, "HYPE": hype, "SOL": sol},
        live_marks={"ETH": 2910.0, "BTC": 90000.0, "HYPE": 18.0, "SOL": 150.0},
    )
    assert "HYPE/SOL" not in res["state"]["positions"]
    assert "ETH/BTC" in res["state"]["positions"]

    # Now drop ETH by 3% so net_pnl_bps <= -150 bps -> must trigger stop_loss_bps
    res2 = sa.run_stat_arb_paper_tick(
        state_dir=tmp_path / "sa",
        cfg=cfg,
        now_ms=_ts_h(1),
        pairs=(("HYPE", "SOL"), ("ETH", "BTC")),
        candle_closes={"ETH": eth, "BTC": btc, "HYPE": hype, "SOL": sol},
        live_marks={"ETH": 2800.0, "BTC": 90000.0, "HYPE": 18.0, "SOL": 150.0},
    )
    assert "ETH/BTC" not in res2["state"]["positions"]
    assert any(t["action"] == "CLOSE" and str(t["reason"]).startswith("stop_loss_bps(") for t in res2["trades_this_tick"])


def test_autopilot_ledoit_wolf_stat_arb_floor_and_tier0_cap() -> None:
    # 4-day collinear returns would yield ~0.999 sample correlation without Ledoit-Wolf shrinkage
    df = pd.DataFrame(
        {
            "stat_arb_paper": [0.001, 0.002, -0.001, 0.0015],
            "cross_dex_paper": [0.00101, 0.00199, -0.00099, 0.00151],
        }
    )
    corr, delta = ap.ledoit_wolf_shrink_corr(df)
    assert delta >= 0.5
    assert corr["stat_arb_paper"]["cross_dex_paper"] < 0.6

    sleeves = {
        "spot_perp_paper": {
            "active": True,
            "positions_count": 2,
            "deployed_frac": 0.8,
            "returns": [0.001, 0.0012, 0.0009, 0.0011],
            "returns_dt_hours": [24.0] * 4,
        },
        "stat_arb_paper": {
            "active": True,
            "positions_count": 1,
            "deployed_frac": 0.4,
            "trailing_dd_pct": 0.5,
            "equity_usd": 100_200.0,
            "starting_capital_usd": 100_000.0,
            "readiness_tier": "observation",
            "returns": [0.002, 0.0021, 0.0019, 0.002],
            "returns_dt_hours": [24.0] * 4,
        },
        "tier0_lending_reserve": {
            "apr_pct": 5.5,
            "yield_stack_healthy": True,
            "yield_stack_apr_pct": 8.2,
        },
    }
    cfg = ap.AutopilotConfig(
        use_ledoit_wolf_shrinkage=True,
        min_stat_arb_weight=0.10,
        max_tier0_reserve_weight=0.20,
        max_hlp_reserve_weight=0.10,
        target_hlp_reserve_weight=0.10,
        max_yield_stack_weight=0.18,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
        enforce_readiness_caps=True,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    assert abs(sum(w.values()) - 1.0) < 1e-3
    assert w["stat_arb_paper"] >= 0.10 - 1e-4
    assert w["tier0_lending_reserve"] <= 0.20 + 1e-4


def test_carry_two_tier_hysteresis_and_blacklists(tmp_path: Path, monkeypatch) -> None:
    # Spot+Perp: PAXG blacklisted, and single-tick -0.4% flip must NOT close when hysteresis enabled
    sp_dir = tmp_path / "sp"
    sp_dir.mkdir(parents=True, exist_ok=True)
    t0 = _ts_h(0)
    sp_state = {
        "starting_capital_usd": 100_000.0,
        "free_cash_usd": 80_000.0,
        "hlp_usd": 0.0,
        "last_tick_ms": t0,
        "positions": {
            "ETH": {
                "base_symbol": "ETH",
                "spot_pair": "ETH/USDC",
                "direction": "forward",
                "qty": 3.0,
                "entry_spot_px": 3000.0,
                "entry_perp_px": 3000.0,
                "last_spot_px": 3000.0,
                "last_perp_px": 3000.0,
                "spot_notional_usd": 9_000.0,
                "perp_notional_usd": 9_000.0,
                "perp_margin_usd": 4_500.0,
                "max_leverage": 10,
                "entry_l2_slip_bps": 2.0,
                "cum_cost_usd": 6.0,
                "hours_held": 2.0,
                "opened_ms": t0 - 2 * 3_600_000,
                "ewma_12h_apr_pct": 12.0,
            }
        },
    }
    (sp_dir / "state.json").write_text(json.dumps(sp_state), encoding="utf-8")
    opps = [
        spa.SpotPerpOpportunity(
            base_symbol="PAXG",
            spot_pair="PAXG/USDC",
            spot_token="PAXG",
            quote_token="USDC",
            asset_tier="gold_rwa",
            is_proxy_hedge=False,
            only_isolated=False,
            max_leverage=10,
            spot_mid_px=2600.0,
            perp_mark_px=2600.0,
            perp_oracle_px=2600.0,
            mark_basis_bps=0.0,
            funding_rate_h=35.0 / (8760.0 * 100.0),
            funding_apr_pct=35.0,
            spot_day_vol_usd=1_000_000.0,
            perp_day_vol_usd=5_000_000.0,
            perp_oi_usd=10_000_000.0,
            entry_l2_slip_bps=1.0,
            exec_basis_bps=0.0,
            l2_full_fill_ok=True,
            one_way_fee_bps=5.5,
            capital_efficiency_pct=66.7,
            net_deposit_apr_pct=20.0,
            boros_fixed_apr_pct=None,
            payback_hours=10.0,
            eligible=True,
            reject_reason="",
        ),
        spa.SpotPerpOpportunity(
            base_symbol="ETH",
            spot_pair="ETH/USDC",
            spot_token="ETH",
            quote_token="USDC",
            asset_tier="large_cap",
            is_proxy_hedge=False,
            only_isolated=False,
            max_leverage=20,
            spot_mid_px=3000.0,
            perp_mark_px=3000.0,
            perp_oracle_px=3000.0,
            mark_basis_bps=0.0,
            funding_rate_h=-0.4 / (8760.0 * 100.0),
            funding_apr_pct=-0.4,  # noisy near-zero print
            spot_day_vol_usd=10_000_000.0,
            perp_day_vol_usd=50_000_000.0,
            perp_oi_usd=100_000_000.0,
            entry_l2_slip_bps=1.0,
            exec_basis_bps=0.0,
            l2_full_fill_ok=True,
            one_way_fee_bps=5.5,
            capital_efficiency_pct=66.7,
            net_deposit_apr_pct=-0.4,
            boros_fixed_apr_pct=None,
            payback_hours=None,
            eligible=False,
            reject_reason="",
        ),
    ]
    scan = spa.SpotPerpScanSnapshot(
        observed_at_ms=t0 + 3_600_000,
        observed_at_utc="test",
        hlp_apr_pct=10.0,
        hlp_tvl_usd=1_000_000.0,
        clip_usd=5_000.0,
        target_perp_leverage=2.0,
        use_maker_fees=True,
        opportunities=opps,
    )
    sp_cfg = spa.SpotPerpPaperConfig(
        blacklisted_coins=("PAXG",),
        enable_two_tier_exit_hysteresis=True,
        emergency_flip_apr_pct=-80.0,
        min_clean_streak=1,
    )
    monkeypatch.setattr(spa, "scan_spot_perp_opportunities", lambda *a, **kw: scan)
    res_sp = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=sp_cfg,
        now_ms=t0 + 3_600_000,
        markets=[],
        hlp_summary=(10.0, 1_000_000.0),
        exit_only=False,
    )
    assert "ETH" in res_sp["state"]["positions"]
    assert "PAXG" not in res_sp["state"]["positions"]


def test_cross_dex_maker_first_legging_and_blacklist(tmp_path: Path) -> None:
    t0 = _ts_h(0)
    hl_q = {
        "LIT": cds.DexMarketQuote("hyperliquid", "LIT", "LIT", 2.0, 0.0001, 100.0, 10_000_000.0, 10_000_000.0, 1.0, funding_interval_h=1.0),
        "XMR": cds.DexMarketQuote("hyperliquid", "XMR", "XMR", 200.0, 0.0001, 100.0, 10_000_000.0, 10_000_000.0, 1.0, funding_interval_h=1.0),
    }
    lt_q = {
        "LIT": cds.DexMarketQuote("lighter", "LIT", "LIT", 2.0, -0.00005, -43.8, 5_000_000.0, 5_000_000.0, 1.0, funding_interval_h=1.0),
        "XMR": cds.DexMarketQuote("lighter", "XMR", "XMR", 200.0, -0.0001, -87.6, 5_000_000.0, 5_000_000.0, 1.0, funding_interval_h=1.0),
    }
    def _book(venue: str, sym: str, coin: str = ""):
        if venue == "hyperliquid":
            return [(1.9998, 50_000.0)], [(2.0002, 50_000.0)]
        # Thin Lighter book: 1st level $2k, 2nd level 15 bps away -> taker slip > 5 bps, maker-first = ~1 bps!
        return [(1.9999, 1_000.0), (1.9960, 50_000.0)], [(2.0001, 1_000.0), (2.0040, 50_000.0)]

    cfg = cdp.CrossDexPaperConfig(
        blacklisted_pairs=("XMR@lighter",),
        enable_maker_first_legging=True,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        entry_apr_pct=30.0,
        max_l2_slip_bps=5.0,
        min_exec_basis_bps=-5.0,
    )
    res = cdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "cd",
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        lighter_quotes=lt_q,
        extended_quotes={},
        book_fetcher=_book,
    )
    assert "XMR" not in res["state"]["positions"]
    assert "LIT" in res["state"]["positions"]


def test_cex_dex_positive_basis_fast_track_and_squeeze_interval_guard(tmp_path: Path) -> None:
    t0 = _ts_h(0)
    hl_q = {
        "WLFI": cds.DexMarketQuote("hyperliquid", "WLFI", "WLFI", 0.20, -0.0001, -87.6, 28_000_000.0, 7_800_000.0, 1.0, funding_interval_h=1.0),
        "BERA": cds.DexMarketQuote("hyperliquid", "BERA", "BERA", 5.0, -0.0018, -1576.8, 10_000_000.0, 6_000_000.0, 1.0, funding_interval_h=1.0),
    }
    bybit_q = {
        "WLFI": cds.DexMarketQuote("bybit", "WLFI", "WLFIUSDT", 0.20025, 0.0001, 87.6, 105_000_000.0, 16_800_000.0, 1.0, funding_interval_h=8.0),
        "BERA": cds.DexMarketQuote("bybit", "BERA", "BERAUSDT", 5.002, -0.0009, -788.4, 20_000_000.0, 8_000_000.0, 1.0, funding_interval_h=8.0),
    }
    def _book(venue: str, sym: str, coin: str = ""):
        if "WLFI" in sym:
            if venue == "hyperliquid":
                return [(0.19999, 200_000.0)], [(0.20001, 200_000.0)]
            return [(0.20024, 200_000.0)], [(0.20026, 200_000.0)]  # +11.5 bps favorable basis for Long HL / Short Bybit
        if venue == "hyperliquid":
            return [(4.999, 50_000.0)], [(5.001, 50_000.0)]
        return [(5.001, 50_000.0)], [(5.003, 50_000.0)]

    cx_dir = tmp_path / "cx"
    cx_dir.mkdir(parents=True, exist_ok=True)
    # Seed negative EWMA for WLFI so normal ewma_gate would block it without Fast-Track
    (cx_dir / "state.json").write_text(
        json.dumps({"ewma_apr_by_key": {"WLFI@bybit:long_hl": 2.0}}),
        encoding="utf-8",
    )
    cfg = cxp.CexDexPaperConfig(
        enable_positive_basis_fast_track=True,
        fast_track_min_basis_bps=8.0,
        fast_track_min_oi_usd=5_000_000.0,
        fast_track_min_live_apr_pct=25.0,
        require_funding_interval_match_on_squeeze=True,
        min_persistence_ticks=2,
        entry_apr_pct=10.5,
        enforce_canonical_blacklist=False,
    )
    res = cxp.run_cex_dex_paper_tick(
        state_dir=cx_dir,
        cfg=cfg,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"bybit": bybit_q},
        book_fetcher=_book,
    )
    assert "WLFI" in res["state"]["positions"]
    assert "BERA" not in res["state"]["positions"]


def test_testnet_alo_kappa_pricing_and_settlement_blackout(tmp_path: Path) -> None:
    limits = ex.RiskLimits(block_settlement_alo_blackout=True, settlement_blackout_sec=30, use_kappa_alo_offset=True)
    # 59:45 UTC -> inside blackout; 58:00 UTC -> outside blackout
    assert ex.is_funding_settlement_blackout(3585 * 1000, limits) is True
    assert ex.is_funding_settlement_blackout(15 * 1000, limits) is True
    assert ex.is_funding_settlement_blackout(3480 * 1000, limits) is False

    cal_dir = tmp_path / "hl_mm_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (cal_dir / "calibration.json").write_text(
        json.dumps({"BTC": {"kappa_per_bp": 0.8, "empirical_sigma_1s_bps": 1.2}}),
        encoding="utf-8",
    )
    loaded = ex.load_mm_calibration_kappa(tmp_path)
    assert loaded["BTC"]["kappa_per_bp"] == 0.8

    buy_px = ex.compute_kappa_alo_passive_px("buy", 90_000.0, 90_010.0, 5, kappa_per_bp=0.8, sigma_1s_bps=1.2)
    sell_px = ex.compute_kappa_alo_passive_px("sell", 90_000.0, 90_010.0, 5, kappa_per_bp=0.8, sigma_1s_bps=1.2)
    assert 0.0 < buy_px < 90_000.0
    assert sell_px > 90_010.0


def test_open_trades_serializer_populates_spot_perp_and_stat_arb(tmp_path: Path) -> None:
    sp_dir = tmp_path / "hl_spot_perp_paper"
    sa_dir = tmp_path / "hl_stat_arb_paper"
    sp_dir.mkdir(parents=True, exist_ok=True)
    sa_dir.mkdir(parents=True, exist_ok=True)
    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "positions": {
                    "BTC": {
                        "base_symbol": "BTC",
                        "perp_notional_usd": 12_000.0,
                        "entry_funding_apr_pct": 14.5,
                        "live_funding_apr_pct": 16.2,
                        "hours_held": 5.0,
                        "cum_cost_usd": 10.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (sa_dir / "state.json").write_text(
        json.dumps(
            {
                "positions": {
                    "ETH/BTC": {
                        "pair": "ETH/BTC",
                        "notional_a_usd": 10_000.0,
                        "notional_b_usd": 10_000.0,
                        "hours_held": 3.0,
                        "cum_cost_usd": 8.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    payload = td.build_trades_payload(tmp_path, status="open")
    by_pair = {r["pair"]: r for r in payload["trades"]}
    assert by_pair["BTC"]["notional_usd"] == 12_000.0
    assert by_pair["BTC"]["entry_spread_apr"] == 14.5
    assert by_pair["BTC"]["avg_realized_spread_apr"] == 16.2
    assert by_pair["ETH/BTC"]["notional_usd"] == 10_000.0


def test_mm_auto_discovery_filters_by_actual_bbo_spread(monkeypatch) -> None:
    from hl_quant import hl_mm_avellaneda_stoikov as as_mm

    quotes = {
        "TIGHT": cds.DexMarketQuote("hyperliquid", "TIGHT", "TIGHT", 10.0, 0.0, 0.0, 5_000_000.0, 1_000_000.0, 10.0),
        "WIDE": cds.DexMarketQuote("hyperliquid", "WIDE", "WIDE", 10.0, 0.0, 0.0, 2_000_000.0, 1_000_000.0, 10.0),
    }
    monkeypatch.setattr(cds, "fetch_hyperliquid_quotes", lambda _c, info_url="": quotes)

    class _FakeResp:
        def __init__(self, doc: dict) -> None:
            self.status_code = 200
            self._doc = doc

        def json(self) -> dict:
            return self._doc

    class _FakeClient:
        def post(self, _url: str, json: dict) -> _FakeResp:
            coin = json.get("coin")
            if coin == "TIGHT":
                # 1 bps actual touch spread despite 10 bps impactPxs spread
                return _FakeResp({"levels": [[{"px": "9.9995"}], [{"px": "10.0005"}]]})
            # 8 bps actual touch spread
            return _FakeResp({"levels": [[{"px": "9.996"}], [{"px": "10.004"}]]})

    res = as_mm.discover_mm_target_coins(
        _FakeClient(),  # type: ignore[arg-type]
        include_hip3_growth=False,
        include_mid_liq_alts=True,
        min_book_spread_bps=5.0,
        min_day_vol_usd=100_000.0,
        max_coins=4,
    )
    assert res == ("WIDE",)


def test_stat_arb_treasury_sweep_preserves_negative_working_cash(tmp_path: Path) -> None:
    sdir = tmp_path / "sa_neg_cash"
    sdir.mkdir(parents=True, exist_ok=True)
    t0 = _ts_h(0)
    # Seed state with free_cash=-1000 and locked_margin=60000 -> equity=59000
    (sdir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 59_000.0,
                "free_cash_usd": -1_000.0,
                "swept_treasury_usd": 0.0,
                "last_tick_ms": t0,
                "positions": {
                    "ETH/BTC": {
                        "pair": "ETH/BTC",
                        "coin_a": "ETH",
                        "coin_b": "BTC",
                        "sign_a": 1.0,
                        "notional_a_usd": 60_000.0,
                        "notional_b_usd": 60_000.0,
                        "margin_locked_usd": 60_000.0,
                        "last_px_a": 3000.0,
                        "last_px_b": 90000.0,
                        "cum_cost_usd": 10.0,
                        "cum_pair_pnl_usd": 0.0,
                        "net_pnl_usd": -10.0,
                        "hours_held": 1.0,
                        "opened_ms": t0,
                        "last_accrual_ms": t0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    n = 60
    eth = [3000.0] * n
    btc = [90000.0] * n
    cfg = sa.StatArbPaperConfig(
        enable_treasury_auto_sweep=True,
        accrue_funding=False,
        use_alo_maker=False,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        max_pair_gross_equity_frac=0.0,
    )
    res = sa.run_stat_arb_paper_tick(
        state_dir=sdir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth, "BTC": btc},
        live_marks={"ETH": 3000.0, "BTC": 90000.0},
    )
    assert res["state"]["free_cash_usd"] == -1000.0
    assert res["state"]["equity_usd"] == 59_000.0

    # Second flat tick must NOT invent +$1,000 phantom profit
    res2 = sa.run_stat_arb_paper_tick(
        state_dir=sdir,
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth, "BTC": btc},
        live_marks={"ETH": 3000.0, "BTC": 90000.0},
    )
    assert res2["state"]["equity_usd"] == 59_000.0


def test_boros_carry_accrual_capped_at_maturity(tmp_path: Path) -> None:
    bdir = tmp_path / "boros_cap"
    bdir.mkdir(parents=True, exist_ok=True)
    t0 = _ts_h(0)
    (bdir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 25_000.0,
                "equity_usd": 25_000.0,
                "last_tick_ms": t0,
                "positions": {
                    "btc-mat": {
                        "market_id": "btc-mat",
                        "symbol": "BTC",
                        "side": "long_yu",
                        "notional_usd": 5_000.0,
                        "collateral_posted_usd": 1_250.0,
                        "entry_fixed_apr_pct": 5.0,
                        "last_floating_apr_pct": 30.0,  # 25% carry spread
                        "last_mark_apr_pct": 5.0,
                        "days_to_maturity": 0.5,  # exactly 12 hours remaining
                        "mtm_value_usd": 0.0,
                        "hours_held": 0.0,
                        "cum_funding_usd": 0.0,
                        "cum_cost_usd": 0.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = bp.BorosPaperConfig(hold_to_maturity=True)
    # Run 13 hours later with expired market absent from snapshot
    res = bp.run_boros_paper_tick(
        state_dir=bdir,
        cfg=cfg,
        now_ms=t0 + 13 * 3_600_000,
        snapshot={"observed_at_ms": t0 + 13 * 3_600_000, "markets": []},
    )
    expected_12h = 5_000.0 * 0.25 * (12.0 / 8_760.0)
    assert abs(res["state"]["cum_funding_usd"] - expected_12h) < 1e-3
    assert res["state"]["positions"] == {}

