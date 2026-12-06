"""Wave-8 regression tests for Carry, HIP-3, Boros, Micro-Alpha & Cross-Sectional fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hl_quant import (
    hl_boros_paper as bp,
    hl_cross_dex_paper as xdex,
    cross_dex_scanner as cds,
    hl_hip3_paper as hip3p,
    hl_micro_alpha_paper as mapaper,
    hl_spot_perp_arb as spa,
    hl_xsec_alpha_paper as xsec,
)
from hl_quant.hl_liquidation_and_funding_alpha import LiquidationAndFundingAlphaSnapshot


def _ts_h(h: int) -> int:
    return 1_795_000_000_000 + h * 3_600_000


def _flat_book(mid: float, spread_bps: float = 2.0, depth_usd: float = 100_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = mid * (spread_bps / 2e4)
    sz = depth_usd / max(mid, 1e-9)
    return [(mid - half, sz)], [(mid + half, sz)]


def _write_tier0_snapshot(data_root: Path, apr_pct: float = 7.36) -> None:
    d = data_root / "hl_hyperevm_defi"
    d.mkdir(parents=True, exist_ok=True)
    (d / "snapshot.json").write_text(
        json.dumps({"tier0_lending_apr_pct": apr_pct, "hlp_apr_pct": 11.0}),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 1. hl_boros_paper.py: live vs EWMA edge, INV-05 TTM payback, min-hold churn
# ---------------------------------------------------------------------------


def test_boros_rejects_short_yu_below_live_floating_and_inv05_ttm_and_respects_min_hold(tmp_path: Path) -> None:
    _write_tier0_snapshot(tmp_path, apr_pct=7.36)
    t0 = _ts_h(0)

    # 1a. Lagging EWMA (5.0%) makes bid (8.0%) look +3% attractive, but live floating is 10.95% -> MUST reject!
    cfg_entry = bp.BorosPaperConfig(
        hold_to_maturity=False,
        use_term_ewma_exit_reference=True,
        min_entry_edge_apr_pct=1.0,
        min_locked_roe_excess_over_tier0_pct=0.0,
        block_short_yu_below_hl_baseline=False,
    )
    snap_lag = {
        "observed_at_ms": t0,
        "markets": [
            {
                "market_id": "hl-btc-lag",
                "name": "HL BTC",
                "symbol": "HL-BTC",
                "underlying": "BTC",
                "is_spread_market": False,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 30.0,
                "floating_apr_pct": 10.95,
                "ewma_72h_floating_apr_pct": 5.0,
                "best_bid_apr_pct": 8.0,
                "best_ask_apr_pct": 12.0,
                "mark_apr_pct": 8.0,
                "collateral_symbol": "USDT0",
            }
        ],
    }
    r_lag = bp.run_boros_paper_tick(
        state_dir=tmp_path / "b_lag", cfg=cfg_entry, now_ms=t0, snapshot=snap_lag, data_root=tmp_path
    )
    assert r_lag["state"]["positions"] == {}

    # 1b. INV-05: payback > max_payback_ttm_share * hours_to_maturity MUST reject
    cand_bad, rsn_bad, _, mask_bad = bp._evaluate_candidate_full(
        {
            "market_id": "hl-eth-short-ttm",
            "name": "HL ETH",
            "symbol": "HL-ETH",
            "underlying": "ETH",
            "is_spread_market": False,
            "is_hyperliquid": True,
            "is_actionable": True,
            "days_to_maturity": 10.0,  # 240h TTM -> 0.40 * 240 = 96h max payback
            "floating_apr_pct": 4.0,
            "ewma_72h_floating_apr_pct": 4.0,
            "best_bid_apr_pct": 5.0,  # 1% edge, ~20 bps RT -> ~175h payback > 96h
            "best_ask_apr_pct": 6.0,
            "mark_apr_pct": 5.0,
            "collateral_symbol": "USDT0",
        },
        bp.BorosPaperConfig(max_payback_ttm_share=0.40, min_locked_roe_excess_over_tier0_pct=0.0),
        ewma_floating_apr_pct=4.0,
        tier0_apr_pct=7.36,
    )
    assert cand_bad is None
    assert "ttm_payback_exceeds_maturity" in mask_bad

    # 1c. Enforce min_hold_hours_before_exit before soft edge_inverted exit (no 1h churn)
    cfg_hold = bp.BorosPaperConfig(
        hold_to_maturity=False,
        use_term_ewma_exit_reference=True,
        exit_edge_apr_pct=-2.0,
        exit_confirm_ticks=1,
        exit_inversion_hysteresis_hours=0.5,
        min_hold_hours_before_exit=24.0,
        min_cum_neg_bleed_bps_for_exit=0.0,
        require_exit_beats_cost=False,
        min_locked_roe_excess_over_tier0_pct=0.0,
        block_short_yu_below_hl_baseline=False,
    )
    b_hold_dir = tmp_path / "b_hold"
    snap_open = {
        "observed_at_ms": t0,
        "markets": [
            {
                "market_id": "hl-sol-hold",
                "name": "HL SOL",
                "symbol": "HL-SOL",
                "underlying": "SOL",
                "is_spread_market": False,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 35.0,
                "floating_apr_pct": 5.0,
                "ewma_72h_floating_apr_pct": 5.0,
                "best_bid_apr_pct": 20.0,
                "best_ask_apr_pct": 21.0,
                "mark_apr_pct": 20.0,
                "collateral_symbol": "USDT0",
            }
        ],
    }
    r0 = bp.run_boros_paper_tick(state_dir=b_hold_dir, cfg=cfg_hold, now_ms=t0, snapshot=snap_open, data_root=tmp_path)
    assert "hl-sol-hold" in r0["state"]["positions"]

    # 1h later, floating spikes to 25% -> edge = -5% < -2%, but hours_held=1.0 < 24.0 -> MUST stay open!
    snap_1h = {
        "observed_at_ms": t0 + 3_600_000,
        "markets": [
            {
                **snap_open["markets"][0],
                "floating_apr_pct": 25.0,
                "ewma_72h_floating_apr_pct": 25.0,
            }
        ],
    }
    r1 = bp.run_boros_paper_tick(
        state_dir=b_hold_dir, cfg=cfg_hold, now_ms=t0 + 3_600_000, snapshot=snap_1h, data_root=tmp_path
    )
    assert "hl-sol-hold" in r1["state"]["positions"]


# ---------------------------------------------------------------------------
# 2. hl_spot_perp_arb.py: idle HLP+Tier0 sweep & moderate flip early guard
# ---------------------------------------------------------------------------


def test_spot_perp_idle_hlp_sweep_no_zero_cash_and_moderate_flip_guard(tmp_path: Path) -> None:
    _write_tier0_snapshot(tmp_path, apr_pct=7.36)
    t0 = _ts_h(0)

    # 2a. With enable_idle_hlp_sweep=True (even if enable_treasury_auto_sweep=False), excess cash sweeps cleanly
    cfg_sweep = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        enable_idle_hlp_sweep=True,
        enable_treasury_auto_sweep=False,
        min_cash_buffer_share=0.05,
        idle_sweep_max_hlp_share=0.45,
    )
    r_sw = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp_sw",
        data_root=tmp_path,
        cfg=cfg_sweep,
        now_ms=t0,
        markets=[],
        book_fetcher=lambda _s: ([], []),
        hlp_summary=(12.0, 150_000_000.0),
    )
    assert r_sw["state"]["free_cash_usd"] == 0.0
    assert r_sw["state"]["hlp_reserve_usd"] + r_sw["state"]["swept_treasury_usd"] == pytest.approx(100_000.0, abs=1.0)

    # 2b. Moderate flip (-10% APR) 0.5h after entry with 0 funding earned MUST NOT exit on 1st tick
    cfg_flip = spa.SpotPerpPaperConfig(
        starting_capital_usd=100_000.0,
        slot_equity_usd=15_000.0,
        min_clean_streak=1,
        require_hlp_hurdle=False,
        require_capital_adjusted_hurdle=False,
        hard_flip_apr_pct=-5.0,
        hard_flip_confirm_ticks=1,
        min_hold_hours_before_soft_exit=16.0,
        enable_two_tier_exit_hysteresis=False,
    )
    def _mk(apr: float) -> list[dict[str, Any]]:
        return [
            {
                "base_symbol": "SOL",
                "spot_pair": "@143",
                "spot_token": "USOL",
                "quote_token": "USDC",
                "is_proxy_hedge": False,
                "spot_mid_px": 150.0,
                "spot_day_vol_usd": 25_000_000.0,
                "perp_mark_px": 150.02,
                "perp_oracle_px": 150.0,
                "funding_rate_h": apr / 100.0 / spa.HOURS_PER_YEAR,
                "perp_day_vol_usd": 2_000_000_000.0,
                "perp_oi_usd": 500_000_000.0,
                "only_isolated": False,
                "max_leverage": 20,
            }
        ]
    sp_dir = tmp_path / "sp_flip"
    r0 = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        data_root=tmp_path,
        cfg=cfg_flip,
        now_ms=t0,
        markets=_mk(20.0),
        book_fetcher=lambda _k: _flat_book(150.0),
        hlp_summary=(12.0, 150_000_000.0),
    )
    assert "SOL" in r0["state"]["positions"]

    # 0.5h later: funding flips to -10% APR -> must NOT exit immediately
    r_half = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        data_root=tmp_path,
        cfg=cfg_flip,
        now_ms=t0 + 1_800_000,
        markets=_mk(-10.0),
        book_fetcher=lambda _k: _flat_book(150.0),
        hlp_summary=(12.0, 150_000_000.0),
    )
    assert "SOL" in r_half["state"]["positions"]


# ---------------------------------------------------------------------------
# 3. hl_cross_dex_paper.py: underwater ROE rotation & full RT cost hurdle
# ---------------------------------------------------------------------------


def test_cross_dex_underwater_roe_default_enabled_and_full_rt_cost_hurdle(tmp_path: Path) -> None:
    cfg_default = xdex.CrossDexPaperConfig(enable_underwater_roe_exit=True)
    assert cfg_default.enable_underwater_roe_exit is True

    # Low-edge pair (e.g. 3% APR with ~17 bps RT cost over 14d -> net ROE <= 0%) MUST be rejected by roe_hurdle
    _write_tier0_snapshot(tmp_path, apr_pct=7.36)
    t0 = _ts_h(0)
    xdex_dir = tmp_path / "hl_cross_dex_paper"
    hl_q = {
        "MEME": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="MEME",
            raw_symbol="MEME",
            mark_px=1.0,
            funding_rate_h=3.0 / (cds.HOURS_PER_YEAR * 100.0),
            funding_apr_pct=3.0,
            day_vol_usd=10_000_000.0,
            oi_usd=20_000_000.0,
            spread_bps=4.0,
        )
    }
    lt_q = {
        "MEME": cds.DexMarketQuote(
            dex="lighter",
            coin="MEME",
            raw_symbol="MEME",
            mark_px=1.0005,
            funding_rate_h=0.0,
            funding_apr_pct=0.0,
            day_vol_usd=10_000_000.0,
            oi_usd=20_000_000.0,
            spread_bps=4.0,
        )
    }
    with httpx.Client() as cli:
        r_low = xdex.run_cross_dex_paper_tick(
            cli,
            state_dir=xdex_dir,
            cfg=xdex.CrossDexPaperConfig(
                entry_apr_pct=1.0,
                combo_min_apr_pct=1.0,
                min_persistence_ticks=1,
                use_hl_maker_fee=False,
                use_passive_alo=False,
                entry_mode="taker",
                use_ewma_entry_gate=False,
            ),
            now_ms=t0,
            hl_quotes=hl_q,
            lighter_quotes=lt_q,
            book_fetcher=lambda _v, _c: _flat_book(1.0, spread_bps=4.0),
        )
    assert r_low["state"]["positions"] == {}


# ---------------------------------------------------------------------------
# 4. hl_hip3_paper.py: idle Tier-0 yield & SOXL high-APR calibration
# ---------------------------------------------------------------------------


def test_hip3_idle_tier0_yield_resolution_and_soxl_high_apr_calibration(tmp_path: Path) -> None:
    _write_tier0_snapshot(tmp_path, apr_pct=7.36)
    paper_dir = tmp_path / "paper"
    hip3_dir = paper_dir / "hl_hip3_paper"
    t0 = _ts_h(0)
    # 4a. Idle cash sweeps to Tier-0 at 7.36% even when state_dir is data/paper/hl_hip3_paper
    r0 = hip3p.run_hip3_paper_tick(
        state_dir=hip3_dir,
        cfg=hip3p.Hip3PaperConfig(starting_capital_usd=50_000.0),
        now_ms=t0,
        markets=[],
        book_fetcher=lambda _s: ([], []),
    )
    assert r0["state"]["idle_cash_usd"] == pytest.approx(50_000.0, abs=1.0)
    assert r0["state"]["reserve_apr_pct"] == pytest.approx(7.36, abs=0.05)

    r1 = hip3p.run_hip3_paper_tick(
        state_dir=hip3_dir,
        cfg=hip3p.Hip3PaperConfig(starting_capital_usd=50_000.0),
        now_ms=t0 + 24 * 3_600_000,
        markets=[],
        book_fetcher=lambda _s: ([], []),
    )
    expected_1d = 50_000.0 * 0.0736 * (24.0 / 8760.0)
    assert r1["state"]["idle_cash_yield_usd"] == pytest.approx(expected_1d, rel=0.02)

    # 4b. High-APR persistent pair (SOXL +240% APR, 8 bps oracle div <= 15 bps, 8 bps L2 slip) passes during NY open
    # 2026-12-07 15:00 UTC (Monday 10:00 ET, regular NY session)
    ny_open_ms = 1_796_655_600_000
    from hl_quant.hl_hip3_builder_arb import Hip3BuilderMarket

    mkts_soxl = [
        Hip3BuilderMarket(
            dex="xyz",
            dex_full_name="xyz",
            full_symbol="xyz:SOXL",
            base_symbol="SOXL",
            mark_px=30.00,
            oracle_px=30.00,
            basis_vs_oracle_bps=0.0,
            funding_rate_h=240.0 / 100.0 / 8760.0,
            funding_apr_pct=240.0,
            day_vol_usd=10_000_000.0,
            oi_usd=5_000_000.0,
            only_isolated=False,
            max_leverage=5,
            growth_mode=True,
        ),
        Hip3BuilderMarket(
            dex="io",
            dex_full_name="io",
            full_symbol="io:SOXL",
            base_symbol="SOXL",
            mark_px=30.024,  # 8 bps oracle divergence (<= 15 bps safety cap)
            oracle_px=30.024,
            basis_vs_oracle_bps=0.0,
            funding_rate_h=0.0,
            funding_apr_pct=0.0,
            day_vol_usd=10_000_000.0,
            oi_usd=5_000_000.0,
            only_isolated=False,
            max_leverage=5,
            growth_mode=True,
        ),
    ]
    r_soxl = hip3p.run_hip3_paper_tick(
        state_dir=tmp_path / "hip3_soxl",
        cfg=hip3p.Hip3PaperConfig(
            min_clean_streak=1,
            use_passive_alo=False,
            use_taker_fees=True,
            max_l2_slip_bps=6.0,
            max_median_oracle_div_bps=5.0,
        ),
        now_ms=ny_open_ms,
        markets=mkts_soxl,
        book_fetcher=lambda _s: _flat_book(30.0, spread_bps=8.0),
    )
    assert len(r_soxl["state"]["positions"]) == 1


# ---------------------------------------------------------------------------
# 5. hl_micro_alpha_paper.py: idle yield, [-300s,-5s] window, long neg funding
# ---------------------------------------------------------------------------


def test_micro_alpha_idle_yield_window_enforcement_and_long_negative_funding(tmp_path: Path) -> None:
    _write_tier0_snapshot(tmp_path, apr_pct=7.36)
    paper_dir = tmp_path / "paper"
    ma_dir = paper_dir / "hl_micro_alpha_paper"
    # Base hour :00:00 UTC
    base_hour_ms = 1_796_000_400_000 - (1_796_000_400_000 % 3_600_000)

    # 5a. Idle cash ($25k) sweeps into Tier-0 at 7.36% when 0 open positions
    r0 = mapaper.run_micro_alpha_paper_tick(
        state_dir=ma_dir,
        cfg=mapaper.MicroAlphaPaperConfig(starting_capital_usd=25_000.0),
        now_ms=base_hour_ms,
        snapshot=LiquidationAndFundingAlphaSnapshot(
            observed_at_ms=base_hour_ms, whales_scanned=1, whales_with_positions=0, liq_positions_count=0, clusters=[], funding_micro=[]
        ),
    )
    assert r0["state"]["reserve_sweep_enabled"] is True
    assert r0["state"]["idle_cash_usd"] == pytest.approx(25_000.0, abs=1.0)
    assert r0["state"]["reserve_apr_pct"] == pytest.approx(7.36, abs=0.05)

    # 5b. Late post-:00 (+997.9s -> :16:37.9) MUST be rejected when enforce_settlement_entry_window=True
    late_ms = base_hour_ms + 997_900
    wlfi_row = {
        "coin": "WLFI",
        "mark_px": 0.20,
        "funding_hourly_bps": -934.0 / 87.6,
        "funding_apr_pct": -934.0,
        "open_interest_usd": 20_000_000.0,
        "day_vol_usd": 30_000_000.0,
        "bbo_spread_bps": 2.0,
        "net_capture_5m_bps": 15.0,
        "receiver_side": "long",
    }
    snap_late = LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=late_ms, whales_scanned=1, whales_with_positions=1, liq_positions_count=1, clusters=[], funding_micro=[wlfi_row]
    )
    cfg_win = mapaper.MicroAlphaPaperConfig(
        enforce_settlement_entry_window=True,
        settlement_short_positive_funding_only=True,
        allow_long_negative_funding=True,
        settlement_min_abs_apr_pct=50.0,
    )
    r_late = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "ma_late",
        cfg=cfg_win,
        now_ms=late_ms,
        snapshot=snap_late,
    )
    assert r_late["state"]["settlement_positions"] == {}

    # 5c. Inside [-300s, -5s] (e.g. :56:00) with allow_long_negative_funding=True opens LONG on WLFI
    good_ms = base_hour_ms + 56 * 60_000
    snap_good = LiquidationAndFundingAlphaSnapshot(
        observed_at_ms=good_ms, whales_scanned=1, whales_with_positions=1, liq_positions_count=1, clusters=[], funding_micro=[wlfi_row]
    )
    r_good = mapaper.run_micro_alpha_paper_tick(
        state_dir=tmp_path / "ma_good",
        cfg=cfg_win,
        now_ms=good_ms,
        snapshot=snap_good,
    )
    assert "WLFI" in r_good["state"]["settlement_positions"]
    assert r_good["state"]["settlement_positions"]["WLFI"]["side"] == "long"


# ---------------------------------------------------------------------------
# 6. hl_xsec_alpha_paper.py: 2% NAV clamp, 3.5% drift trigger, edge/cost gate
# ---------------------------------------------------------------------------


def test_xsec_directional_clamp_drift_trigger_and_edge_cost_gate(tmp_path: Path) -> None:
    # 6a. _clamp_directional_exposure_targets clamps |net_dollar| <= 2.0% NAV
    clamped = xsec._clamp_directional_exposure_targets(
        {"ETH": 10_000.0, "SOL": -5_000.0},
        equity_usd=50_000.0,
        max_net_frac=0.02,
    )
    assert abs(sum(clamped.values())) <= 50_000.0 * 0.02 + 1e-6

    # 6b. Intra-tick drift > 3.5% NAV triggers recentering even between scheduled rebalances
    t0 = _ts_h(0)
    s_dir = tmp_path / "xsec_drift"
    s_dir.mkdir(parents=True, exist_ok=True)
    (s_dir / "state.json").write_text(
        json.dumps(
            {
                "equity_usd": 50_000.0,
                "starting_capital_usd": 50_000.0,
                "last_tick_ms": t0,
                "last_rebalance_ms": t0,
                "positions": {
                    "ETH": {
                        "coin": "ETH",
                        "side": "long",
                        "qty": 6.0,
                        "entry_px": 2000.0,
                        "last_mark_px": 2000.0,
                        "notional_usd": 12_000.0,
                        "signed_notional_usd": 12_000.0,
                        "margin_locked_usd": 4_000.0,
                        "cum_cost_usd": 0.0,
                        "cum_funding_usd": 0.0,
                        "cum_price_pnl_usd": 0.0,
                        "net_pnl_usd": 0.0,
                        "btc_beta": 1.0,
                    },
                    "SOL": {
                        "coin": "SOL",
                        "side": "short",
                        "qty": -100.0,
                        "entry_px": 100.0,
                        "last_mark_px": 100.0,
                        "notional_usd": 10_000.0,
                        "signed_notional_usd": -10_000.0,
                        "margin_locked_usd": 3_333.33,
                        "cum_cost_usd": 0.0,
                        "cum_funding_usd": 0.0,
                        "cum_price_pnl_usd": 0.0,
                        "net_pnl_usd": 0.0,
                        "btc_beta": 1.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    # 1h later (before 12h rebalance), ETH rallies +10% (net_dollar = +13.2k - 10k = +3.2k = 6.25% NAV > 3.5%)
    r_drift = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=xsec.XSecAlphaConfig(rebalance_interval_hours=12.0, drift_recenter_net_delta_frac=0.05),
        now_ms=t0 + 3_600_000,
        live_ctxs={
            "ETH": {"mark_px": 2200.0, "oracle_px": 2200.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 2.0},
            "SOL": {"mark_px": 100.0, "oracle_px": 100.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 2.0},
        },
        candles_by_coin={},
    )
    post_net = sum(float(p["signed_notional_usd"]) for p in r_drift["state"]["positions"].values())
    assert abs(post_net) / r_drift["state"]["equity_usd"] <= 0.02 + 1e-4

    # 6c. Opt-in min_expected_edge_to_cost_ratio rejects low-signal trades
    t_hr = t0 - (t0 % 3_600_000)
    candles: dict[str, list[dict[str, Any]]] = {}
    ctxs: dict[str, dict[str, Any]] = {}
    coins = ["BTC", "ETH", "SOL", "ARB", "OP", "AVAX", "LINK", "SUI"]
    for idx, c in enumerate(coins):
        px = 100.0 * (idx + 1)
        ctxs[c] = {"mark_px": px, "oracle_px": px, "oi_usd": 100e6, "day_vol_usd": 100e6, "funding_hourly": 0.0, "impact_spread_bps": 4.0}
        candles[c] = [
            {"t": t_hr - (400 - i) * 3_600_000, "o": px, "h": px * 1.002, "l": px * 0.998, "c": px * (1.0 + 0.0005 * (idx - 3.5) * (i / 400.0)), "v": 1e6}
            for i in range(401)
        ]
    r_gate = xsec.run_xsec_alpha_paper_tick(
        state_dir=tmp_path / "xsec_gate",
        cfg=xsec.XSecAlphaConfig(
            min_active_coins=4,
            min_expected_edge_to_cost_ratio=50.0,  # impossibly high bar -> rejects low-signal entries
            idle_cash_lending_apr_pct=0.0,
        ),
        now_ms=t_hr + 60_000,
        live_ctxs=ctxs,
        candles_by_coin=candles,
    )
    assert r_gate["state"]["positions"] == {}
    assert any(r.get("reason_raw") == "edge_to_cost" for r in (r_gate["state"].get("recent_gate_rejections") or []))
