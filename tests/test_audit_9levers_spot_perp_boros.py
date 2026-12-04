from __future__ import annotations

from pathlib import Path

import pytest

from hl_quant import hl_boros_paper as bp
from hl_quant import hl_spot_perp_arb as spa


def _flat_book(mid: float, spread_bps: float = 2.0, depth_usd: float = 500_000.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    half = mid * (spread_bps / 2.0) / 1e4
    bid = mid - half
    ask = mid + half
    sz = depth_usd / max(mid, 1e-6)
    return [(bid, sz)], [(ask, sz)]


# ---------------------------------------------------------------------------
# Lever 3: Spot-Perp ROE Hurdle, Sunk-Cost Exit & Hysteresis Invariant
# ---------------------------------------------------------------------------


def test_lever3_default_24h_ewma_roe_hurdle_rejects_10_95_pct_at_1_43x_lock(tmp_path: Path) -> None:
    """Default SpotPerpPaperConfig enforces 24h EWMA ROE hurdle and rejects 10.95% funding (7.66% ROE) at 1.43x lock."""
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        enforce_settlement_window=False,
        enforce_half_life_gate=False,
        enforce_pre_settlement_ewma_filter=False,
        require_7d_funding_stability=False,
        entry_apr_pct=5.0,
        target_perp_leverage=2.32,  # ~1.43x capital lock
        liquid_pair_perp_leverage=2.32,
        tier0_lending_apr_pct=11.24,
        hurdle_amortization_days=30.0,
        positive_basis_fast_track_cover_ratio=0.80,
        enable_idle_hlp_sweep=True,
        use_24h_ewma_roe_hurdle=True,
    )
    assert cfg.use_24h_ewma_roe_hurdle is True

    t0 = 1_796_000_000_000
    mkts = [
        {
            "base_symbol": "ETH",
            "spot_pair": "@151",
            "spot_token": "UETH",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 25,
            "spot_mid_px": 3000.0,
            "spot_day_vol_usd": 40_000_000.0,
            "perp_mark_px": 3002.0,
            "perp_oracle_px": 3000.0,
            "funding_rate_h": 10.95 / (spa.HOURS_PER_YEAR * 100.0),
            "funding_history": [10.95 / (spa.HOURS_PER_YEAR * 100.0)] * 24,
            "spot_day_vol_usd": 40_000_000.0,
            "perp_day_vol_usd": 200_000_000.0,
            "perp_oi_usd": 100_000_000.0,
        }
    ]
    res = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp",
        cfg=cfg,
        now_ms=t0,
        markets=mkts,
        book_fetcher=lambda _k: _flat_book(3000.0, spread_bps=1.0),
        hlp_summary=(11.90, 150_000_000.0),
    )
    assert "ETH" not in res["state"]["positions"]
    assert res["state"].get("gate_rejections", {}).get("roe_hurdle", 0) >= 1


def test_lever3_sunk_cost_aware_exit_and_hysteresis_invariant(tmp_path: Path) -> None:
    """Exit hurdle is strictly < entry hurdle and sunk-cost aware: small shortfall < exit fee amort stays open."""
    entry_roe, _ = spa.compute_spot_perp_locked_roe_hurdle_apr(
        tier0_apr_pct=11.24,
        hlp_apr_pct=11.90,
        rt_cost_bps=0.0,
        capital_lock_multiplier=1.43,
        amort_days=30.0,
        buffer_apr_pct=0.0,
    )
    exit_roe = spa.compute_spot_perp_exit_roe_hurdle_apr(
        exit_benchmark_apr_pct=11.90,
        exit_cost_usd=0.0,
        net_equity_usd=14_300.0,
        exit_amort_days=14.0,
        entry_roe_hurdle_apr_pct=entry_roe,
    )
    assert entry_roe > exit_roe

    # Held position at 10.90% live ROE vs 11.24% Tier0 with $10k notional and 1.5 bps maker fee ($1.50 -> ~0.27% 14d amort)
    # 10.90% is < 11.24% Tier0, but >= 11.24 - 0.27 = 10.97%? Wait: use $4.00 exit cost (4 bps) -> ~0.73% amort -> hurdle 10.51%.
    # 10.90% >= 10.51% so sunk-cost-aware exit MUST keep position open!
    t0 = 1_796_100_000_000
    sp_dir = tmp_path / "sp_sunk"
    sp_dir.mkdir(parents=True, exist_ok=True)
    import json

    (sp_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "free_cash_usd": 85_690.0,
                "hlp_reserve_usd": 0.0,
                "last_tick_ms": t0,
                "ewma_24h_apr_by_symbol": {"BTC": {"val": 15.60, "last_ms": t0, "samples": 24}},
                "positions": {
                    "BTC": {
                        "base_symbol": "BTC",
                        "spot_pair": "@142",
                        "spot_token": "UBTC",
                        "asset_tier": "Crypto - Large Cap",
                        "direction": "forward",
                        "qty": 0.1,
                        "entry_spot_px": 100_000.0,
                        "entry_perp_px": 100_000.0,
                        "last_spot_px": 100_000.0,
                        "last_perp_px": 100_000.0,
                        "spot_notional_usd": 10_000.0,
                        "spot_collateral_usd": 10_000.0,
                        "perp_notional_usd": 10_000.0,
                        "perp_margin_usd": 4_310.0,
                        "max_leverage": 40,
                        "hours_held": 48.0,
                        "opened_ms": t0 - 48 * 3_600_000,
                        "last_accrual_ms": t0,
                        "entry_cost_usd": 4.0,
                        "cum_cost_usd": 4.0,
                        "cum_funding_usd": 20.0,
                        "cum_basis_mtm_usd": 0.0,
                        "payback_achieved": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    btc_mkt = [
        {
            "base_symbol": "BTC",
            "spot_pair": "@142",
            "spot_token": "UBTC",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "only_isolated": False,
            "max_leverage": 40,
            "spot_mid_px": 100_000.0,
            "perp_mark_px": 100_000.0,
            "perp_oracle_px": 100_000.0,
            "funding_rate_h": 15.60 / (spa.HOURS_PER_YEAR * 100.0),
            "spot_day_vol_usd": 50_000_000.0,
            "perp_day_vol_usd": 200_000_000.0,
            "perp_oi_usd": 100_000_000.0,
        }
    ]
    cfg = spa.SpotPerpPaperConfig(
        enable_passive_underwater_roe_exit=True,
        require_capital_adjusted_hurdle=True,
        include_hlp_in_capital_hurdle=True,
        enable_treasury_auto_sweep=True,
        tier0_lending_apr_pct=11.24,
        spot_maker_fee_bps=2.0,
        perp_maker_fee_bps=2.0,
        exit_confirm_ticks=1,
        min_hold_hours_before_soft_exit=24.0,
        enable_yield_bearing_collateral=False,
    )
    res = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        markets=btc_mkt,
        book_fetcher=lambda _k: _flat_book(100_000.0, spread_bps=1.0),
        hlp_summary=(11.30, 150_000_000.0),
        exit_only=True,
    )
    assert "BTC" in res["state"]["positions"]


def test_lever3_khype_collateral_loop_safety_bounds() -> None:
    cfg = spa.SpotPerpPaperConfig()
    assert 0.0 < cfg.khype_loop_max_ltv < cfg.khype_loop_repay_ltv < cfg.khype_loop_liq_ltv < 1.0
    own_mr, borrowed_mr, mult = spa._compute_khype_loop_sizing(
        2.3,
        max_ltv=cfg.khype_loop_max_ltv,
        own_margin_floor=cfg.khype_loop_own_margin_floor,
    )
    assert own_mr >= cfg.khype_loop_own_margin_floor
    assert borrowed_mr >= 0.0
    assert mult >= 1.0


# ---------------------------------------------------------------------------
# Lever 4: Boros Carry, Locked ROE, Payback, TTM Cap (<= 0.35) & EWMA Exit
# ---------------------------------------------------------------------------


def test_lever4_boros_defaults_and_locked_roe_payback_formulas(tmp_path: Path) -> None:
    cfg = bp.BorosPaperConfig(
        max_payback_ttm_share=0.35,
        use_term_ewma_exit_reference=True,
        min_hold_hours_before_exit=48.0,
    )
    assert cfg.max_payback_ttm_share <= 0.35
    assert cfg.use_term_ewma_exit_reference is True
    assert cfg.min_hold_hours_before_exit >= 24.0

    # long_yu: net_carry = EWMA_float (18.0%) - fixed_ask (8.0%) = 10.0%
    # locked_roe = 10.0% / 0.25 = 40.0% (NEVER entry_fixed_apr / 0.25 = 32.0%)
    # rt_cost_bps = DEFAULT_PERP_ROUND_TRIP_COST_BPS (9.0) + boros_fee_bps (10.0) = 19.0 bps
    # payback_h = (19/100) / 10.0 * 8760 = 166.44h
    t0 = 1_796_200_000_000
    snap = {
        "observed_at_ms": t0,
        "markets": [
            {
                "market_id": "hl-eth-1",
                "name": "Hyperliquid ETH",
                "symbol": "HL-ETH",
                "underlying": "ETH",
                "is_spread_market": False,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 40.0,  # 960h -> 166.44h / 960h = 0.173 <= 0.35
                "floating_apr_pct": 18.0,
                "ewma_72h_floating_apr_pct": 18.0,
                "best_bid_apr_pct": 7.5,
                "best_ask_apr_pct": 8.0,
                "mark_apr_pct": 7.8,
                "collateral_symbol": "USDT0",
            }
        ],
    }
    res = bp.run_boros_paper_tick(state_dir=tmp_path / "boros_long", cfg=cfg, now_ms=t0, snapshot=snap)
    pos = res["state"]["positions"]["hl-eth-1"]
    assert pos["side"] == "long_yu"
    assert pos["entry_edge_apr_pct"] == pytest.approx(10.0, abs=1e-4)
    assert pos["locked_roe_at_entry_pct"] == pytest.approx(40.0, abs=0.01)
    expected_rt_bps = cfg.perp_round_trip_cost_bps + cfg.boros_fee_bps
    expected_payback_h = (expected_rt_bps / 100.0) / 10.0 * 8760.0
    assert pos["min_payback_hours_at_entry"] == pytest.approx(expected_payback_h, abs=0.5)


def test_lever4_never_opens_short_yu_when_fixed_below_float_and_spread_market(tmp_path: Path) -> None:
    """short_yu must NEVER open when fixed_bid < EWMA_float (negative carry) on standard or spread markets."""
    cfg = bp.BorosPaperConfig(min_entry_edge_apr_pct=1.0, min_spread_apr_pct=1.0, min_locked_roe_excess_over_tier0_pct=0.0)
    t0 = 1_796_200_000_000
    snap = {
        "observed_at_ms": t0,
        "markets": [
            {
                "market_id": "std-neg",
                "name": "Hyperliquid BTC",
                "symbol": "HL-BTC",
                "underlying": "BTC",
                "is_spread_market": False,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 30.0,
                "floating_apr_pct": 15.0,
                "ewma_72h_floating_apr_pct": 15.0,
                "best_bid_apr_pct": 12.0,  # fixed_bid < float -> short_yu negative carry (-3%), ask=16% -> long_yu negative (-1%)
                "best_ask_apr_pct": 16.0,
                "mark_apr_pct": 14.0,
                "collateral_symbol": "USDT0",
            },
            {
                "market_id": "spread-neg",
                "name": "HL-GATE ETH Spread",
                "symbol": "HL-GATE-ETH",
                "underlying": "ETH",
                "is_spread_market": True,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 30.0,
                "floating_apr_pct": 10.0,
                "hl_ewma_72h_floating_apr_pct": 14.0,
                "gate_ewma_72h_floating_apr_pct": 4.0,  # spread EWMA = 10.0%
                "best_bid_apr_pct": 8.0,  # fixed_bid < spread EWMA -> negative carry
                "best_ask_apr_pct": 11.0,
                "mark_apr_pct": 9.5,
                "collateral_symbol": "USDT0",
            },
        ],
    }
    res = bp.run_boros_paper_tick(state_dir=tmp_path / "boros_neg", cfg=cfg, now_ms=t0, snapshot=snap)
    assert res["state"]["positions"] == {}


def test_lever4_strict_ttm_cap_0_35_rejects_inv05_violator(tmp_path: Path) -> None:
    """A candidate with 0.35 < payback_h / ttm_h <= 0.40 is rejected by max_payback_ttm_share=0.35."""
    cfg = bp.BorosPaperConfig(
        perp_round_trip_cost_bps=15.0,
        min_locked_roe_excess_over_tier0_pct=0.0,
        min_entry_edge_apr_pct=0.0,
        min_spread_apr_pct=0.0,
        base_edge_apr_pct=0.0,
        jump_buffer_apr_pct=0.0,
        max_breakeven_ttm_ratio=0.0,
        max_payback_ttm_share=0.35,
    )
    # rt_cost_bps = 25 bps -> edge = 6.0% -> payback_h = 0.0025 / 0.06 * 8760 = 365.0h
    # days = 40.0 -> ttm_h = 960.0h -> share = 365 / 960 = 0.3802 (> 0.35, <= 0.40) -> MUST reject!
    t0 = 1_796_200_000_000
    snap = {
        "observed_at_ms": t0,
        "markets": [
            {
                "market_id": "ttm-038",
                "name": "Hyperliquid SOL",
                "symbol": "HL-SOL",
                "underlying": "SOL",
                "is_spread_market": False,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 40.0,
                "floating_apr_pct": 14.0,
                "ewma_72h_floating_apr_pct": 14.0,
                "best_bid_apr_pct": 7.5,
                "best_ask_apr_pct": 8.0,  # edge = 6.0%
                "mark_apr_pct": 7.8,
                "collateral_symbol": "USDT0",
            }
        ],
    }
    res = bp.run_boros_paper_tick(state_dir=tmp_path / "boros_ttm", cfg=cfg, now_ms=t0, snapshot=snap)
    assert res["state"]["positions"] == {}
    assert res["state"]["boros_gate_rejections_detail"].get("ttm_payback_exceeds_maturity", 0) >= 1


def test_lever4_ewma_exit_reference_prevents_1h_noise_premature_exit(tmp_path: Path) -> None:
    """With use_term_ewma_exit_reference=True and min_hold_hours_before_exit=48h, 1h spot dip cannot close early."""
    cfg = bp.BorosPaperConfig(
        hold_to_maturity=False,
        exit_edge_apr_pct=-2.0,
        exit_confirm_ticks=1,
        min_locked_roe_excess_over_tier0_pct=0.0,
        use_term_ewma_exit_reference=True,
        min_hold_hours_before_exit=48.0,
    )
    t0 = 1_796_200_000_000
    snap_open = {
        "observed_at_ms": t0,
        "markets": [
            {
                "market_id": "hl-eth-ewma",
                "name": "Hyperliquid ETH",
                "symbol": "HL-ETH",
                "underlying": "ETH",
                "is_spread_market": False,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 40.0,
                "floating_apr_pct": 18.0,
                "ewma_72h_floating_apr_pct": 18.0,
                "best_bid_apr_pct": 7.5,
                "best_ask_apr_pct": 8.0,
                "mark_apr_pct": 7.8,
                "collateral_symbol": "USDT0",
            }
        ],
    }
    b_dir = tmp_path / "boros_ewma"
    r0 = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t0, snapshot=snap_open)
    assert "hl-eth-ewma" in r0["state"]["positions"]

    # 10h later: spot 1h floating crashes to -20% APR, while 72h EWMA stays positive -> must stay open!
    t1 = t0 + 10 * 3_600_000
    snap_dip = {
        "observed_at_ms": t1,
        "markets": [
            {
                "market_id": "hl-eth-ewma",
                "name": "Hyperliquid ETH",
                "symbol": "HL-ETH",
                "underlying": "ETH",
                "is_spread_market": False,
                "is_hyperliquid": True,
                "is_actionable": True,
                "days_to_maturity": 39.5,
                "floating_apr_pct": -20.0,
                "ewma_72h_floating_apr_pct": 14.0,
                "best_bid_apr_pct": 7.5,
                "best_ask_apr_pct": 8.0,
                "mark_apr_pct": 7.8,
                "collateral_symbol": "USDT0",
            }
        ],
    }
    r1 = bp.run_boros_paper_tick(state_dir=b_dir, cfg=cfg, now_ms=t1, snapshot=snap_dip)
    assert "hl-eth-ewma" in r1["state"]["positions"]
