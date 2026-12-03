"""Focused regression tests for post-6c42786 live yield audit follow-up upgrades.

Covers:
1. Autopilot shrunk expected APR for event sleeves (unblocking flat stat_arb/micro_alpha
   rebalance payback) + Carry-Tilted Mean-Variance tilt.
2. Doctor EVENT_CRON_PHASE_ERROR alignment to :56:30 UTC pre-settlement window,
   PREMATURE_EXIT_CHURN exclusion of paid-back/take-profit trades, and active_universe
   scoping for MM_UNIVERSE_STARVATION.
3. Pendle Boros Roll-Down / Implied-APR mean-reversion early take-profit exit,
   underwater legacy ROE exit, and dynamic TTM margin recycling into Tier-0.
4. Shared concave-impact child slicing + :00 settlement execution-timing overlay +
   Cross-DEX dynamic slippage payback gate & Extended 0 bps passive maker fee.
5. HIP-3 Growth Mode x Lighter RWA cross-venue pairing (0.60 bps RT maker) &
   Avellaneda-Stoikov MM continuous funding-drift reservation skew + active_universe persistence.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from hl_quant import cross_dex_scanner as cds
from hl_quant import execution_stress as es
from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_cross_dex_paper as xdp
from hl_quant import hl_diagnostics_doctor as doc
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_telemetry_diagnostics as td


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Autopilot shrunk expected APR & Carry-Tilted MVO
# ---------------------------------------------------------------------------


def test_autopilot_event_sleeve_shrunk_apr_unblocks_flat_stat_arb_payback() -> None:
    cfg = ap.AutopilotConfig(event_sleeve_shrinkage_half_life_days=7.0)
    # stat_arb earned +0.51% over 4 days (96h) and is currently flat (100% swept in Tier-0 @ 13.04%)
    sleeves = {
        "tier0_lending_reserve": {"apr_pct": 13.07},
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 100_510.0,
            "starting_capital_usd": 100_000.0,
            "positions_count": 0,
            "deployed_frac": 0.0,
            "swept_share": 1.0,
            "reserve_apr_pct": 13.04,
            "returns": [0.00051] * 10,
            "returns_dt_hours": [9.6] * 10,
        },
    }
    est_apr = ap.estimate_sleeve_expected_apr_pct("stat_arb_paper", sleeves, cfg=cfg, tier0_apr_pct=13.07)
    # Realized ann ~46.5% capped to 45%, shrunk with w = 96 / (96 + 168) = 0.3636 -> ~24.6% >> 13.07%
    assert est_apr > 20.0
    assert est_apr > sleeves["tier0_lending_reserve"]["apr_pct"]


def test_autopilot_event_sleeve_negative_track_does_not_inflate_payback() -> None:
    cfg = ap.AutopilotConfig(event_sleeve_shrinkage_half_life_days=7.0)
    sleeves = {
        "tier0_lending_reserve": {"apr_pct": 13.07},
        "stat_arb_paper": {
            "active": True,
            "positions_count": 0,
            "deployed_frac": 0.0,
            "swept_share": 1.0,
            "reserve_apr_pct": 13.04,
            "returns": [-0.001] * 10,
            "returns_dt_hours": [9.6] * 10,
        },
    }
    est_apr = ap.estimate_sleeve_expected_apr_pct("stat_arb_paper", sleeves, cfg=cfg, tier0_apr_pct=13.07)
    assert est_apr < 13.07


def test_autopilot_carry_tilted_mvo_favors_higher_excess_carry_sleeve() -> None:
    rets = [0.0004, -0.0001, 0.0003, 0.0002, -0.0001, 0.0005, 0.0002, 0.0003, -0.0001, 0.0004, 0.0002, 0.0003]
    sleeves = {
        "tier0_lending_reserve": {"active": True, "apr_pct": 10.0, "deployed_frac": 1.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 10.0, "deployed_frac": 1.0},
        "hip3_paper": {
            "active": True,
            "apr_pct": 38.0,
            "positions_count": 2,
            "deployed_frac": 1.0,
            "returns": list(rets),
            "returns_dt_hours": [4.0] * len(rets),
        },
        "boros_paper": {
            "active": True,
            "apr_pct": 7.0,
            "positions_count": 2,
            "deployed_frac": 1.0,
            "returns": list(rets),
            "returns_dt_hours": [4.0] * len(rets),
        },
        "cross_dex_paper": {
            "active": True,
            "apr_pct": 14.0,
            "positions_count": 2,
            "deployed_frac": 1.0,
            "returns": list(rets),
            "returns_dt_hours": [4.0] * len(rets),
        },
    }
    cfg_base = ap.AutopilotConfig(
        min_history_ticks_for_opt=6,
        min_risk_parity_days=0.0,
        use_ledoit_wolf_shrinkage=True,
        carry_tilt_strength=0.0,
        enforce_readiness_caps=False,
        max_single_sleeve_weight=0.60,
    )
    cfg_tilt = ap.AutopilotConfig(
        min_history_ticks_for_opt=6,
        min_risk_parity_days=0.0,
        use_ledoit_wolf_shrinkage=True,
        carry_tilt_strength=0.40,
        enforce_readiness_caps=False,
        max_single_sleeve_weight=0.60,
    )
    w_base = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg_base)
    w_tilt = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg_tilt)
    assert w_tilt["hip3_paper"] > w_base["hip3_paper"]
    assert w_tilt["cross_dex_paper"] < w_base["cross_dex_paper"]


# ---------------------------------------------------------------------------
# 2. Doctor & Telemetry Diagnostics
# ---------------------------------------------------------------------------


def test_doctor_event_cron_phase_accepts_56_30_and_flags_post_00(tmp_path: Path) -> None:
    trades_ok = [
        {"strategy_id": "micro_alpha_paper", "event_timing": {"opened_lag_sec": -210.0}, "exit_diagnostics": {}},
        {"strategy_id": "micro_alpha_paper", "event_timing": {"opened_lag_sec": -180.0}, "exit_diagnostics": {}},
    ]
    res_ok = doc.build_doctor_diagnostics_payload(tmp_path, window="itd", trades_payload={"trades": trades_ok})
    chk_ok = {c["check_id"]: c for c in res_ok["checks"]}["EVENT_CRON_PHASE_ERROR"]
    assert chk_ok["status"] == "OK"

    trades_late = [
        {"strategy_id": "micro_alpha_paper", "event_timing": {"opened_lag_sec": 45.0}, "exit_diagnostics": {}},
    ]
    res_late = doc.build_doctor_diagnostics_payload(tmp_path, window="itd", trades_payload={"trades": trades_late})
    chk_late = {c["check_id"]: c for c in res_late["checks"]}["EVENT_CRON_PHASE_ERROR"]
    assert chk_late["status"] == "WARN"

    trades_too_early = [
        {"strategy_id": "micro_alpha_paper", "event_timing": {"opened_lag_sec": -420.0}, "exit_diagnostics": {}},
    ]
    res_early = doc.build_doctor_diagnostics_payload(tmp_path, window="itd", trades_payload={"trades": trades_too_early})
    chk_early = {c["check_id"]: c for c in res_early["checks"]}["EVENT_CRON_PHASE_ERROR"]
    assert chk_early["status"] == "WARN"


def test_premature_exit_flag_excludes_paid_back_and_take_profit(tmp_path: Path) -> None:
    ma_dir = tmp_path / "hl_micro_alpha_paper"
    ma_dir.mkdir(parents=True)
    t0 = 1_796_270_190_000  # :56:30 UTC
    t1 = t0 + 18 * 60_000  # 18m hold
    df = pd.DataFrame(
        [
            {
                "ts_ms": t0,
                "action": "SETTLEMENT_OPEN",
                "coin": "XMR",
                "notional_usd": 5_000.0,
                "cost_usd": 2.0,
                "entry_spread_apr_pct": 80.0,
                "opened_lag_sec": -210.0,
            },
            {
                "ts_ms": t1,
                "action": "SETTLEMENT_CLOSE",
                "coin": "XMR",
                "notional_usd": 5_000.0,
                "cost_usd": 2.0,
                "hours_held": 0.30,
                "final_net_pnl_usd": 65.0,
                "paid_back": True,
                "reason": "settlement_horizon_exit",
                "entry_spread_apr_pct": 80.0,
                "opened_lag_sec": -210.0,
            },
        ]
    )
    df.to_parquet(ma_dir / "trades.parquet", index=False)
    closed_rows, _ = td._extract_strategy_trades(tmp_path, "micro_alpha_paper", tier0_apr=12.0)
    assert len(closed_rows) == 1
    assert closed_rows[0]["payback_achieved"] is True
    assert closed_rows[0]["exit_diagnostics"]["premature_exit_flag"] is False


def test_doctor_mm_starvation_scoped_to_active_universe(tmp_path: Path) -> None:
    summaries = {
        f"LEGACY{i}": {"coin": f"LEGACY{i}", "paused": True, "pause_reason": "non_hip3_growth", "inventory_usd": 0.0, "maker_fee_bps": 1.5}
        for i in range(10)
    }
    summaries["io:SKHX"] = {"coin": "io:SKHX", "paused": False, "inventory_usd": 0.0, "maker_fee_bps": 0.3, "median_book_spread_bps": 6.0}
    summaries["xyz:NVDA"] = {"coin": "xyz:NVDA", "paused": False, "inventory_usd": 0.0, "maker_fee_bps": 0.3, "median_book_spread_bps": 5.0}
    _write_json(
        tmp_path / "hl_mm_paper_queue" / "summary.json",
        {
            "mode": "paper_queue",
            "active_universe": ["io:SKHX", "xyz:NVDA"],
            "summaries": summaries,
        },
    )
    mm_diag = doc.build_mm_diagnostics_payload(tmp_path)
    assert mm_diag["total_coins"] == 2
    assert mm_diag["active_coins_count"] == 2
    assert mm_diag["paused_coins_count"] == 0
    res = doc.build_doctor_diagnostics_payload(tmp_path, mm_diag=mm_diag, trades_payload={"trades": []})
    chk = {c["check_id"]: c for c in res["checks"]}["MM_UNIVERSE_STARVATION"]
    assert chk["status"] == "OK"


# ---------------------------------------------------------------------------
# 3. Pendle Boros Roll-Down, Underwater Legacy Exit & TTM Margin Recycling
# ---------------------------------------------------------------------------


def test_boros_roll_down_take_profit_and_ttm_margin_recycling(tmp_path: Path) -> None:
    state_dir = tmp_path / "hl_boros_paper"
    t0 = 1_796_000_000_000
    cfg = bp.BorosPaperConfig(
        starting_capital_usd=25_000.0,
        slot_notional_usd=5_000.0,
        collateral_margin_ratio=0.25,
        hold_to_maturity=True,
        reserve_tier0_apr_pct=12.0,
        enable_roll_down_exit=True,
        roll_down_min_hold_hours=24.0,
        roll_down_min_implied_move_apr_pct=4.0,
        roll_down_min_exit_cost_mult=2.0,
        roll_down_target_irr_pct=25.0,
        enable_ttm_margin_recycling=True,
        ttm_margin_floor_ratio=0.25,
    )
    # Seed an open Short YU entered at 22% fixed (30d TTM -> $1,250 initial collateral)
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 25_000.0,
            "hwm_equity_usd": 25_000.0,
            "last_tick_ms": t0,
            "last_idle_accrual_ms": t0,
            "positions": {
                "MKT-HYPE": {
                    "market_id": "MKT-HYPE",
                    "symbol": "HYPERLIQUID-HYPE-25DEC2026",
                    "side": "short_yu",
                    "notional_usd": 5_000.0,
                    "collateral_posted_usd": 1_250.0,
                    "margin_locked_usd": 1_250.0,
                    "entry_fixed_apr_pct": 22.0,
                    "last_floating_apr_pct": 10.0,
                    "ewma_floating_apr_pct": 10.0,
                    "last_mark_apr_pct": 22.0,
                    "days_to_maturity": 30.0,
                    "entry_days_to_maturity": 30.0,
                    "hours_held": 0.0,
                    "cum_funding_usd": 0.0,
                    "cum_cost_usd": 4.75,
                    "mtm_value_usd": 0.0,
                    "opened_ms": t0,
                }
            },
        },
    )
    # Tick 1 (+12h, TTM drops to 15d -> verify TTM margin recycling scales collateral down to 50% = $625)
    t1 = t0 + 12 * 3_600_000
    snap1 = {
        "observed_at_ms": t1,
        "markets": [
            {
                "market_id": "MKT-HYPE",
                "symbol": "HYPERLIQUID-HYPE-25DEC2026",
                "is_actionable": True,
                "days_to_maturity": 15.0,
                "floating_apr_pct": 10.0,
                "mark_apr_pct": 20.0,  # Only 2% move -> no roll-down yet (< 24h)
                "best_bid_apr_pct": 20.0,
                "best_ask_apr_pct": 20.5,
            }
        ],
    }
    res1 = bp.run_boros_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t1, snapshot=snap1)
    pos1 = res1["state"]["positions"]["MKT-HYPE"]
    assert abs(pos1["collateral_posted_usd"] - 625.0) < 0.05

    # Tick 2 (+30h total held): implied mark compresses to 11% (-11% favorable move -> huge MTM gain, low remaining ROE)
    t2 = t1 + 18 * 3_600_000
    snap2 = {
        "observed_at_ms": t2,
        "markets": [
            {
                "market_id": "MKT-HYPE",
                "symbol": "HYPERLIQUID-HYPE-25DEC2026",
                "is_actionable": True,
                "days_to_maturity": 14.25,
                "floating_apr_pct": 10.0,
                "mark_apr_pct": 11.0,
                "best_bid_apr_pct": 11.0,
                "best_ask_apr_pct": 11.5,
            }
        ],
    }
    res2 = bp.run_boros_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t2, snapshot=snap2)
    assert "MKT-HYPE" not in res2["state"]["positions"]
    close_tr = [tr for tr in res2["trades"] if tr["action"] == "CLOSE"]
    assert len(close_tr) == 1
    assert close_tr[0]["reason"].startswith("roll_down_take_profit")
    assert close_tr[0]["final_net_pnl_usd"] > 10.0
    assert td.normalize_exit_reason(close_tr[0]["reason"]) == "take_profit"


def test_boros_underwater_legacy_exit_frees_trapped_margin(tmp_path: Path) -> None:
    state_dir = tmp_path / "hl_boros_paper"
    t0 = 1_796_000_000_000
    cfg = bp.BorosPaperConfig(
        starting_capital_usd=25_000.0,
        slot_notional_usd=5_000.0,
        collateral_margin_ratio=0.25,
        hold_to_maturity=True,
        exit_confirm_ticks=2,
        min_hold_hours_before_exit=24.0,
        reserve_tier0_apr_pct=13.0,
        use_term_ewma_exit_reference=True,
        use_limit_exit_order=True,
        enable_underwater_legacy_exit=True,
        underwater_legacy_exit_gap_apr_pct=3.0,
        underwater_exit_cost_mult=1.5,
    )
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 25_000.0,
            "equity_usd": 24_950.0,
            "hwm_equity_usd": 25_000.0,
            "last_tick_ms": t0,
            "last_idle_accrual_ms": t0,
            "positions": {
                "LEGACY-ETH": {
                    "market_id": "LEGACY-ETH",
                    "symbol": "HYPERLIQUID-ETH-25DEC2026",
                    "side": "short_yu",
                    "notional_usd": 5_000.0,
                    "collateral_posted_usd": 1_250.0,
                    "margin_locked_usd": 1_250.0,
                    "entry_fixed_apr_pct": 7.5,
                    "last_floating_apr_pct": 11.0,
                    "ewma_floating_apr_pct": 11.0,
                    "last_mark_apr_pct": 7.6,
                    "days_to_maturity": 25.0,
                    "hours_held": 30.0,
                    "cum_funding_usd": -1.5,
                    "cum_cost_usd": 4.75,
                    "mtm_value_usd": -0.3,
                    "opened_ms": t0 - 30 * 3_600_000,
                }
            },
        },
    )
    snap_base = {
        "market_id": "LEGACY-ETH",
        "symbol": "HYPERLIQUID-ETH-25DEC2026",
        "is_actionable": True,
        "days_to_maturity": 24.9,
        "floating_apr_pct": 11.0,
        "ewma_72h_floating_apr_pct": 11.0,
        "mark_apr_pct": 7.6,
        "best_bid_apr_pct": 7.6,
        "best_ask_apr_pct": 7.8,
    }
    # Tick 1 confirms streak=1 (not exited yet)
    r1 = bp.run_boros_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t0 + 3_600_000, snapshot={"observed_at_ms": t0 + 3_600_000, "markets": [snap_base]})
    assert "LEGACY-ETH" in r1["state"]["positions"]
    # Tick 2 confirms streak=2 -> exits cleanly via underwater_roe_below_tier0
    r2 = bp.run_boros_paper_tick(state_dir=state_dir, cfg=cfg, now_ms=t0 + 2 * 3_600_000, snapshot={"observed_at_ms": t0 + 2 * 3_600_000, "markets": [snap_base]})
    assert "LEGACY-ETH" not in r2["state"]["positions"]
    close_tr = [tr for tr in r2["trades"] if tr["action"] == "CLOSE"]
    assert len(close_tr) == 1
    assert close_tr[0]["reason"].startswith("underwater_roe_below_tier0")


# ---------------------------------------------------------------------------
# 4. Concave Slicing, :00 Settlement Overlay, Cross-DEX Dynamic Payback & Extended 0 bps Maker
# ---------------------------------------------------------------------------


def test_plan_concave_child_slices_splits_thin_book_within_180s() -> None:
    # Single $10k clip into $20k top-5 depth => 15 * (0.5)^0.55 = 10.25 bps (> 5.5 bps cap)
    # Split into 4 slices of $2.5k spaced by 30s => 90s total <= 180s, impact = 15 * (0.125)^0.55 = 4.78 bps <= 5.5 bps
    plan = es.plan_concave_child_slices(
        10_000.0,
        20_000.0,
        base_impact_bps=15.0,
        eta=0.55,
        replenishment_half_life_sec=15.0,
        max_exec_sec=180.0,
        min_slice_usd=1_000.0,
        max_slice_impact_bps=5.5,
    )
    assert plan.feasible is True
    assert plan.num_slices >= 3
    assert plan.total_exec_sec <= 180.0
    assert plan.concave_impact_bps <= 5.5


def test_evaluate_settlement_timing_overlay_entry_and_soft_exit() -> None:
    ts_05 = int(datetime(2026, 12, 3, 12, 5, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts_50 = int(datetime(2026, 12, 3, 12, 50, 0, tzinfo=timezone.utc).timestamp() * 1000)
    # High positive HL funding (+60% APR), short HL:
    # Entry at :05 UTC deferred (post-settlement dip), allowed at :50 UTC (pre-settlement bid-up)
    assert es.evaluate_settlement_timing_overlay(ts_05, hl_funding_apr_pct=60.0, is_entry=True, short_hl=True)[0] is True
    assert es.evaluate_settlement_timing_overlay(ts_50, hl_funding_apr_pct=60.0, is_entry=True, short_hl=True)[0] is False
    # Soft exit at :50 UTC deferred (collect imminent :00 payout), allowed at :05 UTC
    assert es.evaluate_settlement_timing_overlay(ts_50, hl_funding_apr_pct=60.0, is_entry=False, short_hl=True)[0] is True
    assert es.evaluate_settlement_timing_overlay(ts_05, hl_funding_apr_pct=60.0, is_entry=False, short_hl=True)[0] is False
    # Low funding (+15% APR): never deferred
    assert es.evaluate_settlement_timing_overlay(ts_05, hl_funding_apr_pct=15.0, is_entry=True, short_hl=True)[0] is False


def test_cross_dex_dynamic_slip_payback_and_extended_0bps_maker(tmp_path: Path) -> None:
    # Check Extended maker vs taker fee helper
    cfg_maker = xdp.CrossDexPaperConfig(extended_fee_bps=2.0, extended_maker_fee_bps=0.0)
    assert cfg_maker.other_fee_bps("extended", is_maker=True) == 0.0
    assert cfg_maker.other_fee_bps("extended", is_maker=False) == 2.0
    assert cfg_maker.other_fee_bps("lighter", is_maker=True) == 0.0

    # High-APR Extended pair (+130% APR) with ~8 bps L2 slip at $5k and +10 bps favorable mark basis:
    # rejected by static 5 bps L2 cap, accepted by dynamic payback gate.
    t0 = 1_796_280_000_000  # :33 UTC (neutral settlement minute)
    hl_q = {
        "DOGE": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="DOGE",
            raw_symbol="DOGE",
            mark_px=0.20020,
            oracle_px=0.20020,
            funding_rate_h=140.0 / 876000.0,
            funding_apr_pct=140.0,
            day_vol_usd=15_000_000.0,
            oi_usd=20_000_000.0,
            spread_bps=2.0,
        ),
    }
    ext_q = {
        "DOGE": cds.DexMarketQuote(
            dex="extended",
            coin="DOGE",
            raw_symbol="DOGE-USD",
            mark_px=0.20000,
            oracle_px=0.20000,
            funding_rate_h=10.0 / 876000.0,
            funding_apr_pct=10.0,
            day_vol_usd=8_000_000.0,
            oi_usd=10_000_000.0,
            spread_bps=2.0,
        ),
    }

    def _thin_book(venue: str, raw_sym: str):
        if venue == "hyperliquid":
            # Mid = 0.20020, top bid $500 at 0.20019, rest at 0.20010 => ~4.5 bps HL slip
            return ([(0.20019, 2500.0), (0.20010, 50_000.0)], [(0.20021, 2500.0), (0.20030, 50_000.0)])
        # Extended mid = 0.20000, top ask $500 at 0.20001, rest at 0.20010 => ~4.5 bps Ext slip (total ~9 bps > 5 bps, exec basis ~+1 bps > -3 bps)
        return ([(0.19999, 2500.0), (0.19990, 50_000.0)], [(0.20001, 2500.0), (0.20010, 50_000.0)])

    cfg_static = xdp.CrossDexPaperConfig(
        min_persistence_ticks=1,
        max_l2_slip_bps=5.0,
        use_passive_alo=True,
        use_other_maker_alo=True,
        extended_maker_fee_bps=0.0,
        enable_dynamic_slip_payback_gate=False,
        enable_maker_first_legging=False,
    )
    res_static = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "static",
        cfg=cfg_static,
        now_ms=t0,
        hl_quotes=hl_q,
        lighter_quotes={},
        extended_quotes=ext_q,
        book_fetcher=_thin_book,
    )
    assert len(res_static["state"]["positions"]) == 0

    cfg_dyn = xdp.CrossDexPaperConfig(
        min_persistence_ticks=1,
        max_l2_slip_bps=5.0,
        use_passive_alo=True,
        use_other_maker_alo=True,
        extended_maker_fee_bps=0.0,
        enable_dynamic_slip_payback_gate=True,
        max_dynamic_l2_slip_bps=16.0,
        max_dynamic_slip_payback_hours=24.0,
        enable_maker_first_legging=False,
    )
    res_dyn = xdp.run_cross_dex_paper_tick(
        None,  # type: ignore[arg-type]
        state_dir=tmp_path / "dyn",
        cfg=cfg_dyn,
        now_ms=t0,
        hl_quotes=hl_q,
        lighter_quotes={},
        extended_quotes=ext_q,
        book_fetcher=_thin_book,
    )
    assert "DOGE" in res_dyn["state"]["positions"]
    # Passive Extended maker fee 0.0 bps + HL maker 1.5 bps => one_way_fee_bps == 1.5
    assert res_dyn["state"]["positions"]["DOGE"]["entry_one_way_fee_bps"] == 1.5


def test_cex_dex_timing_overlay_defers_post_settlement_entry_only(tmp_path: Path) -> None:
    ts_05 = int(datetime(2026, 12, 3, 12, 5, 0, tzinfo=timezone.utc).timestamp() * 1000)
    hl_q = {
        "SOL": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="SOL",
            raw_symbol="SOL",
            mark_px=100.0,
            oracle_px=100.0,
            funding_rate_h=65.0 / 876000.0,
            funding_apr_pct=65.0,
            day_vol_usd=20_000_000.0,
            oi_usd=30_000_000.0,
            spread_bps=2.0,
        ),
    }
    cex_maps = {
        "okx": {
            "SOL": cds.DexMarketQuote(
                dex="okx",
                coin="SOL",
                raw_symbol="SOL-USDT-SWAP",
                mark_px=100.0,
                oracle_px=100.0,
                funding_rate_h=10.0 / 876000.0,
                funding_apr_pct=10.0,
                day_vol_usd=50_000_000.0,
                oi_usd=40_000_000.0,
                spread_bps=2.0,
            ),
        }
    }

    def _deep_book(venue: str, raw_sym: str, coin: str = ""):
        return ([(99.99, 500.0)], [(100.01, 500.0)])

    cfg = cdp.CexDexPaperConfig(
        min_persistence_ticks=1,
        enable_settlement_timing_overlay=True,
        settlement_overlay_min_apr_pct=40.0,
        use_ewma_entry_gate=False,
    )
    res = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cex_dex",
        cfg=cfg,
        now_ms=ts_05,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_maps,
        book_fetcher=_deep_book,
    )
    assert len(res["state"]["positions"]) == 0
    assert res["state"]["gate_rejections"].get("timing_gate", 0) >= 1


# ---------------------------------------------------------------------------
# 5. HIP-3 x Lighter RWA & MM Continuous Funding Skew + active_universe
# ---------------------------------------------------------------------------


def test_hip3_lighter_rwa_pairing_and_060bps_rt_maker() -> None:
    mock_lt = {
        "NVDA": cds.DexMarketQuote(
            dex="lighter",
            coin="NVDA",
            raw_symbol="NVDA",
            mark_px=150.0,
            oracle_px=150.0,
            funding_rate_h=5.0 / 876000.0,
            funding_apr_pct=5.0,
            day_vol_usd=4_000_000.0,
            oi_usd=3_000_000.0,
            spread_bps=2.0,
        ),
        "XAU": cds.DexMarketQuote(
            dex="lighter",
            coin="XAU",
            raw_symbol="XAU",
            mark_px=2700.0,
            oracle_px=2700.0,
            funding_rate_h=4.0 / 876000.0,
            funding_apr_pct=4.0,
            day_vol_usd=3_000_000.0,
            oi_usd=5_000_000.0,
            spread_bps=2.0,
        ),
        "BTC": cds.DexMarketQuote(
            dex="lighter",
            coin="BTC",
            raw_symbol="BTC",
            mark_px=95000.0,
            oracle_px=95000.0,
            funding_rate_h=10.0 / 876000.0,
            funding_apr_pct=10.0,
            day_vol_usd=50_000_000.0,
            oi_usd=80_000_000.0,
            spread_bps=1.0,
        ),
    }
    with patch.object(cds, "fetch_lighter_quotes", return_value=mock_lt):
        lt_mkts = hip3.fetch_lighter_rwa_as_hip3_markets(None, hip3_bases={"NVDA", "GOLD"})  # type: ignore[arg-type]
    by_base = {m.base_symbol: m for m in lt_mkts}
    assert set(by_base.keys()) == {"NVDA", "GOLD"}
    assert by_base["NVDA"].dex == "lighter"
    assert by_base["NVDA"].full_symbol == "lighter:NVDA"
    assert by_base["NVDA"].est_maker_fee_bps == 0.0
    assert by_base["GOLD"].full_symbol == "lighter:XAU"

    hl_nvda = hip3.Hip3BuilderMarket(
        dex="xyz",
        dex_full_name="xyz",
        full_symbol="xyz:NVDA",
        base_symbol="NVDA",
        mark_px=150.02,
        oracle_px=150.0,
        basis_vs_oracle_bps=1.33,
        funding_rate_h=45.0 / 876000.0,
        funding_apr_pct=45.0,
        day_vol_usd=8_000_000.0,
        oi_usd=10_000_000.0,
        only_isolated=False,
        max_leverage=10,
        growth_mode=True,
        deployer_fee_scale=1.0,
        est_taker_fee_bps=0.90,
        est_maker_fee_bps=0.30,
    )
    opps = hip3.scan_hip3_cross_builder_arb([hl_nvda, by_base["NVDA"]], min_spread_apr_pct=10.0)
    assert len(opps) == 1
    opp = opps[0]
    assert opp.short_symbol == "xyz:NVDA"
    assert opp.long_symbol == "lighter:NVDA"
    assert opp.both_growth_mode is True
    assert opp.est_rt_maker_fee_bps == 0.60
    assert opp.independent_dex_margin is True


def test_mm_continuous_funding_skew_tilts_fair_px_and_caps() -> None:
    book = mm.L2BookSnapshot(
        coin="xyz:NVDA",
        observed_ms=1_796_280_000_000,
        best_bid=149.95,
        best_ask=150.05,
        bid_sz1=50.0,
        ask_sz1=50.0,
        imbalance5=0.0,
        mid_px=150.0,
        microprice=150.0,
        book_spread_bps=6.67,
    )
    spec = mm.AssetSpec("xyz:NVDA", sz_decimals=2, max_leverage=10, growth_mode=True)
    p_base = mm.ASParams(hip3_growth_mode=True, continuous_funding_skew_beta=0.0)
    p_skew = mm.ASParams(hip3_growth_mode=True, continuous_funding_skew_beta=0.50, max_continuous_funding_skew_bps=2.5)

    d_base = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=p_base, funding_rate_1h_bps=2.0)
    d_pos = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=p_skew, funding_rate_1h_bps=2.0)
    d_neg = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=p_skew, funding_rate_1h_bps=-2.0)
    d_cap = mm.compute_as_quotes(book, spec, inventory_sz=0.0, sigma_tau_bps=4.0, params=p_skew, funding_rate_1h_bps=50.0)

    # Positive funding -> shorts receive funding -> fair_px shifts down (-1.0 bps)
    assert d_pos.fair_px < d_base.fair_px
    # Negative funding -> longs receive funding -> fair_px shifts up (+1.0 bps)
    assert d_neg.fair_px > d_base.fair_px
    # Extreme funding capped cleanly at -2.5 bps
    expected_cap_fair = 150.0 * (1.0 - 2.5e-4)
    assert abs(d_cap.fair_px - expected_cap_fair) < 1e-6


def test_mm_paper_queue_persists_active_universe(tmp_path: Path) -> None:
    snaps = {
        "xyz:NVDA": ([(149.90, 100.0)], [(150.10, 100.0)]),
        "io:SKHX": ([(99.90, 100.0)], [(100.10, 100.0)]),
    }
    mm.run_mm_paper_queue_tick(
        data_root=tmp_path,
        coins=("xyz:NVDA", "io:SKHX"),
        snapshots=snaps,
        params=mm.ASParams(hip3_growth_mode=True, hip3_growth_only=True),
        now_ms=1_796_280_000_000,
        out_subdir="hl_mm_paper_queue",
    )
    saved = json.loads((tmp_path / "hl_mm_paper_queue" / "summary.json").read_text(encoding="utf-8"))
    assert saved["active_universe"] == ["xyz:NVDA", "io:SKHX"]


def test_portfolio_netting_excludes_lighter_rwa_leg_from_hypercore_exposure(tmp_path: Path) -> None:
    from hl_quant import hl_portfolio_netting as pn

    _write_json(
        tmp_path / "hl_hip3_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "positions": {
                "NVDA": {
                    "short_symbol": "xyz:NVDA",
                    "long_symbol": "lighter:110",
                    "short_notional_usd": 5_000.0,
                    "long_notional_usd": 5_000.0,
                }
            },
        },
    )
    net_per_usd, _ = pn.extract_sleeve_exposures_per_usd(tmp_path)
    h3_exp = net_per_usd.get("hip3_paper") or {}
    assert "xyz:NVDA" in h3_exp
    assert h3_exp["xyz:NVDA"] < 0.0
    assert all("lighter" not in k.lower() and k != "110" for k in h3_exp)
