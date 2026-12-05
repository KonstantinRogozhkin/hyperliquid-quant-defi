"""Regression tests for Sprint 1 Quick Wins (Boros, Micro-Alpha, Autopilot, Spot+Perp)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_micro_alpha_paper as mapaper
from hl_quant import hl_spot_perp_arb as spa
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant.scheduler import build_job_specs


def _ts_utc(year: int, month: int, day: int, hour: int, minute: int) -> int:
    from datetime import datetime, timezone

    return int(datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp() * 1000)


def test_boros_7d_ewma_48h_lock_bleed_gate_and_min_abs_fixed_filter(tmp_path: Path) -> None:
    cfg = bp.BorosPaperConfig(
        hold_to_maturity=False,
        use_term_ewma_exit_reference=True,
        floating_ewma_tau_hours=168.0,
        min_hold_hours_before_exit=48.0,
        min_cum_neg_bleed_bps_for_exit=9.5,
        exit_edge_apr_pct=-5.0,
        exit_confirm_ticks=2,
        min_entry_edge_apr_pct=8.0,
        min_spread_apr_pct=6.0,
        min_abs_fixed_apr_pct=5.0,
        max_breakeven_ttm_ratio=0.30,
    )
    t0 = _ts_utc(2026, 12, 1, 0, 23)
    snap0 = {
        "observed_at_ms": t0,
        "markets": [
            # HL-GATE with 2.4% fixed rate cannot pay back 19 bps RT -> rejected by min_abs_fixed_apr_pct
            {
                "market_id": "hl-gate-trap",
                "symbol": "HL-GATE",
                "underlying": "ETH",
                "is_actionable": True,
                "days_to_maturity": 22.0,
                "floating_apr_pct": -12.0,
                "best_bid_apr_pct": 2.4,
                "best_ask_apr_pct": 2.8,
                "mark_apr_pct": 2.4,
            },
            # HYPERLIQUID-ETH-25DEC2026 (+10.39% fixed - float) -> accepted cleanly
            {
                "market_id": "hl-eth-dec26",
                "symbol": "HYPERLIQUID-ETH-25DEC2026",
                "underlying": "ETH",
                "is_actionable": True,
                "days_to_maturity": 24.0,
                "floating_apr_pct": 10.95,
                "best_bid_apr_pct": 21.34,
                "best_ask_apr_pct": 22.00,
                "mark_apr_pct": 21.34,
            },
        ],
    }
    bdir = tmp_path / "boros"
    r0 = bp.run_boros_paper_tick(state_dir=bdir, cfg=cfg, now_ms=t0, snapshot=snap0)
    assert list(r0["state"]["positions"].keys()) == ["hl-eth-dec26"]

    # Transient 2-hour spikes in 1h floating rate (e.g. 35% -> instant edge -13.66%) must NOT trigger exit:
    # 7d EWMA moves slowly AND 48h min-hold + 9.5 bps bleed lock protect the slot.
    for h in (1, 2, 3, 4):
        th = t0 + h * 3_600_000
        rh = bp.run_boros_paper_tick(
            state_dir=bdir,
            cfg=cfg,
            now_ms=th,
            snapshot={
                "observed_at_ms": th,
                "markets": [
                    {
                        "market_id": "hl-eth-dec26",
                        "symbol": "HYPERLIQUID-ETH-25DEC2026",
                        "underlying": "ETH",
                        "is_actionable": True,
                        "days_to_maturity": 24.0 - h / 24.0,
                        "floating_apr_pct": 35.0,
                        "best_bid_apr_pct": 21.34,
                        "best_ask_apr_pct": 22.00,
                        "mark_apr_pct": 21.34,
                    }
                ],
            },
        )
        assert "hl-eth-dec26" in rh["state"]["positions"]
        assert rh["trades"] == []


def test_micro_alpha_58_to_03_window_positive_1m_capture_and_beta_hedge(tmp_path: Path) -> None:
    jobs = {j.name: j for j in build_job_specs()}
    assert jobs["micro_alpha_paper"].minutes == (1, 5, 15, 56)
    assert jobs["micro_alpha_paper"].second_for_minute(56) == 30

    cfg = mapaper.MicroAlphaPaperConfig(
        settlement_min_oi_usd=10_000_000.0,
        settlement_min_capture_1m_bps=5.0,
        settlement_min_capture_5m_bps=5.0,
        settlement_max_hold_minutes=8.0,
        settlement_post_hour_max_minutes=5.0,
        min_tick_interval_ms=120_000,
        enforce_settlement_entry_window=True,
        settlement_beta_hedge=True,
    )
    t_58 = _ts_utc(2026, 12, 2, 11, 58)
    snap = {
        "observed_at_ms": t_58 - 20 * 60_000,
        "clusters": [],
        "funding_micro": [
            # TRUMP has negative 1m capture (-31.6 bps) -> MUST BE REJECTED even if 5m is positive
            {
                "coin": "TRUMP",
                "open_interest_usd": 45_000_000.0,
                "mark_px": 10.0,
                "funding_hourly_bps": 4.0,
                "receiver_side": "short",
                "net_capture_1m_bps": -31.6,
                "net_capture_5m_bps": 7.0,
            },
            # PENDLE (+14.65 bps 1m / +15.68 bps 5m) -> ACCEPTED and hedged via BTC
            {
                "coin": "PENDLE",
                "open_interest_usd": 35_000_000.0,
                "mark_px": 5.0,
                "funding_hourly_bps": 5.0,
                "receiver_side": "short",
                "net_capture_1m_bps": 14.65,
                "net_capture_5m_bps": 15.68,
                "beta_btc": 1.0,
            },
        ],
    }
    sdir = tmp_path / "micro_alpha"
    r_open = mapaper.run_micro_alpha_paper_tick(
        state_dir=sdir,
        cfg=cfg,
        now_ms=t_58,
        snapshot=snap,
        live_marks={"PENDLE": 5.0, "TRUMP": 10.0, "BTC": 90_000.0},
    )
    assert set(r_open["state"]["settlement_positions"].keys()) == {"PENDLE"}
    p_pos = r_open["state"]["settlement_positions"]["PENDLE"]
    assert p_pos["beta_hedged"] is True
    assert p_pos["hedge_coin"] == "BTC"
    assert p_pos["hedge_notional_usd"] == pytest.approx(4_000.0)

    # At 12:03 UTC (5 minutes later, crossed :00): market rallies +2% across both PENDLE and BTC.
    # Naked short PENDLE would lose -$80, but long BTC beta hedge offsets +$80, preserving positive funding!
    t_03 = _ts_utc(2026, 12, 2, 12, 3)
    r_close = mapaper.run_micro_alpha_paper_tick(
        state_dir=sdir,
        cfg=cfg,
        now_ms=t_03,
        snapshot=snap,
        live_marks={"PENDLE": 5.10, "TRUMP": 10.20, "BTC": 91_800.0},
    )
    assert r_close["state"]["settlement_positions"] == {}
    close_tr = [t for t in r_close["trades"] if t["action"] == "SETTLEMENT_CLOSE"]
    assert len(close_tr) == 1
    # Funding = +$2.00 (5 bps on $4k), price PnL = -$80 + $80 = $0, exit fees = 2 legs * 1.5 bps * $4k = -$1.20 -> +$0.80
    assert close_tr[0]["net_pnl_usd"] == pytest.approx(0.80, abs=0.05)


def test_autopilot_yield_floor_14d_cost_gate_and_bootstrap_unattributed_pnl_fix(tmp_path: Path) -> None:
    # 1. Dynamic Yield Floor: when hyperevm_yield_stack (8.55%) < tier0_lending (10.42%) < HLP (11.28%),
    # hyperevm_yield_stack receives 0.0% weight and HLP fills up to 10% look-through cap!
    sleeves = {
        "spot_perp_paper": {
            "active": True,
            "positions_count": 2,
            "deployed_frac": 0.43,
            "internal_hlp_share": 0.15,
            "returns": [0.0005] * 8,
            "returns_dt_hours": [4.0] * 8,
        },
        "tier0_lending_reserve": {
            "apr_pct": 10.42,
            "yield_stack_healthy": True,
            "yield_stack_apr_pct": 8.55,
        },
        "hlp_savings_reserve": {
            "apr_pct": 11.28,
        },
    }
    cfg = ap.AutopilotConfig(
        max_hlp_reserve_weight=0.10,
        target_hlp_reserve_weight=0.10,
        max_tier0_reserve_weight=0.60,
        max_yield_stack_weight=0.18,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    assert w.get("hyperevm_yield_stack", 0.0) == 0.0
    lt_hlp = w["hlp_savings_reserve"] + w["spot_perp_paper"] * 0.15
    assert lt_hlp == pytest.approx(0.10, abs=0.005)

    # 2. Attribution reconciliation of the exact -$70.00 Day-0 bootstrap allocation cost
    ap_dir = tmp_path / "hl_autopilot"
    ap_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"tick_ms": 1_764_000_000_000, "equity_usd": 249_930.0, "net_equity_usd": 249_930.0, "rebalanced": False},
            {"tick_ms": 1_764_400_000_000, "equity_usd": 249_928.21, "net_equity_usd": 249_894.52, "rebalanced": True},
        ]
    ).to_parquet(ap_dir / "ticks.parquet", index=False)
    pd.DataFrame(
        [
            {
                "tick_ms": 1_764_400_000_000,
                "observed_at_utc": "2026-12-02 00:00 UTC",
                "reason": "deadband_drift(6.00%)",
                "turnover_pct": 20.0,
                "turnover_usd": 50_000.0,
                "cost_usd": 43.83,
                "gross_equity_usd": 249_928.21,
                "before_weights_json": "{}",
                "after_weights_json": "{}",
            }
        ]
    ).to_parquet(ap_dir / "rebalances.parquet", index=False)
    (ap_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 250_000.0,
                "gross_equity_usd": 249_928.21,
                "net_equity_usd": 249_894.52,
                "cum_mgmt_fee_usd": 33.69,
                "cum_perf_fee_usd": 0.0,
                "accrued_perf_fee_usd": 0.0,
                "cum_rebalance_cost_usd": 43.83,  # Legacy pre-fix state missing $70.00 Day-0 bootstrap cost
                "sleeve_pnl_backfill_v1": True,
                "sleeve_cum_pnl_usd": {"spot_perp_paper": 42.04},
                "sleeves": [
                    {
                        "name": "spot_perp_paper",
                        "label": "Spot+Perp",
                        "target_weight_pct": 24.0,
                        "actual_weight_pct": 24.0,
                        "allocation_usd": 60_000.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    attr = td.build_autopilot_attribution_payload(tmp_path)
    assert attr["bootstrap_cost_usd"] == pytest.approx(70.00, abs=0.01)
    assert attr["cum_rebalance_cost_usd"] == pytest.approx(113.83, abs=0.01)
    assert attr["unattributed_pnl_usd"] == pytest.approx(0.0, abs=0.02)


def test_spot_perp_tier0_hlp_hurdle_basis_fast_track_spot_l2_cap_and_low_idle_cash(tmp_path: Path) -> None:
    cfg = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        hlp_reserve_share=0.15,
        max_hlp_reserve_share=0.25,
        enable_idle_hlp_sweep=True,
        idle_sweep_max_hlp_share=0.25,
        idle_sweep_hot_cash_share=0.04,
        min_cash_buffer_share=0.04,
        enable_treasury_auto_sweep=True,
        treasury_margin_buffer_share=0.04,
        tier0_lending_apr_pct=10.42,
        require_hlp_hurdle=True,
        require_capital_adjusted_hurdle=True,
        include_hlp_in_capital_hurdle=True,
        hurdle_amortization_days=14.0,
        max_l2_slip_bps=4.0,
        max_spot_leg_rt_slip_bps=8.0,
        positive_basis_fast_track_cover_ratio=0.80,
        enable_two_tier_exit_hysteresis=True,
        hysteresis_min_neg_hours=5,
        hysteresis_min_cum_bleed_bps=3.0,
    )

    def _books(key: str):
        if key == "@PAXG_THIN":
            # Wide 40 bps spot spread -> > 8 bps spot RT slip -> rejected
            return ([(2694.6, 50.0)], [(2705.4, 50.0)])
        if key == "PURR":
            # Perp trades +60 bps above spot mid=1.0000 -> positive basis covers >= 80% of RT cost!
            return ([(1.0059, 100_000.0)], [(1.0061, 100_000.0)])
        if key == "PURR/USDC":
            return ([(0.9999, 100_000.0)], [(1.0001, 100_000.0)])
        return ([(99.99, 10_000.0)], [(100.01, 10_000.0)])

    markets = [
        # 1) SOL at base 10.95% funding -> ROE ~7.8% < max(Tier0 10.42%, HLP 11.28%) + 14d RT cost -> REJECTED
        {
            "base_symbol": "SOL",
            "spot_pair": "@SOL",
            "spot_token": "USOL",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "spot_mid_px": 100.0,
            "spot_day_vol_usd": 5_000_000.0,
            "perp_mark_px": 100.0,
            "perp_oracle_px": 100.0,
            "funding_rate_h": 0.1095 / 8760.0,
            "perp_day_vol_usd": 50_000_000.0,
            "perp_oi_usd": 20_000_000.0,
            "only_isolated": False,
            "max_leverage": 20,
            "expected_half_life_hours": 120.0,
        },
        # 2) Thin spot book -> REJECTED by spot_l2_rt_slip > 8.0 bps
        {
            "base_symbol": "XAUT",
            "spot_pair": "@PAXG_THIN",
            "spot_token": "XAUT",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "spot_mid_px": 2700.0,
            "spot_day_vol_usd": 1_000_000.0,
            "perp_mark_px": 2700.0,
            "perp_oracle_px": 2700.0,
            "funding_rate_h": 0.30 / 8760.0,
            "perp_day_vol_usd": 10_000_000.0,
            "perp_oi_usd": 5_000_000.0,
            "only_isolated": False,
            "max_leverage": 10,
            "expected_half_life_hours": 120.0,
        },
        # 3) PURR with +60 bps positive basis and +4% funding -> ACCEPTED via Positive-Basis Fast-Track!
        {
            "base_symbol": "PURR",
            "spot_pair": "PURR/USDC",
            "spot_token": "PURR",
            "quote_token": "USDC",
            "is_proxy_hedge": False,
            "spot_mid_px": 1.0,
            "spot_day_vol_usd": 2_000_000.0,
            "perp_mark_px": 1.006,
            "perp_oracle_px": 1.006,
            "funding_rate_h": 0.04 / 8760.0,
            "perp_day_vol_usd": 10_000_000.0,
            "perp_oi_usd": 5_000_000.0,
            "only_isolated": False,
            "max_leverage": 5,
            "expected_half_life_hours": 48.0,
        },
    ]
    sp_dir = tmp_path / "hl_spot_perp_paper"
    res = spa.run_spot_perp_paper_tick(
        state_dir=sp_dir,
        data_root=tmp_path,
        cfg=cfg,
        now_ms=_ts_utc(2026, 12, 2, 12, 27),
        markets=markets,
        book_fetcher=_books,
        hlp_summary=(11.28, 250_000_000.0),
    )
    st = res["state"]
    assert "SOL" not in st["positions"]
    assert "XAUT" not in st["positions"]
    assert "PURR" in st["positions"]
    # Idle cash buffer <= 4.1% of equity; HLP + Tier-0 Treasury sweep holds the rest!
    assert st["free_cash_usd"] <= st["equity_usd"] * 0.045
    assert (st["hlp_reserve_usd"] + st["swept_treasury_usd"]) >= st["equity_usd"] * 0.75
