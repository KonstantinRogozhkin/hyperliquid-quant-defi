from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant import cross_dex_scanner as cds
from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_telemetry_diagnostics as td
from hl_quant.hl_testnet_executor import AssetSpec
from hl_quant.scheduler import build_job_specs


def test_lookthrough_credits_realized_event_alpha_and_swept_reserves_net_of_fee(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    for folder, ts_col, start_eq, end_eq in (
        ("hl_stat_arb_paper", "tick_ms", 100_000.0, 100_750.0),
        ("hl_micro_alpha_paper", "ts_ms", 25_000.0, 25_180.0),
    ):
        p = data_root / folder
        p.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {ts_col: 1_796_000_000_000, "equity_usd": start_eq},
                {ts_col: 1_796_000_000_000 + 7 * 86_400_000, "equity_usd": end_eq},
            ]
        ).to_parquet(p / "ticks.parquet", index=False)

    ap_st = {
        "gross_equity_usd": 250_000.0,
        "risk_telemetry": {"tier0_lending_apr_pct": 10.0},
        "sleeves": [
            {"name": "stat_arb_paper", "actual_weight_pct": 30.0, "allocation_usd": 75_000.0},
            {"name": "micro_alpha_paper", "actual_weight_pct": 10.0, "allocation_usd": 25_000.0},
            {"name": "cex_dex_paper", "actual_weight_pct": 15.0, "allocation_usd": 37_500.0},
            {"name": "hlp_savings_reserve", "actual_weight_pct": 19.0, "allocation_usd": 47_500.0},
            {"name": "tier0_lending_reserve", "actual_weight_pct": 21.0, "allocation_usd": 52_500.0},
            {"name": "crisis_cta", "actual_weight_pct": 5.0, "allocation_usd": 12_500.0},
        ],
        "cta_state": {"weights": {"BTC": 0.0}, "idle_collateral_swept_share": 0.90},
    }
    ov = {
        "hlp_metrics": {"apr_pct": 12.2},
        "stat_arb_paper": {"equity_usd": 100_750.0, "starting_capital_usd": 100_000.0, "swept_treasury_usd": 100_750.0, "positions": {}},
        "micro_alpha_paper": {"equity_usd": 25_180.0, "starting_capital_usd": 25_000.0, "swept_treasury_usd": 25_180.0, "positions": {}},
        "cex_dex_paper": {"equity_usd": 100_000.0, "swept_treasury_usd": 96_000.0, "positions": {}},
    }
    analytics = {
        "leaderboard": [
            {"id": "crisis_cta", "days_tracked": 7, "share_price_gross": 1.005},
        ]
    }
    lt = td._compute_lookthrough_metrics(data_root, ap_st=ap_st, overview=ov, analytics=analytics)
    assert lt["expected_blended_net_apr_pct"] is not None
    assert lt["expected_blended_net_apr_pct"] >= 15.5

    # Flat/negative event sleeve returns must not be inflated above Tier-0
    pd.DataFrame(
        [
            {"tick_ms": 1_796_000_000_000, "equity_usd": 100_000.0},
            {"tick_ms": 1_796_000_000_000 + 7 * 86_400_000, "equity_usd": 99_500.0},
        ]
    ).to_parquet(data_root / "hl_stat_arb_paper" / "ticks.parquet", index=False)
    td._read_parquet_cached.cache_clear() if hasattr(td._read_parquet_cached, "cache_clear") else None
    lt_neg = td._compute_lookthrough_metrics(data_root, ap_st=ap_st, overview=ov, analytics={})
    assert lt_neg["expected_blended_net_apr_pct"] < lt["expected_blended_net_apr_pct"]


def test_stat_arb_wave2_pairs_and_clusters() -> None:
    for pair in (("AVAX", "NEAR"), ("AAVE", "CRV"), ("LTC", "BCH")):
        assert pair in sa.WAVE2_OOS_PAIRS
    assert sa.COIN_CLUSTERS["LTC"] == "pow_legacy"
    assert sa.COIN_CLUSTERS["BCH"] == "pow_legacy"


def test_cex_dex_persistent_8h_squeeze_and_high_slip_payback(tmp_path: Path) -> None:
    hl_q = {
        "APE": cds.DexMarketQuote(
            dex="hyperliquid",
            coin="APE",
            raw_symbol="APE",
            mark_px=1.0,
            oracle_px=1.0,
            funding_rate_h=-0.03,
            funding_apr_pct=-262.8,
            day_vol_usd=20_000_000.0,
            oi_usd=25_000_000.0,
            spread_bps=2.0,
        )
    }
    now_ms = 1_796_000_000_000
    cex_q = {
        "binance": {
            "APE": cds.DexMarketQuote(
                dex="binance",
                coin="APE",
                raw_symbol="APEUSDT",
                mark_px=1.001,
                oracle_px=1.001,
                funding_rate_h=-0.01,
                funding_apr_pct=-87.6,
                day_vol_usd=30_000_000.0,
                oi_usd=25_000_000.0,
                spread_bps=2.0,
                funding_interval_h=8.0,
                next_funding_ms=now_ms + 3_600_000,
            )
        }
    }
    hl_book = ([(0.9999, 50_000.0)], [(1.0001, 50_000.0)])
    cex_book = ([(1.0009, 50_000.0)], [(1.0011, 50_000.0)])
    state_dir = tmp_path / "cd"
    state_dir.mkdir(parents=True, exist_ok=True)
    # Seed streak=4 and warm EWMA
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_000.0,
                "spread_streaks": {"APE@binance:long_hl": {"n": 4, "first_ms": now_ms - 14_400_000, "last_inc_ms": now_ms - 1_800_000}},
                "ewma_apr_by_key": {"APE@binance:long_hl": 175.2},
            }
        ),
        encoding="utf-8",
    )
    cfg = cdp.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        child_clip_usd=3_500.0,
        min_adaptive_clip_usd=1_500.0,
        allow_persistent_8h_squeeze=True,
        require_7d_hl_funding_stability=False,
        enforce_cex_settlement_clock=False,
        enable_settlement_timing_overlay=False,
        use_hl_maker_fee=False,
        use_maker_fees=False,
        use_passive_alo=False,
    )
    res = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=now_ms,
        hl_quotes=hl_q,
        cex_quotes_by_venue=cex_q,
        book_fetcher=lambda v, *_a: hl_book if v == "hyperliquid" else cex_book,
    )
    pos = res["state"]["positions"].get("APE")
    assert pos is not None
    assert pos["hl_notional_usd"] == pytest.approx(1_750.0)  # 0.5 * 3500


def test_boros_negative_roe_exits_faster_than_positive_low_roe(tmp_path: Path) -> None:
    now_ms = 1_796_000_000_000
    snap = {
        "observed_at_ms": now_ms,
        "markets": [
            {
                "market_id": "HL-ETH",
                "name": "HYPERLIQUID-ETH-25DEC2026",
                "base_symbol": "ETH",
                "days_to_maturity": 20.0,
                "best_bid_apr_pct": 8.0,
                "best_ask_apr_pct": 8.5,
                "mark_apr_pct": 8.2,
                "floating_apr_pct": 1.0,
                "floating_ewma_24h_apr_pct": 1.0,
                "floating_ewma_72h_apr_pct": 1.0,
                "is_actionable": True,
            }
        ],
    }
    state_dir = tmp_path / "boros"
    state_dir.mkdir(parents=True, exist_ok=True)
    # Long YU at 8.5% fixed with floating 1.0% -> negative forward ROE (-30% on 0.25x margin), held 14h, streak=1
    (state_dir / "state.json").write_text(
        json.dumps(
            {
                "starting_capital_usd": 25_000.0,
                "equity_usd": 24_900.0,
                "last_tick_ms": now_ms - 3_600_000,
                "positions": {
                    "HL-ETH": {
                        "market_id": "HL-ETH",
                        "market_name": "HYPERLIQUID-ETH-25DEC2026",
                        "side": "long_yu",
                        "notional_usd": 5_000.0,
                        "collateral_posted_usd": 1_250.0,
                        "entry_fixed_apr_pct": 8.5,
                        "opened_ms": now_ms - 14 * 3_600_000,
                        "last_accrual_ms": now_ms - 3_600_000,
                        "hours_held": 13.0,
                        "underwater_roe_streak": 1,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = bp.BorosPaperConfig(
        enable_underwater_legacy_exit=True,
        underwater_require_nonpositive_edge=False,
        min_hold_hours_before_exit=48.0,
        exit_confirm_ticks=3,
        reserve_tier0_apr_pct=10.0,
    )
    res = bp.run_boros_paper_tick(state_dir=state_dir, cfg=cfg, snapshot=snap, now_ms=now_ms, exit_only=True)
    assert "HL-ETH" not in res["state"]["positions"]


def test_mm_widens_half_spread_on_negative_markout() -> None:
    params = mm.ASParams(enable_markout_spread_widening=True, markout_widen_trigger_bps=-1.0, markout_widen_slope=1.5, markout_widen_max_bps=8.0)
    book = mm.L2BookSnapshot(
        coin="xyz:NVDA",
        observed_ms=1_796_000_000_000,
        best_bid=99.98,
        best_ask=100.02,
        bid_sz1=10.0,
        ask_sz1=10.0,
        imbalance5=0.0,
        mid_px=100.0,
        microprice=100.0,
        book_spread_bps=4.0,
    )
    spec = AssetSpec(coin="xyz:NVDA", sz_decimals=2, max_leverage=10)
    q_clean = mm.compute_as_quotes(
        book, spec, inventory_sz=0.0, sigma_tau_bps=5.0, params=params, rolling_markout_5s_bps=0.5
    )
    q_toxic = mm.compute_as_quotes(
        book, spec, inventory_sz=0.0, sigma_tau_bps=5.0, params=params, rolling_markout_5s_bps=-5.0
    )
    assert q_toxic.half_spread_bps > q_clean.half_spread_bps


def test_autopilot_excess_tier0_routes_to_higher_expected_apr_sleeve() -> None:
    sleeves: dict[str, dict[str, Any]] = {
        "tier0_lending_reserve": {"active": True, "apr_pct": 10.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
        "stat_arb_paper": {"active": True, "equity_usd": 100_800.0, "starting_capital_usd": 100_000.0, "positions_count": 2, "deployed_frac": 0.4, "returns": [0.002] * 12, "returns_dt_hours": [4.0] * 12},
        "cex_dex_paper": {"active": True, "equity_usd": 100_500.0, "starting_capital_usd": 100_000.0, "positions_count": 2, "deployed_frac": 1.0, "apr_pct": 28.0, "returns": [0.001] * 12, "returns_dt_hours": [4.0] * 12},
        "hip3_paper": {"active": True, "equity_usd": 50_000.0, "starting_capital_usd": 50_000.0, "positions_count": 1, "deployed_frac": 1.0, "apr_pct": 4.0, "returns": [0.0001] * 12, "returns_dt_hours": [4.0] * 12},
    }
    cfg = ap.AutopilotConfig(
        max_tier0_reserve_weight=0.35,
        min_stat_arb_weight=0.26,
        stat_arb_pre_gate_cap_weight=0.35,
        carry_tilt_strength=0.85,
        enforce_readiness_caps=False,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert w["tier0_lending_reserve"] <= 0.3501
    assert w["cex_dex_paper"] > w["hip3_paper"]


def test_scheduler_wires_wave2_production_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HL_ENABLE_TESTNET_EXECUTION", raising=False)
    jobs = {j.name: j for j in build_job_specs()}
    sp_cmd = jobs["spot_perp_paper"].build_command(Path("/app"), tmp_path, False)
    sa_cmd = jobs["stat_arb_paper"].build_command(Path("/app"), tmp_path, False)
    ma_cmd = jobs["micro_alpha_paper"].build_command(Path("/app"), tmp_path, False)
    ap_cmd = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)

    assert "--enable-portfolio-margin" in sp_cmd
    assert "--max-slots" in sa_cmd and "14" in sa_cmd
    assert "--settlement-slot-notional-usd" in ma_cmd and "6000" in ma_cmd
    assert "--data-root" not in ma_cmd
    assert "--min-stat-arb-weight" in ap_cmd and ap_cmd[ap_cmd.index("--min-stat-arb-weight") + 1] == "0.06"
    assert "--max-tier0-reserve-weight" in ap_cmd and ap_cmd[ap_cmd.index("--max-tier0-reserve-weight") + 1] == "0.15"
    assert "--min-healthy-cex-dex-weight" in ap_cmd and ap_cmd[ap_cmd.index("--min-healthy-cex-dex-weight") + 1] == "0.22"
