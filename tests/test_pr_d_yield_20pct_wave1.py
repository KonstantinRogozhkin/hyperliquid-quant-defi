"""Regression tests for Wave 1 yield optimization & production bug fixes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_boros_paper as bp
from hl_quant import hl_cex_dex_paper as cdp
from hl_quant import hl_hip3_builder_arb as hip3
from hl_quant import hl_hip3_paper as hp
from hl_quant import hl_mm_avellaneda_stoikov as mm
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_telemetry_diagnostics as td


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Autopilot: EWMA acceleration, zero-cost fast-track, zero-payback exclusion, look-through mgmt fee
# ---------------------------------------------------------------------------


def test_autopilot_zero_payback_underwater_exclusion() -> None:
    sleeves = {
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "closed_pairs_count": 10,
            "payback_achieved_count": 7,
            "positions_count": 1,
            "returns": [0.001] * 10,
            "deployed_frac": 0.5,
        },
        "cross_dex_paper": {
            "active": True,
            "equity_usd": 49_920.0,
            "starting_capital_usd": 50_000.0,
            "closed_pairs_count": 12,
            "payback_achieved_count": 0,
            "positions_count": 0,
            "returns": [-0.0005] * 10,
            "deployed_frac": 0.0,
        },
        "boros_paper": {
            "active": True,
            "equity_usd": 24_860.0,
            "starting_capital_usd": 25_000.0,
            "closed_pairs_count": 13,
            "payback_achieved_count": 0,
            "positions_count": 4,
            "returns": [-0.001] * 10,
            "deployed_frac": 0.2,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 9.45},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    cfg = ap.AutopilotConfig(
        exclude_zero_payback_underwater_sleeves=True,
        enforce_readiness_caps=False,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=False, cfg=cfg)
    assert w["cross_dex_paper"] == 0.0
    assert w["boros_paper"] == 0.0
    assert w["stat_arb_paper"] > 0.0


def test_autopilot_ewma_acceleration_and_zero_cost_fast_track_and_lookthrough_fee(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_hyperevm_defi" / "snapshot.json",
        {"tier0_lending_apr_pct": 9.45, "hlp_apr_pct": 12.0},
    )
    _write_json(
        data_root / "hl_onchain_events" / "latest_snapshot.json",
        {"hlp_apr_pct": 12.0},
    )
    # Seed stat_arb with 50% swept_treasury_usd so look-through passive_reserve_share includes it
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "margin_locked_usd": 20_000.0,
            "swept_treasury_usd": 70_000.0,
            "positions": {"ETH/BTC": {"coin_a": "ETH", "coin_b": "BTC", "sign_a": 1.0, "notional_a_usd": 10_000.0, "notional_b_usd": 10_000.0}},
        },
    )
    t0 = 1_796_000_000_000
    state_dir.mkdir(parents=True, exist_ok=True)
    # Seed state where last rebalance was 6h ago (inside 24h cooldown, outside 4h zero-cost interval)
    # and HLP deposit was >96h ago so HLP lockup is inactive, while CTA/HLP/stat_arb are stuck low.
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "equity_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_share_price": 1.0,
            "last_tick_ms": t0 - 3_600_000,
            "last_rebalance_ms": t0 - 6 * 3_600_000,
            "last_rebalance_ts_ms": t0 - 6 * 3_600_000,
            "hlp_last_deposit_ts_ms": t0 - 120 * 3_600_000,
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 180_000.0,
                "hlp_savings_reserve": 20_000.0,
                "stat_arb_paper": 46_875.0,
                "crisis_cta": 3_125.0,
            },
            "target_weights": {
                "tier0_lending_reserve": 0.72,
                "hlp_savings_reserve": 0.08,
                "stat_arb_paper": 0.1875,
                "crisis_cta": 0.0125,
            },
        },
    )
    cfg = ap.AutopilotConfig(
        target_weight_ewma_alpha=0.25,
        rebalance_deadband_pct=10.0,
        min_rebalance_interval_hours=24.0,
        zero_cost_rebalance_min_interval_hours=4.0,
        zero_cost_rebalance_deadband_pct=2.5,
        target_hlp_reserve_weight=0.19,
        max_hlp_reserve_weight=0.20,
        unhedged_hlp_reserve_cap=0.20,
        min_stat_arb_weight=0.18,
        charge_mgmt_fee_on_passive_reserves=False,
        enforce_readiness_caps=False,
    )
    # Mock zero-cost tick: downward BTC/ETH/SOL series activates Crisis-CTA, HLP 12% > Tier-0 9.45%
    down = [100.0 * (0.99 ** i) for i in range(60)]
    flat = [100.0] * 60
    res = ap.run_autopilot_tick(
        None,
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        daily_closes={"BTC": down, "ETH": down, "SOL": down, "HYPE": flat, "PAXG": flat},
    )
    st = res["state"]
    # Crisis-CTA must accelerate directly toward 5% instead of 0.25*5 + 0.75*1.25 = 2.19%
    assert st["target_weights"]["crisis_cta"] == pytest.approx(0.05, abs=0.002)
    # HLP must accelerate with eff_alpha >= 0.75 (0.08 -> >= 0.16)
    assert st["target_weights"]["hlp_savings_reserve"] >= 0.155
    # Look-through passive_reserve_share includes 70% swept inside 18.75% stat_arb (~0.1312) + 0.80 direct = ~0.9312
    # Mgmt fee for 1h on 250k at 1% * (1 - 0.9312) = ~$0.0196 (vs ~$0.057 without look-through)
    assert st["cum_mgmt_fee_usd"] < 0.03


# ---------------------------------------------------------------------------
# 2. Stat-Arb: Hook-confirmed extended entry z & max_vol_scale cap
# ---------------------------------------------------------------------------


def test_stat_arb_hook_confirmed_extended_entry_z_and_stop(tmp_path: Path) -> None:
    cfg = sa.StatArbPaperConfig(
        max_entry_z=2.75,
        hook_confirmed_max_entry_z=3.25,
        hook_extended_slot_scale=0.65,
        stop_z=3.1,
        require_z_hook_confirmation=True,
        max_entry_z_accel=0.0,
        use_alo_maker=False,
        enable_stationarity_filter=False,
        enable_vol_scaled_sizing=False,
        max_half_life_hours=0.0,
        min_tp_cost_mult=0.0,
    )
    # Build 60-bar spread series: stable around log(2000/50000), then dips on bar 59 and hooks back on bar 60
    eth_closes = [2000.0 + (20.0 if i % 2 == 0 else -20.0) for i in range(58)] + [1915.0, 1930.0]
    btc_closes = [50000.0] * 60
    prev_z_val, _, _ = sa.compute_pair_zscore(eth_closes[:-1], btc_closes[:-1], lookback=59)
    z_val, _, _ = sa.compute_pair_zscore(eth_closes, btc_closes, lookback=60)
    assert z_val is not None and prev_z_val is not None
    assert prev_z_val < z_val < 0.0
    assert 2.75 <= abs(z_val) < 3.25
    res = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa",
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth_closes, "BTC": btc_closes},
        live_marks={"ETH": 1930.0, "BTC": 50000.0},
        cfg=cfg,
        now_ms=1_796_000_000_000,
    )
    pos = res["state"]["positions"]["ETH/BTC"]
    assert pos["hook_extended_entry"] is True
    assert pos["notional_a_usd"] == pytest.approx(6500.0, rel=1e-3)
    assert pos["effective_stop_z"] == pytest.approx(round(abs(z_val) + 0.85, 3), rel=1e-3)


# ---------------------------------------------------------------------------
# 3. CEXxDEX: Adaptive clip deduplication down to $500
# ---------------------------------------------------------------------------


def test_cexdex_adaptive_clip_steps_below_1500_when_min_500() -> None:
    cfg = cdp.CexDexPaperConfig(
        child_clip_usd=1750.0,
        min_adaptive_clip_usd=500.0,
        enable_adaptive_clip_sizing=True,
    )
    max_entry_clip_usd = min(cfg.slot_notional_usd, cfg.child_clip_usd)
    tested = []
    seen = set()
    for scale in (0.75, 0.50, 0.35, 0.25):
        cand = max(cfg.min_adaptive_clip_usd, round(max_entry_clip_usd * scale, 2))
        if cand > max_entry_clip_usd or cand in seen:
            continue
        seen.add(cand)
        tested.append(cand)
    assert tested == [1312.5, 875.0, 612.5, 500.0]


# ---------------------------------------------------------------------------
# 4. HIP-3: OI-proportional sizing & underwater ROE exit
# ---------------------------------------------------------------------------


def test_hip3_oi_proportional_sizing_and_underwater_roe_exit(tmp_path: Path) -> None:
    state_dir = tmp_path / "hip3"
    t0 = 1_796_000_000_000
    # Seed a held NVDA position at 80h with -4.59% APR (underwater vs 9.45% Tier-0)
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_000.0,
            "free_cash_usd": 45_000.0,
            "last_tick_ms": t0 - 3_600_000,
            "positions": {
                "NVDA": {
                    "base_symbol": "NVDA",
                    "short_symbol": "io:NVDA",
                    "long_symbol": "xyz:NVDA",
                    "direction": "Short io:NVDA / Long xyz:NVDA",
                    "short_dex": "io",
                    "long_dex": "xyz",
                    "both_growth_mode": True,
                    "any_only_isolated": False,
                    "leg_notional_usd": 5000.0,
                    "short_qty": 50.0,
                    "long_qty": 50.0,
                    "margin_locked_usd": 5000.0,
                    "per_leg_leverage": 2.0,
                    "opened_ms": t0 - 80 * 3_600_000,
                    "last_accrual_ms": t0 - 3_600_000,
                    "hours_held": 80.0,
                    "entry_short_px": 100.0,
                    "entry_long_px": 100.0,
                    "last_short_px": 100.0,
                    "last_long_px": 100.0,
                    "entry_cost_usd": 1.2,
                    "cum_cost_usd": 1.2,
                    "cum_funding_usd": 4.0,
                    "payback_achieved": True,
                    "ewma_12h_apr_pct": -4.6,
                    "underwater_roe_streak": 2,
                }
            },
        },
    )
    mkts = [
        hip3.Hip3BuilderMarket(
            dex="io", dex_full_name="io", full_symbol="io:NVDA", base_symbol="NVDA",
            mark_px=100.0, oracle_px=100.0, basis_vs_oracle_bps=0.0,
            funding_rate_h=-4.6 / 876000.0, funding_apr_pct=-4.6,
            day_vol_usd=10_000_000.0, oi_usd=5_000_000.0,
            only_isolated=False, max_leverage=10, growth_mode=True,
        ),
        hip3.Hip3BuilderMarket(
            dex="xyz", dex_full_name="xyz", full_symbol="xyz:NVDA", base_symbol="NVDA",
            mark_px=100.0, oracle_px=100.0, basis_vs_oracle_bps=0.0,
            funding_rate_h=0.0, funding_apr_pct=0.0,
            day_vol_usd=10_000_000.0, oi_usd=5_000_000.0,
            only_isolated=False, max_leverage=10, growth_mode=True,
        ),
    ]
    cfg = hp.Hip3PaperConfig(
        enable_two_tier_exit_hysteresis=True,
        enable_underwater_roe_exit=True,
        underwater_roe_confirm_ticks=3,
        idle_cash_lending_apr_pct=9.45,
        defer_off_hours_soft_exits=True,
        use_passive_alo=False,
        exit_apr_pct=-12.0,
    )
    res = hp.run_hip3_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        markets=mkts,
        book_fetcher=lambda sym: ([(99.99, 1000.0)], [(100.01, 1000.0)]),
        now_ms=t0,
    )
    assert "NVDA" not in res["state"]["positions"]
    assert any("underwater_roe_below_tier0" in json.dumps(r) for r in (res.get("trades") or []))


# ---------------------------------------------------------------------------
# 5. MM v3: wide_spread_adverse_pause cooldown auto-recovery
# ---------------------------------------------------------------------------


def test_mm_wide_spread_adverse_pause_recovers_after_cooldown() -> None:
    t0 = 1_796_000_000_000
    params = mm.ASParams(
        paper_adverse_pause_bps=-5.0,
        paper_adverse_pause_cooldown_min=60.0,
    )
    # Coin paused on wide_spread_adverse_pause 65m ago with prev_mk=-2.0 (above -5.0 threshold!)
    prev_s = {
        "paused": True,
        "halt_reason": "wide_spread_adverse_pause",
        "adverse_pause_since_ms": t0 - 65 * 60_000,
        "observed_at_ms": t0 - 5 * 60_000,
        "ewma_markout_bps": -2.0,
        "fills_count": 20,
        "net_pnl_usd": -0.1,
    }
    should_pause, next_since, eff_mk, tox_mult, size_scale, rec_until = mm._resolve_adverse_markout_pause_state(
        prev_s=prev_s,
        ts_ms=t0,
        prev_fills=20,
        prev_mk=-2.0,
        tkan_alpha_ic=0.05,
        coin_params=params,
    )
    assert should_pause is False
    assert next_since is None
    assert eff_mk == pytest.approx(-1.0)
    assert tox_mult == pytest.approx(1.15)
    assert size_scale == pytest.approx(0.50)
    assert rec_until == 22


# ---------------------------------------------------------------------------
# 6. Boros: Phantom spread-market zero-float & below-HL-baseline short_yu guards
# ---------------------------------------------------------------------------


def test_boros_blocks_phantom_spread_and_below_hl_shelf_short_yu() -> None:
    cfg = bp.BorosPaperConfig(
        use_term_ewma_exit_reference=True,
        allow_spot_fallback_when_ewma_cold=False,
        block_short_yu_below_hl_baseline=True,
        hl_baseline_floor_apr_pct=10.5,
        short_yu_bear_float_max_apr_pct=5.0,
    )
    # 1. Spread market with floating_apr_pct == 0.0 and nonzero EWMA -> rejected
    cand, reason, _, _ = bp._evaluate_candidate_full(
        {
            "market_id": 242,
            "symbol": "HYPERLIQUID-ETH-GATE-ETHUSDT-25DEC2026",
            "is_spread_market": True,
            "is_actionable": True,
            "days_to_maturity": 21.0,
            "floating_apr_pct": 0.0,
            "best_bid_apr_pct": 2.48,
            "best_ask_apr_pct": 2.52,
        },
        cfg,
        ewma_floating_apr_pct=4.4,
    )
    assert cand is None
    assert reason == "missing_floating_rate"

    # 2. Single HL market with bid=7.68% < 10.5% and ref_float=8.4% >= 5.0% -> short_yu blocked
    cand2, reason2, _, _ = bp._evaluate_candidate_full(
        {
            "market_id": 128,
            "symbol": "HYPERLIQUID-ETH-25DEC2026",
            "is_spread_market": False,
            "is_hyperliquid": True,
            "is_actionable": True,
            "days_to_maturity": 21.0,
            "floating_apr_pct": 10.95,
            "best_bid_apr_pct": 7.68,
            "best_ask_apr_pct": 7.95,
        },
        cfg,
        ewma_floating_apr_pct=7.20,
    )
    assert cand2 is None
    assert reason2 == "ewma_edge_below_hurdle"


# ---------------------------------------------------------------------------
# 7. Telemetry: :00 settlement time-stop not counted as premature_exit_flag
# ---------------------------------------------------------------------------


def test_telemetry_settlement_timestop_not_premature(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    ma_dir = data_root / "hl_micro_alpha_paper"
    ma_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    t0 = 1_796_300_000_000
    pd.DataFrame(
        [
            {
                "tick_ms": t0,
                "action": "SETTLEMENT_CLOSE",
                "pair": "STRK",
                "sleeve": "settlement_00",
                "notional_usd": 1060.0,
                "cost_usd": 0.32,
                "hold_hours": 0.31,
                "entry_apr_pct": 60.0,
                "exit_apr_pct": 45.0,
                "net_pnl_usd": -0.34,
                "paid_back": False,
                "reason": "below_exit_threshold",
            }
        ]
    ).to_parquet(ma_dir / "trades.parquet", index=False)
    payload = td.build_trades_payload(data_root, window="itd")
    assert payload["summary_by_strategy"]["micro_alpha_paper"]["premature_exits_count"] == 0


def test_codex_review_regressions_missing_quote_unknown_payback_and_tkan_ic(tmp_path: Path) -> None:
    # 1. Autopilot: missing payback_achieved_count (None) is treated as unknown, NOT 0 paybacks
    sleeves = {
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 100_500.0,
            "starting_capital_usd": 100_000.0,
            "closed_pairs_count": 10,
            "payback_achieved_count": 7,
            "positions_count": 1,
            "returns": [0.001] * 10,
            "deployed_frac": 0.5,
        },
        "boros_paper": {
            "active": True,
            "equity_usd": 24_860.0,
            "starting_capital_usd": 25_000.0,
            "closed_pairs_count": 13,
            "payback_achieved_count": None,
            "positions_count": 1,
            "returns": [-0.0002] * 10,
            "deployed_frac": 0.2,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 9.45},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }
    w = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=False,
        cfg=ap.AutopilotConfig(exclude_zero_payback_underwater_sleeves=True, enforce_readiness_caps=False),
    )
    assert w["boros_paper"] > 0.0

    # 2. HIP-3: missing quote with enable_underwater_roe_exit=True must not raise UnboundLocalError
    t0 = 1_796_000_000_000
    h3_dir = tmp_path / "hip3_missing"
    _write_json(
        h3_dir / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_000.0,
            "free_cash_usd": 45_000.0,
            "last_tick_ms": t0 - 3_600_000,
            "positions": {
                "NVDA": {
                    "base_symbol": "NVDA",
                    "short_symbol": "io:NVDA",
                    "long_symbol": "xyz:NVDA",
                    "direction": "Short io:NVDA / Long xyz:NVDA",
                    "short_dex": "io",
                    "long_dex": "xyz",
                    "leg_notional_usd": 5000.0,
                    "margin_locked_usd": 5000.0,
                    "per_leg_leverage": 2.0,
                    "opened_ms": t0 - 80 * 3_600_000,
                    "last_accrual_ms": t0 - 3_600_000,
                    "hours_held": 80.0,
                }
            },
        },
    )
    res_h3 = hp.run_hip3_paper_tick(
        None,
        state_dir=h3_dir,
        cfg=hp.Hip3PaperConfig(enable_underwater_roe_exit=True),
        markets=[],
        now_ms=t0,
    )
    assert "NVDA" in res_h3["state"]["positions"]

    # 3. MM AUTO ranking reads producer field tkan_alpha_ic from summary.json
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_hl_mm_paper_tick",
        Path(__file__).resolve().parents[1] / "scripts" / "analytics" / "run_hl_mm_paper_tick.py",
    )
    assert spec and spec.loader
    mm_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mm_cli)
    data_root = tmp_path / "paper_mm"
    _write_json(
        data_root / "hl_mm_calibration" / "calibration.json",
        {
            "xyz:NEG": {"calibration_ok": True, "observed_at_ms": t0},
            "io:POS": {"calibration_ok": True, "observed_at_ms": t0},
        },
    )
    _write_json(
        data_root / "hl_mm_paper_queue" / "summary.json",
        {
            "summaries": {
                "xyz:NEG": {"tkan_alpha_ic": -0.15},
                "io:POS": {"tkan_alpha_ic": 0.25},
            }
        },
    )
    ordered = mm_cli._prioritize_calibrated_coins(
        data_root,
        ("xyz:NEG", "io:POS"),
        hip3_growth_mode=True,
        max_calibration_age_hours=3.0,
        now_ms=t0,
    )
    assert ordered == ("io:POS", "xyz:NEG")
