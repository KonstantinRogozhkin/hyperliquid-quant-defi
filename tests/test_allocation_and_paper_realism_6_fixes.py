"""Regression tests for the 6 live-paper allocation, filter, and paper-realism fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from hl_quant import (
    hl_autopilot as ap,
    hl_cex_dex_paper as cdp,
    hl_spot_perp_arb as spa,
    hl_stat_arb_paper as sa,
    hl_xs_meta_combiner as xmc,
    hl_xsec_alpha_paper as xsec,
)
from hl_quant.common import build_autopilot_cli_args_from_config, load_strategy_config
from hl_quant.portfolio.projection import _enforce_xs_cluster_cap_on_weights
from hl_quant.scheduler import build_job_specs


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


# --------------------------------------------------------------------------- 1. XS Quality Caps, Cadence-Aware CUSUM & Config Sync


def test_xs_cluster_cap_splits_by_shrunk_quality_with_13d_small_sample_humility() -> None:
    """1) XS cluster cap 0.32 prioritizes higher-quality sleeves while shrinking 13-day luck toward 1.0."""
    sleeves = {
        "xs_funding_shock_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_382.0,  # +$1,382 over 13d
            "days_tracked": 13.0,
            "trailing_dd_pct": 0.4,
            "returns": [0.0004] * 78,
            "dt_hours": [4.0] * 78,
        },
        "xs_funding_vr_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_554.0,  # +$554 over 13d
            "days_tracked": 13.0,
            "trailing_dd_pct": 0.5,
            "returns": [0.00018] * 78,
            "dt_hours": [4.0] * 78,
        },
        "xs_clv_pressure_paper": {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 99_100.0,  # losing sleeve
            "days_tracked": 13.0,
            "trailing_dd_pct": 1.8,
            "returns": [-0.0003] * 78,
            "dt_hours": [4.0] * 78,
        },
    }
    q_scores = ap._compute_shrunk_sleeve_quality_scores(sleeves, prior_days=21.0)
    assert q_scores["xs_funding_shock_paper"] > q_scores["xs_funding_vr_paper"] > 1.0
    assert q_scores["xs_clv_pressure_paper"] < 1.0
    # 13d sample shrinks strongly enough that funding_shock cannot corner 100% of the cluster
    assert q_scores["xs_funding_shock_paper"] <= 1.65

    weights = {
        "xs_funding_shock_paper": 0.20,
        "xs_funding_vr_paper": 0.20,
        "xs_clv_pressure_paper": 0.12,
    }
    trimmed = _enforce_xs_cluster_cap_on_weights(
        weights,
        max_xs_cluster_weight=0.32,
        quality_scores=q_scores,
    )
    assert trimmed == pytest.approx(0.20, abs=1e-6)
    assert sum(weights.values()) == pytest.approx(0.32, abs=1e-6)
    assert weights["xs_funding_shock_paper"] > weights["xs_funding_vr_paper"] > weights["xs_clv_pressure_paper"]
    assert weights["xs_funding_shock_paper"] <= 0.20 + 1e-9


def test_profitable_hourly_xs_funding_vr_not_slashed_to_0_9pct_by_false_cusum_quarantine() -> None:
    """1b) Hourly XS sleeve with +$554 net profit and low DD is not slashed 90% (8.3% -> 0.9%) on 5h noise."""
    rng = np.random.default_rng(42)
    # 162 mildly positive hourly ticks followed by 6 noisy -0.25% hourly wiggles; net ITD remains +$554
    hourly_rets = list(rng.normal(0.00015, 0.0009, 162)) + [-0.0022] * 6
    hourly_dts = [1.0] * 168
    s_inf = {
        "starting_capital_usd": 100_000.0,
        "equity_usd": 100_554.0,
        "trailing_dd_pct": 1.1,
        "returns": hourly_rets,
        "dt_hours": hourly_dts,
    }
    cs = ap._evaluate_sleeve_cusum_for_autopilot(
        "xs_funding_vr_paper",
        s_inf,
        returns=hourly_rets,
        dt_hours=hourly_dts,
        cfg=ap.AutopilotConfig(),
    )
    assert cs.status != "quarantine"
    assert cs.quarantine_required is False
    assert cs.budget_scale >= 0.65

    # Conversely, an actually underwater high-DD bleeding sleeve still enters full 0.10x quarantine
    bleeding_rets = [-0.004] * 48
    bleeding_dts = [4.0] * 48
    cs_bad = ap._evaluate_sleeve_cusum_for_autopilot(
        "xs_session_vol_paper",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 96_500.0,
            "trailing_dd_pct": 3.5,
            "returns": bleeding_rets,
            "dt_hours": bleeding_dts,
        },
        returns=bleeding_rets,
        dt_hours=bleeding_dts,
        cfg=ap.AutopilotConfig(),
    )
    assert cs_bad.status == "quarantine"
    assert cs_bad.budget_scale == pytest.approx(0.10)


def test_blank_env_vars_do_not_override_autopilot_yaml_and_sleeve_hard_cap_remediates(tmp_path: Path) -> None:
    """1c) Blank Dokploy env vars fall back to autopilot.yaml defaults; prod weights > YAML cap remediate immediately."""
    args = build_autopilot_cli_args_from_config(
        environ={
            "HL_AP_MAX_XS_SESSION_VOL_WEIGHT": "   ",
            "HL_AP_MAX_XS_CLV_PRESSURE_WEIGHT": "",
            "HL_AP_MAX_XS_FUNDING_SHOCK_WEIGHT": "",
        }
    )
    assert args[args.index("--max-xs-session-vol-weight") + 1] == "0.0"
    assert args[args.index("--max-xs-clv-pressure-weight") + 1] == "0.0"
    assert args[args.index("--max-xs-funding-shock-weight") + 1] == "0.20"
    assert args[args.index("--dust-unwind-full-threshold-weight") + 1] == "0.08"

    # Seed prod state holding 5% xs_session_vol + 5% xs_clv_pressure (~10%) despite max=0 in config
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    for folder, eq in (
        ("hl_xs_session_vol_paper", 99_200.0),
        ("hl_xs_clv_pressure_paper", 99_100.0),
        ("hl_xs_funding_shock_paper", 101_382.0),
        ("hl_xs_funding_vr_paper", 100_554.0),
    ):
        _write_json(
            data_root / folder / "state.json",
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": eq,
                "positions": {"BTC": {"signed_notional_usd": 10_000.0}},
                "deployed_frac": 0.5,
            },
        )
    t0 = 1_796_800_000_000
    t1 = t0 + 3_600_000  # inside 12h cooldown
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "last_rebalance_ts_ms": t0,
            "sleeve_allocations_usd": {
                "xs_session_vol_paper": 12_500.0,
                "xs_clv_pressure_paper": 12_500.0,
                "xs_funding_shock_paper": 20_000.0,
                "xs_funding_vr_paper": 20_000.0,
                "tier0_lending_reserve": 185_000.0,
            },
            "actual_weights": {
                "xs_session_vol_paper": 0.05,
                "xs_clv_pressure_paper": 0.05,
                "xs_funding_shock_paper": 0.08,
                "xs_funding_vr_paper": 0.08,
                "tier0_lending_reserve": 0.74,
            },
            "target_weights": {
                "xs_session_vol_paper": 0.0,
                "xs_clv_pressure_paper": 0.0,
                "xs_funding_shock_paper": 0.16,
                "xs_funding_vr_paper": 0.14,
                "tier0_lending_reserve": 0.70,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        max_xs_session_vol_weight=0.0,
        max_xs_clv_pressure_weight=0.0,
        max_xs_funding_shock_weight=0.20,
        max_xs_funding_vr_weight=0.20,
        max_xs_cluster_weight=0.32,
        enable_scoped_cap_remediation=True,
        min_rebalance_interval_hours=12.0,
        rebalance_deadband_pct=10.0,
        rebalance_l1_deadband_pct=20.0,
    )
    closes = {c: [100.0] * 70 for c in ap.CTA_UNIVERSE}
    res = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t1, daily_closes=closes)
    aw = res["state"]["actual_weights"]
    assert aw.get("xs_session_vol_paper", 0.0) == 0.0
    assert aw.get("xs_clv_pressure_paper", 0.0) == 0.0


# --------------------------------------------------------------------------- 2. Stat-Arb 6% Dust Unwind & >=1.8σ Stop Distance


def test_stat_arb_6pct_zero_target_residual_unwinds_as_dust_above_step_clamp(tmp_path: Path) -> None:
    """2a) 6.0% zero-target stat_arb residual unwinds 100% as dust even when max_rebalance_step_weight=0.06."""
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 98_438.0,  # -$1,562
            "positions": {},
            "deployed_frac": 0.0,
        },
    )
    t0 = 1_796_800_000_000
    t1 = t0 + 3_600_000  # inside cooldown and below 10% L1 deadband
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "last_rebalance_ts_ms": t0,
            "sleeve_allocations_usd": {
                "stat_arb_paper": 15_000.0,  # 6.0% stuck residual
                "tier0_lending_reserve": 235_000.0,
            },
            "actual_weights": {
                "stat_arb_paper": 0.06,
                "tier0_lending_reserve": 0.94,
            },
            "target_weights": {
                "stat_arb_paper": 0.0,
                "tier0_lending_reserve": 1.0,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        min_stat_arb_weight=0.0,
        enable_yield_stack_priority_sweep=True,
        max_rebalance_step_weight=0.06,
        dust_unwind_full_threshold_weight=0.08,
        rebalance_deadband_pct=8.0,
        rebalance_l1_deadband_pct=15.0,
        min_rebalance_interval_hours=12.0,
        target_weight_ewma_alpha=0.25,
        max_directional_weight=0.0,
    )
    closes = {c: [100.0] * 70 for c in ap.CTA_UNIVERSE}
    res = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t1, daily_closes=closes)
    st = res["state"]
    assert st["sleeve_allocations_usd"].get("stat_arb_paper", 0.0) == 0.0
    assert st["actual_weights"].get("stat_arb_paper", 0.0) == 0.0
    assert "stat_arb_paper" in st["risk_telemetry"]["dust_unwound_sleeves"]


def test_stat_arb_stop_z_enforces_min_distance_beyond_entry_z(tmp_path: Path) -> None:
    """2b) Stat-Arb does not stop out at +1.1 sigma (z=3.2 on entry_z=2.2) when min_stop_z_distance=1.8."""
    jobs = {j.name: j for j in build_job_specs()}
    sa_cmd = jobs["stat_arb_paper"].build_command(Path("."), tmp_path, False)
    assert sa_cmd[sa_cmd.index("--stop-z") + 1] == "4.0"
    assert sa_cmd[sa_cmd.index("--min-stop-z-distance") + 1] == "1.8"

    state_dir = tmp_path / "sa"
    t0 = 1_796_800_000_000
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "free_cash_usd": 90_000.0,
            "last_tick_ms": t0,
            "positions": {
                "ETH/BTC": {
                    "pair": "ETH/BTC",
                    "coin_a": "ETH",
                    "coin_b": "BTC",
                    "sign_a": -1.0,
                    "notional_a_usd": 10_000.0,
                    "notional_b_usd": 10_000.0,
                    "leg_notional_usd": 10_000.0,
                    "margin_locked_usd": 10_000.0,
                    "entry_px_a": 3000.0,
                    "entry_px_b": 60000.0,
                    "last_px_a": 3000.0,
                    "last_px_b": 60000.0,
                    "entry_z": 2.35,
                    "effective_stop_z": 3.1,
                    "entry_spread_vol": 0.015,
                    "entry_half_life_hours": 18.0,
                    "hours_held": 2.0,
                    "opened_ms": t0,
                    "last_accrual_ms": t0,
                }
            },
        },
    )
    cfg = sa.StatArbPaperConfig(
        entry_z=2.2,
        stop_z=4.0,
        min_stop_z_distance=1.8,  # effective stop >= 2.35 + 1.8 = 4.15
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        use_alo_maker=False,
    )
    rng_sa = np.random.default_rng(7)
    base_eth = list(3000.0 * np.exp(rng_sa.normal(0.0, 0.004, 65)))
    # Push final ETH bar to +3.35 sigma above mean (~3000 * exp(3.35 * 0.004)) -> z ~ +3.35 (> old 3.1, < new 4.15)
    base_eth[-1] = float(np.mean(base_eth[:-1])) * float(np.exp(3.45 * float(np.std(np.log(base_eth[:-1])))))
    candles_sa = {
        "ETH": base_eth,
        "BTC": [60000.0] * 65,
    }
    res_hold = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        pairs=(("ETH", "BTC"),),
        candle_closes=candles_sa,
        live_marks={"ETH": base_eth[-1], "BTC": 60000.0},
        exit_only=True,
    )
    assert "ETH/BTC" in res_hold["state"]["positions"]


# --------------------------------------------------------------------------- 3 & 4. CEXxDEX Floor & Spot-Perp 21d Amortization


def test_autopilot_cex_dex_floor_cut_and_spot_perp_21d_amortization_unlocks_mid_apr_carry(tmp_path: Path) -> None:
    """3 & 4) autopilot.yaml lowers cex_dex floor to 4%; spot_perp 21d amortization unlocks 16% APR carry."""
    doc = load_strategy_config("autopilot")
    assert doc["value_flags"]["min-healthy-cex-dex-weight"]["default"] == "0.04"
    assert doc["value_flags"]["min-rebalance-gain-to-cost-ratio"]["default"] == "2.0"
    assert doc["value_flags"]["reserve-to-alpha-gain-horizon-days"]["default"] == "14.0"

    jobs = {j.name: j for j in build_job_specs()}
    sp_cmd = jobs["spot_perp_paper"].build_command(Path("."), tmp_path, False)
    assert sp_cmd[sp_cmd.index("--hurdle-amortization-days") + 1] == "30.0"
    assert sp_cmd[sp_cmd.index("--max-payback-hours") + 1] == "360.0"

    # At 7d amortization + unsaturated HLP cap (5% swept vs 25% max), 16.5% APR BTC carry is blocked (~24-28% hurdle);
    # with 21d amortization + sweep-ceiling saturation check, 16.5% APR cleanly opens and beats 8.65% Yield Stack.
    t0 = 1_796_800_000_000
    mkt_btc = {
        "base_symbol": "BTC",
        "spot_pair": "@142",
        "spot_token": "UBTC",
        "quote_token": "USDC",
        "is_proxy_hedge": False,
        "only_isolated": False,
        "max_leverage": 40,
        "spot_mid_px": 100_000.0,
        "perp_mark_px": 100_010.0,
        "perp_oracle_px": 100_000.0,
        "funding_rate_h": 16.5 / (spa.HOURS_PER_YEAR * 100.0),
        "funding_history": [16.5 / (spa.HOURS_PER_YEAR * 100.0)] * 36,
        "spot_day_vol_usd": 50_000_000.0,
        "perp_day_vol_usd": 500_000_000.0,
        "perp_oi_usd": 250_000_000.0,
    }
    books = lambda _k: ([(99_995.0, 20.0)], [(100_005.0, 20.0)])
    cfg_21d = spa.SpotPerpPaperConfig(
        min_clean_streak=1,
        hlp_reserve_share=0.05,
        idle_sweep_max_hlp_share=0.05,
        max_hlp_reserve_share=0.25,
        enable_idle_hlp_sweep=True,
        enforce_settlement_window=False,
        enforce_pre_settlement_ewma_filter=False,
        require_7d_funding_stability=False,
        use_24h_ewma_roe_hurdle=True,
        require_capital_adjusted_hurdle=True,
        hurdle_amortization_days=21.0,
        max_payback_hours=360.0,
        locked_roe_buffer_apr_pct=1.5,
        tier0_lending_apr_pct=8.65,
        use_tier_based_leverage=True,
    )
    res = spa.run_spot_perp_paper_tick(
        state_dir=tmp_path / "sp_21d",
        data_root=tmp_path,
        cfg=cfg_21d,
        now_ms=t0,
        markets=[mkt_btc],
        book_fetcher=books,
        hlp_summary=(15.5, 150_000_000.0),
    )
    assert "BTC" in res["state"]["positions"]


# --------------------------------------------------------------------------- 5 & 6. Filter Calibration & Paper ALO Realism


def test_spot_perp_24h_regime_shift_starter_and_carry_amortized_basis_gate(tmp_path: Path) -> None:
    """5) 24h regime-shift persistence starter (0.5x size) and carry-amortized basis gate rescue valid carry."""
    t0 = 1_796_800_000_000
    # 5 days slightly negative (-1% APR) followed by 36h strong +24% APR shift -> 7d positive share < 60%, 24h = 100%
    rates_shift = [-1.0 / (spa.HOURS_PER_YEAR * 100.0)] * 132 + [24.0 / (spa.HOURS_PER_YEAR * 100.0)] * 36

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("type") == "fundingHistory":
            rows = [
                {"coin": "SOL", "fundingRate": str(r), "time": t0 - (len(rates_shift) - idx) * 3_600_000}
                for idx, r in enumerate(rates_shift)
            ]
            return httpx.Response(200, json=rows)
        return httpx.Response(200, json=[])

    mkt_sol = {
        "base_symbol": "SOL",
        "spot_pair": "@156",
        "spot_token": "SOL",
        "quote_token": "USDC",
        "is_proxy_hedge": False,
        "only_isolated": False,
        "max_leverage": 20,
        "spot_mid_px": 100.0,
        "perp_mark_px": 99.86,  # -14 bps mark basis (would fail rigid -12 bps without carry-amortized basis gate)
        "perp_oracle_px": 100.0,
        "funding_rate_h": 24.0 / (spa.HOURS_PER_YEAR * 100.0),
        "funding_history": rates_shift,
        "spot_day_vol_usd": 30_000_000.0,
        "perp_day_vol_usd": 200_000_000.0,
        "perp_oi_usd": 90_000_000.0,
    }
    books = lambda _k: ([(99.855, 5_000.0)], [(99.865, 5_000.0)]) if _k == "SOL" else ([(99.995, 5_000.0)], [(100.005, 5_000.0)])
    cfg = spa.SpotPerpPaperConfig(
        slot_equity_usd=10_000.0,
        min_clean_streak=2,
        min_streak_spacing_hours=1.0,
        require_7d_funding_stability=True,
        enable_carry_amortized_basis_gate=True,
        enable_24h_regime_shift_persistence_starter=True,
        enable_bluechip_soft_starter=False,
        enforce_settlement_window=False,
        enforce_pre_settlement_ewma_filter=False,
        use_24h_ewma_roe_hurdle=True,
        require_capital_adjusted_hurdle=True,
        hurdle_amortization_days=21.0,
        max_payback_hours=360.0,
        tier0_lending_apr_pct=7.0,
        hlp_reserve_share=0.15,
        max_hlp_reserve_share=0.15,
    )
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        spa.run_spot_perp_paper_tick(
            client,
            state_dir=tmp_path / "sp_filt",
            cfg=cfg,
            now_ms=t0,
            markets=[mkt_sol],
            book_fetcher=books,
            hlp_summary=(11.0, 150_000_000.0),
        )
        res2 = spa.run_spot_perp_paper_tick(
            client,
            state_dir=tmp_path / "sp_filt",
            cfg=cfg,
            now_ms=t0 + 2 * 3_600_000,
            markets=[mkt_sol],
            book_fetcher=books,
            hlp_summary=(11.0, 150_000_000.0),
        )
    assert "SOL" in res2["state"]["positions"]
    # Half-sized 0.5x starter slot on 24h regime shift
    assert res2["state"]["positions"]["SOL"]["perp_notional_usd"] < 5_000.0


def test_cex_dex_and_xsec_realistic_alo_fill_and_nonzero_slippage(tmp_path: Path) -> None:
    """6) Dual-ALO CEXxDEX never books 0 slippage or 100% fill; XS ALO cost scales up on wide spreads."""
    t0 = 1_796_631_900_000  # 2026-12-07 08:25:00 UTC (0.42h post-08:00 CEX settlement & outside :00..:10 HL window)
    hl_q = {
        "SOL": cdp.cds.DexMarketQuote(
            dex="hyperliquid",
            coin="SOL",
            raw_symbol="SOL",
            mark_px=100.0,
            oracle_px=100.0,
            funding_rate_h=48.0 / (cdp.cds.HOURS_PER_YEAR * 100.0),
            funding_apr_pct=48.0,
            day_vol_usd=1e8,
            oi_usd=5e7,
            spread_bps=1.0,
            funding_interval_h=1.0,
        )
    }
    okx_q = {
        "SOL": cdp.cds.DexMarketQuote(
            dex="okx",
            coin="SOL",
            raw_symbol="SOL-USDT-SWAP",
            mark_px=100.0,
            oracle_px=100.0,
            funding_rate_h=0.0,
            funding_apr_pct=0.0,
            day_vol_usd=1e8,
            oi_usd=5e7,
            spread_bps=1.0,
            funding_interval_h=1.0,
        )
    }
    books = lambda *_a, **_kw: ([(99.99, 2_000.0)], [(100.01, 2_000.0)])  # 2 bps ToB spread

    cfg_real = cdp.CexDexPaperConfig(
        slot_notional_usd=8_000.0,
        child_clip_usd=2_500.0,
        use_hl_maker_fee=True,
        use_maker_fees=True,
        cex_maker_fee_bps=0.10,
        rebalance_drag_bps=0.0,
        max_payback_hours=36.0,
        use_passive_alo=True,
        enable_maker_first_legging=False,
        enable_realistic_alo_execution=True,
        allow_calendar_normalized_squeeze=True,
        min_persistence_ticks=1,
        use_ewma_entry_gate=False,
        require_7d_hl_funding_stability=False,
        enforce_cex_settlement_clock=False,
    )
    res_cx = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_real",
        cfg=cfg_real,
        now_ms=t0,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_q},
        book_fetcher=books,
    )
    pos = res_cx["state"]["positions"]["SOL"]
    assert pos["entry_exec_slip_bps"] >= 0.85  # never 0.0 bps!
    assert pos["leg_notional_usd"] < 8_000.0  # < 100% passive ALO fill!
    res_cx2 = cdp.run_cex_dex_paper_tick(
        None,
        state_dir=tmp_path / "cx_real",
        cfg=cfg_real,
        now_ms=t0 + 3_600_000,
        hl_quotes=hl_q,
        cex_quotes_by_venue={"okx": okx_q},
        book_fetcher=books,
        exit_only=True,
    )
    pos2 = res_cx2["state"]["positions"]["SOL"]
    assert pos2["est_exit_cost_usd"] > pos2["leg_notional_usd"] * cfg_real.one_way_total_bps_for("okx") / 1e4

    # XS realistic ALO cost model increases slippage on wide 12 bps spreads (fixing inverted min(...) cap)
    cfg_xs = xsec.XSecAlphaConfig(
        use_maker_alo=True,
        maker_fee_bps=1.5,
        taker_fee_bps=4.5,
        min_slippage_bps=1.5,
        enable_realistic_alo_fill_model=True,
    )
    fee_tight, slip_tight, tot_tight = xsec._compute_one_way_cost_bps(cfg_xs, 2.0)
    fee_wide, slip_wide, tot_wide = xsec._compute_one_way_cost_bps(cfg_xs, 12.0)
    assert fee_wide > fee_tight > 1.5
    assert slip_wide > slip_tight >= 1.5
    assert tot_wide > tot_tight

    # Scheduler wires --realistic-alo-execution on cex_dex_paper and --realistic-alo-fill on xs_meta_combiner
    jobs_v2 = {j.name: j for j in build_job_specs()}
    cx_cmd = jobs_v2["cex_dex_paper"].build_command(Path("."), tmp_path, False)
    assert "--realistic-alo-execution" in cx_cmd
    mc_cfgs = xmc._build_sleeve_configs(None, realistic_alo_fill=True)
    assert all(c.enable_realistic_alo_fill_model is True for c in mc_cfgs.values())
