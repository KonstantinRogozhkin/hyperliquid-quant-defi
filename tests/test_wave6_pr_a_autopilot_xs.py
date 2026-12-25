"""Wave-6 PR A regression tests: XS INV-08 neutrality & execution costs + Autopilot churn, HLP lockup & covariance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant.autopilot.portfolios.spec import primary_policy
from tests.autopilot_patching import patch_autopilot
from hl_quant import hl_xsec_alpha_paper as xsec
from hl_quant import scheduler


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _flat_closes() -> dict[str, list[float]]:
    return {c: [100.0 + 0.02 * i for i in range(60)] for c in ("BTC", "ETH", "SOL", "HYPE", "PAXG")}


def _make_candles(prices: list[float], *, end_ms: int) -> list[dict[str, Any]]:
    h_ms = 3_600_000
    n = len(prices)
    start_ms = end_ms - n * h_ms
    rows = []
    for i, px in enumerate(prices):
        t_open = start_ms + i * h_ms
        rows.append(
            {
                "t": t_open,
                "T": t_open + h_ms - 1,
                "o": str(px),
                "h": str(px * 1.005),
                "l": str(px * 0.995),
                "c": str(px),
                "v": "1000000",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 1. XS INV-08 Neutrality (Dollar + BTC-Beta + Frozen Legs + MTM Drift Trigger)
# ---------------------------------------------------------------------------


def test_xs_project_post_deadband_accounts_for_frozen_unpriced_leg_and_btc_beta() -> None:
    # Frozen unpriced leg holds +$3,000 (6% NAV) with beta=1.2 -> liquid legs must offset it!
    planned = {
        "ETH": 10_000.0,
        "SOL": 8_000.0,
        "AVAX": -9_000.0,
        "LINK": -9_000.0,
    }
    betas = {"ETH": 1.6, "SOL": 1.4, "AVAX": 0.7, "LINK": 0.8}
    projected = xsec._project_post_deadband_targets(
        planned,
        planned,
        [],
        equity_usd=50_000.0,
        max_net_delta_frac=0.0075,
        min_position_notional_usd=250.0,
        frozen_net_dollar_usd=3_000.0,
        betas=betas,
        frozen_net_beta_usd=3_600.0,
        max_net_beta=0.05,
        max_single_notional_usd=12_500.0,
    )
    tot_dollar = 3_000.0 + sum(projected.values())
    tot_beta = (3_600.0 + sum(v * betas[c] for c, v in projected.items())) / 50_000.0
    assert abs(tot_dollar) / 50_000.0 <= 0.0075 + 1e-6
    assert abs(tot_beta) <= 0.05 + 1e-6


def test_xs_inter_rebalance_mtm_drift_and_failed_signal_recenter(tmp_path: Path) -> None:
    s_dir = tmp_path / "hl_xsec_drift"
    s_dir.mkdir(parents=True, exist_ok=True)
    h_ms = 3_600_000
    t0 = 500_000 * h_ms
    t1 = t0 + 2 * h_ms  # Inside 12h rebalance window (scheduled rebalance NOT due)
    # Seed balanced book (+25k long ETH/SOL vs -25k short AVAX/LINK)
    _write_json(
        s_dir / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_000.0,
            "hwm_equity_usd": 50_000.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "rebalance_count": 1,
            "positions": {
                "ETH": {"coin": "ETH", "side": "long", "qty": 12.5, "entry_px": 1000.0, "last_mark_px": 1000.0, "notional_usd": 12_500.0, "signed_notional_usd": 12_500.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
                "SOL": {"coin": "SOL", "side": "long", "qty": 125.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 12_500.0, "signed_notional_usd": 12_500.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
                "AVAX": {"coin": "AVAX", "side": "short", "qty": -125.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 12_500.0, "signed_notional_usd": -12_500.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
                "LINK": {"coin": "LINK", "side": "short", "qty": -125.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 12_500.0, "signed_notional_usd": -12_500.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
            },
        },
    )
    # Longs rally +10%, shorts fall -2% -> MTM net delta jumps to +$2,000 (~4% NAV > 2.5% drift trigger)
    live_ctxs = {
        "ETH": {"mark_px": 1100.0, "oracle_px": 1100.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 2.0},
        "SOL": {"mark_px": 110.0, "oracle_px": 110.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 2.0},
        "AVAX": {"mark_px": 102.0, "oracle_px": 102.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 2.0},
        "LINK": {"mark_px": 102.0, "oracle_px": 102.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 2.0},
    }
    cfg = xsec.XSecAlphaConfig(rebalance_interval_hours=12.0, idle_cash_lending_apr_pct=0.0)
    res = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=live_ctxs,
        candles_by_coin={},
    )
    assert res["tick"]["did_rebalance"] is False
    assert res["tick"]["did_drift_recenter"] is True
    # Preserves 12h rebalance schedule while restoring INV-08 neutrality well below 1%!
    assert res["state"]["last_rebalance_ms"] == t0
    assert abs(res["state"]["net_delta_pct"]) <= 0.85
    assert any(tr["exit_reason"] == "neutrality_recenter" for tr in res["trades"])

    # Also test failed signal on a scheduled rebalance tick (candles_by_coin={} -> btc_history_unavailable)
    t2 = t0 + 13 * h_ms
    # Push longs up again by +12% while signal data is missing
    live_ctxs_fail = {
        "ETH": {"mark_px": 1232.0, "oracle_px": 1232.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 2.0},
        "SOL": {"mark_px": 123.2, "oracle_px": 123.2, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 2.0},
        "AVAX": {"mark_px": 102.0, "oracle_px": 102.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 2.0},
        "LINK": {"mark_px": 102.0, "oracle_px": 102.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 2.0},
    }
    res2 = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t2,
        live_ctxs=live_ctxs_fail,
        candles_by_coin={},
    )
    assert res2["tick"]["did_rebalance"] is False
    assert res2["tick"]["did_drift_recenter"] is True
    assert abs(res2["state"]["net_delta_pct"]) <= 0.85


def test_xs_spread_hysteresis_retains_held_coin_and_rejects_new_entry() -> None:
    h_ms = 3_600_000
    now_ms = 500_000 * h_ms + 60_000
    end_ms = 500_000 * h_ms
    coins = ["BTC", "ETH", "SOL", "AVAX", "LINK", "DOGE", "SUI", "ARB", "OP", "HELD_WIDE", "NEW_WIDE"]
    live_ctxs: dict[str, dict[str, Any]] = {}
    candles: dict[str, list[dict[str, Any]]] = {}
    for idx, c in enumerate(coins):
        imp = 18.0 if c in ("HELD_WIDE", "NEW_WIDE") else 4.0
        live_ctxs[c] = {
            "mark_px": 100.0,
            "oracle_px": 100.0,
            "oi_usd": 20_000_000.0,
            "day_vol_usd": 20_000_000.0,
            "funding_hourly": 0.0,
            "impact_spread_bps": imp,
        }
        drift = 1.0 + 0.001 * ((idx % 5) - 2)
        series = [100.0 * (drift ** (i / 24.0)) for i in range(190)]
        candles[c] = _make_candles(series, end_ms=end_ms)

    cfg = xsec.XSecAlphaConfig(max_impact_spread_bps=12.0, exit_impact_spread_mult=1.75, min_active_coins=8)
    weights, meta = xsec.compute_xsec_target_weights(
        live_ctxs=live_ctxs,
        candles_by_coin=candles,
        funding_by_coin={},
        now_ms=now_ms,
        cfg=cfg,
        held_coins=frozenset({"HELD_WIDE"}),
    )
    assert weights
    assert "NEW_WIDE" in meta["rejected"]
    assert "HELD_WIDE" not in meta["rejected"]


# ---------------------------------------------------------------------------
# 2. Autopilot Negative-Carry Loophole, Scoped Cap Breach, HLP Lockup & Step Clamp
# ---------------------------------------------------------------------------


def test_autopilot_blocks_zero_cost_negative_carry_and_floors_flat_cost(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    # High-yield Yield Stack (13.7%) vs Tier-0 (7.3%) + flat 0%-APR sleeve
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "inputs": {"morpho_feusd_apy_pct": 7.3, "morpho_feusd_tvl_usd": 10e6, "hlp_apr_pct": 10.0},
            "strategies": [
                {"name": "Liminal", "rate_type": "Floating", "net_deposit_apr_pct": 13.7, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "liminal"}
            ],
        },
    )
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "positions": {},
            "apr_pct": 0.0,
            "trailing_dd_pct": 0.0,
        },
    )
    t0 = 1_796_200_000_000
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 80_000.0,
                "hyperevm_yield_stack": 20_000.0,
                "spot_perp_paper": 0.0,
            },
            "actual_weights": {
                "tier0_lending_reserve": 0.80,
                "hyperevm_yield_stack": 0.20,
                "spot_perp_paper": 0.0,
            },
            "target_weights": {
                "tier0_lending_reserve": 0.80,
                "hyperevm_yield_stack": 0.20,
                "spot_perp_paper": 0.0,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        min_rebalance_interval_hours=1.0,
        rebalance_deadband_pct=5.0,
        target_weight_ewma_alpha=1.0,
        min_rebalance_gain_to_cost_ratio=3.0,
        min_rebalance_cost_deployed_frac=0.25,
        max_yield_stack_weight=0.20,
        max_directional_weight=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        daily_closes=_flat_closes(),
    )
    rt = res["state"]["risk_telemetry"]
    assert rt["delta_expected_daily_net_carry_usd"] < 0.0
    assert rt["est_rebalance_cost_usd"] > 0.0
    assert rt["rebalanced_this_tick"] is False
    assert rt["rebalance_skip_reason"] == "payback_hurdle_failed"


def test_autopilot_scoped_cap_remediation_trims_only_breaching_sleeve(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "inputs": {"morpho_feusd_apy_pct": 7.0, "morpho_feusd_tvl_usd": 10e6, "hlp_apr_pct": 11.0},
            "strategies": [
                {"name": "Liminal", "rate_type": "Floating", "net_deposit_apr_pct": 13.7, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "liminal"}
            ],
        },
    )
    for folder in ("hl_stat_arb_paper", "hl_cex_dex_paper"):
        _write_json(
            data_root / folder / "state.json",
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 100_500.0,
                "positions": {"A": {"notional_usd": 50_000.0}},
                "apr_pct": 18.0,
                "trailing_dd_pct": 0.2,
            },
        )
    t0 = 1_796_200_000_000
    # Seed crisis_cta at 12.0% (> 10.5% cap) inside 48h cooldown; unrelated stat_arb & cex_dex should NOT be churned!
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "crisis_cta": 12_000.0,
                "stat_arb_paper": 35_000.0,
                "cex_dex_paper": 33_000.0,
                "tier0_lending_reserve": 20_000.0,
            },
            "actual_weights": {
                "crisis_cta": 0.12,
                "stat_arb_paper": 0.35,
                "cex_dex_paper": 0.33,
                "tier0_lending_reserve": 0.20,
            },
            "target_weights": {
                "crisis_cta": 0.10,
                "stat_arb_paper": 0.20,
                "cex_dex_paper": 0.20,
                "tier0_lending_reserve": 0.50,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        yield_stack_rebalance_cost_bps=0.0,  # legacy free stack leg: this test pins other rebalance logic
        max_directional_weight=0.10,
        min_rebalance_interval_hours=48.0,
        rebalance_deadband_pct=10.0,
        target_weight_ewma_alpha=0.3,
        max_yield_stack_weight=0.20,
        enable_scoped_cap_remediation=True,
        enable_alpha_ewma_accelerator=False,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 2 * 3_600_000,
        daily_closes=_flat_closes(),
    )
    st = res["state"]
    assert st["risk_telemetry"]["rebalanced_this_tick"] is True
    assert st["actual_weights"]["crisis_cta"] <= 0.1001
    # Unrelated alpha sleeves were NOT snapped/churned!
    assert st["actual_weights"]["stat_arb_paper"] == pytest.approx(0.35, abs=0.002)
    assert st["actual_weights"]["cex_dex_paper"] == pytest.approx(0.33, abs=0.002)
    # Freed 2% CTA routed to high-APR Yield Stack instead of causing $70k turnover
    assert st["actual_weights"]["hyperevm_yield_stack"] == pytest.approx(0.02, abs=0.002)
    # The stack leg is free here; the CTA pays for selling 2% of NAV worth of its own legs.
    cta_sold_usd = 2_000.0 * st["cta_state"]["gross_leverage"]
    assert st["cum_rebalance_cost_usd"] == pytest.approx(cta_sold_usd * cfg.cta_turnover_cost_bps / 1e4, rel=0.02)


def test_hlp_lockup_waterfall_protects_yield_stack_ahead_of_zero_pos_and_low_apr() -> None:
    target = {
        "hlp_savings_reserve": 0.0,
        "tier0_lending_reserve": 0.08,
        "hyperevm_yield_stack": 0.15,
        "spot_perp_paper": 0.15,
        "cex_dex_paper": 0.12,
        "stat_arb_paper": 0.50,
    }
    actual = {
        "hlp_savings_reserve": 0.15,
        "tier0_lending_reserve": 0.05,
        "hyperevm_yield_stack": 0.15,
        "spot_perp_paper": 0.05,
        "cex_dex_paper": 0.05,
        "stat_arb_paper": 0.55,
    }
    expected_apr = {
        "tier0_lending_reserve": 7.3,
        "hyperevm_yield_stack": 13.72,
        "spot_perp_paper": 8.0,  # 0-position sleeve
        "cex_dex_paper": 9.5,  # active but LOWER APR than Yield Stack (13.72%)
        "stat_arb_paper": 24.0,
    }
    constrained, blocked = ap._apply_hlp_lockup_constraint(
        target,
        actual,
        hlp_lockup_active=True,
        locked_hlp_weight=0.15,
        sleeve_expected_apr=expected_apr,
        zero_position_sleeves={"spot_perp_paper"},
        min_tier0_floor_under_lockup=0.05,
    )
    assert blocked == pytest.approx(0.15, abs=1e-4)
    # 0.03 Tier-0 headroom + 0.10 zero-pos spot_perp increase + 0.02 lower-APR cex_dex increase absorb all 0.15;
    # 13.72% Yield Stack remains completely untouched at 0.15!
    assert constrained["hyperevm_yield_stack"] == pytest.approx(0.15, abs=1e-4)
    assert constrained["spot_perp_paper"] == pytest.approx(0.05, abs=1e-4)
    assert constrained["cex_dex_paper"] == pytest.approx(0.10, abs=1e-4)


def test_hlp_partial_unlock_cap_breach_and_tail_sweep_to_yield_stack(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "inputs": {"morpho_feusd_apy_pct": 7.0, "morpho_feusd_tvl_usd": 10e6, "hlp_apr_pct": 11.0},
            "strategies": [
                {"name": "Liminal", "rate_type": "Floating", "net_deposit_apr_pct": 13.7, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "liminal"}
            ],
        },
    )
    t_now = 1_796_600_000_000
    t_old = t_now - 120 * 3_600_000  # unlocked (> 96h)
    t_new = t_now - 10 * 3_600_000  # locked (< 96h)
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 3_600_000,
            "last_rebalance_ms": t_now - 3_600_000,
            "rebalances_count": 1,
            "hlp_tranches": [
                {"ts_ms": t_old, "amount_usd": 20_000.0},
                {"ts_ms": t_new, "amount_usd": 5_000.0},
            ],
            "hlp_last_deposit_ts_ms": t_new,
            "sleeve_allocations_usd": {
                "hlp_savings_reserve": 25_000.0,
                "tier0_lending_reserve": 75_000.0,
            },
            "actual_weights": {
                "hlp_savings_reserve": 0.25,
                "tier0_lending_reserve": 0.75,
            },
            "target_weights": {
                "hlp_savings_reserve": 0.15,
                "tier0_lending_reserve": 0.85,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        max_hlp_reserve_weight=0.15,
        unhedged_hlp_reserve_cap=0.15,
        target_hlp_reserve_weight=0.08,
        max_yield_stack_weight=0.20,
        enable_yield_stack_priority_sweep=True,
        enable_scoped_cap_remediation=True,
        min_rebalance_interval_hours=48.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    st = res["state"]
    # Unlocked 10% HLP excess is released down to 15% cap even while the 5% newer tranche is locked!
    assert st["actual_weights"]["hlp_savings_reserve"] == pytest.approx(0.15, abs=0.005)
    assert st["actual_weights"]["hyperevm_yield_stack"] == pytest.approx(0.10, abs=0.005)


def test_ledoit_wolf_shrink_corr_standardized_pairwise_avoids_identity_collapse() -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-11-15", periods=20, freq="D", tz="UTC")
    f = rng.normal(0.0, 0.01, size=20)
    # Heterogeneous scales (100x vol difference) + newly launched 2-day sleeve with 18 NaNs!
    df = pd.DataFrame(
        {
            "cta": 10.0 * f + rng.normal(0.0, 0.02, size=20),
            "xs_a": 0.1 * f + rng.normal(0.0, 0.0003, size=20),
            "new_sleeve": [np.nan] * 18 + [0.002, -0.001],
        },
        index=dates,
    )
    corr, delta = ap.ledoit_wolf_shrink_corr(df)
    assert delta < 0.95
    assert corr["cta"]["xs_a"] > 0.25
    assert corr["cta"]["cta"] == 1.0


def test_heal_legacy_perf_fee_respects_tier0_hurdle(tmp_path: Path) -> None:
    cfg = ap.AutopilotConfig(starting_capital_usd=250_000.0, perf_fee_pct=10.0, perf_fee_hurdle_tier0=True)
    state: dict[str, Any] = {
        "starting_capital_usd": 250_000.0,
        "gross_share_price": 0.999,
        "hwm_net_share_price": 1.0,
        "hwm_hurdle_share_price": 1.01,  # 1% Tier-0 hurdle = $252,500
        "cum_perf_fee_usd": 50.0,
        "accrued_perf_fee_usd": 0.0,
        "pre_perf_net_equity_usd": 251_000.0,  # +$1,050 healed < $2,500 hurdle -> 0 perf fee!
        "net_equity_usd": 251_000.0,
    }
    ap._heal_legacy_single_period_perf_fee(
        state,
        ticks_path=tmp_path / "ticks.parquet",
        state_path=tmp_path / "state.json",
        cfg=cfg,
    )
    assert state["accrued_perf_fee_usd"] == 0.0
    assert state["hwm_hurdle_share_price"] == pytest.approx(1.01, abs=1e-6)


def test_scheduler_wave6_pr_a_wiring(tmp_path: Path) -> None:
    jobs = {j.name: j for j in scheduler.build_job_specs()}
    ap_cmd = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)
    assert "--min-rebalance-interval-hours" in ap_cmd
    assert ap_cmd[ap_cmd.index("--min-rebalance-interval-hours") + 1] == "12.0"
    assert "--max-rebalance-step-weight" in ap_cmd
    assert ap_cmd[ap_cmd.index("--max-rebalance-step-weight") + 1] == "0.12"
    assert "--portable-alpha-rebal-deadband-pct" in ap_cmd
    assert ap_cmd[ap_cmd.index("--portable-alpha-rebal-deadband-pct") + 1] == "1.5"
    assert "--min-rebalance-cost-deployed-frac" in ap_cmd
    assert ap_cmd[ap_cmd.index("--min-rebalance-cost-deployed-frac") + 1] == "0.25"
    assert "--no-alpha-ewma-accelerator" in ap_cmd
    assert "--enable-scoped-cap-remediation" in ap_cmd
    assert ap_cmd[ap_cmd.index("--min-micro-alpha-weight") + 1] == "0.02"
    assert ap_cmd[ap_cmd.index("--min-xs-funding-shock-weight") + 1] == "0.06"

    for job_name, max_impact_bps in (
        ("xs_funding_shock_paper", "16.0"),
        ("xs_session_vol_paper", "20.0"),
        ("xs_clv_pressure_paper", "20.0"),
        ("xs_funding_vr_paper", "20.0"),
    ):
        cmd = jobs[job_name].build_command(Path("/app"), tmp_path, False)
        assert cmd[cmd.index("--max-impact-spread-bps") + 1] == max_impact_bps

    clv_cmd = jobs["xs_clv_pressure_paper"].build_command(Path("/app"), tmp_path, False)
    assert clv_cmd[clv_cmd.index("--target-gross-leverage") + 1] == "1.25"
    assert clv_cmd[clv_cmd.index("--weight-ema-alpha") + 1] == "0.03"

    fvr_cmd = jobs["xs_funding_vr_paper"].build_command(Path("/app"), tmp_path, False)
    assert fvr_cmd[fvr_cmd.index("--weight-ema-alpha") + 1] == "0.025"


def test_scheduler_autopilot_cli_flags_parse_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    from typer.testing import CliRunner

    spec = importlib.util.spec_from_file_location(
        "run_hl_autopilot_tick_mod",
        Path(__file__).resolve().parents[1] / "scripts/analytics/run_hl_autopilot_tick.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    captured: dict[str, Any] = {}

    def fake_run(_client: Any, *, data_root: Path, state_dir: Path, cfg: ap.AutopilotConfig, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["risk_policy"] == primary_policy()
        captured["cfg"] = cfg
        return {"status": "duplicate_tick_skipped", "state": {"last_tick_ms": 1}}

    monkeypatch.setattr(ap, "run_autopilot_tick", fake_run)
    jobs = {j.name: j for j in scheduler.build_job_specs()}
    ap_cmd = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)
    res = CliRunner().invoke(mod.app, ap_cmd[2:])
    assert res.exit_code == 0, res.output
    cfg = captured["cfg"]
    assert cfg.min_rebalance_interval_hours == pytest.approx(12.0)
    assert cfg.max_rebalance_step_weight == pytest.approx(0.12)
    assert cfg.min_rebalance_cost_deployed_frac == pytest.approx(0.25)
    assert cfg.portable_alpha_rebal_deadband_pct == pytest.approx(1.5)
    assert cfg.enable_alpha_ewma_accelerator is False
    assert cfg.enable_scoped_cap_remediation is True



def test_autopilot_step_clamp_and_zero_target_tail_sweep_prefers_yield_stack(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "peg_healthy": True,
            "inputs": {"morpho_feusd_apy_pct": 7.0, "morpho_feusd_tvl_usd": 10e6, "hlp_apr_pct": 11.0},
            "strategies": [
                {"name": "Liminal", "rate_type": "Floating", "net_deposit_apr_pct": 13.7, "liq_buffer_pct": 100.0, "allocatable": True, "issuer_group": "liminal"}
            ],
        },
    )
    t_now = 1_796_650_000_000
    # Seed 2.5% residual dust in boros_paper (zero target) while HLP has room AND Yield Stack yields 13.7% > 11.0% HLP
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 3_600_000,
            "last_rebalance_ms": t_now - 3_600_000,
            "rebalances_count": 1,
            "hlp_tranches": [],
            "sleeve_allocations_usd": {
                "boros_paper": 2_500.0,
                "tier0_lending_reserve": 97_500.0,
            },
            "actual_weights": {
                "boros_paper": 0.025,
                "tier0_lending_reserve": 0.975,
            },
            "target_weights": {
                "boros_paper": 0.0,
                "tier0_lending_reserve": 1.0,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        max_hlp_reserve_weight=0.15,
        unhedged_hlp_reserve_cap=0.15,
        max_yield_stack_weight=0.20,
        enable_yield_stack_priority_sweep=True,
        rebalance_deadband_pct=15.0,
        rebalance_l1_deadband_pct=20.0,
        min_rebalance_interval_hours=48.0,
        boros_min_closed_trades=15,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    st = res["state"]
    assert st["actual_weights"]["boros_paper"] == 0.0
    # Swept dust must go to 13.7% Yield Stack, NOT HLP (which would trigger 96h lockup)!
    assert st["actual_weights"]["hyperevm_yield_stack"] == pytest.approx(0.025, abs=0.002)
    assert st["actual_weights"].get("hlp_savings_reserve", 0.0) == 0.0
    assert st["hlp_tranches"] == []


def test_autopilot_max_step_clamp_and_portable_alpha_deadband(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "positions": {"A/B": {"notional_a_usd": 40_000.0, "notional_b_usd": 40_000.0}},
            "apr_pct": 25.0,
            "trailing_dd_pct": 0.1,
            "swept_treasury_usd": 20_000.0,
        },
    )
    t_now = 1_796_700_000_000
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 72 * 3_600_000,
            "last_rebalance_ms": t_now - 72 * 3_600_000,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "stat_arb_paper": 5_000.0,
                "tier0_lending_reserve": 95_000.0,
            },
            "actual_weights": {
                "stat_arb_paper": 0.05,
                "tier0_lending_reserve": 0.95,
            },
            "target_weights": {
                "stat_arb_paper": 0.05,
                "tier0_lending_reserve": 0.95,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        min_stat_arb_weight=0.25,
        stat_arb_pre_gate_cap_weight=0.30,
        max_rebalance_step_weight=0.06,
        enable_alpha_ewma_accelerator=False,
        target_weight_ewma_alpha=1.0,
        rebalance_deadband_pct=5.0,
        min_rebalance_interval_hours=24.0,
        max_directional_weight=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    st = res["state"]
    assert st["risk_telemetry"]["rebalanced_this_tick"] is True
    # Clamped to 0.05 + 0.06 = 0.11 instead of jumping +20% in one tick!
    assert st["actual_weights"]["stat_arb_paper"] <= 0.1105
    assert st["actual_weights"]["stat_arb_paper"] >= 0.1095


# ---------------------------------------------------------------------------
# 3. Regression Tests for All 5 Codex PR #146 Review Findings
# ---------------------------------------------------------------------------


def test_xs_project_post_deadband_respects_per_coin_oi_caps() -> None:
    # Frozen +$200k on $1M NAV: liquid short ETH has $10M OI -> 1% cap = $100k (cannot expand past -$100k!)
    planned = {"SOL": 100_000.0, "ETH": -100_000.0, "BTC": -50_000.0}
    projected = xsec._project_post_deadband_targets(
        planned,
        planned,
        [],
        equity_usd=1_000_000.0,
        max_net_delta_frac=0.0075,
        min_position_notional_usd=250.0,
        frozen_net_dollar_usd=200_000.0,
        max_single_notional_usd=250_000.0,
        max_notional_by_coin={"SOL": 100_000.0, "ETH": 100_000.0, "BTC": 250_000.0},
    )
    # ETH must remain strictly capped at its 1% OI limit ($100k); BTC absorbs the extra short hedge within its $250k cap.
    assert abs(projected["ETH"]) <= 100_000.0 + 1e-6
    assert abs(projected["BTC"]) <= 250_000.0 + 1e-6
    assert abs(200_000.0 + sum(projected.values())) <= 7_500.0 + 1.0


def test_xs_spread_hysteresis_blocks_opposite_side_open_on_flip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s_dir = tmp_path / "hl_xsec_flip_hyst"
    s_dir.mkdir(parents=True, exist_ok=True)
    h_ms = 3_600_000
    t0 = 500_000 * h_ms
    t1 = t0 + 12 * h_ms
    _write_json(
        s_dir / "state.json",
        {
            "starting_capital_usd": 50_000.0,
            "equity_usd": 50_000.0,
            "hwm_equity_usd": 50_000.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "rebalance_count": 1,
            "positions": {
                "WIDE": {"coin": "WIDE", "side": "long", "qty": 100.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 10_000.0, "signed_notional_usd": 10_000.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
                "ETH": {"coin": "ETH", "side": "short", "qty": -100.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 10_000.0, "signed_notional_usd": -10_000.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
            },
        },
    )
    live_ctxs = {
        "WIDE": {"mark_px": 100.0, "oracle_px": 100.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 18.0},
        "ETH": {"mark_px": 100.0, "oracle_px": 100.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 3.0},
        "SOL": {"mark_px": 100.0, "oracle_px": 100.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 3.0},
    }
    # Signal wants to flip WIDE from +10k long to -10k short while WIDE spread is 18 bps (> 12 bps entry cap)
    monkeypatch.setattr(
        xsec,
        "compute_xsec_target_weights",
        lambda **_kw: ({"WIDE": -0.20, "ETH": 0.10, "SOL": 0.10}, {"betas": {"WIDE": 1.0, "ETH": 1.0, "SOL": 1.0}}),
    )
    cfg = xsec.XSecAlphaConfig(max_impact_spread_bps=12.0, exit_impact_spread_mult=1.75, idle_cash_lending_apr_pct=0.0)
    res = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=live_ctxs,
        candles_by_coin={},
    )
    # WIDE must close cleanly to flat (0) and MUST NOT open a new short at 18 bps spread!
    assert "WIDE" not in res["state"]["positions"]
    assert any(tr["coin"] == "WIDE" and tr["action"] == "CLOSE" for tr in res["trades"])
    assert not any(tr["coin"] == "WIDE" and tr["action"] == "OPEN" for tr in res["trades"])


def test_hlp_lockup_waterfall_skips_exhausted_entries_and_preserves_tier0_floor() -> None:
    # 30% locked HLP deficit: 5% exhausted low-APR increase + 10% Yield Stack + 25% higher-APR increase -> Tier-0 5% floor MUST survive!
    target = {
        "hlp_savings_reserve": 0.0,
        "tier0_lending_reserve": 0.05,
        "hyperevm_yield_stack": 0.10,
        "cex_dex_paper": 0.15,  # +0.05 increase (lower APR than YS)
        "stat_arb_paper": 0.70,  # +0.25 increase (higher APR than YS)
    }
    actual = {
        "hlp_savings_reserve": 0.30,
        "tier0_lending_reserve": 0.05,
        "hyperevm_yield_stack": 0.10,
        "cex_dex_paper": 0.10,
        "stat_arb_paper": 0.45,
    }
    expected_apr = {
        "tier0_lending_reserve": 7.0,
        "hyperevm_yield_stack": 13.7,
        "cex_dex_paper": 9.0,
        "stat_arb_paper": 24.0,
    }
    constrained, blocked = ap._apply_hlp_lockup_constraint(
        target,
        actual,
        hlp_lockup_active=True,
        locked_hlp_weight=0.30,
        sleeve_expected_apr=expected_apr,
        zero_position_sleeves=set(),
        min_tier0_floor_under_lockup=0.05,
    )
    assert blocked == pytest.approx(0.30, abs=1e-4)
    # Phase 1 exhausts cex_dex (+0.05 -> 0.10), Phase 2 drains YS (0.10 -> 0.0), Phase 3 trims stat_arb (+0.15 -> 0.55)
    assert constrained["tier0_lending_reserve"] >= 0.0499
    assert constrained["cex_dex_paper"] == pytest.approx(0.10, abs=1e-4)
    assert constrained["hyperevm_yield_stack"] == pytest.approx(0.0, abs=1e-4)
    assert constrained["stat_arb_paper"] == pytest.approx(0.55, abs=1e-4)


def test_autopilot_balanced_step_clamp_applied_when_residuals_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    for folder in ("hl_stat_arb_paper", "hl_cex_dex_paper"):
        _write_json(
            data_root / folder / "state.json",
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 101_000.0,
                "positions": {"A": {"notional_usd": 50_000.0}},
                "apr_pct": 22.0,
                "trailing_dd_pct": 0.1,
            },
        )
    t_now = 1_796_750_000_000
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 72 * 3_600_000,
            "last_rebalance_ms": t_now - 72 * 3_600_000,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "stat_arb_paper": 20_000.0,
                "cex_dex_paper": 40_000.0,
                "tier0_lending_reserve": 40_000.0,
            },
            "actual_weights": {
                "stat_arb_paper": 0.20,
                "cex_dex_paper": 0.40,
                "tier0_lending_reserve": 0.40,
            },
            "target_weights": {
                "stat_arb_paper": 0.20,
                "cex_dex_paper": 0.40,
                "tier0_lending_reserve": 0.40,
            },
            "cta_state": {},
        },
    )
    # Balanced rotation: stat_arb 20% -> 40% (+20%), cex_dex 40% -> 20% (-20%), residuals cancel to 0!
    patch_autopilot(
        monkeypatch,
        "compute_autopilot_target_weights",
        lambda *_a, **_kw: {
            "stat_arb_paper": 0.40,
            "cex_dex_paper": 0.20,
            "tier0_lending_reserve": 0.40,
        },
    )
    cfg = ap.AutopilotConfig(
        max_rebalance_step_weight=0.06,
        target_weight_ewma_alpha=1.0,
        rebalance_deadband_pct=5.0,
        min_rebalance_interval_hours=24.0,
        max_directional_weight=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    st = res["state"]
    assert st["risk_telemetry"]["rebalanced_this_tick"] is True
    # Must clamp to 26% / 34%, NOT skip clamping and jump to 40% / 20%!
    assert st["actual_weights"]["stat_arb_paper"] == pytest.approx(0.26, abs=0.002)
    assert st["actual_weights"]["cex_dex_paper"] == pytest.approx(0.34, abs=0.002)


def test_portable_alpha_deadband_never_blocks_safety_governor_reduction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "positions": {"A/B": {"notional_a_usd": 40_000.0, "notional_b_usd": 40_000.0}},
            "apr_pct": 25.0,
            "trailing_dd_pct": 0.1,
        },
    )
    t_now = 1_796_800_000_000
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 3_600_000,
            "last_rebalance_ms": t_now - 3_600_000,
            "rebalances_count": 1,
            "portable_alpha_overlay_usd": {"stat_arb_paper": 6_000.0},
            "sleeve_allocations_usd": {
                "stat_arb_paper": 50_000.0,
                "tier0_lending_reserve": 50_000.0,
            },
            "actual_weights": {
                "stat_arb_paper": 0.50,
                "tier0_lending_reserve": 0.50,
            },
            "target_weights": {
                "stat_arb_paper": 0.50,
                "tier0_lending_reserve": 0.50,
            },
            "cta_state": {},
        },
    )
    # Governor tightens zero_netting_margin_mult < 1.0 requiring a 1% reduction ($6k -> $5k < 1.5% deadband)
    patch_autopilot(
        monkeypatch,
        "compute_portable_alpha_overlay",
        lambda *_a, **_kw: {
            "enabled": True,
            "active": True,
            "reason": "active",
            "overlay_total_weight_pct": 5.0,
            "overlay_total_usd": 5_000.0,
            "overlay_weights": {"stat_arb_paper": 0.05},
            "overlay_usd": {"stat_arb_paper": 5_000.0},
            "per_sleeve_overlay_margin_usd": {"stat_arb_paper": 1_500.0},
            "governor_mult": 0.8333,
            "vol_governor_mult": 1.0,
            "dd_brake_mult": 1.0,
            "zero_netting_margin_mult": 0.8333,
            "mmr_guard_mult": 1.0,
            "portfolio_dd_pct": 0.0,
            "ex_ante_port_vol_pct": 3.0,
            "target_port_vol_pct": 4.5,
            "zero_netting_margin_util_pct": 45.0,
            "zero_netting_stressed_mmr_x": 12.0,
            "partition_check_sum_pct": 100.0,
            "liquid_tier0_share_pct": 50.0,
        },
    )
    cfg = ap.AutopilotConfig(
        enable_portable_alpha_overlay=True,
        portable_alpha_rebal_deadband_pct=1.5,
        rebalance_deadband_pct=20.0,
        min_rebalance_interval_hours=48.0,
        max_directional_weight=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    pa = res["state"]["risk_telemetry"]["portable_alpha"]
    # Safety reduction MUST execute immediately (5000.0, NOT held at unsafe 6000.0)!
    assert pa["overlay_usd"]["stat_arb_paper"] == pytest.approx(5_000.0, abs=1.0)
    assert not pa.get("deadband_held")


def test_xs_spread_blocked_expansion_never_unskipped_by_neutrality_projector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s_dir = tmp_path / "hl_xsec_spread_no_expand"
    s_dir.mkdir(parents=True, exist_ok=True)
    h_ms = 3_600_000
    t0 = 500_000 * h_ms
    t1 = t0 + 12 * h_ms
    _write_json(
        s_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "hwm_equity_usd": 100_000.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "rebalance_count": 1,
            "positions": {
                "WIDE": {"coin": "WIDE", "side": "short", "qty": -100.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 10_000.0, "signed_notional_usd": -10_000.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
                "ETH": {"coin": "ETH", "side": "long", "qty": 100.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 10_000.0, "signed_notional_usd": 10_000.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
            },
        },
    )
    live_ctxs = {
        "WIDE": {"mark_px": 100.0, "oracle_px": 100.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 18.0},
        "ETH": {"mark_px": 100.0, "oracle_px": 100.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 3.0},
    }
    # Signal wants to expand WIDE from -$10k to -$20k while WIDE spread is 18 bps (> 12 bps entry cap)
    monkeypatch.setattr(
        xsec,
        "compute_xsec_target_weights",
        lambda **_kw: ({"WIDE": -0.20, "ETH": 0.20}, {"betas": {"WIDE": 1.0, "ETH": 1.0}}),
    )
    cfg = xsec.XSecAlphaConfig(max_impact_spread_bps=12.0, exit_impact_spread_mult=1.75, idle_cash_lending_apr_pct=0.0)
    res = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=live_ctxs,
        candles_by_coin={},
    )
    # WIDE must NOT expand past $10k; neutrality is restored by trimming ETH instead!
    assert abs(res["state"]["positions"]["WIDE"]["signed_notional_usd"]) <= 10_000.0 + 1e-2
    assert abs(res["state"]["net_delta_pct"]) <= 0.85


def test_autopilot_payback_gate_rechecks_after_step_clamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "positions": {"A/B": {"notional_a_usd": 40_000.0, "notional_b_usd": 40_000.0}},
            "apr_pct": 25.0,
            "trailing_dd_pct": 0.1,
        },
    )
    _write_json(
        data_root / "hl_cex_dex_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "positions": {"BTC": {"notional_usd": 50_000.0}},
            "apr_pct": 40.0,
            "trailing_dd_pct": 0.1,
        },
    )
    t_now = 1_796_850_000_000
    # Actual: stat_arb 0% (25% APR), cex_dex 40% (40% APR), tier0 60% (7% APR) -> 20.2% APR.
    # Unclamped target: 40% / 34% / 26% -> 25.42% APR (positive),
    # BUT after 6% step clamp: 6% / 34% / 60% -> 19.3% APR (NEGATIVE carry uplift!) -> MUST be rejected!
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 72 * 3_600_000,
            "last_rebalance_ms": t_now - 72 * 3_600_000,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "stat_arb_paper": 0.0,
                "cex_dex_paper": 40_000.0,
                "tier0_lending_reserve": 60_000.0,
            },
            "actual_weights": {
                "stat_arb_paper": 0.0,
                "cex_dex_paper": 0.40,
                "tier0_lending_reserve": 0.60,
            },
            "target_weights": {
                "stat_arb_paper": 0.0,
                "cex_dex_paper": 0.40,
                "tier0_lending_reserve": 0.60,
            },
            "cta_state": {},
        },
    )
    patch_autopilot(
        monkeypatch,
        "estimate_sleeve_expected_apr_pct",
        lambda k_name, *_a, **_kw: {
            "stat_arb_paper": 25.0,
            "cex_dex_paper": 40.0,
            "tier0_lending_reserve": 7.0,
        }.get(k_name, 7.0),
    )
    patch_autopilot(
        monkeypatch,
        "compute_autopilot_target_weights",
        lambda *_a, **_kw: {
            "stat_arb_paper": 0.40,
            "cex_dex_paper": 0.34,
            "tier0_lending_reserve": 0.26,
        },
    )
    cfg = ap.AutopilotConfig(
        default_tier0_lending_apr_pct=7.0,
        max_rebalance_step_weight=0.06,
        target_weight_ewma_alpha=1.0,
        rebalance_deadband_pct=5.0,
        min_rebalance_interval_hours=24.0,
        min_rebalance_gain_to_cost_ratio=3.0,
        max_directional_weight=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    rt = res["state"]["risk_telemetry"]
    assert rt["delta_expected_daily_net_carry_usd"] < 0.0
    assert rt["rebalanced_this_tick"] is False
    assert rt["rebalance_skip_reason"] == "payback_hurdle_failed"


def test_xs_beta_recenter_closes_min_size_pair_when_continuous_slack_exhausted() -> None:
    # Exact Codex scenario: $50k equity, four +$5k legs at beta=2.8 and four -$5k legs at beta=0.0.
    # Continuous trimming stops at eight $250 legs (net beta = 0.056 > 0.05); discrete pair close drops
    # one long/short pair cleanly to net beta = 0.042 <= 0.05 with $0 net dollar exposure!
    planned = {
        "L1": 5_000.0,
        "L2": 5_000.0,
        "L3": 5_000.0,
        "L4": 5_000.0,
        "S1": -5_000.0,
        "S2": -5_000.0,
        "S3": -5_000.0,
        "S4": -5_000.0,
    }
    betas = {"L1": 2.8, "L2": 2.8, "L3": 2.8, "L4": 2.8, "S1": 0.0, "S2": 0.0, "S3": 0.0, "S4": 0.0}
    projected = xsec._project_post_deadband_targets(
        planned,
        planned,
        [],
        equity_usd=50_000.0,
        max_net_delta_frac=0.0075,
        min_position_notional_usd=250.0,
        betas=betas,
        max_net_beta=0.05,
    )
    net_dollar = sum(projected.values())
    net_beta = sum(v * betas[c] for c, v in projected.items()) / 50_000.0
    assert abs(net_dollar) / 50_000.0 <= 0.0075 + 1e-6
    assert abs(net_beta) <= 0.05 + 1e-6


def test_xs_drift_recenter_never_expands_wide_spread_leg(tmp_path: Path) -> None:
    s_dir = tmp_path / "hl_xsec_drift_spread_cap"
    s_dir.mkdir(parents=True, exist_ok=True)
    h_ms = 3_600_000
    t0 = 500_000 * h_ms
    t1 = t0 + 2 * h_ms  # Non-rebalance tick -> triggers 4b drift recentering
    _write_json(
        s_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "hwm_equity_usd": 100_000.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "rebalance_count": 1,
            "positions": {
                "FROZEN": {"coin": "FROZEN", "side": "long", "qty": 200.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 20_000.0, "signed_notional_usd": 20_000.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
                "ETH": {"coin": "ETH", "side": "long", "qty": 100.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 10_000.0, "signed_notional_usd": 10_000.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
                "WIDE": {"coin": "WIDE", "side": "short", "qty": -100.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 10_000.0, "signed_notional_usd": -10_000.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
            },
        },
    )
    # FROZEN is missing from ctxs (unpriced), WIDE has 18 bps spread (> 12 bps entry limit) -> WIDE must NOT expand!
    live_ctxs = {
        "ETH": {"mark_px": 100.0, "oracle_px": 100.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 3.0},
        "WIDE": {"mark_px": 100.0, "oracle_px": 100.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 18.0},
    }
    cfg = xsec.XSecAlphaConfig(rebalance_interval_hours=12.0, max_impact_spread_bps=12.0, idle_cash_lending_apr_pct=0.0)
    res = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=live_ctxs,
        candles_by_coin={},
    )
    assert res["tick"]["did_drift_recenter"] is True
    assert "ETH" not in res["state"]["positions"]
    # WIDE stays capped at -$10k, NEVER expanded to -$19.8k at 18 bps spread!
    assert abs(res["state"]["positions"]["WIDE"]["signed_notional_usd"]) <= 10_000.0 + 1e-2


def test_xs_deadband_held_wide_spread_leg_never_expanded_for_frozen_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s_dir = tmp_path / "hl_xsec_db_wide_no_expand"
    s_dir.mkdir(parents=True, exist_ok=True)
    h_ms = 3_600_000
    t0 = 500_000 * h_ms
    t1 = t0 + 12 * h_ms
    _write_json(
        s_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_000.0,
            "hwm_equity_usd": 100_000.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": t0,
            "rebalance_count": 1,
            "positions": {
                "FROZEN": {"coin": "FROZEN", "side": "long", "qty": 200.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 20_000.0, "signed_notional_usd": 20_000.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
                "WIDE": {"coin": "WIDE", "side": "short", "qty": -100.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 10_000.0, "signed_notional_usd": -10_000.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
                "ETH": {"coin": "ETH", "side": "long", "qty": 100.0, "entry_px": 100.0, "last_mark_px": 100.0, "notional_usd": 10_000.0, "signed_notional_usd": 10_000.0, "opened_ms": t0, "last_accrual_ms": t0, "btc_beta": 1.0},
            },
        },
    )
    # FROZEN is missing from ctxs; WIDE is 18 bps (> 12 bps) and raw target (-$9k) is inside deadband vs held -$10k!
    live_ctxs = {
        "WIDE": {"mark_px": 100.0, "oracle_px": 100.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 18.0},
        "ETH": {"mark_px": 100.0, "oracle_px": 100.0, "oi_usd": 50e6, "day_vol_usd": 50e6, "funding_hourly": 0.0, "impact_spread_bps": 3.0},
    }
    monkeypatch.setattr(
        xsec,
        "compute_xsec_target_weights",
        lambda **_kw: ({"WIDE": -0.09, "ETH": 0.09}, {"betas": {"WIDE": 1.0, "ETH": 1.0}}),
    )
    cfg = xsec.XSecAlphaConfig(max_impact_spread_bps=12.0, exit_impact_spread_mult=1.75, idle_cash_lending_apr_pct=0.0)
    res = xsec.run_xsec_alpha_paper_tick(
        state_dir=s_dir,
        cfg=cfg,
        now_ms=t1,
        live_ctxs=live_ctxs,
        candles_by_coin={},
    )
    # Deadband-held WIDE MUST stay capped at <= $10k (never expanded to -$19.8k at 18 bps spread)!
    assert abs(res["state"]["positions"]["WIDE"]["signed_notional_usd"]) <= 10_000.0 + 1e-2


def test_scoped_cap_remediation_still_runs_when_post_cooldown_payback_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    for folder in ("hl_stat_arb_paper", "hl_cex_dex_paper"):
        _write_json(
            data_root / folder / "state.json",
            {
                "starting_capital_usd": 100_000.0,
                "equity_usd": 101_000.0,
                "positions": {"A": {"notional_usd": 50_000.0}},
                "apr_pct": 25.0,
                "trailing_dd_pct": 0.1,
            },
        )
    t_now = 1_796_900_000_000
    # Post-cooldown (72h elapsed) + CTA cap breach (12% > 10% cap) + uneconomic portfolio-wide target (negative carry)!
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 72 * 3_600_000,
            "last_rebalance_ms": t_now - 72 * 3_600_000,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "crisis_cta": 12_000.0,
                "stat_arb_paper": 30_000.0,
                "cex_dex_paper": 40_000.0,
                "tier0_lending_reserve": 18_000.0,
            },
            "actual_weights": {
                "crisis_cta": 0.12,
                "stat_arb_paper": 0.30,
                "cex_dex_paper": 0.40,
                "tier0_lending_reserve": 0.18,
            },
            "target_weights": {
                "crisis_cta": 0.12,
                "stat_arb_paper": 0.30,
                "cex_dex_paper": 0.40,
                "tier0_lending_reserve": 0.18,
            },
            "cta_state": {},
        },
    )
    patch_autopilot(
        monkeypatch,
        "estimate_sleeve_expected_apr_pct",
        lambda k_name, *_a, **_kw: {
            "crisis_cta": 10.0,
            "stat_arb_paper": 10.0,
            "cex_dex_paper": 40.0,
            "tier0_lending_reserve": 7.0,
        }.get(k_name, 7.0),
    )
    # Model wants to slash high-APR cex_dex (40%) into low-APR stat_arb (10%) -> negative carry!
    patch_autopilot(
        monkeypatch,
        "compute_autopilot_target_weights",
        lambda *_a, **_kw: {
            "crisis_cta": 0.10,
            "stat_arb_paper": 0.50,
            "cex_dex_paper": 0.10,
            "tier0_lending_reserve": 0.30,
        },
    )
    cfg = ap.AutopilotConfig(
        max_directional_weight=0.10,
        enable_scoped_cap_remediation=True,
        max_rebalance_step_weight=0.06,
        min_rebalance_interval_hours=24.0,
        rebalance_deadband_pct=5.0,
        min_rebalance_gain_to_cost_ratio=3.0,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    st = res["state"]
    assert st["risk_telemetry"]["rebalance_payback_ok"] is False
    # Payback failed -> ONLY scoped CTA cap repair runs (12% -> 10%); cex_dex (40%) & stat_arb (30%) stay untouched!
    assert st["actual_weights"]["crisis_cta"] <= 0.1001
    assert st["actual_weights"]["cex_dex_paper"] == pytest.approx(0.40, abs=0.002)
    assert st["actual_weights"]["stat_arb_paper"] == pytest.approx(0.30, abs=0.002)


def test_cap_breach_exempt_from_partial_unwind_limiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "positions": {"A/B": {"notional_a_usd": 40_000.0, "notional_b_usd": 40_000.0}},
            "apr_pct": 25.0,
            "trailing_dd_pct": 0.1,
        },
    )
    t_now = 1_796_950_000_000
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 72 * 3_600_000,
            "last_rebalance_ms": t_now - 72 * 3_600_000,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "crisis_cta": 12_000.0,
                "stat_arb_paper": 20_000.0,
                "tier0_lending_reserve": 68_000.0,
            },
            "actual_weights": {
                "crisis_cta": 0.12,
                "stat_arb_paper": 0.20,
                "tier0_lending_reserve": 0.68,
            },
            "target_weights": {
                "crisis_cta": 0.12,
                "stat_arb_paper": 0.20,
                "tier0_lending_reserve": 0.68,
            },
            "cta_state": {},
        },
    )
    patch_autopilot(
        monkeypatch,
        "estimate_sleeve_expected_apr_pct",
        lambda k_name, *_a, **_kw: {
            "crisis_cta": 10.0,
            "stat_arb_paper": 35.0,
            "tier0_lending_reserve": 7.0,
        }.get(k_name, 7.0),
    )
    patch_autopilot(
        monkeypatch,
        "compute_autopilot_target_weights",
        lambda *_a, **_kw: {
            "crisis_cta": 0.10,
            "stat_arb_paper": 0.30,
            "tier0_lending_reserve": 0.60,
        },
    )
    # Ordinary rebalance passes payback + max_single_step_unwind_frac=0.70 must NOT hold crisis_cta at 10.6%!
    cfg = ap.AutopilotConfig(
        max_directional_weight=0.10,
        enable_scoped_cap_remediation=True,
        max_single_step_unwind_frac=0.70,
        max_rebalance_step_weight=0.06,
        min_rebalance_interval_hours=24.0,
        rebalance_deadband_pct=5.0,
        min_rebalance_gain_to_cost_ratio=2.0,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    st = res["state"]
    assert st["risk_telemetry"]["rebalanced_this_tick"] is True
    # crisis_cta MUST hit <= 10.0% cap (NOT partially held at 10.6%) while stat_arb obeys 6% step clamp!
    assert st["actual_weights"]["crisis_cta"] <= 0.1001
    assert st["actual_weights"]["stat_arb_paper"] == pytest.approx(0.26, abs=0.002)


def test_portable_alpha_deadband_checks_per_sleeve_50pct_physical_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 101_000.0,
            "positions": {"A/B": {"notional_a_usd": 40_000.0, "notional_b_usd": 40_000.0}},
            "apr_pct": 25.0,
            "trailing_dd_pct": 0.1,
        },
    )
    t_now = 1_796_980_000_000
    # Physical stat_arb is $6,000 -> 50% per-sleeve ceiling is $3,000, while prev_overlay was $4,000!
    # Diff is $1,000 (1.0% NAV < 1.5% deadband) and all governors == 1.0, yet deadband MUST NOT preserve unsafe $4,000!
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "gross_equity_usd": 100_000.0,
            "net_equity_usd": 100_000.0,
            "pre_perf_net_equity_usd": 100_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 3_600_000,
            "last_rebalance_ms": t_now - 3_600_000,
            "rebalances_count": 1,
            "portable_alpha_overlay_usd": {"stat_arb_paper": 4_000.0},
            "sleeve_allocations_usd": {
                "stat_arb_paper": 6_000.0,
                "tier0_lending_reserve": 94_000.0,
            },
            "actual_weights": {
                "stat_arb_paper": 0.06,
                "tier0_lending_reserve": 0.94,
            },
            "target_weights": {
                "stat_arb_paper": 0.06,
                "tier0_lending_reserve": 0.94,
            },
            "cta_state": {},
        },
    )
    patch_autopilot(
        monkeypatch,
        "compute_portable_alpha_overlay",
        lambda *_a, **_kw: {
            "enabled": True,
            "active": True,
            "reason": "active",
            "overlay_total_weight_pct": 3.0,
            "overlay_total_usd": 3_000.0,
            "overlay_weights": {"stat_arb_paper": 0.03},
            "overlay_usd": {"stat_arb_paper": 3_000.0},
            "per_sleeve_overlay_margin_usd": {"stat_arb_paper": 900.0},
            "governor_mult": 1.0,
            "vol_governor_mult": 1.0,
            "dd_brake_mult": 1.0,
            "zero_netting_margin_mult": 1.0,
            "mmr_guard_mult": 1.0,
            "portfolio_dd_pct": 0.0,
            "ex_ante_port_vol_pct": 2.0,
            "target_port_vol_pct": 4.5,
            "zero_netting_margin_util_pct": 10.0,
            "zero_netting_stressed_mmr_x": 30.0,
            "partition_check_sum_pct": 100.0,
            "liquid_tier0_share_pct": 94.0,
        },
    )
    cfg = ap.AutopilotConfig(
        enable_portable_alpha_overlay=True,
        portable_alpha_rebal_deadband_pct=1.5,
        rebalance_deadband_pct=20.0,
        min_rebalance_interval_hours=48.0,
        max_directional_weight=0.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes=_flat_closes(),
    )
    pa = res["state"]["risk_telemetry"]["portable_alpha"]
    assert pa["overlay_usd"]["stat_arb_paper"] == pytest.approx(3_000.0, abs=1.0)
    assert not pa.get("deadband_held")
