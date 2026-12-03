"""Regression tests for audit 0ded5a8 yield, churn, lockup, dust, netting, and stat-arb remediations."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_portfolio_netting as pn
from hl_quant import hl_stat_arb_paper as sa
from hl_quant import hl_telemetry_diagnostics as diag
from scripts.analytics import run_hl_autopilot_tick as ap_cli
from scripts.analytics import run_hl_stat_arb_paper_tick as sa_cli


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _flat_closes(n: int = 45) -> dict[str, list[float]]:
    return {
        "BTC": [60_000.0] * n,
        "ETH": [3_000.0] * n,
        "SOL": [150.0] * n,
        "HYPE": [25.0] * n,
        "PAXG": [2_600.0] * n,
    }


def _seed_reserves(
    data_root: Path,
    *,
    tier0_apr: float = 9.0,
    hlp_apr: float = 12.0,
    ys_apr: float = 7.0,
    hlp_hedged: bool = True,
) -> None:
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "inputs": {
                "hyperlend_usdc_apy_pct": tier0_apr,
                "felix_usdc_apy_pct": max(0.0, tier0_apr - 0.5),
                "hlp_apr_pct": hlp_apr,
                "morpho_usdc_tvl_usd": 5_000_000.0,
            },
            "tier0_lending_best": {"apy_pct": tier0_apr, "tvl_usd": 5_000_000.0},
            "strategies": [
                {
                    "name": "HyperEVM Yield Stack",
                    "net_apr_pct": ys_apr,
                    "peg_discount_bps": 10.0,
                    "liquidity_buffer_pct": 35.0,
                }
            ],
        },
    )
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "free_cash_usd": 50_000.0,
            "hlp_reserve_usd": 0.0,
            "positions": {"ETH": {"notional_usd": 50_000.0, "est_net_apr_pct": 14.0}},
            "risk_telemetry": {"gross_leverage": 1.0, "hlp_apr_pct": hlp_apr},
        },
    )
    if hlp_hedged:
        _write_json(
            data_root / "hl_hlp_hedge" / "snapshot.json",
            {"hlp_net_directional_pct": 1.5},
        )


def _mean_reverting_pair(
    n: int = 120,
    *,
    seed: int = 7,
    base_a: float = 100.0,
    base_b: float = 100.0,
    final_z_jump: float = 0.06,
) -> tuple[list[float], list[float]]:
    """Build a clean stationary mean-reverting pair whose final bar breaches |z| >= 2.0."""
    rng = np.random.default_rng(seed)
    # Slow common trend + stationary AR(1) spread (phi=0.80 -> half-life ~3-8h, strong ADF)
    common = np.cumsum(rng.normal(0.0, 0.002, size=n))
    spread = np.zeros(n, dtype=float)
    for i in range(1, n - 1):
        spread[i] = 0.80 * spread[i - 1] + rng.normal(0.0, 0.006)
    spread[-1] = final_z_jump
    px_b = base_b * np.exp(common)
    px_a = base_a * np.exp(common + spread)
    return [float(x) for x in px_a], [float(x) for x in px_b]


# --------------------------------------------------------------------------- 1. Cooldown, Emergency Bypass & Anti-Ping-Pong


def test_autopilot_cooldown_24h_persistence_backfill_and_emergency_bypass(tmp_path: Path) -> None:
    # Verify CLI production defaults
    sig = inspect.signature(ap_cli.main)
    assert sig.parameters["min_rebalance_interval_hours"].default.default == 24.0
    assert sig.parameters["max_rebalance_payback_days"].default.default == pytest.approx(2.8)
    assert sig.parameters["hlp_lockup_hours"].default.default == 96.0
    assert sig.parameters["min_stat_arb_weight"].default.default == pytest.approx(0.18)
    assert sig.parameters["stat_arb_pre_gate_cap_weight"].default.default == pytest.approx(0.20)
    assert sig.parameters["stat_arb_post_gate_target_weight"].default.default == pytest.approx(0.22)
    assert sig.parameters["max_hlp_reserve_weight"].default.default == pytest.approx(0.20)
    assert sig.parameters["charge_mgmt_fee_on_passive_reserves"].default.default is False

    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _seed_reserves(data_root, tier0_apr=8.0, hlp_apr=12.0)
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "margin_locked_usd": 50_000.0,
            "positions": {"ETH/BTC": {"coin_a": "ETH", "coin_b": "BTC", "sign_a": 1.0, "notional_a_usd": 25_000.0, "notional_b_usd": 25_000.0}},
        },
    )

    t0 = 1_796_000_000_000
    cfg = ap.AutopilotConfig(
        rebalance_deadband_pct=5.0,
        rebalance_l1_deadband_pct=5.0,
        min_rebalance_interval_hours=24.0,
        max_rebalance_payback_days=0.0,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=10.0,
    )
    ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t0, daily_closes=_flat_closes())

    # Out-of-order past timestamp must be rejected cleanly
    r_past = ap.run_autopilot_tick(
        data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t0 - 60_000, daily_closes=_flat_closes()
    )
    assert r_past["status"] == "duplicate_tick_skipped"

    # Trigger first legitimate drift rebalance at t0 + 2h (last_rebalance_ts_ms == 0 on bootstrap)
    st = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st["sleeve_allocations_usd"]["spot_perp_paper"] += 30_000.0
    st["sleeve_allocations_usd"]["stat_arb_paper"] = max(0.0, st["sleeve_allocations_usd"]["stat_arb_paper"] - 30_000.0)
    _write_json(state_dir / "state.json", st)

    t1 = t0 + 2 * 3_600_000
    r1 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t1, daily_closes=_flat_closes())
    assert r1["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r1["state"]["last_rebalance_ms"] == t1
    assert r1["state"]["last_rebalance_ts_ms"] == t1
    assert r1["state"]["rebalances_count"] == 1

    # Erase last_rebalance_ms/ts_ms in state.json to verify backfill from rebalances.parquet still blocks churn inside 24h!
    st1 = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st1["last_rebalance_ms"] = 0
    st1["last_rebalance_ts_ms"] = 0
    st1["sleeve_allocations_usd"]["spot_perp_paper"] += 25_000.0
    st1["sleeve_allocations_usd"]["stat_arb_paper"] = max(0.0, st1["sleeve_allocations_usd"]["stat_arb_paper"] - 25_000.0)
    _write_json(state_dir / "state.json", st1)

    t2 = t1 + 4 * 3_600_000  # only 4h after t1 (< 24h cooldown)
    r2 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t2, daily_closes=_flat_closes())
    assert r2["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r2["state"]["risk_telemetry"]["rebalance_skip_reason"] == "cooldown_active"
    assert r2["state"]["rebalance_skip_counts"]["cooldown_active"] == 1
    assert r2["state"]["last_rebalance_ts_ms"] == t1
    assert r2["state"]["rebalances_count"] == 1

    # Emergency Bypass A: sleeve drawdown stop (>= 4% DD) bypasses 24h cooldown immediately
    sa_st = json.loads((data_root / "hl_stat_arb_paper" / "state.json").read_text(encoding="utf-8"))
    sa_st["trailing_dd_pct"] = 5.2
    _write_json(data_root / "hl_stat_arb_paper" / "state.json", sa_st)
    # Give stat_arb > 0.5% actual weight so DD stop breach fires
    st2 = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st2["sleeve_allocations_usd"]["stat_arb_paper"] = 25_000.0
    st2["sleeve_allocations_usd"]["spot_perp_paper"] = max(0.0, st2["sleeve_allocations_usd"]["spot_perp_paper"] - 25_000.0)
    _write_json(state_dir / "state.json", st2)

    t3 = t1 + 6 * 3_600_000
    r3 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t3, daily_closes=_flat_closes())
    assert r3["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r3["state"]["risk_telemetry"]["rebalance_reason"] == "hard_limit_breach"
    assert "sleeve_dd_stop" in r3["state"]["risk_telemetry"]["emergency_breach_triggers"]
    assert r3["state"]["actual_weights"]["stat_arb_paper"] == 0.0

    # Emergency Bypass B: crisis_cta > 5.5% bypasses cooldown immediately
    st3 = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st3["sleeve_allocations_usd"]["crisis_cta"] = 20_000.0  # ~8% > 5.5%
    _write_json(state_dir / "state.json", st3)
    t4 = t3 + 2 * 3_600_000
    r4 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t4, daily_closes=_flat_closes())
    assert r4["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert "cta_cap" in r4["state"]["risk_telemetry"]["emergency_breach_triggers"]
    assert r4["state"]["actual_weights"]["crisis_cta"] <= 0.05 + 1e-6

    # Emergency Bypass C: circuit breaker de-risk bypasses cooldown while never increasing trading sleeves
    _write_json(
        data_root / "circuit_breaker.json",
        {"tripped": True, "severity": "halt", "reason": "test_emergency_halt", "tripped_at_ms": t4 + 1_000},
    )
    sa_st["trailing_dd_pct"] = 0.0
    _write_json(data_root / "hl_stat_arb_paper" / "state.json", sa_st)
    st4 = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st4["sleeve_allocations_usd"]["spot_perp_paper"] += 40_000.0
    st4["sleeve_allocations_usd"]["tier0_lending_reserve"] = max(
        35_000.0, st4["sleeve_allocations_usd"]["tier0_lending_reserve"] - 40_000.0
    )
    _write_json(state_dir / "state.json", st4)
    prev_sp_w = st4["sleeve_allocations_usd"]["spot_perp_paper"] / sum(st4["sleeve_allocations_usd"].values())

    t5 = t4 + 2 * 3_600_000
    r5 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t5, daily_closes=_flat_closes())
    assert r5["state"]["risk_telemetry"]["circuit_breaker_halted"] is True
    assert r5["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert "circuit_breaker_derisk" in r5["state"]["risk_telemetry"]["emergency_breach_triggers"]
    assert r5["state"]["actual_weights"]["spot_perp_paper"] < prev_sp_w
    assert r5["state"]["actual_weights"]["stat_arb_paper"] == 0.0  # never increases trading sleeve during halt
    cb.clear_circuit_breaker(data_root, reason="test_done", now_ms=t5 + 60_000)

    # Anti-ping-pong HLP yield-floor hysteresis: small 0.35% APR flip keeps existing HLP allocation instead of snapping to 0
    sleeves_hyst = {
        "spot_perp_paper": {"active": True, "equity_usd": 100_000.0, "positions_count": 1, "deployed_frac": 1.0, "returns": []},
        "tier0_lending_reserve": {"active": True, "apr_pct": 10.35},
        "hlp_savings_reserve": {"active": True, "apr_pct": 10.00},
    }
    w_fresh = ap.compute_autopilot_target_weights(sleeves_hyst, cta_active=False, cfg=cfg, prev_hlp_weight=0.0)
    w_held = ap.compute_autopilot_target_weights(sleeves_hyst, cta_active=False, cfg=cfg, prev_hlp_weight=0.08)
    assert w_fresh["hlp_savings_reserve"] == 0.0  # fresh entry requires HLP within 0.25% of Tier-0
    assert w_held["hlp_savings_reserve"] > 0.05  # held HLP stays put until Tier-0 beats HLP by > 1.0%


# --------------------------------------------------------------------------- 2. Rebalance Payback Hurdle (7d > 2.5x cost)


def test_autopilot_rebalance_payback_hurdle_7d_vs_2_5x_cost(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    # Setup: spot_perp earns 14% APR, tier0 earns 10% APR, hlp earns 10% APR
    _seed_reserves(data_root, tier0_apr=10.0, hlp_apr=10.0)
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "blended_portfolio_apr_pct": 14.0,
            "free_cash_usd": 0.0,
            "hlp_reserve_usd": 0.0,
            "positions": {"ETH": {"notional_usd": 100_000.0, "est_net_apr_pct": 14.0}},
            "risk_telemetry": {"gross_leverage": 1.0, "hlp_apr_pct": 10.0},
        },
    )

    t0 = 1_796_000_000_000
    # max_rebalance_payback_days = 2.8 => delta_daily * 7.0 > 2.5 * est_cost
    cfg = ap.AutopilotConfig(
        rebalance_deadband_pct=5.0,
        rebalance_l1_deadband_pct=5.0,
        min_rebalance_interval_hours=24.0,
        max_rebalance_payback_days=2.8,
        min_rebalance_gain_to_cost_ratio=2.0,
        rebalance_gain_horizon_days=7.0,
        rebalance_cost_bps=10.0,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=0.0,
    )
    ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t0, daily_closes=_flat_closes())

    # Move $50k from spot_perp (14% APR) into tier0 (10% APR):
    # Rebalancing back earns +4% APR on $50k = $5.48/day -> 7d uplift = $38.36.
    # Est traded_turn = 0.5 * 0.20 = 0.10 -> est_cost = $250k * 0.10 * 10bps = $25.00.
    # 7d uplift / cost = 1.53x (< 2.5x; payback = 4.56d > 2.8d) -> MUST SKIP!
    st = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st["sleeve_allocations_usd"]["spot_perp_paper"] -= 50_000.0
    st["sleeve_allocations_usd"]["tier0_lending_reserve"] += 50_000.0
    _write_json(state_dir / "state.json", st)

    t1 = t0 + 25 * 3_600_000
    r_skip = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t1, daily_closes=_flat_closes())
    rt_skip = r_skip["state"]["risk_telemetry"]
    assert rt_skip["rebalanced_this_tick"] is False
    assert rt_skip["rebalance_payback_ok"] is False
    assert rt_skip["rebalance_skip_reason"] == "payback_hurdle_failed"
    assert r_skip["state"]["rebalance_skip_counts"]["payback_hurdle_failed"] == 1
    assert rt_skip["est_rebalance_cost_usd"] > 0.0
    assert rt_skip["expected_7d_yield_uplift_usd"] > 0.0
    assert rt_skip["rebalance_payback_days_est"] is not None
    assert rt_skip["rebalance_payback_days_est"] >= 2.8

    # Now boost spot_perp carry to 35% APR (+25% over tier0):
    # Daily uplift = $50k * 25% / 365 = $34.25/day -> 7d uplift = $239.73 >> 2.5 * $25.00 (payback ~0.73d < 2.8d) -> EXECUTES!
    sp_st = json.loads((data_root / "hl_spot_perp_paper" / "state.json").read_text(encoding="utf-8"))
    sp_st["blended_portfolio_apr_pct"] = 35.0
    sp_st["positions"]["ETH"]["est_net_apr_pct"] = 35.0
    _write_json(data_root / "hl_spot_perp_paper" / "state.json", sp_st)

    t2 = t1 + 25 * 3_600_000
    r_ok = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t2, daily_closes=_flat_closes())
    rt_ok = r_ok["state"]["risk_telemetry"]
    assert rt_ok["rebalanced_this_tick"] is True
    assert rt_ok["rebalance_payback_ok"] is True
    assert rt_ok["expected_7d_yield_uplift_usd"] > 2.5 * rt_ok["est_rebalance_cost_usd"]

    reb_df = pd.read_parquet(state_dir / "rebalances.parquet")
    assert not reb_df.empty
    assert float(reb_df.iloc[-1]["expected_7d_yield_uplift_usd"]) > 0.0
    assert "market_nav_drift_pct" in reb_df.columns
    assert "optimizer_target_jump_pct" in reb_df.columns


# --------------------------------------------------------------------------- 3. 96h HLP Lockup Protection


def test_autopilot_hlp_96h_lockup_blocks_reduction_and_preserves_sum_one(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _seed_reserves(data_root, tier0_apr=8.0, hlp_apr=15.0, hlp_hedged=True)

    t0 = 1_796_000_000_000
    cfg = ap.AutopilotConfig(
        target_reserve_weight=0.35,
        min_tier0_reserve_weight=0.10,
        target_hlp_reserve_weight=0.18,
        max_hlp_reserve_weight=0.20,
        unhedged_hlp_reserve_cap=0.15,
        hlp_lockup_hours=96.0,
        rebalance_deadband_pct=5.0,
        rebalance_l1_deadband_pct=5.0,
        min_rebalance_interval_hours=24.0,
        max_rebalance_payback_days=0.0,
        target_weight_ewma_alpha=1.0,
        min_tick_spacing_min=0.0,
    )
    r0 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t0, daily_closes=_flat_closes())
    hlp_w0 = r0["state"]["actual_weights"]["hlp_savings_reserve"]
    assert hlp_w0 == pytest.approx(0.18, abs=1e-3)
    assert r0["state"]["hlp_last_deposit_ts_ms"] == t0
    assert r0["state"]["risk_telemetry"]["hlp_lockup_active"] is True
    assert r0["state"]["risk_telemetry"]["hlp_lockup_remaining_hours"] == pytest.approx(96.0, abs=0.05)

    # At t0 + 30h (inside 96h lockup), collapse HLP APR to 1% while Tier-0 is 12% so model wants HLP -> 0%
    _seed_reserves(data_root, tier0_apr=12.0, hlp_apr=1.0, hlp_hedged=True)
    t1 = t0 + 30 * 3_600_000
    r1 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t1, daily_closes=_flat_closes())
    # Model target drops to 0.0, but executable rebalance is blocked by 96h lockup -> no phantom rebalance!
    assert r1["state"]["target_weights"]["hlp_savings_reserve"] == 0.0
    assert r1["state"]["actual_weights"]["hlp_savings_reserve"] >= hlp_w0 - 1e-3
    assert r1["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert r1["state"]["risk_telemetry"]["rebalance_skip_reason"] == "hlp_lockup_active"
    assert r1["state"]["risk_telemetry"]["hlp_lockup_active"] is True
    assert r1["state"]["risk_telemetry"]["hlp_lockup_blocked_weight_pct"] > 10.0

    # Even when another sleeve drifts enough to trigger a rebalance at t0 + 40h, HLP STILL cannot drop
    # and the locked HLP delta is absorbed cleanly into tier0_lending_reserve with sum(weights) == 1.0!
    st1 = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st1["sleeve_allocations_usd"]["spot_perp_paper"] += 40_000.0
    st1["sleeve_allocations_usd"]["tier0_lending_reserve"] = max(
        30_000.0, st1["sleeve_allocations_usd"]["tier0_lending_reserve"] - 40_000.0
    )
    _write_json(state_dir / "state.json", st1)
    hlp_before_t2 = st1["sleeve_allocations_usd"]["hlp_savings_reserve"] / sum(st1["sleeve_allocations_usd"].values())

    t2 = t0 + 40 * 3_600_000
    r2 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t2, daily_closes=_flat_closes())
    assert r2["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r2["state"]["actual_weights"]["hlp_savings_reserve"] >= hlp_before_t2 - 1e-3
    assert sum(r2["state"]["actual_weights"].values()) == pytest.approx(1.0, abs=1e-4)
    assert sum(r2["state"]["sleeve_allocations_usd"].values()) == pytest.approx(r2["state"]["gross_equity_usd"], abs=0.02)

    # After 96h lockup expires (t0 + 97h, and >= 24h after t2), HLP withdrawal to 0.0 is allowed!
    t3 = t0 + 97 * 3_600_000
    r3 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t3, daily_closes=_flat_closes())
    assert r3["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert r3["state"]["actual_weights"]["hlp_savings_reserve"] == 0.0
    assert r3["state"]["risk_telemetry"]["hlp_lockup_active"] is False
    assert sum(r3["state"]["actual_weights"].values()) == pytest.approx(1.0, abs=1e-4)


# --------------------------------------------------------------------------- 4. Residual Dust (<5%) Full Single-Step Unwind


def test_autopilot_residual_dust_below_5pct_full_single_step_unwind(tmp_path: Path) -> None:
    # A. Direct single-step unwind helper: <5% zero-target dust bypasses 70% cap, while 20% unwind honors 70% cap
    eff_w, dust_list = ap._apply_single_step_unwind_cap(
        {
            "hyperevm_yield_stack": 0.0,
            "hip3_paper": 0.0,
            "hlp_savings_reserve": 0.20,
            "tier0_lending_reserve": 0.80,
        },
        {
            "hyperevm_yield_stack": 0.036,  # exact 0.12 * (1 - 0.70) residual dust from audit!
            "hip3_paper": 0.20,
            "hlp_savings_reserve": 0.164,
            "tier0_lending_reserve": 0.60,
        },
        max_single_step_unwind_frac=0.70,
        dust_unwind_full_threshold_weight=0.05,
    )
    assert eff_w["hyperevm_yield_stack"] == 0.0
    assert "hyperevm_yield_stack" in dust_list
    assert eff_w["hip3_paper"] == pytest.approx(0.06, abs=1e-4)  # 0.20 * (1 - 0.70) = 0.06
    assert sum(eff_w.values()) == pytest.approx(1.0, abs=1e-4)

    # B. End-to-end inside cooldown/deadband: 3.6% hyperevm_yield_stack + 1.5% zero-target trading sleeve
    # unwind 100% in 1 step and immediately free capacity for hlp_savings_reserve!
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _seed_reserves(data_root, tier0_apr=9.0, hlp_apr=12.5, ys_apr=6.0, hlp_hedged=True)

    t0 = 1_796_000_000_000
    t1 = t0 + 3_600_000  # 1h later (inside 24h cooldown)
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
                "tier0_lending_reserve": 197_253.12,
                "hlp_savings_reserve": 40_000.0,  # 16.0% (< 20.0% cap -> 4.0% room)
                "hyperevm_yield_stack": 8_996.88,  # 3.6% residual dust
                "boros_paper": 3_750.0,  # 1.5% zero-target dust
            },
            "actual_weights": {
                "tier0_lending_reserve": 0.789,
                "hlp_savings_reserve": 0.16,
                "hyperevm_yield_stack": 0.036,
                "boros_paper": 0.015,
            },
            "target_weights": {
                "tier0_lending_reserve": 0.80,
                "hlp_savings_reserve": 0.20,
                "hyperevm_yield_stack": 0.0,
                "boros_paper": 0.0,
            },
            "cta_state": {},
        },
    )

    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        max_yield_stack_weight=0.0,
        target_hlp_reserve_weight=0.20,
        max_hlp_reserve_weight=0.20,
        unhedged_hlp_reserve_cap=0.15,
        rebalance_deadband_pct=15.0,
        rebalance_l1_deadband_pct=15.0,
        min_rebalance_interval_hours=24.0,
        max_single_step_unwind_frac=0.70,
        dust_unwind_full_threshold_weight=0.05,
        target_weight_ewma_alpha=1.0,
    )
    res = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t1, daily_closes=_flat_closes())
    st = res["state"]
    assert st["sleeve_allocations_usd"]["hyperevm_yield_stack"] == 0.0
    assert st["actual_weights"]["hyperevm_yield_stack"] == 0.0
    assert st["sleeve_allocations_usd"]["boros_paper"] == 0.0
    assert st["actual_weights"]["boros_paper"] == 0.0
    assert "hyperevm_yield_stack" in st["risk_telemetry"]["dust_unwound_sleeves"]
    assert "boros_paper" in st["risk_telemetry"]["dust_unwound_sleeves"]
    # Freed capacity immediately topped up hlp_savings_reserve toward its 20% cap ($50k) and started HLP 96h lockup!
    assert st["sleeve_allocations_usd"]["hlp_savings_reserve"] >= 49_500.0
    assert st["hlp_last_deposit_ts_ms"] == t1
    # Diagnostics must report zero residual_dust_sleeves
    attr = diag.build_autopilot_attribution_payload(data_root)
    assert attr["residual_dust_sleeves"] == []


# --------------------------------------------------------------------------- 5. Mgmt Fee Exclusion on Passive Reserves & Reconciliation


def test_autopilot_passive_reserve_mgmt_fee_exclusion_and_attribution_reconciliation(tmp_path: Path) -> None:
    assert ap.AutopilotConfig().charge_mgmt_fee_on_passive_reserves is False

    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _seed_reserves(data_root, tier0_apr=8.0, hlp_apr=12.0)

    t0 = 1_796_000_000_000
    # 71.8% passive reserves (tier0 + hlp), 28.2% active sleeve (spot_perp)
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
                "tier0_lending_reserve": 150_000.0,  # 60.0%
                "hlp_savings_reserve": 29_500.0,  # 11.8%
                "spot_perp_paper": 70_500.0,  # 28.2%
            },
            "actual_weights": {
                "tier0_lending_reserve": 0.60,
                "hlp_savings_reserve": 0.118,
                "spot_perp_paper": 0.282,
            },
            "last_sleeve_equities": {"spot_perp_paper": 100_000.0},
            "cta_state": {},
        },
    )

    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        max_hlp_reserve_weight=0.20,
        unhedged_hlp_reserve_cap=0.15,
        mgmt_fee_annual_pct=1.0,
        perf_fee_pct=10.0,
        rebalance_deadband_pct=99.0,
        rebalance_l1_deadband_pct=99.0,
        min_tick_spacing_min=0.0,
    )
    # Advance 5.25 days (126 hours) matching audit window, with +0.5% active sleeve gain
    sp_st = json.loads((data_root / "hl_spot_perp_paper" / "state.json").read_text(encoding="utf-8"))
    sp_st["equity_usd"] = 100_500.0
    _write_json(data_root / "hl_spot_perp_paper" / "state.json", sp_st)

    t1 = t0 + int(126 * 3_600_000)
    res = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t1, daily_closes=_flat_closes())
    st = res["state"]
    # Expected 1% annual fee over 126h on ONLY 28.2% active NAV (~$70.5k) ≈ $10.18, NOT ~$35.97 on full $250k!
    assert st["risk_telemetry"]["mgmt_fee_base_mult"] == pytest.approx(0.282, abs=0.005)
    assert 9.5 < st["cum_mgmt_fee_usd"] < 11.0
    assert st["cum_hlp_savings_yield_usd"] > 0.0
    assert st["cum_tier0_lending_yield_usd"] > 0.0
    assert "fee_accrual_rounding_usd" in st["unattributed_pnl_breakdown_usd"]

    # Diagnostics reconciliation should have near-zero unexplained residual
    attr = diag.build_autopilot_attribution_payload(data_root)
    assert abs(attr["unattributed_pnl_breakdown_usd"]["unexplained_residual_usd"]) <= 0.05


# --------------------------------------------------------------------------- 6. Cross-Sleeve Netting


def test_cross_sleeve_netting_canonical_coins_and_rebalance_flow_savings(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    _seed_reserves(data_root, tier0_apr=8.0, hlp_apr=12.0)

    # Seed offsetting positions across sleeves using mixed ticker formats (ETH-PERP, eth, kpepe/kPEPE, xyz:NVDA)
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "free_cash_usd": 0.0,
            "hlp_reserve_usd": 0.0,
            "positions": {
                "ETH-PERP": {"coin": "ETH-PERP", "notional_usd": 60_000.0, "est_net_apr_pct": 18.0},
                "kpepe": {"coin": "kpepe", "notional_usd": 20_000.0, "est_net_apr_pct": 15.0},
            },
            "risk_telemetry": {"gross_leverage": 1.0, "hlp_apr_pct": 12.0},
        },
    )
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "margin_locked_usd": 50_000.0,
            "positions": {
                "ETH/kPEPE": {
                    "coin_a": "eth",
                    "coin_b": "kPEPE",
                    "sign_a": 1.0,
                    "notional_a_usd": 60_000.0,
                    "notional_b_usd": 20_000.0,
                }
            },
        },
    )
    _write_json(
        data_root / "hl_hip3_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "margin_locked_usd": 40_000.0,
            "positions": {
                "NVDA_spread": {
                    "long_symbol": "xyz:NVDA",
                    "short_symbol": "flx:NVDA",
                    "notional_usd": 40_000.0,
                }
            },
        },
    )

    # 1) Portfolio exposure netting snapshot canonicalizes ETH-PERP/eth -> ETH, kpepe/kPEPE -> kPEPE, xyz:NVDA -> xyz:NVDA
    snap = pn.build_autopilot_netting_snapshot(
        data_root,
        {
            "sleeve_allocations_usd": {
                "spot_perp_paper": 50_000.0,
                "stat_arb_paper": 50_000.0,
                "hip3_paper": 25_000.0,
            },
            "cta_state": {"weights": {"xyz:NVDA": -0.5}},
        },
        est_fee_bps=5.0,
    )
    assert snap["netted_notional_usd"] > 0.0
    assert snap["netted_offset_usd"] == snap["netted_notional_usd"]
    assert snap["netting_efficiency_pct"] > 0.0
    by_coin = {r["coin"]: r for r in snap["per_coin"]}
    assert "ETH" in by_coin and "ETH-PERP" not in by_coin
    assert "kPEPE" in by_coin and "KPEPE" not in by_coin
    assert "xyz:NVDA" in by_coin
    assert by_coin["ETH"]["net_notional_usd"] == pytest.approx(0.0, abs=0.05)  # -30k spot_perp vs +30k stat_arb
    assert by_coin["ETH"]["netted_offset_usd"] == pytest.approx(60_000.0, abs=0.05)
    assert sum(r["gross_notional_usd"] for r in snap["per_coin"]) == pytest.approx(snap["gross_order_notional_usd"], abs=0.05)

    # 2) Current-rebalance signed coin flow netting reduces estimated and actual rebalance costs in Autopilot!
    flow = pn.compute_rebalance_flow_netting(
        data_root,
        prev_alloc_usd={"spot_perp_paper": 20_000.0, "stat_arb_paper": 20_000.0},
        target_alloc_usd={"spot_perp_paper": 60_000.0, "stat_arb_paper": 60_000.0},
        est_fee_bps=5.0,
    )
    # spot_perp buys +$40k allocation => short -$24k ETH; stat_arb buys +$40k => long +$24k ETH -> $24k matched one-way!
    assert flow["matched_one_way_notional_usd"] >= 24_000.0 - 1.0
    assert flow["netted_notional_usd"] >= 48_000.0 - 1.0
    assert flow["netting_efficiency_pct"] > 0.0
    assert flow["estimated_fee_savings_usd"] > 0.0

    # End-to-end Autopilot rebalance applies genuine flow-netting cost reduction
    state_dir = data_root / "hl_autopilot"
    t0 = 1_796_000_000_000
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t0,
            "last_rebalance_ms": 0,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 20_000.0,
                "stat_arb_paper": 20_000.0,
                "tier0_lending_reserve": 210_000.0,
            },
            "actual_weights": {
                "spot_perp_paper": 0.08,
                "stat_arb_paper": 0.08,
                "tier0_lending_reserve": 0.84,
            },
            "last_sleeve_equities": {"spot_perp_paper": 100_000.0, "stat_arb_paper": 100_000.0},
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        rebalance_deadband_pct=5.0,
        rebalance_l1_deadband_pct=5.0,
        min_rebalance_interval_hours=24.0,
        max_rebalance_payback_days=0.0,
        target_weight_ewma_alpha=1.0,
        min_stat_arb_weight=0.18,
        stat_arb_pre_gate_cap_weight=0.20,
        rebalance_cost_bps=10.0,
        min_tick_spacing_min=0.0,
    )
    res = ap.run_autopilot_tick(
        data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t0 + 25 * 3_600_000, daily_closes=_flat_closes()
    )
    rt = res["state"]["risk_telemetry"]
    assert rt["rebalanced_this_tick"] is True
    assert rt["netting_efficiency_pct"] > 0.0
    assert rt["netted_notional_usd"] > 0.0
    assert rt["rebalance_flow_netting_fee_savings_usd"] > 0.0
    assert rt["est_rebalance_cost_usd"] < rt["est_rebalance_cost_before_netting_usd"]


# --------------------------------------------------------------------------- 7. Stat-Arb 4-6 Concurrent Pairs, Idle Sweep & Autopilot 20% Cap


def test_stat_arb_concurrent_pairs_cluster_caps_and_live_tier0_idle_sweep(tmp_path: Path) -> None:
    # Verify Stat-Arb config & CLI defaults
    cfg_default = sa.StatArbPaperConfig()
    assert cfg_default.max_slots == 6
    assert cfg_default.max_pairs_per_cluster == 2
    assert cfg_default.max_pairs_per_coin == 2
    assert cfg_default.idle_cash_lending_apr_pct is None
    assert ("DYDX", "ARB") in sa.DEFAULT_PAIRS
    assert ("TON", "SUI") in sa.DEFAULT_PAIRS
    assert ("AVAX", "DOT") in sa.DEFAULT_PAIRS
    assert ("HYPE", "SOL") not in sa.DEFAULT_PAIRS

    sa_sig = inspect.signature(sa_cli.main)
    assert sa_sig.parameters["max_slots"].default.default == 6
    assert sa_sig.parameters["max_pairs_per_cluster"].default.default == 2
    assert sa_sig.parameters["max_pairs_per_coin"].default.default == 2

    # Seed live Tier-0 benchmark APR (10.5%) in data_root so resolve_live_reserve_benchmark_apr picks it up automatically
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_stat_arb_paper"
    _seed_reserves(data_root, tier0_apr=10.5, hlp_apr=12.0)

    # Build 7 candidate pairs across uncorrelated clusters + 3 pairs in eth_l2 to verify max_pairs_per_cluster=2
    test_pairs = (
        ("DYDX", "ARB"),  # defi / eth_l2
        ("ARB", "OP"),  # eth_l2
        ("STRK", "OP"),  # eth_l2 (cluster 2nd)
        ("MNT", "ARB"),  # eth_l2 (should be capped by cluster/coin cap!)
        ("TON", "SUI"),  # alt_l1
        ("AVAX", "DOT"),  # alt_l1
        ("ETH", "BTC"),  # majors
        ("AAVE", "UNI"),  # defi
    )
    closes_map: dict[str, list[float]] = {}
    marks: dict[str, float] = {}
    funding: dict[str, float] = {}

    # Build independent stationary series per pair with clean non-overlapping anchors
    # Use shared cluster anchors where coins repeat (ARB, OP)
    rng = np.random.default_rng(42)
    n = 120
    arb_series = 1.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n)))
    closes_map["ARB"] = [float(x) for x in arb_series]
    for coin, s_idx, jump in (
        ("DYDX", 1, 0.06),
        ("OP", 2, -0.055),
        ("STRK", 3, 0.058),
        ("MNT", 4, -0.062),
    ):
        r_c = np.random.default_rng(100 + s_idx)
        sp = np.zeros(n, dtype=float)
        for i in range(1, n - 1):
            sp[i] = 0.78 * sp[i - 1] + r_c.normal(0.0, 0.005)
        sp[-1] = jump
        closes_map[coin] = [float(x) for x in arb_series * np.exp(sp)]

    for (ca, cb), seed_i in ((("TON", "SUI"), 201), (("AVAX", "DOT"), 202), (("ETH", "BTC"), 203), (("AAVE", "UNI"), 204)):
        sa_s, sb_s = _mean_reverting_pair(n=n, seed=seed_i, final_z_jump=0.065)
        closes_map[ca] = sa_s
        closes_map[cb] = sb_s

    for c, series in closes_map.items():
        marks[c] = series[-1]
        funding[c] = 0.0

    t0 = 1_796_000_000_000
    cfg = sa.StatArbPaperConfig(
        max_slots=6,
        max_pairs_per_cluster=2,
        max_pairs_per_coin=2,
        idle_cash_lending_apr_pct=None,  # auto-resolve live Tier-0 APR (10.5%)
        enable_breakout_divergence_filter=False,
        max_drift_divergence_ann_pct=0.0,
        enable_stationarity_filter=False,
        min_half_life_hours=0.0,
        max_half_life_hours=0.0,
    )
    r0 = sa.run_stat_arb_paper_tick(
        state_dir=state_dir,
        data_root=data_root,
        pairs=test_pairs,
        cfg=cfg,
        now_ms=t0,
        candle_closes=closes_map,
        live_marks=marks,
        funding_rates_h=funding,
    )
    st0 = r0["state"]
    positions = st0["positions"]
    assert 4 <= len(positions) <= 6
    # Verify per-cluster and per-coin caps held strictly
    cluster_counts: dict[str, int] = {}
    coin_counts: dict[str, int] = {}
    for p in positions.values():
        cl = p["cluster"]
        cluster_counts[cl] = cluster_counts.get(cl, 0) + 1
        coin_counts[p["coin_a"]] = coin_counts.get(p["coin_a"], 0) + 1
        coin_counts[p["coin_b"]] = coin_counts.get(p["coin_b"], 0) + 1
    assert max(cluster_counts.values()) <= 2
    assert max(coin_counts.values()) <= 2

    # Verify live Tier-0 APR resolution & emitted analytics JSON fields
    assert st0["reserve_apr_pct"] == pytest.approx(10.5, abs=0.1)
    assert st0["tier0_reserve_usd"] > 0.0
    assert st0["swept_treasury_usd"] == st0["tier0_reserve_usd"]
    assert st0["idle_cash_usd"] <= st0["equity_usd"] * 0.105
    assert st0["margin_locked_usd"] > 0.0
    assert st0["blended_portfolio_apr_pct"] > 0.0

    # Tick 2 (+24h): verify idempotent reserve yield accrual with NO double-counting in equity!
    t1 = t0 + 24 * 3_600_000
    r1 = sa.run_stat_arb_paper_tick(
        state_dir=state_dir,
        data_root=data_root,
        pairs=test_pairs,
        cfg=cfg,
        now_ms=t1,
        candle_closes=closes_map,
        live_marks=marks,
        funding_rates_h=funding,
    )
    st1 = r1["state"]
    expected_24h_yield = st0["tier0_reserve_usd"] * (10.5 / 100.0 / 8760.0) * 24.0
    assert st1["reserve_yield_usd"] == pytest.approx(expected_24h_yield, rel=0.02)
    assert st1["idle_cash_yield_usd"] == st1["reserve_yield_usd"]
    assert st1["tick_reserve_yield_usd"] == pytest.approx(expected_24h_yield, rel=0.02)
    reconciled_eq = (
        st1["starting_capital_usd"]
        + st1["cum_pair_pnl_usd"]
        + st1["cum_funding_usd"]
        - st1["cum_costs_usd"]
        + st1["reserve_yield_usd"]
    )
    assert st1["equity_usd"] == pytest.approx(reconciled_eq, abs=0.05)

    # Duplicate tick (+1min) must skip cleanly without double-accruing yield
    r_dup = sa.run_stat_arb_paper_tick(
        state_dir=state_dir,
        data_root=data_root,
        pairs=test_pairs,
        cfg=cfg,
        now_ms=t1 + 60_000,
        candle_closes=closes_map,
        live_marks=marks,
        funding_rates_h=funding,
    )
    assert r_dup["status"] == "duplicate_hour_skipped"
    assert r_dup["state"]["reserve_yield_usd"] == st1["reserve_yield_usd"]


def test_autopilot_scales_stat_arb_to_20pct_and_preserves_cta_and_metamodel_caps() -> None:
    sleeves = {
        "stat_arb_paper": {
            "active": True,
            "equity_usd": 100_406.77,
            "starting_capital_usd": 100_000.0,
            "deployed_frac": 0.076,  # low margin utilization, swept into Tier-0!
            "swept_share": 0.824,
            "reserve_apr_pct": 10.0,
            "positions_count": 4,
            "trailing_dd_pct": 0.09,
            "days_tracked": 5,
            "readiness_tier": "Sandbox",
            "readiness_cap_weight": 0.10,
            "returns": [0.0008] * 12,
        },
        "spot_perp_paper": {
            "active": True,
            "equity_usd": 100_100.0,
            "starting_capital_usd": 100_000.0,
            "deployed_frac": 0.45,
            "positions_count": 2,
            "trailing_dd_pct": 0.1,
            "readiness_tier": "Curated Core",
            "readiness_cap_weight": 0.35,
            "returns": [0.0002] * 12,
        },
        "cex_dex_paper": {
            "active": True,
            "equity_usd": 100_050.0,
            "starting_capital_usd": 100_000.0,
            "deployed_frac": 0.40,
            "positions_count": 2,
            "trailing_dd_pct": 0.1,
            "readiness_tier": "Curated Core",
            "readiness_cap_weight": 0.25,
            "returns": [0.0002] * 12,
        },
        "metamodel_paper": {
            "active": True,
            "equity_usd": 99_500.0,
            "starting_capital_usd": 100_000.0,
            "deployed_frac": 0.50,
            "positions_count": 1,
            "trailing_dd_pct": 0.5,
            "readiness_tier": "Observation",
            "readiness_cap_weight": 0.0,
            "returns": [-0.001, 0.0001] * 6,
        },
        "tier0_lending_reserve": {"active": True, "apr_pct": 10.0},
        "hlp_savings_reserve": {"active": True, "apr_pct": 12.0},
    }

    # Production CLI settings from run_hl_autopilot_tick.py
    cfg = ap.AutopilotConfig(
        target_reserve_weight=0.19,
        target_hlp_reserve_weight=0.18,
        max_hlp_reserve_weight=0.20,
        unhedged_hlp_reserve_cap=0.15,
        max_tier0_reserve_weight=0.60,
        max_yield_stack_weight=0.0,
        min_stat_arb_weight=0.18,
        stat_arb_pre_gate_cap_weight=0.20,
        stat_arb_post_gate_target_weight=0.22,
        stat_arb_post_gate_cap_weight=0.25,
        enable_idle_sleeve_hlp_sweep=True,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
        idle_sleeve_sweep_fraction=0.95,
        idle_sleeve_max_deployed_frac=1.0,
        max_idle_reserve_weight=0.80,
        enforce_readiness_caps=True,
        enable_go_live_gate_scaling=True,
        min_risk_parity_days=30.0,
    )
    w = ap.compute_autopilot_target_weights(sleeves, cta_active=True, cfg=cfg)
    assert 0.18 <= w["stat_arb_paper"] <= 0.22 + 1e-6
    assert w["hlp_savings_reserve"] <= 0.20 + 1e-6
    assert w["crisis_cta"] <= 0.05 + 1e-6
    assert w["metamodel_paper"] == 0.0
    assert math.isclose(sum(w.values()), 1.0, abs_tol=1e-4)


# --------------------------------------------------------------------------- 8. Adversarial Review Regressions (M2, M3, M1, L3)


def test_m2_single_step_unwind_fallback_renorm_preserves_hlp_96h_lockup() -> None:
    """[M2] Fallback renormalization & rounding adjustment MUST NEVER shrink locked HLP below actual_weights."""
    # Force fallback renormalization: tier0=0.0, no sleeve increasing above actual, partial unwind retains 0.30 of hip3
    # -> tot > 1.0 with zero upward delta to trim -> hits fallback renormalization!
    target = {
        "hlp_savings_reserve": 0.20,
        "hip3_paper": 0.10,
        "spot_perp_paper": 0.35,
        "stat_arb_paper": 0.35,
        "tier0_lending_reserve": 0.0,
    }
    actual = {
        "hlp_savings_reserve": 0.20,
        "hip3_paper": 0.40,  # unwinding 0.40 -> 0.10 capped at 50% => retains 0.25 (+0.15 excess over target!)
        "spot_perp_paper": 0.40,  # already >= target (no upward delta)
        "stat_arb_paper": 0.40,  # already >= target (no upward delta)
        "tier0_lending_reserve": 0.0,
    }
    eff, _ = ap._apply_single_step_unwind_cap(
        target,
        actual,
        max_single_step_unwind_frac=0.50,
        dust_unwind_full_threshold_weight=0.05,
        hlp_lockup_active=True,
    )
    assert eff["hlp_savings_reserve"] >= actual["hlp_savings_reserve"] - 1e-9
    assert math.isclose(sum(eff.values()), 1.0, abs_tol=1e-4)

    # Also test negative rounding residual (diff < 0) with tier0 == 0.0 and locked HLP as largest weight:
    # rounding diff MUST NOT be deducted from locked hlp_savings_reserve!
    eff_round, _ = ap._apply_single_step_unwind_cap(
        {
            "hlp_savings_reserve": 0.5000,
            "spot_perp_paper": 0.1667,
            "stat_arb_paper": 0.1667,
            "cex_dex_paper": 0.1667,  # sum = 1.0001 -> diff = -0.0001
            "tier0_lending_reserve": 0.0,
        },
        {
            "hlp_savings_reserve": 0.5000,
            "spot_perp_paper": 0.20,
            "stat_arb_paper": 0.15,
            "cex_dex_paper": 0.15,
            "tier0_lending_reserve": 0.0,
        },
        max_single_step_unwind_frac=1.0,
        hlp_lockup_active=True,
    )
    assert eff_round["hlp_savings_reserve"] >= 0.5000 - 1e-9
    assert math.isclose(sum(eff_round.values()), 1.0, abs_tol=1e-4)


def test_m3_spot_perp_reverse_carry_uses_positive_perp_sign_in_netting(tmp_path: Path) -> None:
    """[M3] Spot+Perp reverse carry (Short Spot / Long Perp) MUST register +ntl perp exposure in netting."""
    data_root = tmp_path / "paper"
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "positions": {
                "ETH": {"coin": "ETH", "direction": "reverse", "perp_notional_usd": 40_000.0},
                "SOL": {"coin": "SOL", "direction": "forward", "perp_notional_usd": 30_000.0},
            },
        },
    )

    net_per_usd, _ = pn.extract_sleeve_exposures_per_usd(data_root)
    assert net_per_usd["spot_perp_paper"]["ETH"] == pytest.approx(0.40, abs=1e-6)  # LONG perp (+0.40)
    assert net_per_usd["spot_perp_paper"]["SOL"] == pytest.approx(-0.30, abs=1e-6)  # SHORT perp (-0.30)

    # Reverse carry ETH (+20k) offsets CTA short ETH (-20k), while forward carry SOL (-15k) offsets CTA long SOL (+15k)
    snap = pn.build_autopilot_netting_snapshot(
        data_root,
        {
            "sleeve_allocations_usd": {"spot_perp_paper": 50_000.0, "crisis_cta": 50_000.0},
            "cta_state": {"weights": {"ETH": -0.40, "SOL": 0.30}},
        },
        est_fee_bps=5.0,
    )
    by_coin = {r["coin"]: r for r in snap["per_coin"]}
    assert by_coin["ETH"]["net_notional_usd"] == pytest.approx(0.0, abs=0.05)
    assert by_coin["ETH"]["netted_offset_usd"] == pytest.approx(40_000.0, abs=0.05)
    assert by_coin["SOL"]["net_notional_usd"] == pytest.approx(0.0, abs=0.05)
    assert by_coin["SOL"]["netted_offset_usd"] == pytest.approx(30_000.0, abs=0.05)
    assert snap["netting_efficiency_pct"] == pytest.approx(100.0, abs=0.05)

    # Verify same-direction CTA LONG ETH (+20k) + reverse carry ETH (+20k) does NOT falsely net!
    snap_same = pn.build_autopilot_netting_snapshot(
        data_root,
        {
            "sleeve_allocations_usd": {"spot_perp_paper": 50_000.0, "crisis_cta": 50_000.0},
            "cta_state": {"weights": {"ETH": 0.40}},
        },
        est_fee_bps=5.0,
    )
    by_coin_same = {r["coin"]: r for r in snap_same["per_coin"]}
    assert by_coin_same["ETH"]["net_notional_usd"] == pytest.approx(40_000.0, abs=0.05)
    assert by_coin_same["ETH"]["netted_offset_usd"] == pytest.approx(0.0, abs=0.05)


def test_m1_defensive_venue_breakdown_clamps_legacy_gross_or_negative_debt(tmp_path: Path) -> None:
    """[M1 defensive] Legacy gross/negative debt in spot_perp venue_breakdown_usd never over-allocates venue USD."""
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _seed_reserves(data_root, tier0_apr=8.0, hlp_apr=12.0)
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "free_cash_usd": 0.0,
            "hlp_reserve_usd": 0.0,
            "positions": {"ETH": {"direction": "reverse", "notional_usd": 80_000.0}},
            "risk_telemetry": {
                "gross_leverage": 1.6,
                "hlp_apr_pct": 12.0,
                "venue_breakdown_usd": {
                    "HyperCore Perp": 120_000.0,
                    "Borrowed Spot Debt": -20_000.0,
                },
            },
        },
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=ap.AutopilotConfig(min_tick_spacing_min=0.0),
        now_ms=1_796_000_000_000,
        daily_closes=_flat_closes(),
    )
    st = res["state"]
    vb = st["risk_telemetry"]["venue_breakdown_usd"]
    assert all(v >= 0.0 for v in vb.values())
    assert sum(vb.values()) <= st["gross_equity_usd"] + 0.05


def test_l3_clock_skew_hlp_remaining_hours_and_carry_sleeves_swept_share(tmp_path: Path) -> None:
    """[L3] Clock-skewed HLP lockup reports full lockup hours, and all carry sleeves expose swept_share/reserve_apr_pct."""
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _seed_reserves(data_root, tier0_apr=9.0, hlp_apr=12.0)

    # Seed ALL carry/paper sleeves with swept Tier-0 treasury cash
    for folder, extra in (
        ("hl_cex_dex_paper", {"swept_treasury_usd": 75_000.0, "treasury_lending_apr_pct": 9.2}),
        ("hl_cross_dex_paper", {"swept_treasury_usd": 40_000.0, "reserve_apr_pct": 8.8}),
        ("hl_hip3_paper", {"pooled_treasury_usd": 35_000.0, "treasury_lending_apr_pct": 9.1}),
        ("hl_boros_paper", {"tier0_reserve_usd": 60_000.0, "reserve_apr_pct": 9.4}),
        ("hl_micro_alpha_paper", {"swept_to_treasury_usd": 80_000.0, "idle_cash_lending_apr_pct": 9.3}),
        ("hl_stat_arb_paper", {"swept_treasury_usd": 82_000.0, "reserve_apr_pct": 9.5}),
    ):
        _write_json(
            data_root / folder / "state.json",
            {
                "equity_usd": 100_000.0,
                "starting_capital_usd": 100_000.0,
                "positions": {},
                **extra,
            },
        )

    sleeves = ap.collect_desk_sleeve_metrics(data_root)
    for sname, exp_share, exp_apr in (
        ("cex_dex_paper", 0.75, 9.2),
        ("cross_dex_paper", 0.40, 8.8),
        ("hip3_paper", 0.35, 9.1),
        ("boros_paper", 0.60, 9.4),
        ("micro_alpha_paper", 0.80, 9.3),
        ("stat_arb_paper", 0.82, 9.5),
    ):
        assert sleeves[sname]["swept_share"] == pytest.approx(exp_share, abs=1e-4)
        assert sleeves[sname]["reserve_apr_pct"] == pytest.approx(exp_apr, abs=1e-4)

    # Clock skew: hlp_last_deposit_ts_ms slightly ahead of ts_ms -> lockup active AND remaining hours == 96.0 (not 0.0!)
    t0 = 1_796_000_000_000
    t1 = t0 + 3_600_000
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
            "hlp_last_deposit_ts_ms": t1 + 600_000,  # 10 min in the future (clock skew)
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 210_000.0,
                "hlp_savings_reserve": 40_000.0,
            },
            "actual_weights": {
                "tier0_lending_reserve": 0.84,
                "hlp_savings_reserve": 0.16,
            },
            "cta_state": {},
        },
    )
    res = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=ap.AutopilotConfig(
            max_hlp_reserve_weight=0.20,
            hlp_lockup_hours=96.0,
            rebalance_deadband_pct=99.0,
            rebalance_l1_deadband_pct=99.0,
            min_tick_spacing_min=0.0,
        ),
        now_ms=t1,
        daily_closes=_flat_closes(),
    )
    rt = res["state"]["risk_telemetry"]
    assert rt["hlp_lockup_active"] is True
    assert rt["hlp_lockup_remaining_hours"] == pytest.approx(96.0, abs=1e-6)


def test_codex_p2_hlp_lockup_restarts_on_every_actual_deposit_and_subthreshold_dust_goes_tier0(
    tmp_path: Path,
) -> None:
    """Codex P2 #3: sub-threshold dust (<0.5% NAV) routes to Tier-0; any actual HLP deposit restarts 96h lockup."""
    data_root = tmp_path / "paper"
    _seed_reserves(data_root, tier0_apr=10.0, hlp_apr=12.0)
    state_dir = data_root / "hl_autopilot"
    t0 = 1_796_000_000_000
    t_dust = t0 + 200 * 3_600_000  # well past any prior lockup

    # Case 1: tiny 0.3% dust ($750 < 0.5% threshold) -> must route to Tier-0, NOT silently deposit unlocked HLP
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "last_tick_ms": t_dust - 4 * 3_600_000,
            "last_rebalance_ms": t_dust - 2 * 3_600_000,
            "last_rebalance_ts_ms": t_dust - 2 * 3_600_000,
            "hlp_last_deposit_ts_ms": 0,
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 209_250.0,
                "hlp_savings_reserve": 40_000.0,
                "hyperevm_yield_stack": 750.0,  # 0.3% NAV dust
            },
            "actual_weights": {
                "tier0_lending_reserve": 0.837,
                "hlp_savings_reserve": 0.16,
                "hyperevm_yield_stack": 0.003,
            },
            "cta_state": {},
        },
    )
    res_dust = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=ap.AutopilotConfig(
            max_hlp_reserve_weight=0.20,
            max_yield_stack_weight=0.0,
            hlp_lockup_hours=96.0,
            hlp_deposit_min_delta_weight=0.005,
            min_rebalance_interval_hours=24.0,
            min_tick_spacing_min=0.0,
        ),
        now_ms=t_dust,
        daily_closes=_flat_closes(),
    )
    st_dust = res_dust["state"]
    assert st_dust["sleeve_allocations_usd"]["hyperevm_yield_stack"] == pytest.approx(0.0, abs=1e-2)
    # Proceeds routed to Tier-0 (not HLP), so HLP lockup stays 0
    assert st_dust["sleeve_allocations_usd"]["hlp_savings_reserve"] == pytest.approx(40_000.0, abs=10.0)
    assert int(st_dust["hlp_last_deposit_ts_ms"]) == 0

    # Case 2: normal rebalance adding even 0.2% ($500) to HLP MUST unconditionally restart hlp_last_deposit_ts_ms
    t_rebal = t_dust + 48 * 3_600_000
    state_dir2 = tmp_path / "paper2" / "hl_autopilot"
    _seed_reserves(tmp_path / "paper2", tier0_apr=10.0, hlp_apr=12.0, hlp_hedged=True)
    _write_json(
        state_dir2 / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "last_tick_ms": t_rebal - 4 * 3_600_000,
            "last_rebalance_ms": t_rebal - 48 * 3_600_000,
            "last_rebalance_ts_ms": t_rebal - 48 * 3_600_000,
            "hlp_last_deposit_ts_ms": 0,
            "sleeve_allocations_usd": {
                "spot_perp_paper": 100_000.0,
                "tier0_lending_reserve": 100_500.0,
                "hlp_savings_reserve": 49_500.0,  # 19.8% -> rebalance to 20.0% (+0.2% < 0.5% threshold!)
            },
            "actual_weights": {
                "spot_perp_paper": 0.40,
                "tier0_lending_reserve": 0.402,
                "hlp_savings_reserve": 0.198,
            },
            "cta_state": {},
        },
    )
    res_reb = ap.run_autopilot_tick(
        data_root=tmp_path / "paper2",
        state_dir=state_dir2,
        cfg=ap.AutopilotConfig(
            target_reserve_weight=0.40,
            min_tier0_reserve_weight=0.10,
            target_hlp_reserve_weight=0.20,
            max_hlp_reserve_weight=0.20,
            unhedged_hlp_reserve_cap=0.20,
            max_yield_stack_weight=0.0,
            hlp_lockup_hours=96.0,
            hlp_deposit_min_delta_weight=0.005,
            min_rebalance_interval_hours=24.0,
            rebalance_deadband_pct=0.05,
            rebalance_l1_deadband_pct=0.05,
            target_weight_ewma_alpha=1.0,
            max_rebalance_payback_days=365.0,
            min_tick_spacing_min=0.0,
        ),
        now_ms=t_rebal,
        daily_closes=_flat_closes(),
    )
    assert res_reb["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    assert res_reb["state"]["sleeve_allocations_usd"]["hlp_savings_reserve"] > 49_600.0
    assert int(res_reb["state"]["hlp_last_deposit_ts_ms"]) == t_rebal
    assert res_reb["state"]["risk_telemetry"]["hlp_lockup_active"] is True


def test_codex_p2_micro_alpha_settlement_hedge_leg_included_in_portfolio_netting(tmp_path: Path) -> None:
    """Codex P2 #9: beta-hedged Micro-Alpha settlement positions must contribute opposite-signed hedge leg to netting."""
    data_root = tmp_path / "paper"
    # Micro-Alpha holds $2,000 SOL short hedged with $2,000 BTC long on $10,000 equity (-0.20 SOL, +0.20 BTC)
    # Plus an intra-sleeve $500 BTC short in active positions -> net BTC = +0.15, intra-sleeve offset = 0.10 ($1,000 gross offset)
    _write_json(
        data_root / "hl_micro_alpha_paper" / "state.json",
        {
            "equity_usd": 10_000.0,
            "positions": {
                "BTC": {"coin": "BTC", "side": "short", "notional_usd": 500.0, "status": "open"},
            },
            "settlement_positions": {
                "SOL": {
                    "coin": "SOL",
                    "side": "short",
                    "notional_usd": 2_000.0,
                    "beta_hedged": True,
                    "hedge_coin": "BTC",
                    "hedge_notional_usd": 2_000.0,
                },
                "DOGE": {
                    "coin": "DOGE",
                    "side": "long",
                    "notional_usd": 1_000.0,
                    "beta_hedged": False,
                    "hedge_coin": "BTC",
                    "hedge_notional_usd": 1_000.0,  # ignored when beta_hedged is False
                },
            },
        },
    )
    # Opposing $2,000 BTC short in Spot+Perp (on $10,000 equity -> -0.20 BTC)
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 10_000.0,
            "positions": {
                "BTC": {"coin": "BTC", "direction": "forward", "perp_notional_usd": 2_000.0},
            },
        },
    )

    net_per_usd, intra_per_usd = pn.extract_sleeve_exposures_per_usd(data_root)
    assert net_per_usd["micro_alpha_paper"]["SOL"] == pytest.approx(-0.20, abs=1e-6)
    assert net_per_usd["micro_alpha_paper"]["DOGE"] == pytest.approx(0.10, abs=1e-6)
    assert net_per_usd["micro_alpha_paper"]["BTC"] == pytest.approx(0.15, abs=1e-6)
    assert intra_per_usd["micro_alpha_paper"]["BTC"] == pytest.approx(0.10, abs=1e-6)

    # Cross-sleeve netting snapshot: Micro-Alpha net +$1,500 BTC offsets Spot+Perp -$2,000 BTC
    snap = pn.build_autopilot_netting_snapshot(
        data_root,
        {"sleeve_allocations_usd": {"micro_alpha_paper": 10_000.0, "spot_perp_paper": 10_000.0}},
        est_fee_bps=5.0,
    )
    by_coin = {r["coin"]: r for r in snap["per_coin"]}
    assert by_coin["BTC"]["net_notional_usd"] == pytest.approx(-500.0, abs=0.05)
    # Gross BTC = $2,000 (MA hedge) + $500 (MA pos) + $2,000 (SP) = $4,500; net = -$500 -> netted = $4,000
    assert by_coin["BTC"]["netted_offset_usd"] == pytest.approx(4_000.0, abs=0.05)

    # Rebalance flow netting: scaling both sleeves up by +$10k adds +$1,500 BTC (MA) vs -$2,000 BTC (SP) -> $3,000 flow offset
    flow = pn.compute_rebalance_flow_netting(
        data_root,
        prev_alloc_usd={"micro_alpha_paper": 0.0, "spot_perp_paper": 0.0},
        target_alloc_usd={"micro_alpha_paper": 10_000.0, "spot_perp_paper": 10_000.0},
        est_fee_bps=5.0,
    )
    assert flow["netted_offset_usd"] == pytest.approx(3_000.0, abs=0.05)
    assert flow["matched_one_way_notional_usd"] == pytest.approx(1_500.0, abs=0.05)
    assert flow["estimated_fee_savings_usd"] == pytest.approx(1_500.0 * 5.0 / 1e4, abs=1e-4)


def test_codex_p2_autopilot_netting_discount_normalized_to_cost_basis(tmp_path: Path) -> None:
    """Codex P2: partial netting on multi-leg sleeves must NOT wipe out fees on residual unnetted orders."""
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    _seed_reserves(data_root, tier0_apr=8.0, hlp_apr=8.0)

    # Fully deployed CEXxDEX BTC-short (-$1/alloc) + Stat-Arb BTC-long/ETH-short (+$1 BTC, -$1 ETH per $1 alloc).
    # Scaling both sleeves up by +$1,000 produces $3,000 gross HyperCore flow ($2,000 BTC netted, $1,000 ETH residual).
    # Naive allocation-based cost at 5 bps is 0.5*($1k+$1k)*5bps = $0.50; raw exposure savings is $0.50,
    # so unnormalized subtraction would yield $0.00 cost and bypass the payback gate!
    _write_json(
        data_root / "hl_cex_dex_paper" / "state.json",
        {
            "equity_usd": 10_000.0,
            "starting_capital_usd": 10_000.0,
            "free_cash_usd": 0.0,
            "margin_locked_usd": 10_000.0,
            "blended_portfolio_apr_pct": 10.0,
            "positions": {"BTC": {"coin": "BTC", "direction": "short_hl", "hl_notional_usd": 10_000.0}},
        },
    )
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 10_000.0,
            "starting_capital_usd": 10_000.0,
            "free_cash_usd": 0.0,
            "margin_locked_usd": 10_000.0,
            "blended_portfolio_apr_pct": 10.0,
            "positions": {
                "BTC/ETH": {
                    "coin_a": "BTC",
                    "coin_b": "ETH",
                    "sign_a": 1.0,
                    "notional_a_usd": 10_000.0,
                    "notional_b_usd": 10_000.0,
                }
            },
        },
    )
    t0 = 1_796_000_000_000
    t1 = t0 + 48 * 3_600_000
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
            "last_rebalance_ts_ms": t0,
            "sleeve_allocations_usd": {
                "cex_dex_paper": 0.0,
                "stat_arb_paper": 0.0,
                "tier0_lending_reserve": 100_000.0,
            },
            "actual_weights": {
                "cex_dex_paper": 0.0,
                "stat_arb_paper": 0.0,
                "tier0_lending_reserve": 1.0,
            },
            "cta_state": {},
        },
    )

    # With strict payback hurdle (max 0.01 days) and modest carry uplift, residual fee (> $0) MUST trigger payback_hurdle_failed
    res_blocked = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=ap.AutopilotConfig(
            rebalance_cost_bps=5.0,
            rebalance_deadband_pct=0.5,
            rebalance_l1_deadband_pct=0.5,
            max_rebalance_payback_days=0.01,
            min_rebalance_gain_to_cost_ratio=100.0,
            min_rebalance_interval_hours=24.0,
            target_weight_ewma_alpha=1.0,
            min_tick_spacing_min=0.0,
            max_hlp_reserve_weight=0.0,
            max_yield_stack_weight=0.0,
            target_reserve_weight=0.80,
            min_tier0_reserve_weight=0.80,
        ),
        now_ms=t1,
        daily_closes=_flat_closes(),
    )
    assert res_blocked["state"]["risk_telemetry"]["rebalanced_this_tick"] is False
    assert res_blocked["state"]["risk_telemetry"]["rebalance_skip_reason"] == "payback_hurdle_failed"

    # When payback check allows execution, actual rebalance cost MUST remain strictly positive (residual ETH trade is not free!)
    res_exec = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=ap.AutopilotConfig(
            rebalance_cost_bps=5.0,
            rebalance_deadband_pct=0.5,
            rebalance_l1_deadband_pct=0.5,
            max_rebalance_payback_days=0.0,
            min_rebalance_gain_to_cost_ratio=0.0,
            min_rebalance_interval_hours=24.0,
            target_weight_ewma_alpha=1.0,
            min_tick_spacing_min=0.0,
            max_hlp_reserve_weight=0.0,
            max_yield_stack_weight=0.0,
            target_reserve_weight=0.80,
            min_tier0_reserve_weight=0.80,
        ),
        now_ms=t1 + 3_600_000,
        daily_closes=_flat_closes(),
    )
    assert res_exec["state"]["risk_telemetry"]["rebalanced_this_tick"] is True
    reb_df = pd.read_parquet(state_dir / "rebalances.parquet")
    reb_cost = float(reb_df.iloc[-1]["cost_usd"])
    reb_sav = float(reb_df.iloc[-1]["netting_fee_savings_usd"])
    assert reb_cost > 0.0
    assert reb_sav > 0.0
    assert reb_cost >= 0.30 * (reb_cost + reb_sav)


