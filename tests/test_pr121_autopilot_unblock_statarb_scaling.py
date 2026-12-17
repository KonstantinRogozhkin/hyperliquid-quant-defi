"""Regression tests for PR #121: Autopilot capital-deployment unblock, Tier-0 perf-fee hurdle, and Stat-Arb scaling."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from hl_quant import hl_autopilot as ap
from hl_quant.autopilot.portfolios.spec import primary_policy
from hl_quant import hl_stat_arb_paper as sa
from hl_quant.scheduler import build_job_specs
from scripts.analytics import run_hl_autopilot_tick as ap_cli
from scripts.analytics import run_hl_stat_arb_paper_tick as sa_cli


def _write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _seed_autopilot_env(data_root: Path, *, tier0_apr: float = 6.0, hlp_apr: float = 12.0) -> None:
    _write_json(
        data_root / "hl_hyperevm_yield_stack" / "snapshot.json",
        {
            "inputs": {
                "hyperlend_usdc_apy_pct": tier0_apr,
                "hyperlend_usdc_tvl_usd": 5_000_000.0,
                "hlp_apr_pct": hlp_apr,
            },
            "strategies": [],
        },
    )
    _write_json(data_root / "hl_hlp_hedge" / "snapshot.json", {"hlp_net_directional_pct": 1.0})
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "free_cash_usd": 50_000.0,
            "hlp_reserve_usd": 0.0,
            "positions": {"ETH": {"notional_usd": 50_000.0, "est_net_apr_pct": 10.0}},
            "risk_telemetry": {"gross_leverage": 1.0, "hlp_apr_pct": hlp_apr},
        },
    )
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 101_000.0,
            "starting_capital_usd": 100_000.0,
            "margin_locked_usd": 60_000.0,
            "positions": {
                "ETH/BTC": {
                    "coin_a": "ETH",
                    "coin_b": "BTC",
                    "sign_a": 1.0,
                    "notional_a_usd": 30_000.0,
                    "notional_b_usd": 30_000.0,
                }
            },
        },
    )


def _oscillating_series(base: float, amp: float, n: int) -> list[float]:
    return [base * (1.0 + amp * float(np.sin(i * 0.7))) for i in range(n)]


# --------------------------------------------------------------------------- 1. Autopilot CLI & Scheduler flags


def test_scheduler_explicitly_passes_no_enforce_readiness_caps_and_new_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HL_AUTOPILOT_ENFORCE_READINESS_CAPS", raising=False)
    monkeypatch.delenv("HL_AP_PERF_FEE_HURDLE_TIER0", raising=False)
    jobs = {j.name: j for j in build_job_specs()}

    ap_cmd = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)
    assert "--enforce-readiness-caps" in ap_cmd
    assert "--no-enforce-readiness-caps" not in ap_cmd
    assert "--perf-fee-hurdle-tier0" in ap_cmd
    assert "--reserve-to-alpha-gain-horizon-days" in ap_cmd and "14.0" in ap_cmd
    assert "--unhedged-hlp-reserve-cap" in ap_cmd
    assert ap_cmd[ap_cmd.index("--unhedged-hlp-reserve-cap") + 1] == "0.05"

    monkeypatch.setenv("HL_AUTOPILOT_ENFORCE_READINESS_CAPS", "false")
    monkeypatch.setenv("HL_AP_PERF_FEE_HURDLE_TIER0", "false")
    ap_cmd_en = jobs["autopilot_allocator"].build_command(Path("/app"), tmp_path, False)
    assert "--no-enforce-readiness-caps" in ap_cmd_en
    assert "--enforce-readiness-caps" not in ap_cmd_en
    assert "--no-perf-fee-hurdle-tier0" in ap_cmd_en

    # Verify Typer actually parses --no-enforce-readiness-caps and --perf-fee-hurdle-tier0 into AutopilotConfig
    captured: dict[str, Any] = {}

    def fake_run(_client: Any, *, data_root: Path, state_dir: Path, cfg: ap.AutopilotConfig, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["risk_policy"] == primary_policy()
        captured["cfg"] = cfg
        return {"status": "duplicate_tick_skipped", "state": {"last_tick_ms": 1}}

    monkeypatch.setattr(ap, "run_autopilot_tick", fake_run)
    runner = CliRunner()
    res = runner.invoke(
        ap_cli.app,
        [
            "--data-root",
            str(tmp_path),
            "--no-enforce-readiness-caps",
            "--perf-fee-hurdle-tier0",
            "--reserve-to-alpha-gain-horizon-days",
            "14.0",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["cfg"].enforce_readiness_caps is False
    assert captured["cfg"].perf_fee_hurdle_tier0 is True
    assert captured["cfg"].reserve_to_alpha_gain_horizon_days == pytest.approx(14.0)


# --------------------------------------------------------------------------- 2. Autopilot reserve-to-alpha & payback


def test_reserve_to_alpha_allows_small_concurrent_alpha_trim_and_wider_payback_horizon(tmp_path: Path) -> None:
    import pandas as pd

    data_root = tmp_path / "paper"
    _seed_autopilot_env(data_root, tier0_apr=6.0, hlp_apr=14.0)
    t0 = 1_796_200_000_000
    # Give Spot+Perp modest APR (so target trims from 7.5% -> ~3%) and Stat-Arb healthy positive ticks (~28% APR)
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "free_cash_usd": 85_000.0,
            "hlp_reserve_usd": 0.0,
            "positions": {"ETH": {"notional_usd": 15_000.0, "est_net_apr_pct": 8.0}},
            "risk_telemetry": {"gross_leverage": 0.15, "hlp_apr_pct": 14.0},
        },
    )
    sa_ticks = [
        {"tick_ms": t0 - (14 - i) * 12 * 3_600_000, "equity_usd": 100_000.0 * (1.0 + 0.0005 * i)}
        for i in range(15)
    ]
    pd.DataFrame(sa_ticks).to_parquet(data_root / "hl_stat_arb_paper" / "ticks.parquet", index=False)

    # Prod-like state: 62% Tier-0 (well above 30% max_tier0_reserve_weight), 7.5% Spot+Perp (small trim),
    # 16% Stat-Arb, 14.5% HLP
    state_dir = data_root / "hl_autopilot_prod_like"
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
            "rebalances_count": 1,
            "sleeve_allocations_usd": {
                "tier0_lending_reserve": 155_000.0,  # 62.0%
                "stat_arb_paper": 40_000.0,          # 16.0%
                "hlp_savings_reserve": 36_250.0,     # 14.5%
                "spot_perp_paper": 18_750.0,         # 7.5% -> will trim slightly
            },
            "actual_weights": {
                "tier0_lending_reserve": 0.62,
                "stat_arb_paper": 0.16,
                "hlp_savings_reserve": 0.145,
                "spot_perp_paper": 0.075,
            },
            "target_weights": {
                "tier0_lending_reserve": 0.62,
                "stat_arb_paper": 0.16,
                "hlp_savings_reserve": 0.145,
                "spot_perp_paper": 0.075,
            },
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        min_rebalance_interval_hours=24.0,
        reserve_to_alpha_cooldown_hours=4.0,
        reserve_to_alpha_deadband_pct=3.0,
        rebalance_deadband_pct=8.0,
        rebalance_l1_deadband_pct=10.0,
        min_stat_arb_weight=0.34,
        stat_arb_pre_gate_cap_weight=0.38,
        target_hlp_reserve_weight=0.35,
        max_hlp_reserve_weight=0.40,
        max_tier0_reserve_weight=0.30,
        carry_tilt_strength=1.0,
        enable_idle_sleeve_lending_sweep=True,
        sweep_all_idle_cash=True,
        target_weight_ewma_alpha=1.0,
        rebalance_gain_horizon_days=7.0,
        reserve_to_alpha_gain_horizon_days=14.0,
        max_rebalance_payback_days=2.8,
        min_rebalance_gain_to_cost_ratio=3.0,
        min_tick_spacing_min=0.0,
    )
    # At +5h (> 4h reserve->alpha cooldown, < 24h normal cooldown): must rebalance despite small spot_perp trim!
    r1 = ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 5 * 3_600_000,
        daily_closes=_flat_closes(),
    )
    rt = r1["state"]["risk_telemetry"]
    assert rt["rebalanced_this_tick"] is True
    assert r1["state"]["actual_weights"]["tier0_lending_reserve"] < 0.35
    assert r1["state"]["actual_weights"]["stat_arb_paper"] >= 0.30


# --------------------------------------------------------------------------- 3. Autopilot Tier-0 hurdle perf fee


def test_perf_fee_hurdle_tier0_charges_only_on_alpha_above_tier0_with_clean_reconciliation(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    _seed_autopilot_env(data_root, tier0_apr=10.0, hlp_apr=10.0)
    t0 = 1_796_000_000_000
    state_dir = data_root / "hl_autopilot_hurdle"

    cfg = ap.AutopilotConfig(
        perf_fee_pct=10.0,
        perf_fee_hurdle_tier0=True,
        mgmt_fee_annual_pct=0.0,
        rebalance_cost_bps=0.0,
        charge_mgmt_fee_on_passive_reserves=False,
        min_tier0_reserve_weight=0.10,
        max_tier0_reserve_weight=1.0,
        target_hlp_reserve_weight=0.0,
        max_hlp_reserve_weight=0.0,
        min_stat_arb_weight=0.30,
        stat_arb_pre_gate_cap_weight=0.40,
        min_rebalance_interval_hours=72.0,
        min_tick_spacing_min=0.0,
    )
    # Initial tick
    ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t0, daily_closes=_flat_closes())

    # Tick +24h: Stat-Arb & Spot+Perp flat (0% return), Tier-0 earns 10% APR on its weight -> blended < 10% Tier-0 hurdle!
    t1 = t0 + 24 * 3_600_000
    r1 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t1, daily_closes=_flat_closes())
    st1 = r1["state"]
    assert st1["gross_equity_usd"] > 250_000.0
    assert st1["hwm_hurdle_share_price"] > 1.0
    assert st1["accrued_perf_fee_usd"] == 0.0
    assert abs(st1["cum_fee_accrual_rounding_usd"]) < 0.05

    # Tick +48h: Stat-Arb rallies +3% -> portfolio strongly beats 10% Tier-0 hurdle!
    sa_st = json.loads((data_root / "hl_stat_arb_paper" / "state.json").read_text(encoding="utf-8"))
    sa_st["equity_usd"] = round(sa_st["equity_usd"] * 1.03, 2)
    _write_json(data_root / "hl_stat_arb_paper" / "state.json", sa_st)

    t2 = t1 + 24 * 3_600_000
    r2 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t2, daily_closes=_flat_closes())
    st2 = r2["state"]
    assert st2["accrued_perf_fee_usd"] > 0.0
    # Must be strictly LESS than zero-hurdle 10% fee on (pre_perf - 250k)
    zero_hurdle_fee = (st2["pre_perf_net_equity_usd"] - 250_000.0) * 0.10
    assert st2["accrued_perf_fee_usd"] < zero_hurdle_fee
    assert abs(st2["cum_fee_accrual_rounding_usd"]) < 0.05


def test_autopilot_tier0_apr_falls_back_to_hyperevm_defi_snapshot(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    _write_json(
        data_root / "hl_hyperevm_defi" / "snapshot.json",
        {"best_stable_lending_apr_pct": 8.42},
    )
    sleeves = ap.collect_desk_sleeve_metrics(data_root, default_tier0_lending_apr_pct=5.0)
    assert sleeves["tier0_lending_reserve"]["apr_pct"] == pytest.approx(8.42, abs=1e-2)


# --------------------------------------------------------------------------- 4. Stat-Arb vol-normalized drift filter


def test_stat_arb_vol_normalized_drift_filter_admits_high_vol_and_blocks_structural_trend(tmp_path: Path) -> None:
    t0 = 1_796_300_000_000
    n = 400
    rng = np.random.default_rng(42)

    # Pair A/B: high vol oscillating spread (~12% net drift over 400h -> >260% annualized, fails legacy 35% flat cap,
    # but drift_z < 1.0 relative to high bar vol) with final negative z-score entry trigger.
    noise = rng.normal(0.0, 0.012, size=n - 1)
    # Build stationary-ish oscillating spread with modest cumulative drift (~8% over 400h = ~175% ann!)
    sp = np.zeros(n, dtype=float)
    for i in range(1, n - 1):
        sp[i] = 0.78 * sp[i - 1] + noise[i] + 0.00018
    sp[-1] = float(np.mean(sp[-60:-1]) - 2.6 * np.std(sp[-60:-1], ddof=1))
    px_b = [100.0] * n
    px_a = [float(100.0 * np.exp(v)) for v in sp]

    # Pair C/D: monotonic structural divergence (~15% drift with tiny noise -> drift_z >> 1.5)
    sp_bad = np.linspace(0.0, 0.16, n) + rng.normal(0.0, 0.0005, size=n)
    sp_bad[-1] = float(np.mean(sp_bad[-60:-1]) - 2.5 * np.std(sp_bad[-60:-1], ddof=1))
    px_c = [float(100.0 * np.exp(v)) for v in sp_bad]
    px_d = [100.0] * n

    closes = {"AAA": px_a, "BBB": px_b, "CCC": px_c, "DDD": px_d}
    marks = {"AAA": px_a[-1], "BBB": px_b[-1], "CCC": px_c[-1], "DDD": px_d[-1]}
    books = {
        c: ([(px * 0.9999, 100_000.0)], [(px * 1.0001, 100_000.0)])
        for c, px in marks.items()
    }

    # 1. Legacy flat 35% cap blocks AAA/BBB despite low drift_z
    cfg_flat = sa.StatArbPaperConfig(
        entry_z=2.0,
        stop_z=4.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.0,
        max_drift_divergence_ann_pct=35.0,
        enable_vol_normalized_drift_filter=False,
    )
    r_flat = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa_flat",
        cfg=cfg_flat,
        now_ms=t0,
        pairs=(("AAA", "BBB"), ("CCC", "DDD")),
        candle_closes=closes,
        live_marks=marks,
        l2_books=books,
    )
    assert "AAA/BBB" not in r_flat["state"]["positions"]
    assert "CCC/DDD" not in r_flat["state"]["positions"]

    # 2. Vol-normalized drift filter admits AAA/BBB (drift_z <= 1.5) and still blocks CCC/DDD (drift_z > 1.5)
    cfg_vn = sa.StatArbPaperConfig(
        entry_z=2.0,
        stop_z=4.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.0,
        max_drift_divergence_ann_pct=35.0,
        enable_vol_normalized_drift_filter=True,
        max_drift_divergence_z=1.5,
    )
    r_vn = sa.run_stat_arb_paper_tick(
        None,
        state_dir=tmp_path / "sa_vn",
        cfg=cfg_vn,
        now_ms=t0,
        pairs=(("AAA", "BBB"), ("CCC", "DDD")),
        candle_closes=closes,
        live_marks=marks,
        l2_books=books,
    )
    sigs = {s["pair"]: s for s in r_vn["signals"]}
    assert sigs["AAA/BBB"]["drift_divergence_z"] is not None
    assert sigs["AAA/BBB"]["drift_divergence_z"] <= 1.5
    assert sigs["CCC/DDD"]["drift_divergence_z"] > 1.5
    assert "AAA/BBB" in r_vn["state"]["positions"]
    assert "CCC/DDD" not in r_vn["state"]["positions"]


# --------------------------------------------------------------------------- 5. Stat-Arb MFE partial TP & dynamic trail


def test_stat_arb_z_retrace_requires_min_pnl_and_dynamic_trailing_stop_ratchets(tmp_path: Path) -> None:
    t0 = 1_796_400_000_000
    eth_hist = _oscillating_series(3000.0, 0.004, 58) + [3000.0 * 0.985, 3000.0 * 0.987]
    btc_hist = [90_000.0] * 60
    cfg = sa.StatArbPaperConfig(
        slot_notional_usd=10_000.0,
        entry_z=1.5,
        exit_z=0.10,
        stop_z=4.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.0,
        enable_vol_scaled_sizing=False,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
        enable_mfe_partial_tp=True,
        mfe_partial_tp_bps=75.0,
        mfe_partial_retrace_frac=0.50,
        mfe_partial_retrace_min_pnl_bps=25.0,
        mfe_breakeven_stop_bps=10.0,
        mfe_trailing_stop_vol_mult=0.50,
    )
    state_dir = tmp_path / "sa_dyn_trail"
    r0 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth_hist, "BTC": btc_hist},
        live_marks={"ETH": eth_hist[-1], "BTC": 90_000.0},
        l2_books={
            "ETH": ([(eth_hist[-1] * 0.9999, 50_000.0)], [(eth_hist[-1] * 1.0001, 50_000.0)]),
            "BTC": ([(90_000.0 * 0.9999, 50_000.0)], [(90_000.0 * 1.0001, 50_000.0)]),
        },
    )
    assert "ETH/BTC" in r0["state"]["positions"]

    # Tick +1h: rolling mean shifts so z retraces >50%, while ETH is only +0.10% (+10 bps gross, ~+7 bps net < 25 bps).
    # Must NOT fire premature z_retrace partial TP!
    t1 = t0 + 3_600_000
    eth_t1_px = eth_hist[-1] * 1.0010
    eth_shifted = [eth_hist[-1] * 1.005] * 59 + [eth_t1_px]
    r1 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth_shifted, "BTC": btc_hist},
        live_marks={"ETH": eth_t1_px, "BTC": 90_000.0},
        l2_books={
            "ETH": ([(eth_t1_px * 0.9999, 50_000.0)], [(eth_t1_px * 1.0001, 50_000.0)]),
            "BTC": ([(90_000.0 * 0.9999, 50_000.0)], [(90_000.0 * 1.0001, 50_000.0)]),
        },
    )
    assert [t for t in r1["trades_this_tick"] if t["action"] == "PARTIAL_CLOSE"] == []
    assert r1["state"]["positions"]["ETH/BTC"].get("partial_tp_taken", False) is False

    # Tick +2h: ETH surges +2.2% (+220 bps MFE) while z remains slightly negative -> partial TP fires AND
    # dynamic trailing stop ratchets strictly ABOVE 10 bps breakeven!
    t2 = t1 + 3_600_000
    eth_t2_px = eth_hist[-1] * 1.022
    eth_hi_hist = [eth_t2_px * 1.004] * 59 + [eth_t2_px]
    r2 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t2,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth_hi_hist, "BTC": btc_hist},
        live_marks={"ETH": eth_t2_px, "BTC": 90_000.0},
        l2_books={
            "ETH": ([(eth_t2_px * 0.9999, 50_000.0)], [(eth_t2_px * 1.0001, 50_000.0)]),
            "BTC": ([(90_000.0 * 0.9999, 50_000.0)], [(90_000.0 * 1.0001, 50_000.0)]),
        },
    )
    assert len([t for t in r2["trades_this_tick"] if t["action"] == "PARTIAL_CLOSE"]) == 1
    pos2 = r2["state"]["positions"]["ETH/BTC"]
    assert pos2["partial_tp_taken"] is True
    assert pos2["trailing_stop_bps"] > 50.0  # Ratcheted well above +10 bps static floor!


# --------------------------------------------------------------------------- 6. Stat-Arb 15m exit_only monitor


def test_stat_arb_exit_only_preserves_hourly_cadence_snapshot_and_no_idle_double_count(tmp_path: Path) -> None:
    jobs = {j.name: j for j in build_job_specs()}
    assert "stat_arb_exit_monitor" in jobs
    mon = jobs["stat_arb_exit_monitor"]
    assert mon.minutes == (14, 44, 59)
    assert mon.should_run_at(datetime(2026, 12, 4, 14, 14, tzinfo=timezone.utc))
    assert mon.should_run_at(datetime(2026, 12, 4, 14, 44, tzinfo=timezone.utc))
    assert mon.should_run_at(datetime(2026, 12, 4, 14, 59, tzinfo=timezone.utc))
    assert not mon.should_run_at(datetime(2026, 12, 4, 14, 29, tzinfo=timezone.utc))
    mon_cmd = mon.build_command(Path("/app"), tmp_path, False)
    assert "--exit-only" in mon_cmd

    # Full tick at 10:29 opens no positions (flat), writes snapshot.json with signals
    t0 = int(datetime(2026, 12, 4, 10, 29, tzinfo=timezone.utc).timestamp() * 1000)
    flat_a = [100.0] * 60
    flat_b = [100.0] * 60
    cfg = sa.StatArbPaperConfig(
        idle_cash_lending_apr_pct=10.0,
        enable_treasury_auto_sweep=True,
        entry_z=2.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.0,
    )
    state_dir = tmp_path / "sa_exit_mon"
    r0 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("AAA", "BBB"),),
        candle_closes={"AAA": flat_a, "BBB": flat_b},
        live_marks={"AAA": 100.0, "BBB": 100.0},
    )
    assert r0["status"] == "ok"
    snap0 = json.loads((state_dir / "snapshot.json").read_text(encoding="utf-8"))
    assert len(snap0["signals"]) == 1

    # Exit-only tick at 10:44 (15m later) with 0 open positions:
    # - Runs cleanly without HTTP client (zero network calls!)
    # - Does NOT open positions even if z-score would qualify
    # - Preserves last_tick_ms and snapshot.json signals
    t1 = t0 + 15 * 60_000
    r1 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        pairs=(("AAA", "BBB"),),
        exit_only=True,
    )
    assert r1["status"] == "ok"
    assert r1["exit_only"] is True
    assert r1["state"]["last_tick_ms"] == t0
    assert r1["state"]["last_risk_check_ms"] == t1
    snap1 = json.loads((state_dir / "snapshot.json").read_text(encoding="utf-8"))
    assert len(snap1["signals"]) == 1

    # Next hourly full tick at 11:29 (60m after t0):
    # - Runs (not skipped by exit_only!)
    # - Total idle yield across t0 -> t1 (15m) + t1 -> t2 (45m) equals exact 1.00h yield (NO double-counting!)
    t2 = t0 + 60 * 60_000
    r2 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t2,
        pairs=(("AAA", "BBB"),),
        candle_closes={"AAA": flat_a, "BBB": flat_b},
        live_marks={"AAA": 100.0, "BBB": 100.0},
    )
    assert r2["status"] == "ok"
    expected_1h_yield = r0["state"]["swept_treasury_usd"] * (0.10 / 8760.0)
    assert r2["state"]["cum_idle_yield_usd"] == pytest.approx(expected_1h_yield, rel=1e-3)


def test_stat_arb_cli_wires_new_scaling_and_exit_only_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def fake_tick(_client: Any, *, state_dir: Path, data_root: Path, cfg: sa.StatArbPaperConfig, exit_only: bool = False) -> dict[str, Any]:
        captured["cfg"] = cfg
        captured["exit_only"] = exit_only
        return {"status": "ok", "state": {"equity_usd": 100_000.0, "positions": {}}, "trades_this_tick": []}

    monkeypatch.setattr(sa, "run_stat_arb_paper_tick", fake_tick)
    runner = CliRunner()
    res = runner.invoke(
        sa_cli.app,
        [
            "--state-dir",
            str(tmp_path / "hl_stat_arb_paper"),
            "--per-leg-leverage",
            "3.0",
            "--max-vol-scale",
            "1.35",
            "--target-risk-usd",
            "600",
            "--enable-vol-normalized-drift-filter",
            "--max-drift-divergence-z",
            "1.5",
            "--mfe-trailing-stop-vol-mult",
            "0.50",
            "--exit-only",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["cfg"].per_leg_leverage == pytest.approx(3.0)
    assert captured["cfg"].max_vol_scale == pytest.approx(1.35)
    assert captured["cfg"].target_risk_usd == pytest.approx(600.0)
    assert captured["cfg"].enable_vol_normalized_drift_filter is True
    assert captured["cfg"].max_drift_divergence_z == pytest.approx(1.5)
    assert captured["cfg"].mfe_trailing_stop_vol_mult == pytest.approx(0.50)
    assert captured["exit_only"] is True


def test_stat_arb_exit_only_closes_stopped_open_pair_and_blocks_new_entries(tmp_path: Path) -> None:
    t0 = int(datetime(2026, 12, 4, 10, 29, tzinfo=timezone.utc).timestamp() * 1000)
    eth_hist = _oscillating_series(3000.0, 0.004, 58) + [3000.0 * 0.985, 3000.0 * 0.987]
    btc_hist = [90_000.0] * 60
    sol_hist = [150.0] * 60
    sui_hist = [2.0] * 60
    cfg = sa.StatArbPaperConfig(
        slot_notional_usd=10_000.0,
        entry_z=1.5,
        exit_z=0.10,
        stop_z=3.0,
        stop_cooldown_hours=24.0,
        max_loss_bps=150.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.0,
        enable_vol_scaled_sizing=False,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
    )
    state_dir = tmp_path / "sa_exit_open"
    r0 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"), ("SOL", "SUI")),
        candle_closes={"ETH": eth_hist, "BTC": btc_hist, "SOL": sol_hist, "SUI": sui_hist},
        live_marks={"ETH": eth_hist[-1], "BTC": 90_000.0, "SOL": 150.0, "SUI": 2.0},
        l2_books={
            "ETH": ([(eth_hist[-1] * 0.9999, 50_000.0)], [(eth_hist[-1] * 1.0001, 50_000.0)]),
            "BTC": ([(90_000.0 * 0.9999, 50_000.0)], [(90_000.0 * 1.0001, 50_000.0)]),
            "SOL": ([(149.99, 50_000.0)], [(150.01, 50_000.0)]),
            "SUI": ([(1.999, 50_000.0)], [(2.001, 50_000.0)]),
        },
    )
    assert "ETH/BTC" in r0["state"]["positions"]
    assert "SOL/SUI" not in r0["state"]["positions"]

    # 15m later: ETH drops -2.5% (breaches max_loss_bps=150), while SOL/SUI has a strong entry signal
    t1 = t0 + 15 * 60_000
    eth_crash = eth_hist[-1] * 0.975
    sol_entry_hist = _oscillating_series(150.0, 0.004, 58) + [150.0 * 0.985, 150.0 * 0.987]
    r1 = sa.run_stat_arb_paper_tick(
        None,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t1,
        pairs=(("ETH", "BTC"), ("SOL", "SUI")),
        candle_closes={"ETH": eth_hist[-59:] + [eth_crash], "BTC": btc_hist, "SOL": sol_entry_hist, "SUI": sui_hist},
        live_marks={"ETH": eth_crash, "BTC": 90_000.0, "SOL": sol_entry_hist[-1], "SUI": 2.0},
        l2_books={
            "ETH": ([(eth_crash * 0.9999, 50_000.0)], [(eth_crash * 1.0001, 50_000.0)]),
            "BTC": ([(90_000.0 * 0.9999, 50_000.0)], [(90_000.0 * 1.0001, 50_000.0)]),
            "SOL": ([(sol_entry_hist[-1] * 0.9999, 50_000.0)], [(sol_entry_hist[-1] * 1.0001, 50_000.0)]),
            "SUI": ([(1.999, 50_000.0)], [(2.001, 50_000.0)]),
        },
        exit_only=True,
    )
    assert r1["status"] == "ok"
    assert "ETH/BTC" not in r1["state"]["positions"]
    assert "SOL/SUI" not in r1["state"]["positions"]
    assert any(t["action"] == "CLOSE" and t["pair"] == "ETH/BTC" for t in r1["trades_this_tick"])
    assert r1["state"]["last_tick_ms"] == t0


def test_perf_fee_hurdle_tier0_crystallizes_across_quarter_boundary(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    _seed_autopilot_env(data_root, tier0_apr=8.0, hlp_apr=8.0)
    state_dir = data_root / "hl_autopilot_q_cryst"
    cfg = ap.AutopilotConfig(
        perf_fee_pct=10.0,
        perf_fee_hurdle_tier0=True,
        perf_fee_crystallization="quarter",
        mgmt_fee_annual_pct=0.0,
        rebalance_cost_bps=0.0,
        target_hlp_reserve_weight=0.0,
        max_hlp_reserve_weight=0.0,
        min_stat_arb_weight=0.35,
        stat_arb_pre_gate_cap_weight=0.40,
        min_rebalance_interval_hours=72.0,
        min_tick_spacing_min=0.0,
    )
    t_q4_a = int(datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t_q4_b = int(datetime(2026, 12, 31, 20, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t_q1_a = int(datetime(2027, 1, 1, 4, 0, tzinfo=timezone.utc).timestamp() * 1000)

    ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t_q4_a, daily_closes=_flat_closes())

    # Strong alpha gain in Q4
    sa_st = json.loads((data_root / "hl_stat_arb_paper" / "state.json").read_text(encoding="utf-8"))
    sa_st["equity_usd"] = round(sa_st["equity_usd"] * 1.04, 2)
    _write_json(data_root / "hl_stat_arb_paper" / "state.json", sa_st)
    r_q4 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t_q4_b, daily_closes=_flat_closes())
    accrued_q4 = r_q4["state"]["accrued_perf_fee_usd"]
    assert accrued_q4 > 0.0
    assert r_q4["state"]["cum_perf_fee_usd"] == 0.0

    # Cross into 2027-Q1 beating Tier-0 slightly: full accrued Q4 fee crystallizes cleanly and hurdle ratchets >= new HWM
    sa_st["equity_usd"] = round(sa_st["equity_usd"] * 1.001, 2)
    _write_json(data_root / "hl_stat_arb_paper" / "state.json", sa_st)
    r_q1 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t_q1_a, daily_closes=_flat_closes())
    st_q1 = r_q1["state"]
    assert st_q1["cum_perf_fee_usd"] == pytest.approx(accrued_q4, abs=0.05)
    assert st_q1["hwm_net_share_price"] > 1.0
    assert st_q1["hwm_hurdle_share_price"] >= st_q1["hwm_net_share_price"]
    assert st_q1["net_equity_usd"] == pytest.approx(st_q1["pre_perf_net_equity_usd"] - st_q1["accrued_perf_fee_usd"], abs=0.02)
    assert abs(st_q1["cum_fee_accrual_rounding_usd"]) < 0.25


def test_perf_fee_hurdle_tier0_advances_on_loss_clamped_boundary_crystallization(tmp_path: Path) -> None:
    data_root = tmp_path / "paper"
    _seed_autopilot_env(data_root, tier0_apr=10.0, hlp_apr=10.0)
    state_dir = data_root / "hl_autopilot_q_loss_clamp"
    cfg = ap.AutopilotConfig(
        perf_fee_pct=10.0,
        perf_fee_hurdle_tier0=True,
        perf_fee_crystallization="quarter",
        mgmt_fee_annual_pct=0.0,
        rebalance_cost_bps=0.0,
        target_hlp_reserve_weight=0.0,
        max_hlp_reserve_weight=0.0,
        min_stat_arb_weight=0.35,
        stat_arb_pre_gate_cap_weight=0.40,
        min_rebalance_interval_hours=72.0,
        min_tick_spacing_min=0.0,
    )
    t_q4_a = int(datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t_q4_b = int(datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t_q1_a = int(datetime(2027, 1, 2, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)  # 48h across boundary

    ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t_q4_a, daily_closes=_flat_closes())

    # Q4 gain -> accrues performance fee above hurdle
    sa_st = json.loads((data_root / "hl_stat_arb_paper" / "state.json").read_text(encoding="utf-8"))
    sa_st["equity_usd"] = round(sa_st["equity_usd"] * 1.05, 2)
    _write_json(data_root / "hl_stat_arb_paper" / "state.json", sa_st)
    r_q4 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t_q4_b, daily_closes=_flat_closes())
    accrued_q4 = r_q4["state"]["accrued_perf_fee_usd"]
    hurdle_q4 = r_q4["state"]["hwm_hurdle_share_price"]
    assert accrued_q4 > 0.0

    # Boundary tick has partial pullback: reduces excess above hurdle without eliminating it (cryst_clamped_by_loss=True).
    sa_st["equity_usd"] = round(sa_st["equity_usd"] * 0.985, 2)
    _write_json(data_root / "hl_stat_arb_paper" / "state.json", sa_st)
    r_q1 = ap.run_autopilot_tick(data_root=data_root, state_dir=state_dir, cfg=cfg, now_ms=t_q1_a, daily_closes=_flat_closes())
    st_q1 = r_q1["state"]
    assert 0.0 < st_q1["cum_perf_fee_usd"] < accrued_q4
    # Hurdle must include the 48h Tier-0 benchmark growth even on the loss-clamped path!
    expected_min_hurdle = hurdle_q4 * (1.0 + 0.10 * (48.0 / 8760.0))
    assert st_q1["hwm_hurdle_share_price"] >= expected_min_hurdle - 1e-8
    assert st_q1["hwm_hurdle_share_price"] >= st_q1["hwm_net_share_price"]
    assert abs(st_q1["cum_fee_accrual_rounding_usd"]) < 0.05


def test_stat_arb_scheduler_and_ledger_lock_serialize_concurrent_writers(tmp_path: Path) -> None:
    import threading
    import time

    from hl_quant.scheduler import WorkerScheduler

    # 1. WorkerScheduler serializes stat_arb_paper and stat_arb_exit_monitor via shared ledger_lock_name
    events: list[tuple[str, str, float]] = []
    ev_lock = threading.Lock()
    active_count = 0
    max_overlap = 0

    def fake_runner(cmd: list[str], _env: dict[str, str], _timeout: int) -> int:
        nonlocal active_count, max_overlap
        tag = "exit_only" if "--exit-only" in cmd else "full"
        with ev_lock:
            active_count += 1
            max_overlap = max(max_overlap, active_count)
            events.append(("start", tag, time.monotonic()))
        time.sleep(0.04)
        with ev_lock:
            events.append(("end", tag, time.monotonic()))
            active_count -= 1
        return 0

    sched = WorkerScheduler(data_dir=tmp_path, telegram_enabled=False, runner=fake_runner)
    jobs = {j.name: j for j in sched.jobs}
    assert jobs["stat_arb_paper"].ledger_lock_name == "stat_arb_paper"
    assert jobs["stat_arb_exit_monitor"].ledger_lock_name == "stat_arb_paper"

    rcs: list[int] = []
    t_a = threading.Thread(target=lambda: rcs.append(sched.run_job(jobs["stat_arb_paper"])))
    t_b = threading.Thread(target=lambda: rcs.append(sched.run_job(jobs["stat_arb_exit_monitor"])))
    t_a.start()
    t_b.start()
    t_a.join(timeout=10.0)
    t_b.join(timeout=10.0)

    assert rcs == [0, 0]
    assert max_overlap == 1
    assert len(events) == 4

    # 2. Direct concurrent run_stat_arb_paper_tick() writers (full + exit_only) serialize cleanly via _stat_arb_ledger_lock
    t0 = int(datetime(2026, 12, 4, 10, 29, tzinfo=timezone.utc).timestamp() * 1000)
    eth_hist = _oscillating_series(3000.0, 0.004, 58) + [3000.0 * 0.985, 3000.0 * 0.987]
    btc_hist = [90_000.0] * 60
    cfg = sa.StatArbPaperConfig(
        slot_notional_usd=10_000.0,
        entry_z=1.5,
        exit_z=0.10,
        stop_z=3.0,
        stop_cooldown_hours=24.0,
        max_loss_bps=150.0,
        enable_stationarity_filter=False,
        enable_breakout_divergence_filter=False,
        require_z_hook_confirmation=False,
        min_tp_cost_mult=0.0,
        enable_vol_scaled_sizing=False,
        enable_cointegration_break_exit=False,
        enable_vol_jump_exit=False,
    )
    sa_dir = tmp_path / "paper" / "hl_stat_arb_concurrent"
    sa.run_stat_arb_paper_tick(
        None,
        state_dir=sa_dir,
        cfg=cfg,
        now_ms=t0,
        pairs=(("ETH", "BTC"),),
        candle_closes={"ETH": eth_hist, "BTC": btc_hist},
        live_marks={"ETH": eth_hist[-1], "BTC": 90_000.0},
        l2_books={
            "ETH": ([(eth_hist[-1] * 0.9999, 50_000.0)], [(eth_hist[-1] * 1.0001, 50_000.0)]),
            "BTC": ([(90_000.0 * 0.9999, 50_000.0)], [(90_000.0 * 1.0001, 50_000.0)]),
        },
    )
    errors: list[Exception] = []
    results: list[dict[str, Any]] = []
    eth_crash = eth_hist[-1] * 0.975

    def _run_concurrent(is_exit_only: bool, ts: int) -> None:
        try:
            r = sa.run_stat_arb_paper_tick(
                None,
                state_dir=sa_dir,
                cfg=cfg,
                now_ms=ts,
                pairs=(("ETH", "BTC"),),
                candle_closes={"ETH": eth_hist[-59:] + [eth_crash], "BTC": btc_hist},
                live_marks={"ETH": eth_crash, "BTC": 90_000.0},
                l2_books={
                    "ETH": ([(eth_crash * 0.9999, 50_000.0)], [(eth_crash * 1.0001, 50_000.0)]),
                    "BTC": ([(90_000.0 * 0.9999, 50_000.0)], [(90_000.0 * 1.0001, 50_000.0)]),
                },
                exit_only=is_exit_only,
            )
            results.append(r)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    th1 = threading.Thread(target=_run_concurrent, args=(True, t0 + 15 * 60_000))
    th2 = threading.Thread(target=_run_concurrent, args=(False, t0 + 60 * 60_000))
    th1.start()
    th2.start()
    th1.join(timeout=10.0)
    th2.join(timeout=10.0)

    assert errors == []
    assert len(results) == 2
    final_st = json.loads((sa_dir / "state.json").read_text(encoding="utf-8"))
    assert "ETH/BTC" not in final_st["positions"]
    assert final_st["closed_pairs_count"] == 1


