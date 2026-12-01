from __future__ import annotations

import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from hl_quant import hl_analytics_risk as ar
from hl_quant import hl_autopilot as ap
from scripts.analytics import run_hl_autopilot_tick as cli_runner


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_ticks(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def _dummy_closes() -> dict[str, list[float]]:
    # 60 flat closes so CTA is inactive (0% directional)
    return {c: [100.0] * 60 for c in ap.CTA_UNIVERSE}


def _seed_basic_sleeves(data_root: Path, *, sp_apr: float = 12.0, cd_apr: float = 12.0) -> None:
    _write_json(
        data_root / "hl_spot_perp_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "free_cash_usd": 0.0,
            "hlp_reserve_usd": 0.0,
            "blended_portfolio_apr_pct": sp_apr,
            "positions": {"BTC": {"notional_usd": 50_000.0}},
            "risk_telemetry": {"gross_leverage": 1.0, "net_delta_pct": 0.0},
        },
    )
    _write_json(
        data_root / "hl_cross_dex_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "starting_capital_usd": 50_000.0,
            "positions": {"ETH": {"leg_notional_usd": 25_000.0, "margin_locked_usd": 50_000.0}},
        },
    )
    _write_json(
        data_root / "hl_hip3_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "starting_capital_usd": 50_000.0,
            "positions": {"NVDA": {"leg_notional_usd": 25_000.0, "margin_locked_usd": 50_000.0}},
        },
    )
    _write_json(
        data_root / "hl_stat_arb_paper" / "state.json",
        {
            "equity_usd": 100_000.0,
            "starting_capital_usd": 100_000.0,
            "free_cash_usd": 0.0,
            "positions": {"SOL-ETH": {"notional_usd": 50_000.0}},
            "risk_telemetry": {"gross_leverage": 1.0},
        },
    )


def test_cli_runner_production_defaults() -> None:
    sig = inspect.signature(cli_runner.main)
    assert sig.parameters["target_weight_ewma_alpha"].default.default == 0.35
    assert sig.parameters["min_rebalance_gain_to_cost_ratio"].default.default == 3.0
    assert sig.parameters["max_hlp_reserve_weight"].default.default == 0.20
    assert sig.parameters["max_yield_stack_weight"].default.default == 0.18


def test_ewma_target_weight_smoothing_and_hard_breach_bypass(tmp_path: Path) -> None:
    _seed_basic_sleeves(tmp_path)
    state_dir = tmp_path / "hl_autopilot"
    cfg = ap.AutopilotConfig(target_weight_ewma_alpha=0.5, min_tick_spacing_min=0.0)
    t0 = 1_700_000_000_000
    res1 = ap.run_autopilot_tick(
        data_root=tmp_path, state_dir=state_dir, cfg=cfg, now_ms=t0, daily_closes=_dummy_closes()
    )
    w1 = res1["state"]["target_weights"]
    assert sum(w1.values()) == pytest.approx(1.0, abs=1e-3)

    # On tick 2, hip3_paper remains eligible while its raw target drops (e.g. lower deployed_frac with idle sweep),
    # so EWMA alpha=0.5 blends between prev_w and raw_w (strictly above raw_w and below prev_w).
    cfg_raw = ap.AutopilotConfig(target_weight_ewma_alpha=1.0, min_tick_spacing_min=0.0)
    hp_path = tmp_path / "hl_hip3_paper" / "state.json"
    hp_st = json.loads(hp_path.read_text(encoding="utf-8"))
    hp_st["margin_locked_usd"] = 10_000.0
    _write_json(hp_path, hp_st)
    # Also lower stat_arb weight by changing prev_targets manually to test pure EWMA blending
    st1 = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st1["target_weights"]["hip3_paper"] = 0.30
    _write_json(state_dir / "state.json", st1)

    res2 = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        daily_closes=_dummy_closes(),
    )
    w2 = res2["state"]["target_weights"]
    assert sum(w2.values()) == pytest.approx(1.0, abs=1e-3)
    assert w1["hip3_paper"] < w2["hip3_paper"] < 0.30

    # Simulate a hard breach (tier0 reserve < min_tier0_reserve_weight - 0.02):
    # EWMA must be bypassed so raw target_weights apply immediately.
    st = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st["sleeve_allocations_usd"]["tier0_lending_reserve"] = 0.0
    _write_json(state_dir / "state.json", st)
    res3 = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg_raw,
        now_ms=t0 + 2 * 3_600_000,
        daily_closes=_dummy_closes(),
    )
    w3 = res3["state"]["target_weights"]
    assert w3["hip3_paper"] == pytest.approx(w1["hip3_paper"], abs=0.02)


def test_micro_alpha_settlement_deployed_frac_and_ewma_eligibility(tmp_path: Path) -> None:
    _seed_basic_sleeves(tmp_path)
    _write_json(
        tmp_path / "hl_micro_alpha_paper" / "state.json",
        {
            "equity_usd": 50_000.0,
            "starting_capital_usd": 50_000.0,
            "gross_notional_usd": 0.0,
            "positions": {},
            "settlement_positions": {"ETH": {"notional_usd": 10_000.0}},
            "ticks_count": 3,
        },
    )
    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    assert sleeves["micro_alpha_paper"]["deployed_frac"] == pytest.approx(0.20)
    assert sleeves["micro_alpha_paper"]["net_exposure_frac"] == pytest.approx(-0.20)

    # EWMA must NOT resurrect a sleeve excluded by raw target_weights (e.g. hip3_paper -> 0.0)
    state_dir = tmp_path / "hl_autopilot"
    cfg = ap.AutopilotConfig(
        target_weight_ewma_alpha=0.35,
        rebalance_deadband_pct=20.0,
        min_tick_spacing_min=0.0,
    )
    t0 = 1_700_000_000_000
    ap.run_autopilot_tick(data_root=tmp_path, state_dir=state_dir, cfg=cfg, now_ms=t0, daily_closes=_dummy_closes())
    st = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st["target_weights"]["metamodel_paper"] = 0.15
    _write_json(state_dir / "state.json", st)

    res2 = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        daily_closes=_dummy_closes(),
    )
    assert res2["state"]["target_weights"].get("metamodel_paper", 0.0) == 0.0


def test_cost_aware_3x_payback_gate_blocks_low_uplift_rebalance(tmp_path: Path) -> None:
    _seed_basic_sleeves(tmp_path, sp_apr=5.0)
    state_dir = tmp_path / "hl_autopilot"
    cfg = ap.AutopilotConfig(
        rebalance_deadband_pct=3.0,
        max_rebalance_payback_days=365.0,
        min_rebalance_gain_to_cost_ratio=3.0,
        rebalance_cost_bps=25.0,
        min_tick_spacing_min=0.0,
        default_hlp_apr_pct=5.0,
        default_tier0_lending_apr_pct=5.0,
    )
    t0 = 1_700_000_000_000
    ap.run_autopilot_tick(
        data_root=tmp_path, state_dir=state_dir, cfg=cfg, now_ms=t0, daily_closes=_dummy_closes()
    )
    # Create >3% drift in actual weights while uplift is tiny/zero -> 30d gain <= 3x cost -> blocked
    st = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    st["sleeve_allocations_usd"]["spot_perp_paper"] += 25_000.0
    st["sleeve_allocations_usd"]["stat_arb_paper"] = max(
        0.0, st["sleeve_allocations_usd"]["stat_arb_paper"] - 25_000.0
    )
    _write_json(state_dir / "state.json", st)

    res2 = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t0 + 3_600_000,
        daily_closes=_dummy_closes(),
    )
    assert res2["state"]["rebalances_count"] == 0


def test_hedged_hlp_cap_clamps_when_missing_or_unhedged(tmp_path: Path) -> None:
    _seed_basic_sleeves(tmp_path)
    # Give spot_perp_paper 50% internal HLP share so look-through HLP hits the cap
    sp_path = tmp_path / "hl_spot_perp_paper" / "state.json"
    sp = json.loads(sp_path.read_text(encoding="utf-8"))
    sp["hlp_reserve_usd"] = 50_000.0
    _write_json(sp_path, sp)

    cfg = ap.AutopilotConfig(
        max_hlp_reserve_weight=0.20,
        target_hlp_reserve_weight=0.20,
        enable_idle_sleeve_hlp_sweep=True,
        min_tick_spacing_min=0.0,
    )
    t0 = 1_700_000_000_000

    # 1) Missing hl_hlp_hedge/snapshot.json -> clamped to 0.10
    res_missing = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=tmp_path / "ap_missing",
        cfg=cfg,
        now_ms=t0,
        daily_closes=_dummy_closes(),
    )
    assert res_missing["state"]["look_through_hlp_weight_pct"] <= 10.05

    # 2) Unhedged (|net_delta_pct| > 5.0) -> clamped to 0.10
    _write_json(tmp_path / "hl_hlp_hedge" / "snapshot.json", {"hlp_net_directional_pct": 8.5})
    res_unhedged = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=tmp_path / "ap_unhedged",
        cfg=cfg,
        now_ms=t0,
        daily_closes=_dummy_closes(),
    )
    assert res_unhedged["state"]["look_through_hlp_weight_pct"] <= 10.05

    # 3) Hedged (|net_delta_pct| <= 5.0) -> allows up to 0.20 (look-through > 10%)
    _write_json(tmp_path / "hl_hlp_hedge" / "snapshot.json", {"hlp_net_directional_pct": 2.0})
    res_hedged = ap.run_autopilot_tick(
        data_root=tmp_path,
        state_dir=tmp_path / "ap_hedged",
        cfg=cfg,
        now_ms=t0,
        daily_closes=_dummy_closes(),
    )
    assert res_hedged["state"]["look_through_hlp_weight_pct"] > 10.05
    assert res_hedged["state"]["look_through_hlp_weight_pct"] <= 20.05


def test_boros_and_micro_alpha_autopilot_caps_and_gating(tmp_path: Path) -> None:
    assert ap.SLEEVE_CATEGORY["boros_paper"] == "MN"
    assert ap.SLEEVE_CATEGORY["micro_alpha_paper"] == "MN"
    assert ap.DEFAULT_BASE_WEIGHTS["boros_paper"] == pytest.approx(0.08)
    assert ap.DEFAULT_BASE_WEIGHTS["micro_alpha_paper"] == pytest.approx(0.04)

    _write_json(
        tmp_path / "hl_boros_paper" / "state.json",
        {"equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "positions": {}, "gross_leverage": 0.0},
    )
    _write_json(
        tmp_path / "hl_micro_alpha_paper" / "state.json",
        {"equity_usd": 100_000.0, "starting_capital_usd": 100_000.0, "positions": {}, "gross_leverage": 0.0},
    )
    sleeves = ap.collect_desk_sleeve_metrics(tmp_path)
    assert "boros_paper" in sleeves
    assert "micro_alpha_paper" in sleeves

    # With enforce_readiness_caps=True and positions_count==0 & ticks==0, both are gated to 0.0
    w_gated = ap.compute_autopilot_target_weights(
        sleeves, cta_active=False, cfg=ap.AutopilotConfig(enforce_readiness_caps=True)
    )
    assert w_gated["boros_paper"] == 0.0
    assert w_gated["micro_alpha_paper"] == 0.0

    # Once active with positions, they are capped at 0.10 and 0.05 respectively
    sleeves["boros_paper"]["positions_count"] = 2
    sleeves["micro_alpha_paper"]["positions_count"] = 1
    w_live = ap.compute_autopilot_target_weights(
        sleeves,
        cta_active=False,
        cfg=ap.AutopilotConfig(enforce_readiness_caps=True, max_single_sleeve_weight=0.40),
    )
    assert 0.0 < w_live["boros_paper"] <= 0.10
    assert 0.0 < w_live["micro_alpha_paper"] <= 0.05


def test_analytics_risk_includes_boros_and_micro_alpha(tmp_path: Path) -> None:
    assert ar.STRATEGY_NAMES["boros_paper"] == "Pendle Boros YU Paper"
    assert ar.STRATEGY_NAMES["micro_alpha_paper"] == "Micro-Alpha (:00 + H2)"

    t0 = 1_700_000_000_000
    for folder in ("hl_boros_paper", "hl_micro_alpha_paper"):
        _write_json(
            tmp_path / folder / "state.json",
            {"starting_capital_usd": 100_000.0, "equity_usd": 101_000.0},
        )
        _write_ticks(
            tmp_path / folder / "ticks.parquet",
            [
                {"ts_ms": t0, "equity_usd": 100_000.0},
                {"ts_ms": t0 + 86_400_000, "equity_usd": 100_500.0},
                {"ts_ms": t0 + 2 * 86_400_000, "equity_usd": 101_000.0},
            ],
        )

    payload = ar.build_desk_analytics_payload(tmp_path)
    lb_ids = {row["id"] for row in payload.get("leaderboard", [])}
    assert "boros_paper" in lb_ids
    assert "micro_alpha_paper" in lb_ids
