"""Carry sleeves earning below Tier-0, compounded tracks and the fee-churn quote ceiling.

Prod 2026-12-15: the fund ran 0.5pp behind its own Tier-0 benchmark. HIP-3 (4.5% expected, 4.0% track) and
Cross-DEX (2.6% expected) kept 5-8% NAV while Tier-0 paid 7.3%; a payback-failed rebalance de-risked only
"degraded" donors, so HIP-3 at 8.2% actual vs a 5.1% target never moved. CEXxDEX was charged its rotation
fees twice (-1.9% expected on a 13% realized track), and summed tick returns overstated sawtooth tracks.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from hl_quant import hl_autopilot as ap
from hl_quant.autopilot.caps import _below_reserve_carry_cap, _compute_sleeve_hard_cap
from hl_quant.autopilot.rebalance_decision import _below_reserve_donors
from hl_quant.autopilot.expected_returns import (
    _blend_quote_with_realized_apr,
    _bucket_returns_by_day,
    _compound_return,
    explain_sleeve_expected_apr_pct,
    realized_track_apr_pct,
)
from hl_quant.common.config_loader import build_autopilot_cli_args_from_config

TIER0_APR = 7.33
DOWN = 0.005 / 1.005  # +0.5% then -0.4975% returns exactly to the start


def _carry(daily: list[float], *, quote_apr: float) -> dict[str, Any]:
    """Quoted carry sleeve whose daily returns are spread over six 4h ticks per day."""
    rets: list[float] = []
    growth = 1.0
    for r in daily:
        tick = (1.0 + r) ** (1.0 / 6.0) - 1.0
        rets += [tick] * 6
        growth *= 1.0 + r
    return {
        "active": True,
        "apr_pct": quote_apr,
        "equity_usd": 50_000.0 * growth,
        "starting_capital_usd": 50_000.0,
        "positions_count": 3,
        "deployed_frac": 0.7,
        "trailing_dd_pct": 0.2,
        "days_tracked": len(daily),
        "returns": rets,
        "returns_dt_hours": [4.0] * len(rets),
    }


def _sleeves(hip3: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {"hip3_paper": hip3, "tier0_lending_reserve": {"active": True, "apr_pct": TIER0_APR}}


# --- compounding -------------------------------------------------------------------------------------------


def test_sawtooth_track_compounds_to_zero_instead_of_summing_positive() -> None:
    saw = [0.005, -DOWN] * 30
    assert sum(saw) > 0.0007  # what the summed estimator used to book
    assert _compound_return(saw) == pytest.approx(0.0, abs=1e-12)
    assert sum(_bucket_returns_by_day(saw, [4.0] * len(saw))) == pytest.approx(0.0, abs=1e-12)

    track = realized_track_apr_pct({"returns": saw, "returns_dt_hours": [4.0] * len(saw)})
    assert track is not None
    assert track[0] == pytest.approx(0.0, abs=1e-9)
    assert track[1] == pytest.approx(10.0)


def test_realized_track_needs_a_day_and_prefers_full_history() -> None:
    assert realized_track_apr_pct({"returns": [0.001] * 5, "returns_dt_hours": [4.0] * 5}) is None
    s_info = {
        "returns": [0.001] * 6,  # current config epoch
        "returns_dt_hours": [4.0] * 6,
        "full_returns": [0.0] * 60 + [0.001] * 6,  # whole live track
        "full_returns_dt_hours": [4.0] * 66,
    }
    apr, days = realized_track_apr_pct(s_info) or (0.0, 0.0)
    assert days == pytest.approx(11.0)
    assert 15.0 < apr < 25.0  # 0.6% over 11 days (~20%), not over 1 day (~220%)


# --- CEXxDEX fee churn: the realized track already paid it ---------------------------------------------------


def test_fee_churn_blend_is_capped_at_gross_quote_not_net_quote() -> None:
    cfg = ap.AutopilotConfig()
    hot = _carry([0.0004] * 12, quote_apr=5.6)  # ~15.7% realized over 12 days
    net_quote = 5.6 - 7.35
    legacy = _blend_quote_with_realized_apr(net_quote, hot, cfg=cfg)
    fixed = _blend_quote_with_realized_apr(net_quote, hot, cfg=cfg, ceiling_apr_pct=5.6)
    assert legacy == pytest.approx(net_quote)
    assert net_quote < fixed <= 5.6 + 1e-9

    hot["churn_fee_drag_apr_pct"] = 7.35
    sleeves = {"cex_dex_paper": hot, "tier0_lending_reserve": {"active": True, "apr_pct": TIER0_APR}}
    est = ap.estimate_sleeve_expected_apr_pct("cex_dex_paper", sleeves, cfg=cfg, tier0_apr_pct=TIER0_APR)
    assert est == pytest.approx(fixed, abs=1e-3)
    # A realized track below the net quote is still charged in full.
    cold = {**_carry([0.0] * 12, quote_apr=5.6), "churn_fee_drag_apr_pct": 7.35}
    assert _blend_quote_with_realized_apr(net_quote, cold, cfg=cfg, ceiling_apr_pct=5.6) < 0.0


def test_explain_reports_track_calibration() -> None:
    hip3 = _carry([0.0001] * 12, quote_apr=10.4)
    out = explain_sleeve_expected_apr_pct("hip3_paper", _sleeves(hip3), cfg=ap.AutopilotConfig(), tier0_apr_pct=TIER0_APR)
    assert out["track_days"] == pytest.approx(12.0)
    assert out["track_apr_pct"] == pytest.approx(3.65, abs=0.05)
    assert out["expected_minus_track_pp"] == pytest.approx(out["expected_apr_pct"] - out["track_apr_pct"], abs=1e-3)


# --- below-reserve carry cap --------------------------------------------------------------------------------


def _hip3_cap(hip3: dict[str, Any], cfg: ap.AutopilotConfig) -> float:
    return _compute_sleeve_hard_cap(
        "hip3_paper", _sleeves(hip3), cfg=cfg, internal_hlp_share=0.0, sa_confirmed=False, ma_confirmed=False
    )


def test_carry_sleeve_below_tier0_on_track_and_forecast_is_capped() -> None:
    cfg = ap.AutopilotConfig(below_reserve_min_track_days=10.0, below_reserve_weight_cap=0.01, max_hip3_weight=0.12)
    laggard = _carry([0.0001] * 12, quote_apr=10.4)  # 3.7% track, blended forecast < 7.33%
    assert _below_reserve_carry_cap("hip3_paper", _sleeves(laggard), cfg=cfg) == pytest.approx(0.01)
    assert _hip3_cap(laggard, cfg) == pytest.approx(0.01)
    # Disabled by default, so the caller's cap is untouched.
    assert _hip3_cap(laggard, replace(cfg, below_reserve_min_track_days=0.0)) > 0.01


def test_below_reserve_cap_spares_young_and_winning_carry() -> None:
    cfg = ap.AutopilotConfig(below_reserve_min_track_days=10.0, below_reserve_weight_cap=0.01)
    young = _carry([0.0001] * 6, quote_apr=10.4)  # too short a track to judge
    winner = _carry([0.0004] * 12, quote_apr=10.4)  # ~15.7% track
    assert _below_reserve_carry_cap("hip3_paper", _sleeves(young), cfg=cfg) is None
    assert _below_reserve_carry_cap("hip3_paper", _sleeves(winner), cfg=cfg) is None
    # Track below Tier-0 but a forecast above it (fresh quote not yet outweighed): no cap.
    lag_hot_quote = {**_carry([0.0001] * 12, quote_apr=60.0)}
    assert ap.estimate_sleeve_expected_apr_pct(
        "hip3_paper", _sleeves(lag_hot_quote), cfg=cfg, tier0_apr_pct=TIER0_APR
    ) > TIER0_APR
    assert _below_reserve_carry_cap("hip3_paper", _sleeves(lag_hot_quote), cfg=cfg) is None
    # A blocked reserve pays nothing, so its stale quote never caps a positive-yield carry sleeve.
    laggard = _carry([0.0001] * 12, quote_apr=10.4)
    blocked = _sleeves(laggard)
    blocked["tier0_lending_reserve"]["reserve_blocked"] = True
    assert _below_reserve_carry_cap("hip3_paper", blocked, cfg=cfg) is None
    # Non-carry sleeves are never touched.
    sleeves = {"xs_funding_shock_paper": young, "tier0_lending_reserve": {"active": True, "apr_pct": TIER0_APR}}
    assert _below_reserve_carry_cap("xs_funding_shock_paper", sleeves, cfg=cfg) is None


# --- payback-failed rebalance de-risks below-reserve donors -------------------------------------------------


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _run_payback_failed_tick(tmp_path: Path, *, derisk_below_reserve: bool) -> dict[str, Any]:
    """CEXxDEX holds 16% vs an 8% cap on a 2% quote and a flat track; it is not underwater or churning."""
    data_root = tmp_path / "paper"
    state_dir = data_root / "hl_autopilot"
    t0 = 1_795_700_000_000
    hour_ms = 3_600_000
    cx_dir = data_root / "hl_cex_dex_paper"
    cx_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"tick_ms": t0 + i * hour_ms, "equity_usd": 100_300.0, "tick_costs_usd": 0.0} for i in range(96)]
    ).to_parquet(cx_dir / "ticks.parquet", index=False)
    _write_json(
        cx_dir / "state.json",
        {
            "starting_capital_usd": 100_000.0,
            "equity_usd": 100_300.0,
            "free_cash_usd": 20_000.0,
            "swept_treasury_usd": 55_000.0,
            "reserve_apr_pct": 6.78,
            "positions": {"SOL": {"hl_notional_usd": 25_000.0, "live_net_spread_apr_pct": 2.0}},
        },
    )
    t_now = t0 + 96 * hour_ms
    _write_json(
        state_dir / "state.json",
        {
            "starting_capital_usd": 250_000.0,
            "gross_equity_usd": 250_000.0,
            "net_equity_usd": 250_000.0,
            "pre_perf_net_equity_usd": 250_000.0,
            "hwm_net_share_price": 1.0,
            "last_tick_ms": t_now - 4 * hour_ms,
            "last_rebalance_ms": t_now - 24 * hour_ms,
            "rebalances_count": 1,
            "sleeve_allocations_usd": {"cex_dex_paper": 40_000.0, "tier0_lending_reserve": 210_000.0},
            "actual_weights": {"cex_dex_paper": 0.16, "tier0_lending_reserve": 0.84},
            "target_weights": {"cex_dex_paper": 0.0528, "tier0_lending_reserve": 0.9472},
            "cta_state": {},
        },
    )
    cfg = ap.AutopilotConfig(
        starting_capital_usd=250_000.0,
        max_directional_weight=0.0,
        max_hlp_reserve_weight=0.0,
        max_yield_stack_weight=0.0,
        target_reserve_weight=0.75,
        min_healthy_cex_dex_weight=0.04,
        max_single_sleeve_weight=0.08,  # the optimizer wants less CEXxDEX than it holds
        rebalance_deadband_pct=5.0,
        min_rebalance_interval_hours=12.0,
        max_rebalance_step_weight=0.06,
        max_rebalance_payback_days=0.01,  # force payback_hurdle_failed: only a derisk can act
        min_rebalance_gain_to_cost_ratio=500.0,
        target_weight_ewma_alpha=1.0,
        derisk_below_reserve_donors=derisk_below_reserve,
    )
    return ap.run_autopilot_tick(
        data_root=data_root,
        state_dir=state_dir,
        cfg=cfg,
        now_ms=t_now,
        daily_closes={"BTC": [50_000.0] * 45, "ETH": [3_000.0] * 45},
    )["state"]


def test_payback_failed_tick_derisks_below_reserve_donor_into_tier0(tmp_path: Path) -> None:
    legacy = _run_payback_failed_tick(tmp_path / "legacy", derisk_below_reserve=False)
    assert legacy["risk_telemetry"]["rebalance_payback_ok"] is False
    assert "cex_dex_paper" not in legacy["risk_telemetry"].get("rebalance_derisk_donors", [])
    assert legacy["actual_weights"]["cex_dex_paper"] == pytest.approx(0.16, abs=0.005)

    fixed = _run_payback_failed_tick(tmp_path / "fixed", derisk_below_reserve=True)
    tel = fixed["risk_telemetry"]
    assert tel["rebalance_payback_ok"] is False
    assert tel["rebalanced_this_tick"] is True
    assert "cex_dex_paper" in tel["rebalance_derisk_donors"]
    assert fixed["actual_weights"]["cex_dex_paper"] < 0.16 - 0.03
    assert fixed["actual_weights"]["tier0_lending_reserve"] > legacy["actual_weights"]["tier0_lending_reserve"]


def test_below_reserve_donors_skip_a_blocked_reserve() -> None:
    laggard = _carry([0.0001] * 12, quote_apr=10.4)
    cfg = ap.AutopilotConfig(derisk_below_reserve_donors=True)
    alloc = SimpleNamespace(cta=SimpleNamespace(tier0_apr_cta=TIER0_APR))
    actual, planned = {"hip3_paper": 0.082}, {"hip3_paper": 0.051}

    def donors(*, blocked: bool, paused: bool = False) -> frozenset[str]:
        sleeves = _sleeves(laggard)
        sleeves["tier0_lending_reserve"]["reserve_blocked"] = blocked
        ctx = SimpleNamespace(cfg=cfg, sleeves=sleeves, pause_reserve_accrual=paused)
        return _below_reserve_donors(ctx, alloc, actual, planned)  # type: ignore[arg-type]

    assert donors(blocked=False) == {"hip3_paper"}
    # Proceeds would park in uninvested cash, not in a reserve paying more than the donor.
    assert donors(blocked=True) == frozenset()
    assert donors(blocked=False, paused=True) == frozenset()


# --- production config ----------------------------------------------------------------------------------------


def test_prod_yaml_enables_below_reserve_guards() -> None:
    args = build_autopilot_cli_args_from_config(environ={})
    assert float(args[args.index("--below-reserve-min-track-days") + 1]) == pytest.approx(10.0)
    assert float(args[args.index("--below-reserve-weight-cap") + 1]) == pytest.approx(0.01)
    assert "--derisk-below-reserve-donors" in args
    off = build_autopilot_cli_args_from_config(
        environ={"HL_AP_DERISK_BELOW_RESERVE_DONORS": "false", "HL_AP_BELOW_RESERVE_MIN_TRACK_DAYS": "0"}
    )
    assert "--no-derisk-below-reserve-donors" in off
    assert float(off[off.index("--below-reserve-min-track-days") + 1]) == 0.0
    dflt = ap.AutopilotConfig()
    assert dflt.below_reserve_min_track_days == 0.0
    assert dflt.derisk_below_reserve_donors is False
