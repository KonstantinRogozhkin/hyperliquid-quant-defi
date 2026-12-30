"""AI Arena and virtual portfolio findings of the 2026-12-25 audit."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from hl_quant.autopilot.ai_council import gemini_cli, providers
from hl_quant.autopilot.ai_council.arena_view import _sanitize_decision
from hl_quant.autopilot.ai_council.baselines import max_sharpe_baseline
from hl_quant.autopilot.ai_council.champion import select_arena_champion
from hl_quant.autopilot.ai_council.council import CouncilRunResult, _fill_to_one, run_median_blend, run_solo, run_three_stage_council
from hl_quant.autopilot.ai_council.episodes import build_diagnostic_episodes, build_sequential_episodes
from hl_quant.autopilot.ai_council.packet import (
    FundStatePacket,
    anonymize_packet,
    assert_anonymized_clean,
    build_fund_state_packet,
    read_book_ledgers,
)
from hl_quant.autopilot.ai_council.providers import LLMCallResult
from hl_quant.autopilot.ai_council.replay import EpisodeStep, _rebalance_cost_frac, oracle_step_weights
from hl_quant.autopilot.ai_council.tools import QuantToolset
from hl_quant.autopilot.ai_council.validator import DecisionOutput, hold_weights, validate_allocation
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios.allocators import AiDecisionPolicy
from hl_quant.autopilot.portfolios.cohort import AI_ARENA_COHORT, AI_ARENA_COHORT_RESETS_MS
from hl_quant.autopilot.portfolios.funding_study import STUDIES
from hl_quant.autopilot.portfolios.promotion import LEDGER_COLUMNS, promotion_field, promotion_gate
from hl_quant.autopilot.portfolios.runner import FROZEN_LEFTOVER_MS, run_inputs, run_portfolio_ticks
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs
from hl_quant.autopilot.rebalance_costs import RebalanceCosts
from hl_quant.autopilot.risk_budget import DAY_MS
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.portfolio_store import cohort_summary_path
from hl_quant.portfolio.cboe_skew_filter import MAX_SKEW_AGE_DAYS, read_latest_cboe_skew

HOUR = 3_600_000
SPECS = {s.id: s for s in load_portfolio_specs(Path(__file__).resolve().parents[1] / "config")}
ARENA = {s.arm: s for s in SPECS.values() if s.cohort == AI_ARENA_COHORT}
T0, YS, HLP = "tier0_lending_reserve", "hyperevm_yield_stack", "hlp_savings_reserve"
CEX, MICRO, POOL, CLV = "cex_dex_paper", "micro_alpha_paper", "promoted_alpha_pool_paper", "xs_clv_pressure_paper"
NOW = 20_600 * DAY_MS + 12 * HOUR
MARKET = {
    "closes": {"BTC": [100.0 + i for i in range(75)], "ETH": [50.0 - i / 10 for i in range(75)]},
    "mids": {"BTC": 175.0, "ETH": 42.0},
    "funding": {"BTC": 10.0, "ETH": -5.0},
}


def _day(ms: int) -> str:
    return pd.Timestamp(ms, unit="ms", tz="UTC").strftime("%Y-%m-%d")


# ---------------------------------------------------------------- inputs of the virtual portfolios


def test_the_skew_filter_sees_the_index_on_the_hourly_tick(tmp_path: Path) -> None:
    """The portfolios tick on a frozen copy of the books: what a tick reads must be in the copy."""
    write_json_atomic(tmp_path / "cboe_skew.json", {"cboe_skew": 152.37, "as_of_date": _day(NOW - DAY_MS)})
    out = run_portfolio_ticks(tmp_path, AutopilotConfig(), MARKET, [SPECS["lab_v5_cboe_skew"]], now_ms=NOW)
    assert out["lab_v5_cboe_skew"]["status"] == "ok"
    state = read_json_safe(tmp_path / "hl_portfolios/lab_v5_cboe_skew/state.json")
    assert isinstance(state, dict)
    seen = state["risk_telemetry"]["evidence_allocation"]["cboe_skew_filter"]
    assert (seen["cboe_skew"], seen["scale"], seen["reason"]) == (152.37, 0.6, "high_skew_derisk")


def test_an_old_skew_close_counts_as_missing(tmp_path: Path) -> None:
    last_ok, too_old = NOW - MAX_SKEW_AGE_DAYS * DAY_MS, NOW - (MAX_SKEW_AGE_DAYS + 1) * DAY_MS
    write_json_atomic(tmp_path / "cboe_skew.json", {"cboe_skew": 152.37, "as_of_date": _day(last_ok)})
    assert read_latest_cboe_skew(tmp_path, now_ms=NOW) == 152.37
    write_json_atomic(tmp_path / "cboe_skew.json", {"cboe_skew": 152.37, "as_of_date": _day(too_old)})
    assert read_latest_cboe_skew(tmp_path, now_ms=NOW) is None
    write_json_atomic(tmp_path / "cboe_skew.json", {"cboe_skew": 152.37})
    assert read_latest_cboe_skew(tmp_path, now_ms=NOW) is None

    history = tmp_path / "cboe/SKEW_History.csv"
    history.parent.mkdir()
    fresh = pd.Timestamp(last_ok, unit="ms").strftime("%m/%d/%Y")
    history.write_text(f"DATE,SKEW\n01/02/1990,126.09\n{fresh},148.2\n", encoding="utf-8")
    assert read_latest_cboe_skew(tmp_path, now_ms=NOW) == 148.2
    history.write_text("DATE,SKEW\n01/02/1990,126.09\n", encoding="utf-8")
    assert read_latest_cboe_skew(tmp_path, now_ms=NOW) is None


def test_copies_of_killed_runs_are_removed_and_a_running_council_keeps_its_own(tmp_path: Path) -> None:
    base = tmp_path / "hl_portfolios"
    for name in (".frozen-abandoned", ".frozen-council"):
        (base / name / "hl_benchmarks").mkdir(parents=True)
    old = (base.stat().st_mtime * 1000 - FROZEN_LEFTOVER_MS - HOUR) / 1000
    os.utime(base / ".frozen-abandoned", (old, old))
    with run_inputs(tmp_path, MARKET, now_ms=NOW) as (_frozen, finished):
        finished()
    assert [p.name for p in base.glob(".frozen-*")] == [".frozen-council"]


# ---------------------------------------------------------------- research portfolios and the gate


@pytest.mark.parametrize(
    ("lab", "own"),
    [
        ("lab_v5_dvol_vrp", {"enable_dvol_vrp_filter", "dvol_vrp_threshold_pct", "dvol_vrp_negative_scale"}),
        ("lab_v5_cboe_skew", {"enable_cboe_skew_filter", "cboe_skew_threshold", "cboe_skew_high_scale"}),
        (
            "lab_v5_finzdata_macro",
            {
                "enable_finzdata_macro_filter",
                "finzdata_stress_prob_threshold",
                "finzdata_risk_off_threshold",
                "finzdata_macro_stressed_scale",
            },
        ),
    ],
)
def test_a_filter_lab_differs_from_its_control_only_by_the_filter(lab: str, own: set[str]) -> None:
    control, policy = SPECS["v5_study_control"].policy, SPECS[lab].policy
    assert control is not None and policy is not None and type(policy) is type(control)
    differs = {f.name for f in fields(control) if getattr(policy, f.name) != getattr(control, f.name)}
    assert f"enable_{lab.removeprefix('lab_v5_')}_filter" in differs
    assert differs <= own | {"name"}
    # And some report does compare the two.
    assert any(arms[0] == "v5_study_control" and lab in arms for arms in STUDIES.values())


def _ledger(days: int, daily_usd: Callable[[int], float], policy: Callable[[int], str], *, start_ms: int) -> pd.DataFrame:
    rows = []
    equity = 250_000.0
    for i in range(days * 6):
        equity += daily_usd(i // 6) / 6
        rows.append({"tick_ms": start_ms + i * 4 * HOUR, "net_equity_usd": equity, "tier0_lending_apr_pct": 0.0,
                     "config_hash": policy(i // 6)})  # fmt: skip
    return pd.DataFrame(rows)


def test_the_gate_counts_only_days_against_the_policy_the_fund_runs_now() -> None:
    start = 20_400 * DAY_MS + HOUR
    # Ten bad days of the fund's old policy, then the fund gains $30 a day on the new one and the candidate $20.
    fund = _ledger(45, lambda d: -200.0 if d < 10 else 30.0, lambda d: "old" if d < 10 else "new", start_ms=start)
    candidate = _ledger(45, lambda _d: 20.0, lambda _d: "c", start_ms=start)
    gate = promotion_gate(candidate, fund)
    assert gate["first_day"] == _day(start + 11 * DAY_MS)  # the day of the change itself ran on both policies
    assert gate["days"] == 33 and gate["delta_excess_usd"] == pytest.approx(-330.0, rel=0.05)
    assert not gate["ready"]
    # The candidate's own change of policy starts the count again as well.
    changed = _ledger(45, lambda _d: 90.0, lambda d: "c1" if d < 30 else "c2", start_ms=start)
    late = promotion_gate(changed, fund)
    assert late["days"] == 13 and late["blockers"] == ["collecting"]
    # Ledgers that do not name their policies are compared as before.
    assert promotion_gate(candidate.drop(columns="config_hash"), fund.drop(columns="config_hash"))["days"] == 43


def test_an_arena_arm_is_compared_from_the_arenas_own_period() -> None:
    reset = AI_ARENA_COHORT_RESETS_MS[-1]
    ledger = _ledger(9, lambda _d: 5.0, lambda _d: "v", start_ms=reset - 5 * DAY_MS)[[*LEDGER_COLUMNS[:3], "config_hash"]]
    assert promotion_field(ARENA["C"], ledger, ledger)["promotion"]["first_day"] == _day(reset + DAY_MS)
    assert promotion_field(SPECS["max_sharpe"], ledger, ledger)["promotion"]["first_day"] == _day(reset - 4 * DAY_MS)


# ---------------------------------------------------------------- the packet


BOOK = {YS: 0.45, T0: 0.20, CEX: 0.20, MICRO: 0.15}
PROD_RULES: dict[str, Any] = {
    "rebalance_deadband_pct": 5.0, "rebalance_l1_deadband_pct": 10.0, "min_rebalance_interval_hours": 12.0,
    "reserve_to_alpha_deadband_pct": 3.0, "reserve_to_alpha_cooldown_hours": 4.0, "max_rebalance_step_weight": 0.12,
    "zero_cost_rebalance_deadband_pct": 2.5, "zero_cost_rebalance_min_interval_hours": 4.0,
    "max_tier0_reserve_weight": 0.08, "max_yield_stack_weight": 0.55, "use_sleeve_maker_rebalance_costs": True,
    "sweep_all_idle_cash": True, "min_rebalance_cost_deployed_frac": 0.25, "max_hlp_reserve_weight": 0.05,
    "target_hlp_reserve_weight": 0.0, "max_single_step_unwind_frac": 1.0, "enforce_readiness_caps": False,
}  # fmt: skip


def _sleeves() -> dict[str, dict[str, Any]]:
    book = {"active": True, "equity_usd": 1e5, "starting_capital_usd": 1e5, "positions_count": 5}
    return {
        T0: {"active": True, "apr_pct": 5.0},
        YS: {"active": True, "apr_pct": 11.0},
        HLP: {"active": True, "apr_pct": 7.9},
        CEX: {**book, "deployed_frac": 0.10, "leverage": 0.40},
        MICRO: {**book, "deployed_frac": 0.0, "leverage": 0.0, "positions_count": 0},
        POOL: {**book, "deployed_frac": 0.27, "leverage": 1.09},
        CLV: {**book, "deployed_frac": 0.39, "leverage": 1.18},
    }


def _packet(
    book: dict[str, float] | None = None, *, state: dict[str, Any] | None = None, books: Any = None, **cfg: Any
) -> FundStatePacket:
    spec = ARENA["F"]
    assert isinstance(spec.policy, AiDecisionPolicy)
    return build_fund_state_packet(
        sleeves=_sleeves(),
        state={"net_equity_usd": 250_000.0, "actual_weights": book or BOOK, **(state or {})},
        cfg=spec.policy.configure(AutopilotConfig(**{**PROD_RULES, **cfg})),
        policy=spec.policy,
        ts_ms=NOW,
        allowed_sleeves=spec.policy.selection.allowed,
        books=books,
    )


def _move(book: dict[str, float], **shifts: float) -> dict[str, float]:
    out = dict(book)
    for key, shift in shifts.items():
        out[key] = round(out.get(key, 0.0) + shift, 6)
    out[T0] = round(1.0 - sum(v for k, v in out.items() if k != T0), 6)
    return out


def test_hlp_is_offered_only_as_far_as_the_executor_buys_it() -> None:
    assert HLP not in {s.sleeve_id for s in _packet().sleeves}
    ask = _move(BOOK, **{HLP: 0.10})
    assert f"unknown_sleeve:{HLP}" in validate_allocation(ask, _packet()).violations
    # A book that still holds some may keep or sell it, never buy more.
    held = _move(BOOK, **{HLP: 0.04})
    packet = _packet(held)
    assert next(s for s in packet.sleeves if s.sleeve_id == HLP).max_weight == 0.0
    assert validate_allocation(held, packet).valid and validate_allocation(BOOK, packet).valid
    assert any(v.startswith(f"sleeve_above_cap:{HLP}") for v in validate_allocation(_move(held, **{HLP: 0.02}), packet).violations)
    # With a target above zero the cap is what the executor buys: the target, not the larger limit.
    room = _packet(target_hlp_reserve_weight=0.03)
    assert next(s for s in room.sleeves if s.sleeve_id == HLP).max_weight == 0.03
    assert validate_allocation(_move(BOOK, **{HLP: 0.03}), room).valid
    assert not validate_allocation(_move(BOOK, **{HLP: 0.05}), room).valid


def test_only_tier0_is_the_reserve() -> None:
    book = _move(BOOK, **{HLP: 0.05})
    packet = _packet(book, target_hlp_reserve_weight=0.05)
    assert {s.sleeve_id for s in packet.sleeves if s.asset_class == "passive_reserve"} == {HLP, T0}
    # The shortfall of the medians: nobody voted for HLP.
    votes = {**{s.sleeve_id: 0.0 for s in packet.sleeves}, YS: 0.45, T0: 0.15, CEX: 0.20, MICRO: 0.15}
    assert _fill_to_one(votes, packet) == pytest.approx({**votes, T0: 0.20})
    # HLP does not stand in for the Tier-0 minimum.
    thin = _move(book, **{CEX: 0.10, MICRO: 0.01})
    assert thin[T0] == pytest.approx(0.04) and thin[T0] + thin[HLP] < packet.constraints.min_tier0_weight + 1e-9
    cut = _move(book, **{CEX: 0.10})
    assert cut[T0] == pytest.approx(0.05) and cut[T0] + cut[HLP] == pytest.approx(packet.constraints.min_tier0_weight)
    check = validate_allocation(cut, packet)
    assert check.tier0_weight == pytest.approx(0.05)
    assert any(v.startswith("min_tier0_violated") for v in check.violations)
    # The same without names, in the formula baselines, the replay oracle and an empty book.
    anon, names = anonymize_packet(packet)
    assert _fill_to_one({names[k]: v for k, v in votes.items()}, anon)[names[T0]] == pytest.approx(0.20)
    assert max_sharpe_baseline(packet).target_weights[HLP] == pytest.approx(0.05)
    step = EpisodeStep(step_index=0, packet=packet, realized_returns_next={CEX: 0.01, YS: 0.002, MICRO: 0.001, T0: 1e-4})
    best = oracle_step_weights(step)
    assert best[HLP] == 0.0 and best[T0] == pytest.approx(packet.constraints.min_tier0_weight)
    empty = packet.model_copy(update={"sleeves": [s.model_copy(update={"current_weight": 0.0}) for s in packet.sleeves]})
    assert hold_weights(empty)[T0] == 1.0


def test_costs_positions_and_issuers_reach_the_model(tmp_path: Path) -> None:
    write_json_atomic(
        tmp_path / "hl_promoted_alpha_pool_paper/state.json",
        {"cum_funding_usd": 59.0, "cum_price_pnl_usd": 23.0, "cum_costs_usd": 523.0, "equity_usd": 49_600.0},
    )
    write_json_atomic(
        tmp_path / "hl_cex_dex_paper/state.json",
        {"cum_funding_usd": 744.7, "cum_basis_mtm_usd": 662.2, "cum_costs_usd": 536.2, "equity_usd": 101_000.0},
    )
    mix = {"axis": 0.37, "tori": 0.35, "usdai": 0.28}
    packet = _packet(state={"yield_stack_held_mix": mix}, books=read_book_ledgers(tmp_path))
    rows = {s.sleeve_id: s for s in packet.sleeves}
    assert (rows[POOL].cum_costs_usd, rows[POOL].fee_drag_ratio) == (523.0, pytest.approx(523 / 82, abs=1e-3))
    assert (rows[CEX].cum_funding_usd, rows[CEX].cum_basis_usd) == (744.7, 662.2)
    assert rows[POOL].open_positions_count == 5 and rows[MICRO].open_positions_count == 0
    # No reading is not a zero.
    assert rows[CLV].cum_costs_usd is None and rows[CLV].fee_drag_ratio is None and rows[CLV].turnover_daily is None
    assert packet.cross_structure.yield_stack_issuers == mix
    held = {s.sleeve_id: s.current_weight for s in packet.sleeves}
    assert QuantToolset(packet).simulate_allocation(held)["issuer_exposure"]["axis"] == pytest.approx(0.45 * 0.37)
    anon, _names = anonymize_packet(packet)
    assert_anonymized_clean(anon)
    assert sorted(anon.cross_structure.yield_stack_issuers.values()) == sorted(mix.values())


def test_exported_synthetic_episodes_still_load_in_the_standalone_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its schema knows no "not reported": a null in the export would reject every episode."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks/quant_alloc_bench"))
    from quant_alloc_bench.schemas import Episode as BenchEpisode  # type: ignore[import-not-found]

    for episode in (*build_diagnostic_episodes(episodes_per_regime=1), *build_sequential_episodes(count=1, steps_per_episode=2)):
        assert BenchEpisode.model_validate_json(episode.model_dump_json()).steps[0].packet.sleeves[0].fee_drag_ratio == 0.0


@pytest.mark.parametrize("sleeve", [CEX, MICRO, POOL, CLV])
@pytest.mark.parametrize("shift", [0.05, -0.05])
def test_the_models_cost_estimate_is_the_executors(sleeve: str, shift: float) -> None:
    book = {YS: 0.45, T0: 0.35, CEX: 0.05, MICRO: 0.05, POOL: 0.05, CLV: 0.05}
    packet = _packet(book)
    assert ARENA["F"].policy is not None
    cfg = ARENA["F"].policy.configure(AutopilotConfig(**PROD_RULES))
    target = _move(book, **{sleeve: shift})
    charged = RebalanceCosts(cfg=cfg, sleeves=_sleeves(), gross_before_rebal=250_000.0).trading_cost_usd(target, book, 250_000.0)
    assert charged > 0.0 or (sleeve == MICRO and shift < 0.0)
    assert QuantToolset(packet).simulate_allocation(target)["rebalance_cost_usd"] == pytest.approx(charged, abs=1e-3)
    assert 250_000.0 * _rebalance_cost_frac(packet, book, target)[1] == pytest.approx(charged, abs=1e-3)
    # A packet recorded before the executor's notional was in it.
    old = packet.model_copy(update={"sleeves": [
        s.model_copy(update={"traded_notional_buy": None, "traded_notional_sell": None}) for s in packet.sleeves
    ]})  # fmt: skip
    assert QuantToolset(old).simulate_allocation(target)["rebalance_cost_usd"] == pytest.approx(charged, abs=1e-3)


# ---------------------------------------------------------------- the executor's rules


def _executed(root: Path, target: dict[str, float], state: dict[str, Any]) -> bool:
    spec = ARENA["F"]
    store = root / "book"
    write_json_atomic(store / "state.json", state)
    write_json_atomic(
        root / "hl_ai_council/decisions" / spec.id / "latest.json",
        {"valid_until_ms": NOW + 18 * HOUR, "action": "REBALANCE", "weights": target},
    )
    sleeves = _sleeves()
    # Shares of books that do not exist here: only the carry and event books of this portfolio are priced.
    del sleeves[POOL], sleeves[CLV]
    out = run_autopilot_tick(
        data_root=root,
        state_dir=store,
        cfg=AutopilotConfig(**PROD_RULES),
        now_ms=NOW,
        risk_policy=spec.policy,
        market_snapshot={**json.loads(json.dumps(MARKET)), "reserve_guard": {"blocked": False, "reason": "ok", "as_of_ms": NOW}},
        sleeve_snapshot=sleeves,
    )
    return bool(out["state"]["risk_telemetry"]["rebalanced_this_tick"])


@pytest.mark.parametrize(
    ("hours", "shifts", "reason"),
    [
        (13.0, {CEX: -0.04}, "below_band"),
        (13.0, {CEX: -0.055}, None),
        (13.0, {CEX: 0.02}, "below_band"),
        (13.0, {CEX: 0.035}, None),  # out of Tier-0 a smaller shift is enough
        (5.0, {CEX: 0.035}, None),  # ... after a shorter pause
        (2.0, {CEX: 0.035}, "cooldown"),
        (5.0, {CEX: -0.055}, "cooldown"),
        (13.0, {CEX: -0.05, MICRO: 0.05}, None),
    ],
)
def test_the_packet_says_what_the_executor_will_do(
    tmp_path: Path, hours: float, shifts: dict[str, float], reason: str | None
) -> None:
    book = {T0: 0.60, CEX: 0.25, MICRO: 0.15}
    state = {
        "net_equity_usd": 250_000.0, "starting_capital_usd": 250_000.0, "gross_equity_usd": 250_000.0,
        "actual_weights": book, "target_weights": book, "sleeve_trade_ms": {},
        "sleeve_allocations_usd": {k: 250_000.0 * v for k, v in book.items()},
        "last_sleeve_equities": {CEX: 1e5, MICRO: 1e5},
        "last_tick_ms": NOW - HOUR, "last_rebalance_ms": int(NOW - hours * HOUR),
    }  # fmt: skip
    target = _move(book, **shifts)
    said = QuantToolset(_packet(book, state=state)).simulate_allocation(target)["execution"]
    assert said["reason"] == reason
    assert _executed(tmp_path, target, state) is said["will_trade"] is (reason is None)


def test_a_sale_of_the_stack_waits_a_day_after_its_purchase() -> None:
    state = {"last_rebalance_ms": NOW - 20 * HOUR, "sleeve_trade_ms": {YS: {"buy": NOW - 20 * HOUR}}}
    # Selling the stack for something that earns more: only the lock is left in the way.
    cheap = {**_packet(state=state).model_dump()}
    for row in cheap["sleeves"]:
        if row["sleeve_id"] == CEX:
            row["expected_apr_pct"] = 60.0
    packet = FundStatePacket.model_validate(cheap)
    said = QuantToolset(packet).simulate_allocation(_move(BOOK, **{YS: -0.08, CEX: 0.08}))["execution"]
    assert (said["reason"], said["hours_until_trade"]) == ("yield_stack_bought_recently", 4.0)
    # And a sale that only loses yield is never executed.
    loss = QuantToolset(packet).simulate_allocation(_move(BOOK, **{YS: -0.08}))["execution"]
    assert loss["reason"] == "yield_stack_sale_does_not_pay_back"


class _Model:
    provider, model = "claude", "test"

    def __init__(self, weights: dict[str, float]) -> None:
        self.weights = weights
        self.prompts: list[str] = []

    def generate_with_tools(self, *, system_prompt: str, user_prompt: str, **_kw: Any) -> LLMCallResult:
        self.prompts.append(system_prompt)
        answer = {"action": "REBALANCE", "target_weights": self.weights, "expected_net_gain_bps_7d": 1.0,
                  "rationale_summary": "trim"}  # fmt: skip
        return LLMCallResult(provider=self.provider, model=self.model, content="x", parsed_json=answer)


def _council(packet: FundStatePacket, model: _Model) -> CouncilRunResult:
    return run_three_stage_council(packet, model, model, model)


def _median(packet: FundStatePacket, model: _Model) -> CouncilRunResult:
    vote = CouncilRunResult(
        strategy_kind="solo", packet_hash="p", final_decision=DecisionOutput(action="REBALANCE", target_weights=model.weights)
    )
    return run_median_blend(packet, [vote, vote])


@pytest.mark.parametrize("run", [run_solo, _council, _median])
def test_a_shift_the_executor_never_trades_is_recorded_as_hold(run: Callable[..., CouncilRunResult]) -> None:
    packet = _packet(state={"last_rebalance_ms": NOW - 30 * HOUR})
    small = run(packet, _Model(_move(BOOK, **{MICRO: -0.02})))
    assert small.final_decision.action == "HOLD" and small.fallback_reason is None and small.safety_passed
    assert small.final_decision.target_weights == hold_weights(packet)
    assert "below_rebalance_band" in small.final_decision.risk_flags
    model = _Model(_move(BOOK, **{MICRO: -0.08, CEX: 0.08}))
    big = run(packet, model)
    assert big.final_decision.risk_flags == [] or "below_rebalance_band" not in big.final_decision.risk_flags
    if run is not _council:  # the council's own gain-to-cost rule may still hold it
        assert big.final_decision.action == "REBALANCE"
    assert all("min_shift" in prompt and "will_trade" in prompt for prompt in model.prompts)


# ---------------------------------------------------------------- champion, Gemini, prices


def test_violations_of_a_finished_period_do_not_bar_an_arm_from_the_title(tmp_path: Path) -> None:
    reset = NOW - 20 * DAY_MS
    rows = {
        arm: {"daily_excess_usd": [1.0] * 16, "excess_usd": usd, "double_cost_excess_usd": usd, "max_drawdown_pct": 0.1}
        for arm, usd in (("A", 10.0), ("G", 300.0))
    }
    champion, arm_g = ARENA["L"], ARENA["G"]
    folder = tmp_path / "hl_ai_council/decisions" / arm_g.id
    write_json_atomic(folder / "latest.json", {"valid_until_ms": NOW + HOUR, "safety_passed": True, "weights": BOOK})

    def selected(violation_ms: int, **summary: Any) -> str | None:
        write_json_atomic(cohort_summary_path(tmp_path, AI_ARENA_COHORT), {"profiles": rows, **summary})
        doc = {"generated_at_ms": violation_ms, "safety_passed": False, "fallback_reason": "safety_violation:xs_cap_exceeded"}
        (folder / "audit.jsonl").write_text(json.dumps(doc) + "\n", encoding="utf-8")
        return select_arena_champion(
            tmp_path, portfolio_id=champion.id, policy=champion.policy, candidate_specs=[arm_g], now_ms=NOW  # type: ignore[arg-type]
        ).selected_portfolio_id

    assert selected(reset - HOUR, cohort_reset_ms=reset) == arm_g.id
    assert selected(reset + HOUR, cohort_reset_ms=reset) is None
    assert selected(reset - HOUR) is None  # no period: every recorded decision counts


def test_precomputed_figures_are_not_shown_as_the_models_tool_calls() -> None:
    _outputs, records = gemini_cli._precompute_toolset_records(QuantToolset(_packet()))
    stage = {"stage": "solo", "provider": "gemini", "model": "m", "tool_calls": [r.model_dump() for r in records]}
    shown = _sanitize_decision({"action": "HOLD", "stages": [stage]})
    assert shown is not None and len(records) == 4
    assert shown["stages"][0]["tool_calls_count"] == 0
    assert all(tc["precomputed"] for tc in shown["stages"][0]["tool_calls"])
    stage["tool_calls"] = [{"name": "simulate_allocation"}]  # a call of the model itself, as recorded before
    again = _sanitize_decision({"action": "HOLD", "stages": [stage]})
    assert again is not None and again["stages"][0]["tool_calls_count"] == 1


def test_the_gemini_cli_gets_no_key_of_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = ("CROWDCENT_API_KEY", "UW_API_KEY", "DEFILLAMA_API_KEY", "HL_AUTH_SECRET", "ADDED_NEXT_YEAR_TOKEN")
    for key in keys:
        monkeypatch.setenv(key, "dummy")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:3128")
    env = gemini_cli.build_scrubbed_gemini_cli_env()
    assert not set(keys) & set(env)
    assert env["PATH"] == os.environ["PATH"] and env["HTTPS_PROXY"] == "http://proxy:3128"


@pytest.mark.parametrize(
    ("client", "body"),
    [
        (
            providers.OpenAIClient("gpt", "gpt-6.3-astra", "k"),
            {"usage": {"input_tokens": 70_000, "input_tokens_details": {"cached_tokens": 50_000}, "output_tokens": 1_000},
             "output": [{"type": "message", "content": [{"type": "output_text", "text": "{}"}]}]},
        ),
        (
            providers.AnthropicClient("claude", "claude-opus-5-5", "k"),
            {"usage": {"input_tokens": 20_000, "cache_read_input_tokens": 50_000, "output_tokens": 1_000},
             "content": [{"type": "text", "text": "{}"}]},
        ),
    ],
)  # fmt: skip
def test_a_successful_answer_is_priced_with_its_cache_discount(
    monkeypatch: pytest.MonkeyPatch, client: Any, body: dict[str, Any]
) -> None:
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=body))
    monkeypatch.setattr(providers, "make_client", lambda **_: httpx.Client(transport=transport))
    res = client.generate_with_tools(system_prompt="s", user_prompt="u", toolset=QuantToolset(_packet()))
    assert res.error is None and res.cached_input_tokens == 50_000
    full = providers._estimate_cost_usd(client.provider, 70_000, 1_000, model=client.model)
    paid = providers._estimate_cost_usd(client.provider, 70_000, 1_000, model=client.model, cached_input_tokens=50_000)
    assert res.estimated_cost_usd == paid < full
