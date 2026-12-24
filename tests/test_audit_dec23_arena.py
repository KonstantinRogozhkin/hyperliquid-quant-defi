"""Regressions of the 2026-12-23 audit, part three: AI Arena packets, one comparison period, study continuity."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hl_quant.autopilot.ai_council.arena_view import _period_stats, _read_audit_stats
from hl_quant.autopilot.ai_council.champion import _count_safety_violations
from hl_quant.autopilot.ai_council.packet import _corr_matrix, build_fund_state_packet
from hl_quant.autopilot.ai_council.tools import QuantToolset
from hl_quant.autopilot.ai_council.validator import validate_allocation
from hl_quant.autopilot.ai_council import worker as council_worker
from hl_quant.autopilot.config import AutopilotConfig
from hl_quant.autopilot.portfolios import runner as runner_mod
from hl_quant.autopilot.portfolios.excess import COST_COLUMNS, common_ticks, daily_excess
from hl_quant.autopilot.portfolios.funding_study import FUNDING_ARMS, funding_report
from hl_quant.autopilot.portfolios.runner import run_portfolio_ticks, write_tick_snapshot
from hl_quant.autopilot.portfolios.spec import load_portfolio_specs
from hl_quant.autopilot.risk_budget import DAY_MS, NEUTRAL
from hl_quant.common.io import read_json_safe, write_json_atomic
from hl_quant.common.jsonl_log import append_jsonl
from hl_quant.common.portfolio_store import portfolio_store

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
HOUR = 3_600_000
T0 = 20_500 * DAY_MS + HOUR
MARKET = {
    "closes": {"BTC": [100.0 + i for i in range(75)], "ETH": [50.0 - i / 10 for i in range(75)]},
    "mids": {"BTC": 175.0, "ETH": 42.0},
    "funding": {"BTC": 10.0, "ETH": -5.0},
}
VR = "xs_funding_vr_paper"


# --------------------------------------------------------------------------- packets and caps


def _packet(weights: dict[str, float], exposures: dict[str, dict[str, float]]) -> Any:
    return build_fund_state_packet(
        sleeves={k: {"active": True, "apr_pct": 5.0} for k in weights},
        state={"net_equity_usd": 250_000.0, "actual_weights": weights},
        cfg=AutopilotConfig(),
        policy=replace(NEUTRAL, xs_cap=0.40, coin_cap=0.02, net_delta_cap=0.03),
        sleeve_exposures=exposures,
    )


def test_packet_shows_only_the_coins_the_portfolio_holds() -> None:
    exposures = {VR: {"HYPE": 0.10, "XRP": -0.12}, "cex_dex_paper": {"INIT": 0.001}}
    without = _packet({VR: 0.0, "cex_dex_paper": 0.2, "tier0_lending_reserve": 0.8}, exposures)
    assert without.cross_structure.top_coin_net_exposure == {"INIT": 0.0002}
    holding = _packet({VR: 0.1, "cex_dex_paper": 0.0, "tier0_lending_reserve": 0.9}, exposures)
    assert holding.cross_structure.top_coin_net_exposure == {"XRP": -0.012, "HYPE": 0.01}  # shares of NAV


def test_coin_and_net_delta_caps_reach_the_model() -> None:
    exposures = {VR: {"HYPE": 0.15, "XRP": -0.05}}
    packet = _packet({VR: 0.05, "tier0_lending_reserve": 0.95}, exposures)
    within = {VR: 0.10, "tier0_lending_reserve": 0.90}
    assert validate_allocation(within, packet).valid
    over = {VR: 0.20, "tier0_lending_reserve": 0.80}  # HYPE 3% > 2%
    sim = QuantToolset(packet).simulate_allocation(over)
    assert sim["valid"] is False and any(v.startswith("coin_cap_exceeded") for v in sim["violations"])
    assert sim["top_coin_exposure"]["HYPE"] == pytest.approx(0.03)
    tilted = _packet({VR: 0.05, "tier0_lending_reserve": 0.95}, {VR: {f"C{i}": 0.1 for i in range(4)}})
    assert any(v.startswith("net_delta_cap_exceeded") for v in validate_allocation({VR: 0.15, "tier0_lending_reserve": 0.85}, tilted).violations)


def test_holding_a_book_that_drifted_over_a_cap_is_no_violation() -> None:
    packet = _packet({VR: 0.16, "tier0_lending_reserve": 0.84}, {VR: {"HYPE": 0.15}})  # 2.4% held, cap 2%
    assert validate_allocation({VR: 0.16, "tier0_lending_reserve": 0.84}, packet).valid
    assert validate_allocation({VR: 0.1605, "tier0_lending_reserve": 0.8395}, packet).valid  # rounding by the model
    assert validate_allocation({VR: 0.15, "tier0_lending_reserve": 0.85}, packet).valid
    assert not validate_allocation({VR: 0.17, "tier0_lending_reserve": 0.83}, packet).valid


def test_worker_gives_each_arm_its_own_book(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_tick_snapshot(tmp_path, ts_ms=T0, market=MARKET, cfg=AutopilotConfig())
    write_json_atomic(
        tmp_path / "hl_xs_funding_vr_paper/state.json",
        {"equity_usd": 50_000.0, "positions": {"HYPE": {"coin": "HYPE", "signed_notional_usd": 5_000.0}}},
    )
    # The live fund holds the XS book; the Gemini arm does not, the Claude arm does.
    write_json_atomic(tmp_path / "hl_autopilot/state.json", {"net_equity_usd": 250_000.0, "actual_weights": {VR: 0.2, "tier0_lending_reserve": 0.8}})
    for arm, vr in (("arena_llm_gemini", 0.0), ("arena_llm_claude", 0.1)):
        weights = {VR: vr, "tier0_lending_reserve": 1.0 - vr}
        write_json_atomic(portfolio_store(tmp_path, arm).state, {"net_equity_usd": 250_000.0, "actual_weights": weights})
    seen: dict[str, Any] = {}

    def record(packet: Any, client: Any, *, role_name: str, **_kw: Any) -> Any:
        seen[role_name] = packet
        raise RuntimeError("packet captured")

    class _Client:
        provider = "x"

    monkeypatch.setattr(council_worker, "run_solo", record)
    specs = {s.id: s for s in load_portfolio_specs(CONFIG)}
    for arm, expected in (("arena_llm_gemini", {}), ("arena_llm_claude", {"HYPE": 0.01})):
        monkeypatch.setattr(council_worker, "load_portfolio_specs", lambda _root, arm=arm: [specs[arm]])
        with pytest.raises(RuntimeError, match="packet captured"):
            council_worker.run_ai_council_tick(
                tmp_path, config_root=CONFIG, now_ms=T0, force=True, clients={specs[arm].policy.model_id: _Client()}
            )
        packet = seen[specs[arm].policy.model_id]
        assert packet.cross_structure.top_coin_net_exposure == expected
        assert next(s for s in packet.sleeves if s.sleeve_id == VR).coin_exposures == {"HYPE": 0.1}


def test_correlations_compare_the_same_calendar_days() -> None:
    rng = np.random.default_rng(3)
    moves = rng.normal(0.0, 0.01, 40)
    day = [f"2026-11-{i + 1:02d}" if i < 30 else f"2026-12-{i - 29:02d}" for i in range(40)]
    # The same book, but the second one stopped a day earlier: tails are one day apart.
    tracks = {"a": moves, "b": moves[:-1]}
    dated = {"a": dict(zip(day, moves, strict=True)), "b": dict(zip(day[:-1], moves[:-1], strict=True))}
    assert _corr_matrix(tracks, 30)[0]["a"]["b"] < 0.5
    assert _corr_matrix(tracks, 30, dated)[0]["a"]["b"] > 0.85


# --------------------------------------------------------------------------- one period in the leaderboard


def test_leaderboard_percentages_cover_the_same_period_as_the_dollars() -> None:
    row = {"return_pct": -0.18, "excess_vs_tier0_pct": -0.27, "apy_pct": -9.0, "sharpe": -3.0}
    prof = {"capital_usd": 249_400.0, "net_pnl_usd": 105.0, "excess_usd": 67.89, "first_ms": T0, "last_ms": T0 + DAY_MS,
            "daily_excess_usd": [67.0]}
    stats = _period_stats(prof, row)
    assert stats["return_pct"] == pytest.approx(0.0421, abs=1e-4)
    assert stats["excess_vs_tier0_pct"] == pytest.approx(0.0272, abs=1e-4)
    assert stats["apy_pct"] is None and stats["sharpe"] is None  # one day is not a rate
    longer = _period_stats({**prof, "last_ms": T0 + 10 * DAY_MS, "daily_excess_usd": [5.0, 9.0] * 5}, row)
    assert longer["apy_pct"] == pytest.approx(1.55, abs=0.02) and longer["sharpe"] > 0
    assert _period_stats({}, row) == row  # a summary written before this field


def test_audit_counters_survive_a_log_rotation(tmp_path: Path) -> None:
    path = tmp_path / "hl_ai_council/decisions/arm/audit.jsonl"
    for i in range(6):
        doc = {"action": "HOLD", "generated_at_ms": T0 + i, "safety_passed": i != 0,
               "fallback_reason": "safety_violation:xs_cap_exceeded:0.5>0.2" if i == 0 else None, "pad": "x" * 200}
        append_jsonl(path, [json.dumps(doc)], max_bytes=1_000, keep=2)
    assert path.with_name("audit.jsonl.1").is_file()
    stats = _read_audit_stats(tmp_path, "arm")
    assert stats["decisions"] == 6 and stats["safety_violations"] == 1
    assert stats["recent_decisions"][0]["generated_at_ms"] == T0 + 5
    assert _count_safety_violations(tmp_path, "arm") == 1


# --------------------------------------------------------------------------- studies


def _ledger(days: float, *, rate: float) -> pd.DataFrame:
    ts = np.arange(0, int(days * DAY_MS) + 1, HOUR)
    return pd.DataFrame(
        {
            "tick_ms": ts, "config_hash": "v", "tier0_lending_apr_pct": 5.0, "net_directional_exposure_pct": 0.1,
            "net_equity_usd": 250_000 + ts / DAY_MS * rate, **dict.fromkeys(COST_COLUMNS, 0.0),
            "overlay_rebal_cost_usd": 0.0, "rebalance_cost_usd": 0.5, "fund_sleeve_fees_usd": 0.1,
            "fund_fee_coverage_complete": True,
        }
    )


def _write_study(root: Path, ledgers: dict[str, pd.DataFrame]) -> None:
    for pid, ticks in ledgers.items():
        store, last = portfolio_store(root, pid), int(ticks.tick_ms.max())
        write_json_atomic(store.state, {"last_tick_ms": last, "net_equity_usd": 250_000.0, "sleeve_allocations_usd": {}})
        write_json_atomic(store.netting_snapshot, {"observed_at_ms": last, "net_delta_vector": {"BTC": 100}})
        ticks.to_parquet(store.ticks)


def _urgent(ticks: pd.DataFrame, at_ms: int) -> pd.DataFrame:
    extra = ticks[ticks.tick_ms <= at_ms].tail(1).assign(tick_ms=at_ms, rebalance_cost_usd=7.0)
    return pd.concat([ticks, extra]).sort_values("tick_ms", ignore_index=True)


def test_an_urgent_tick_of_one_arm_does_not_reset_the_study(tmp_path: Path) -> None:
    now = 12 * DAY_MS
    ledgers = {pid: _ledger(12, rate=10.0 * i) for i, pid in enumerate(FUNDING_ARMS)}
    # One arm ticks alone five minutes before a midnight, and again after the last shared tick.
    late = 6 * DAY_MS - 5 * 60_000
    ledgers["funding_vr5"] = _urgent(_urgent(ledgers["funding_vr5"], late), now + 600_000)
    _write_study(tmp_path, ledgers)
    report = funding_report(tmp_path, now)
    assert report["complete"] is True and report["days"] == 11
    assert set(report["current"]) == set(FUNDING_ARMS)
    assert report["current"]["funding_vr5"]["coin_net_pct"]  # its newer book, not a refusal
    assert report["windows"]["11"]["funding_vr5"]["physical_rebalance_usd"] == pytest.approx(11 * 24 * 0.5 + 7.0)


def test_a_missed_run_keeps_the_completed_days(tmp_path: Path) -> None:
    now = 12 * DAY_MS + 6 * HOUR
    ledgers = {pid: _ledger(12.25, rate=1.0) for pid in FUNDING_ARMS}
    ledgers["funding_mix"] = ledgers["funding_mix"].iloc[:-1]
    _write_study(tmp_path, ledgers)
    report = funding_report(tmp_path, now)
    assert report["complete"] is False and "current" not in report
    assert report["days"] == 11


def test_marks_close_every_arm_at_the_same_tick() -> None:
    a = _ledger(4, rate=0.0)
    b = _urgent(a, 2 * DAY_MS - 60_000)
    marks = common_ticks([a, b])
    own, shared = daily_excess(b)[1], daily_excess(b, marks=marks)[1]
    assert own["close_ms"] == 2 * DAY_MS - 60_000
    assert shared["close_ms"] == daily_excess(a)[1]["close_ms"] == 2 * DAY_MS - HOUR


# --------------------------------------------------------------------------- interrupted runs


def test_a_rerun_after_an_interruption_reads_the_first_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    child = tmp_path / "hl_stat_arb_paper/state.json"
    write_json_atomic(child, {"config_hash": "first"})
    specs = [s for s in load_portfolio_specs(CONFIG) if s.id in {"trial_a", "trial_b", "trial_c"}]
    real, seen = runner_mod.run_autopilot_tick, {}

    def tick(**kw: Any) -> Any:
        pid = kw["state_dir"].name
        if pid == "trial_b" and "killed" not in seen:
            seen["killed"] = True
            raise KeyboardInterrupt  # the deploy stops the worker between two arms
        seen.setdefault(pid, read_json_safe(kw["data_root"] / "hl_stat_arb_paper/state.json")["config_hash"])
        return real(**kw)

    monkeypatch.setattr(runner_mod, "run_autopilot_tick", tick)
    with pytest.raises(KeyboardInterrupt):
        run_portfolio_ticks(tmp_path, AutopilotConfig(), MARKET, specs, now_ms=T0)
    write_json_atomic(child, {"config_hash": "fifteen minutes later"})
    results = run_portfolio_ticks(tmp_path, AutopilotConfig(), MARKET, specs, now_ms=T0)
    assert results["trial_a"]["status"] == "duplicate_tick_skipped"
    assert results["trial_b"]["status"] == results["trial_c"]["status"] == "ok"
    assert {seen[p] for p in ("trial_a", "trial_b", "trial_c")} == {"first"}
    assert not list((tmp_path / "hl_portfolios").glob(".frozen-*"))


def test_inputs_of_an_abandoned_snapshot_are_dropped(tmp_path: Path) -> None:
    stale = tmp_path / "hl_portfolios" / f".frozen-run-{T0 - HOUR}"
    stale.mkdir(parents=True)
    with runner_mod.run_inputs(tmp_path, dict(MARKET), now_ms=T0) as (frozen, _finished):
        assert not stale.exists() and frozen.is_dir()
    assert frozen.is_dir()  # not finished: kept for the retry
