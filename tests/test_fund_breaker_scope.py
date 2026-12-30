"""What stops the live paper fund, what stops its books and what stops Testnet only (owner's decision of 2026-12-24)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import pytest

from hl_quant import hl_autopilot as ap
from hl_quant import hl_circuit_breaker as cb
from hl_quant import hl_testnet_executor as ex
from hl_quant.apps.entry_halt import stop_entries
from hl_quant.apps.low_latency_runner import LowLatencyExecutionRunner
from hl_quant.apps.testnet_executor import cycle
from hl_quant.execution.breaker_freshness import MAX_EVALUATION_AGE_MS
from hl_quant.execution.fund_halt import TESTNET_ACCOUNT_CODES, fund_entry_halt
from hl_quant.execution.testnet.cycle import rebalance
from hl_quant.execution.testnet.two_leg import first_leg
from hl_quant.risk import violations

T0 = 1_798_128_000_000
MIN = 60_000
CRASH = {"h6_events": [{"coin": "BTC", "alert": True, "stress_type": "CRASH_BOOK_STRESS"}]}
RISK: dict[str, dict[str, Any]] = {
    "drawdown_kill_switch": {"drawdown_pct": 11.0, "kill_switch_drawdown_pct": 5.0},
    "corrupt_drawdown_pct": {"drawdown_pct": "broken"},
    "capital_floor_breach": {"drawdown_pct": 1.0, "capital_floor_headroom_pct": -0.5},
    "mark_oracle_divergence": {"drawdown_pct": 1.0, "max_mark_oracle_dev_pct": 9.0},
}


def _write(root: Path, name: str, doc: dict[str, Any]) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _testnet(root: Path, code: str | None) -> None:
    _write(root, "hl_testnet_risk/latest.json", RISK.get(code or "", {"drawdown_pct": 0.5}))
    _write(root, "hl_reconciliation/latest.json", {"ok": code != "reconciliation_drift", "breaches": ["pos_drift:ETH"]})


def _market(root: Path, *, crash: bool, at: int = T0) -> None:
    _write(root, "hl_onchain_events/latest_snapshot.json", {**(CRASH if crash else {"h6_events": []}), "ts_ms": at})


def _fund(root: Path, now_ms: int) -> tuple[bool, str]:
    return cb.is_entries_halted(root, now_ms=now_ms, fund=True)


@pytest.mark.parametrize("code", sorted(TESTNET_ACCOUNT_CODES))
def test_testnet_trouble_stops_testnet_but_neither_the_fund_nor_a_book(tmp_path: Path, code: str) -> None:
    _testnet(tmp_path, code)
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0)
    assert cb.is_entries_halted(tmp_path, now_ms=T0) == (True, code)
    runner = SimpleNamespace(data_root=tmp_path, _cb_stat_cache=None)
    assert LowLatencyExecutionRunner._check_circuit_breaker(runner, T0) == (True, code)  # type: ignore[arg-type]
    assert _fund(tmp_path, T0) == (False, "")
    state: dict[str, Any] = {}
    assert stop_entries(state, tmp_path / "book", T0) is False and state == {}


def test_every_testnet_reason_of_the_evaluation_is_listed() -> None:
    """A new check of the Testnet account that is not on the list would start to stop the fund."""
    source = "".join(inspect.getsource(module) for module in (cb, violations))
    raised = re.findall(r'"source": "(?:testnet_risk|reconciliation)", "code": "(\w+)"', source)
    assert set(raised) == TESTNET_ACCOUNT_CODES == set(RISK) | {"reconciliation_drift"}


@pytest.mark.parametrize("source", ["h6", "nav_guard"])
def test_market_and_fund_reasons_stop_the_fund_and_the_books(tmp_path: Path, source: str) -> None:
    if source == "h6":
        _market(tmp_path, crash=True)
    else:
        _write(tmp_path, "hl_autopilot/state.json", {"risk_telemetry": {"nav_guard_triggered": True, "nav_guard_reason": "jump"}})
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0)
    halted, code = _fund(tmp_path, T0)
    assert halted and code == ("h6_critical_stress" if source == "h6" else "nav_guard_triggered")
    state: dict[str, Any] = {}
    assert stop_entries(state, tmp_path / "book", T0) is True
    assert state["entry_halt"] == {"reason": code, "since_ms": T0}
    assert state["gate_rejections"] == {"circuit_breaker": 1}
    # The start of the halt survives the next ticks, and the note goes away with the halt.
    stop_entries(state, tmp_path / "book", T0 + 30 * MIN)
    assert state["entry_halt"]["since_ms"] == T0
    cb.clear_circuit_breaker(tmp_path, now_ms=T0 + 31 * MIN)
    assert stop_entries(state, tmp_path / "book", T0 + 32 * MIN) is False and "entry_halt" not in state


def test_testnet_halt_does_not_keep_an_ended_market_stress_for_the_fund(tmp_path: Path) -> None:
    """The latch holds every reason until the operator clears it; the fund waits out only the market pause."""
    _testnet(tmp_path, "drawdown_kill_switch")
    _market(tmp_path, crash=True)
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0)
    assert _fund(tmp_path, T0) == (True, "h6_critical_stress")
    _market(tmp_path, crash=False, at=T0 + 30 * MIN)
    _testnet(tmp_path, None)
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0 + 30 * MIN)
    assert _fund(tmp_path, T0 + 30 * MIN) == (True, "h6_critical_stress")
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0 + 61 * MIN)
    assert _fund(tmp_path, T0 + 61 * MIN) == (False, "")
    halted, codes = cb.is_entries_halted(tmp_path, now_ms=T0 + 61 * MIN)
    assert halted and codes == "drawdown_kill_switch,h6_critical_stress"  # Testnet waits for the operator


def test_testnet_divergence_does_not_cut_the_market_pause_short(tmp_path: Path) -> None:
    _market(tmp_path, crash=True)
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0)
    _market(tmp_path, crash=False, at=T0 + 45 * MIN)
    _testnet(tmp_path, "mark_oracle_divergence")
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0 + 10 * MIN)
    assert cb.is_entries_halted(tmp_path, now_ms=T0 + 10 * MIN) == (True, "mark_oracle_divergence")
    assert _fund(tmp_path, T0 + 10 * MIN) == (True, "h6_critical_stress")
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0 + 61 * MIN)
    assert _fund(tmp_path, T0 + 61 * MIN) == (False, "")


@pytest.mark.parametrize("reasons", [[], [{"code": "operator"}], ["text"]])
def test_an_unknown_or_unexplained_latch_stops_the_fund_until_it_is_cleared(tmp_path: Path, reasons: list[Any]) -> None:
    _write(
        tmp_path,
        "circuit_breaker.json",
        {"tripped": True, "severity": "halted", "manual_ack_required": True, "reasons": reasons, "evaluated_at_ms": T0},
    )
    assert _fund(tmp_path, T0)[0] is True
    for hours in (1, 30):
        now = T0 + hours * 60 * MIN
        cb.evaluate_global_circuit_breaker(tmp_path, now_ms=now)
        assert _fund(tmp_path, now)[0] is True
    cb.clear_circuit_breaker(tmp_path, now_ms=T0 + 31 * 60 * MIN)
    assert _fund(tmp_path, T0 + 31 * 60 * MIN) == (False, "")


def test_a_latch_set_by_hand_in_an_evaluated_file_stops_the_fund(tmp_path: Path) -> None:
    _testnet(tmp_path, "drawdown_kill_switch")
    doc = cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0)
    assert _fund(tmp_path, T0) == (False, "")
    _write(tmp_path, "circuit_breaker.json", {**doc, "reasons": [*doc["reasons"], {"code": "operator"}]})
    assert _fund(tmp_path, T0) == (True, "operator")
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0 + 120 * MIN)
    assert _fund(tmp_path, T0 + 120 * MIN) == (True, "operator")


def test_a_book_renews_a_stale_evaluation_instead_of_stopping(tmp_path: Path) -> None:
    """With Testnet and MM jobs down nobody evaluates the breaker: that alone must not stop every book."""
    _market(tmp_path, crash=False)
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0)
    late = T0 + MAX_EVALUATION_AGE_MS + MIN
    assert _fund(tmp_path, late) == (True, "stale_circuit_breaker_evaluation")
    _market(tmp_path, crash=False, at=late)
    assert fund_entry_halt(tmp_path, late) == ""
    assert _fund(tmp_path, late) == (False, "")  # the fund's own tick profits from it
    _market(tmp_path, crash=True, at=late + MAX_EVALUATION_AGE_MS)
    assert fund_entry_halt(tmp_path, late + MAX_EVALUATION_AGE_MS + MIN) == "h6_critical_stress"


def test_a_corrupt_latch_stops_the_books_and_a_missing_one_does_not(tmp_path: Path) -> None:
    assert fund_entry_halt(tmp_path, T0) == "" and not (tmp_path / "circuit_breaker.json").exists()
    (tmp_path / "circuit_breaker.json").write_text("{", encoding="utf-8")
    assert fund_entry_halt(tmp_path, T0) == "corrupt_circuit_breaker_state"


@pytest.mark.parametrize(("code", "deployed"), [("drawdown_kill_switch", True), ("h6_critical_stress", False)])
def test_the_fund_tick_ignores_the_testnet_account_only(tmp_path: Path, code: str, deployed: bool) -> None:
    _testnet(tmp_path, code)
    _market(tmp_path, crash=code == "h6_critical_stress")
    cb.evaluate_global_circuit_breaker(tmp_path, now_ms=T0)
    closes = {"BTC": [80_000.0 + i * 200.0 for i in range(60)], "ETH": [2_500.0 + i * 10.0 for i in range(60)]}
    state = ap.run_autopilot_tick(data_root=tmp_path, now_ms=T0, daily_closes=closes)["state"]
    assert state["risk_telemetry"]["circuit_breaker_halted"] is not deployed
    assert (state["sleeve_allocations_usd"]["tier0_lending_reserve"] < 249_999.0) is deployed


def test_testnet_executor_still_reads_the_whole_latch() -> None:
    for module in (rebalance, first_leg, cycle):  # every place of the executor that asks the breaker
        source = inspect.getsource(module)
        assert "is_entries_halted(" in source and "fund=True" not in source
    for module in (ex, *ex._IMPLEMENTATION_MODULES):
        source = inspect.getsource(module)
        assert "fund=True" not in source and "fund_entry_halt" not in source, module.__name__
