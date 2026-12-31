"""One broken record of an artifact must not take a whole diagnostics report down."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import pytest

from hl_quant.diagnostics.telemetry.metrics_bundle import build_metrics_diagnostics_bundle
from hl_quant.metrics import render_prometheus_metrics
from hl_quant.api.schemas import SystemInvariantModel
from hl_quant.common.degradation import degradation_counts
from hl_quant.diagnostics import doctor
from hl_quant.diagnostics.doctor import evaluate_system_invariants
from hl_quant.diagnostics.invariants import INVARIANT_CHECKS, context
from hl_quant.diagnostics.reconciliation import build_doctor_diagnostics_payload
from hl_quant.diagnostics.telemetry.gates import build_gates_diagnostics_payload
from hl_quant.hl_counterfactual import evaluate_counterfactuals

NOW_MS = 1_798_500_000_000
HOUR_MS = 3_600_000


def _write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


# --------------------------------------------------------------------------- gate report


@pytest.mark.parametrize("broken", [7, "text", ["a", 1], True, None])
def test_gate_report_skips_a_counterfactual_that_is_not_a_record(tmp_path: Path, broken: Any) -> None:
    good = {
        "strategy_id": "cross_dex_paper",
        "symbol": "ETH",
        "venue": "lighter",
        "ts_ms": NOW_MS - 30 * HOUR_MS,
        "evaluated_at_ms": NOW_MS - 6 * HOUR_MS,
        "shadow_net_pnl_24h_bps": 4.0,
        "avg_apr_24h_pct": 25.0,
        "reason": "payback_gate",
    }
    _write(tmp_path / "hl_cross_dex_paper" / "state.json", {"last_tick_ms": NOW_MS, "positions": {}})
    _write(tmp_path / "hl_counterfactual" / "latest.json", {"rejected_gates": {"broken": broken, "good": good}})

    scorecard = build_gates_diagnostics_payload(tmp_path, window="24h")["rejected_counterfactual_24h"]

    assert [(item["symbol"], item["shadow_net_pnl_24h_bps"]) for item in scorecard["items"]] == [("ETH", 4.0)]
    assert scorecard["evaluated_count"] == 1


@pytest.mark.parametrize("broken", [7, "text", ["a", 1], True])
def test_the_writer_of_the_counterfactuals_drops_a_broken_record(tmp_path: Path, broken: Any) -> None:
    """The file is cut to the newest 200 trades and 100 gates by time: one bad record stopped the job for good."""
    trades = {f"t{i}": {"closed_at_ms": NOW_MS - i * HOUR_MS} for i in range(201)}
    gates = {f"g{i}": {"ts_ms": NOW_MS - i * HOUR_MS} for i in range(101)}
    latest = tmp_path / "hl_counterfactual" / "latest.json"
    _write(latest, {"post_exit_trades": {"broken": broken, **trades}, "rejected_gates": {"broken": broken, **gates}})

    evaluate_counterfactuals(tmp_path, now_ms=NOW_MS)

    saved = json.loads(latest.read_text(encoding="utf-8"))
    assert list(saved["post_exit_trades"]) == [f"t{i}" for i in range(200)]
    assert list(saved["rejected_gates"]) == [f"g{i}" for i in range(100)]


def test_the_writer_drops_a_broken_record_from_a_short_file_too(tmp_path: Path) -> None:
    latest = tmp_path / "hl_counterfactual" / "latest.json"
    good = {"ts_ms": NOW_MS, "shadow_net_pnl_24h_bps": 4.0}
    _write(latest, {"post_exit_trades": [1, 2], "rejected_gates": {"broken": 7, "good": good}})

    result = evaluate_counterfactuals(tmp_path, now_ms=NOW_MS)

    assert (result["post_exit_trades"], result["rejected_gates"]) == ({}, {"good": good})


# --------------------------------------------------------------------------- Doctor


def _trade(**fields: Any) -> dict[str, Any]:
    return {
        "status": "closed",
        "strategy_id": "micro_alpha_paper",
        "pair": "ETH",
        "opened_at_ms": NOW_MS - 2 * HOUR_MS,
        "closed_at_ms": NOW_MS - HOUR_MS,
        **fields,
    }


def _evaluate(root: Path, *trades: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[Any]]:
    invariants, summary, anomalies = evaluate_system_invariants(
        root,
        now_ms=NOW_MS,
        trades_payload={"trades": list(trades)},
        autopilot_attr={"unattributed_pnl_usd": 0.0, "sleeves": [], "rebalances": []},
    )
    return {inv["id"]: inv for inv in invariants}, summary, anomalies


@pytest.mark.parametrize("broken", ["late", 7, ["a"], True])
def test_a_broken_event_timing_does_not_hide_the_late_trade_next_to_it(tmp_path: Path, broken: Any) -> None:
    _write(tmp_path / "hl_micro_alpha_paper" / "state.json", {"last_tick_ms": NOW_MS, "equity_usd": 25_000.0})
    late_and_unhedged = {"opened_lag_sec": 40.0, "avg_unhedged_beta_usd": 5_000.0}
    trades = (_trade(event_timing=broken), _trade(pair="BTC", event_timing=late_and_unhedged))

    by_id, summary, _ = _evaluate(tmp_path, *trades)

    assert summary["total"] == len(by_id) == 12
    assert by_id["INV-07"]["status"] == "FAIL"
    assert by_id["INV-07"]["evidence"]["offending_trades"] == [{"pair": "BTC", "opened_lag_sec": 40.0}]
    assert [b["max_net_directional_pct_nav"] for b in by_id["INV-08"]["evidence"]["breaches"]] == [20.0]
    payload = build_doctor_diagnostics_payload(
        tmp_path, window="itd", trades_payload={"trades": list(trades)}, overview={}, analytics={}
    )
    late = next(c for c in payload["checks"] if c["check_id"] == "EVENT_CRON_PHASE_ERROR")
    assert (late["status"], late["metric_value"]) == ("WARN", 40.0)


def _raise(_ctx: object) -> dict[str, Any]:
    raise ValueError("boom 0x" + "ab" * 32)


@pytest.mark.parametrize("position", range(len(INVARIANT_CHECKS)))
def test_a_failed_check_is_unknown_and_the_other_eleven_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, position: int
) -> None:
    trade = _trade(event_timing={"opened_lag_sec": 40.0})
    healthy, _, _ = _evaluate(tmp_path, trade)
    failed = INVARIANT_CHECKS[position]
    checks = list(INVARIANT_CHECKS)
    checks[position] = replace(failed, check=_raise)
    monkeypatch.setattr(doctor, "INVARIANT_CHECKS", tuple(checks))
    before = degradation_counts()

    by_id, summary, anomalies = _evaluate(tmp_path, trade)

    assert list(by_id) == list(healthy)
    item = by_id.pop(failed.inv_id)
    assert by_id == {k: v for k, v in healthy.items() if k != failed.inv_id}
    assert (item["status"], item["severity"], item["metric_value"]) == ("UNKNOWN", "warning", None)
    assert item["message"] == "Not verified, the check itself failed: ValueError"
    SystemInvariantModel.model_validate(item)
    assert summary["unknown"] == sum(1 for inv in (item, *by_id.values()) if inv["status"] == "UNKNOWN")
    assert [a["code"] for a in anomalies if a["id"] == failed.inv_id] == [failed.code]
    key = ("diagnostics.invariants.result", failed.inv_id)
    assert degradation_counts()[key] == before.get(key, 0) + 1


def test_a_failed_input_of_the_testnet_check_stays_inside_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object, **_kwargs: object) -> dict[str, Any]:
        raise KeyError("perps_equity_usd")

    monkeypatch.setattr(context, "build_testnet_alo_diagnostics", broken)

    by_id, summary, _ = _evaluate(tmp_path)

    assert summary["total"] == 12
    assert by_id["INV-12"]["evidence"] == {"check_error": "KeyError"}


def test_a_failed_check_is_named_as_the_healthy_one(tmp_path: Path) -> None:
    by_id, _, _ = _evaluate(tmp_path)
    named = {c.inv_id: {"code": c.code, "component": c.component, "formula": c.formula} for c in INVARIANT_CHECKS}
    assert named == {k: {f: inv[f] for f in ("code", "component", "formula")} for k, inv in by_id.items()}


def test_a_failed_check_raises_the_doctor_warning_alert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The alert rules watch ``hl_doctor_check_status``; a crash used to surface as ``hl_metrics_render_errors``."""
    row = 'hl_doctor_check_status{check_id="INVARIANT_CHECK_ERROR"}'

    def exported() -> str:
        return render_prometheus_metrics({}, diagnostics=build_metrics_diagnostics_bundle(tmp_path))

    assert row not in exported()
    checks = [replace(c, check=_raise) if c.inv_id in ("INV-02", "INV-08") else c for c in INVARIANT_CHECKS]
    monkeypatch.setattr(doctor, "INVARIANT_CHECKS", tuple(checks))

    payload = build_doctor_diagnostics_payload(tmp_path, window="itd", trades_payload={"trades": []}, overview={}, analytics={})

    check = next(c for c in payload["checks"] if c["check_id"] == "INVARIANT_CHECK_ERROR")
    assert (check["status"], check["metric_value"]) == ("WARN", 2)
    assert check["summary"] == "Not verified, the check itself failed: INV-02 ValueError, INV-08 ValueError"
    assert check["evidence"] == {"failed_checks": {"INV-02": "ValueError", "INV-08": "ValueError"}}
    assert payload["overall_status"] != "OK"
    assert f"{row} 1" in exported()
