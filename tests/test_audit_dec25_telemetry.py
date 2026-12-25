"""Regression tests for the 2026-12-25 audit: doctor, metrics, alert rules and fund reports."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest
import yaml

from hl_quant.api.app import ARTIFACT_SLA_MINUTES, create_app
from hl_quant.metrics import render_prometheus_metrics

ROOT = Path(__file__).resolve().parents[1]
HOUR_MS = 3_600_000


def _write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _samples(text: str) -> dict[str, float]:
    rows = (line.rsplit(" ", 1) for line in text.splitlines() if line and not line.startswith("#"))
    return {name: float(value) for name, value in rows}


def _by_strategy(samples: dict[str, float], metric: str) -> dict[str, float]:
    found = ((re.match(rf'{metric}{{strategy="([^"]+)"', name), value) for name, value in samples.items())
    return {m.group(1): value for m, value in found if m}


def _alert_exprs() -> tuple[dict[str, str], dict[str, str]]:
    """``(Prometheus alert -> expr, Grafana uid -> expr)`` of the shipped rule files."""
    prom = yaml.safe_load((ROOT / "docs/grafana/prometheus_alerts.yml").read_text(encoding="utf-8"))
    graf = yaml.safe_load((ROOT / "docs/grafana/grafana_alert_rules.yml").read_text(encoding="utf-8"))
    return (
        {r["alert"]: str(r["expr"]) for g in prom["groups"] for r in g["rules"]},
        {r["uid"]: str(r["data"][0]["model"]["expr"]) for g in graf["groups"] for r in g["rules"]},
    )


# --------------------------------------------------------------------------- doctor answers with any anomaly


@pytest.mark.parametrize("revised_pct", [0.4, 2.0])
def test_doctor_answers_when_the_vendor_rewrites_its_history(tmp_path: Path, revised_pct: float) -> None:
    now = int(time.time() * 1000)
    _write(
        tmp_path / "hl_uw_feed" / "snapshot.json",
        {
            "schema": "hl_uw_feed_v1",
            "status": "ok",
            "updated_at_ms": now,
            "observed_at_ms": now,
            "vintage_audit": {"borrow": {"vintage_days": 5, "revision_rate_pct": revised_pct}},
        },
    )
    client = TestClient(create_app(data_root=tmp_path, warmup=False), raise_server_exceptions=False)
    for window in ("24h", "7d"):
        response = client.get(f"/api/v1/diagnostics/doctor?window={window}")
        assert response.status_code == 200
        doctor = response.json()
        check = next(c for c in doctor["checks"] if c["check_id"] == "uw_vintage_integrity")
        found = [a for a in doctor["active_anomalies"] if a["id"] == "uw_vintage_integrity"]
        if revised_pct > 0.5:
            assert check["status"] == "WARN"
            assert [(a["code"], a["component"], a["metric_value"], a["threshold"]) for a in found] == [
                ("UW_VINTAGE_REVISION", "uw_feed", 2.0, 0.5)
            ]
            assert "2.00%" in found[0]["message"]
        else:
            assert check["status"] == "OK" and not found
    overview = client.get("/api/v1/overview")
    assert overview.status_code == 200
    assert client.get("/api/v1/metrics").status_code == 200


def test_a_malformed_anomaly_never_takes_the_doctor_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hl_quant.diagnostics import doctor as doctor_module

    broken: list[Any] = [
        {"id": "only_an_id"},
        {"summary": "only a summary", "severity": None, "category": "data_quality"},
        {"id": 7, "code": 13, "severity": 1.5, "component": ["a"], "message": {"text": "x"}},
        {},
        "plain text",
        None,
    ]
    evaluate = doctor_module.evaluate_system_invariants

    def with_broken(*args: Any, **kwargs: Any) -> Any:
        invariants, summary, anomalies = evaluate(*args, **kwargs)
        return invariants, summary, [*anomalies, *broken]

    monkeypatch.setattr(doctor_module, "evaluate_system_invariants", with_broken)
    client = TestClient(create_app(data_root=tmp_path, warmup=False), raise_server_exceptions=False)
    for path in ("/api/v1/diagnostics/doctor?window=24h", "/api/v1/overview"):
        response = client.get(path)
        assert response.status_code == 200, path
        shown = response.json()["active_anomalies"][-len(broken) :]
        assert [a["message"] for a in shown] == [
            "only_an_id", "only a summary", "{'text': 'x'}", "UNKNOWN_ANOMALY", "plain text", "None",
        ]
        assert all(isinstance(a[k], str) for a in shown for k in ("code", "severity", "component", "message"))


# --------------------------------------------------------------------------- alerts: one problem never hides another


def test_the_fund_drawdown_has_an_alert_no_book_can_hide() -> None:
    prom, graf = _alert_exprs()
    for own, held, unfunded in (
        (prom["HLFundDrawdownCritical"], prom["HLStrategyDrawdownOrApiQuotaCritical"], prom["HLUnfundedStrategyDrawdown"]),
        (graf["hl-crit-fund-drawdown"], graf["hl-crit-dd-or-quota"], graf["hl-warn-unfunded-strategy-drawdown"]),
    ):
        assert 'hl_strategy_current_dd_pct{strategy="neutral_autopilot"}' in own
        for expr in (held, unfunded):
            assert 'strategy!="neutral_autopilot"' in expr
        assert "and on(strategy) hl_strategy_fund_weight_pct > 0" in held
        assert "unless on(strategy) hl_strategy_fund_weight_pct > 0" in unfunded
    # Grafana keeps one series per strategy or check: a single max() stays "firing" and sends nothing new.
    for uid, label in (
        ("hl-crit-dd-or-quota", "strategy"),
        ("hl-warn-unfunded-strategy-drawdown", "strategy"),
        ("hl-crit-doctor-invariants", "check_id"),
        ("hl-warn-doctor-checks", "check_id"),
        ("hl-warn-artifact-stale", "artifact"),
        ("hl-warn-daily-artifact-stale", "artifact"),
        ("hl-warn-payback-fee-churn", "strategy"),
        ("hl-warn-gate-pass-rate-zero", "strategy"),
        ("hl-warn-carry-neg-excess-roe", "strategy, coin"),
    ):
        assert f" by ({label}) (" in graf[uid], uid
    assert "hl_doctor_check_status == 1" in prom["HLDoctorWarningChecks"]
    assert "hl_doctor_check_status == 2" in prom["HLDoctorCriticalChecks"]


def test_daily_artifacts_are_not_judged_by_the_six_hour_rule() -> None:
    prom, graf = _alert_exprs()
    daily = {name for name, sla in ARTIFACT_SLA_MINUTES.items() if sla >= 1440}
    assert {"uw_feed", "data_backup", "mm_calibration", "settlement_study"} <= daily
    for six_hours, once_a_day in (
        (prom["HLArtifactStale"], prom["HLDailyArtifactStale"]),
        (graf["hl-warn-artifact-stale"], graf["hl-warn-daily-artifact-stale"]),
    ):
        skipped = re.findall(r'artifact!~"([^"]+)"', six_hours)
        assert len(skipped) == 2  # too old, missing
        for name in daily:
            assert all(re.fullmatch(pattern, name) for pattern in skipped), name
        for metric in ("hl_artifact_age_minutes", "hl_artifact_exists"):
            covered = re.findall(metric + r'{artifact=~"([^"]+)"}', once_a_day)
            assert {n for n in daily if any(re.fullmatch(p, n) for p in covered)} == daily
        limits = dict(re.findall(r'hl_artifact_age_minutes{artifact=~"([^"]+)"} > (\d+)', once_a_day))
        assert int(limits["data_backup|uw_feed"]) == ARTIFACT_SLA_MINUTES["uw_feed"] == ARTIFACT_SLA_MINUTES["data_backup"]
        assert "hl_artifact_enabled == 1" in once_a_day


def _breaker(tripped: bool, *reasons: str, fund: bool | None) -> dict[str, Any]:
    rows = [{"source": "x", "code": code, "detail": ""} for code in reasons]
    own = {"fund": {"tripped": fund, "reasons": rows if fund else []}} if fund is not None else {}
    return {"tripped": tripped, "severity": "halted" if tripped else "ok", "reasons": rows, **own}


@pytest.mark.parametrize(
    ("breaker", "shared", "fund"),
    [
        (None, 0, 0),
        (_breaker(False, fund=False), 0, 0),
        (_breaker(True, "capital_floor_breach", fund=False), 1, 0),
        (_breaker(True, "h6_critical_stress", fund=True), 1, 1),
        (_breaker(True, "drawdown_kill_switch", fund=None), 1, 0),
        ({"tripped": True, "reasons": 5}, 1, 1),
    ],
)
def test_the_stop_of_the_fund_and_failed_metric_sections_have_alerts(breaker: Any, shared: int, fund: int) -> None:
    got = _samples(render_prometheus_metrics({"circuit_breaker": breaker}))
    assert got["hl_global_circuit_breaker_tripped"] == shared
    assert got["hl_fund_circuit_breaker_tripped"] == fund
    prom, graf = _alert_exprs()
    assert prom["HLFundCircuitBreakerTripped"] == "hl_fund_circuit_breaker_tripped == 1"
    assert prom["HLGlobalCircuitBreakerTripped"] == "hl_global_circuit_breaker_tripped == 1"
    assert prom["HLMetricsRenderErrors"] == "hl_metrics_render_errors > 0"
    assert graf["hl-crit-fund-breaker"] == "hl_fund_circuit_breaker_tripped"
    assert graf["hl-warn-global-breaker"] == "hl_global_circuit_breaker_tripped"
    assert graf["hl-crit-metrics-render-errors"] == "hl_metrics_render_errors"


def test_each_doctor_check_has_its_own_metric(tmp_path: Path) -> None:
    now = int(time.time() * 1000)
    _write(
        tmp_path / "hl_uw_feed" / "snapshot.json",
        {"status": "ok", "updated_at_ms": now, "vintage_audit": {"borrow": {"vintage_days": 5, "revision_rate_pct": 2.0}}},
    )
    client = TestClient(create_app(data_root=tmp_path, warmup=False))
    checks = {c["check_id"]: c["status"] for c in client.get("/api/v1/diagnostics/doctor?window=24h").json()["checks"]}
    got = _samples(client.get("/api/v1/metrics").text)
    levels = {"OK": 0, "WARN": 1, "CRIT": 2}
    assert checks["uw_vintage_integrity"] == "WARN"
    assert {n: v for n, v in got.items() if n.startswith("hl_doctor_check_status{")} == {
        f'hl_doctor_check_status{{check_id="{check_id}"}}': levels[status] for check_id, status in checks.items()
    }


# --------------------------------------------------------------------------- metrics of the books


def test_desk_totals_and_risk_figures_cover_every_paper_book() -> None:
    def book(equity: float, positions: int, start: float = 50_000.0) -> dict[str, Any]:
        return {"equity_usd": equity, "starting_capital_usd": start, "positions": {f"C{i}": {} for i in range(positions)}}

    sleeves = [
        {"name": "spot_perp_paper", "actual_weight_pct": 0.0, "allocation_usd": 0.0},
        {"name": "xs_funding_vr_paper", "actual_weight_pct": 7.85, "allocation_usd": 19_500.0},
        {"name": "xsec_alpha_paper", "actual_weight_pct": 0.0, "allocation_usd": 0.0},
    ]
    overview = {
        "autopilot": {"gross_equity_usd": 249_000.0, "starting_capital_usd": 250_000.0, "sleeves": sleeves},
        "spot_perp_paper": book(100_400.0, 6, 100_000.0),
        "xs_funding_vr_paper": book(53_700.0, 16),
        "xsec_alpha_paper": book(45_600.0, 3),
    }
    analytics = {
        "leaderboard": [{"id": "xs_funding_vr_paper", "sharpe_gross": 5.57}],
        "market_exposure": {"BTC": {"rows": [{"id": "xs_funding_vr_paper", "beta": 0.04}]}},
    }
    got = _samples(render_prometheus_metrics(overview, analytics=analytics))
    assert got["hl_desk_total_paper_equity_usd"] == 199_700.0
    assert got["hl_desk_total_open_positions"] == 22  # Spot+Perp 6 and the held XS book 16
    assert got["hl_desk_experimental_open_positions"] == 3  # the fund holds none of xsec_alpha
    assert _by_strategy(got, "hl_strategy_sharpe_90d")["xs_funding_vr_paper"] == 5.57
    assert _by_strategy(got, "hl_strategy_beta_btc")["xs_funding_vr_paper"] == 0.04
    assert _by_strategy(got, "hl_strategy_fund_weight_pct") == {
        "spot_perp_hlp": 0.0, "xs_funding_vr_paper": 7.85, "xsec_alpha_paper": 0.0,
    }


def test_testnet_execution_gauges_measure_testnet_only(tmp_path: Path) -> None:
    rejected = [{"ts_ms": i, "placed_count": 0, "rejected_count": 10} for i in range(12)]
    (tmp_path / "hl_testnet_audit.jsonl").write_text("\n".join(map(json.dumps, rejected)), encoding="utf-8")
    _write(tmp_path / "hl_mm_paper_queue" / "summary.json", {"summaries": {"BTC": {"fills_count": 2_175}}})
    got = _samples(render_prometheus_metrics({}, data_root=tmp_path))
    assert got["hl_quant_alo_reject_cancel_ratio"] == 1.0  # was 0.05 next to the paper fills, under the 0.35 alert
    # The executor does not time its orders: no sample instead of an instant 0 ms.
    assert not [name for name in got if name.startswith("hl_quant_execution_signal_to_ack_ms")]
    timed = [{**row, "signal_to_ack_ms": 620.0} for row in rejected]
    (tmp_path / "hl_testnet_audit.jsonl").write_text("\n".join(map(json.dumps, timed)), encoding="utf-8")
    got = _samples(render_prometheus_metrics({}, data_root=tmp_path))
    assert got['hl_quant_execution_signal_to_ack_ms{stat="p95"}'] == 620.0
