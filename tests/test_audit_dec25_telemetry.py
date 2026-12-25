"""Regression tests for the 2026-12-25 audit: doctor, metrics, alert rules and fund reports."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from hl_quant.api.app import create_app

ROOT = Path(__file__).resolve().parents[1]
HOUR_MS = 3_600_000


def _write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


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
