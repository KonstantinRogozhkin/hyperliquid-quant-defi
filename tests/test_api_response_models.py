"""Documentation-only ``response_model``s of the big cached routes.

* The models describe real payloads: every route's response on a data root seeded by the real fund
  engine validates against its model.
* They never run on a request: the handler returns ready JSON bytes, so the body is exactly what
  FastAPI produced before (no key reordering, no defaults filled in, no int -> float coercion) and
  a payload outside the model is still served unchanged instead of failing with a 500.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import BaseModel
import pytest

import hl_quant.api.app as api_app
from hl_quant.api import schemas
from hl_quant.api.app import create_app
from hl_quant.autopilot import portfolios
from scripts.ops.check_openapi_ts_contract import seed_contract_data_root

DOCUMENTED_ROUTES: dict[str, type[BaseModel]] = {
    "/api/v1/overview": schemas.OverviewResponse,
    "/api/v1/analytics": schemas.AnalyticsResponse,
    "/api/v1/payback": schemas.PaybackResponse,
    "/api/v1/trades": schemas.TradesResponse,
    "/api/v1/v2/architecture": schemas.V2ArchitectureResponse,
    "/api/v1/portfolios": schemas.PortfolioCompareResponse,
    "/api/v1/portfolios/{portfolio_id}": schemas.PortfolioDetailResponse,
}


@pytest.fixture(scope="module")
def seeded_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("seeded")
    seed_contract_data_root(root)
    return root


@pytest.fixture(scope="module")
def seeded_client(seeded_root: Path) -> TestClient:
    return TestClient(create_app(data_root=seeded_root, build_sha="models", warmup=False))


def test_every_portfolio_ticks_on_the_seeded_data(seeded_root: Path) -> None:
    """A failed tick only logged a line, and the contract check went on with half-empty payloads of nine portfolios."""
    last = json.loads((seeded_root / "hl_portfolios" / "last_run.json").read_text(encoding="utf-8"))
    assert len(last["portfolios"]) > 9
    assert [pid for pid, tick in last["portfolios"].items() if tick["status"] == "failed"] == []


def test_seeding_stops_when_a_portfolio_tick_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(portfolios, "run_portfolio_ticks", lambda *_a, **_k: {"a": {"status": "ok"}, "b": {"status": "failed"}})
    with pytest.raises(RuntimeError, match=r"\['b'\]"):
        seed_contract_data_root(tmp_path)


def test_routes_declare_their_documented_response_models(tmp_path: Path) -> None:
    app = create_app(data_root=tmp_path, warmup=False)
    declared = {r.path: r.response_model for r in app.routes if isinstance(r, APIRoute) and r.path in DOCUMENTED_ROUTES}
    assert declared == DOCUMENTED_ROUTES


@pytest.mark.parametrize(
    "url",
    [
        "/api/v1/overview",
        "/api/v1/analytics",
        "/api/v1/analytics?window=7d",
        "/api/v1/analytics?window=24h&epoch_id=e1",
        "/api/v1/payback",
        "/api/v1/trades",
        "/api/v1/trades?status=open",
        "/api/v1/v2/architecture",
        "/api/v1/portfolios",
        "/api/v1/portfolios/autopilot",
    ],
)
def test_real_payloads_validate_against_their_models(seeded_client: TestClient, url: str) -> None:
    resp = seeded_client.get(url)
    assert resp.status_code == 200
    assert resp.headers.get_list("cache-control") == ["no-store"]
    assert resp.headers["content-type"] == "application/json"
    path = url.split("?", 1)[0]
    model = DOCUMENTED_ROUTES.get(path) or DOCUMENTED_ROUTES["/api/v1/portfolios/{portfolio_id}"]
    model.model_validate(resp.json())


def test_every_fund_portfolio_page_validates(seeded_client: TestClient) -> None:
    rows = seeded_client.get("/api/v1/portfolios").json()["portfolios"]
    fund_ids = [r["id"] for r in rows if r["id"] == "autopilot" or r["id"].startswith("pf_")]
    assert any(pid.startswith("pf_") for pid in fund_ids)
    for pid in fund_ids:
        resp = seeded_client.get(f"/api/v1/portfolios/{pid}")
        assert resp.status_code == 200, pid
        schemas.PortfolioDetailResponse.model_validate(resp.json())
    overview = schemas.OverviewResponse.model_validate(seeded_client.get("/api/v1/overview").json())
    assert overview.fund_portfolios is not None and overview.fund_portfolios.portfolios


def _schema_violations(value: Any, schema: dict[str, Any], components: dict[str, Any], where: str = "$") -> list[str]:
    """Required keys that ``value`` lacks and ``null``s that the OpenAPI schema does not declare (extra keys are fine)."""
    if "$ref" in schema:
        schema = components[schema["$ref"].rsplit("/", 1)[-1]]
    options = schema.get("anyOf", [])
    if value is None:
        typed = "type" in schema or options
        return [f"{where}: undeclared null"] if typed and {"type": "null"} not in [schema, *options] else []
    if options:
        return _schema_violations(value, options[0], components, where)
    if isinstance(value, list) and "items" in schema:
        return [e for i, v in enumerate(value) for e in _schema_violations(v, schema["items"], components, f"{where}[{i}]")]
    if not isinstance(value, dict):
        return []
    found = [f"{where}: no required {key!r}" for key in schema.get("required", []) if key not in value]
    extra = schema.get("additionalProperties")
    for key, item in value.items():
        sub = schema.get("properties", {}).get(key) or (extra if isinstance(extra, dict) else {})
        found += _schema_violations(item, sub, components, f"{where}.{key}")
    return found


@pytest.mark.parametrize(
    "path",
    [
        *(p for p in DOCUMENTED_ROUTES if "{" not in p),
        "/api/v1/portfolios/{portfolio_id}",
        "/api/v1/diagnostics/doctor",
        "/api/v1/live/reconciliation-bridge",
        "/api/v1/mm/diagnostics",
    ],
)
def test_real_payloads_keep_the_required_and_null_promises_of_openapi(seeded_client: TestClient, path: str) -> None:
    """The SPA's types are generated from these promises (``frontend/src/types.generated.ts``)."""
    document = seeded_client.app.openapi()  # type: ignore[attr-defined]
    schema = document["paths"][path]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    resp = seeded_client.get(path.replace("{portfolio_id}", "autopilot"))
    assert resp.status_code == 200
    assert _schema_violations(resp.json(), schema, document["components"]["schemas"]) == []


def test_schema_only_hints_do_not_touch_validation_or_serialization() -> None:
    """``_always_sent`` / ``_Omitted`` / ``_MetricValue`` describe the JSON; the served routes must behave as without them."""
    epoch = schemas.DeployEpochModel.model_validate({"build_sha": "a", "epoch_id": "e"})  # "required" keys still default
    assert epoch.model_dump() == {"build_sha": "a", "epoch_id": "e", "started_at_utc": None, "cutoff_ms": 0, "source": "none"}
    check = {"check_id": "c", "category": "x", "status": "OK", "summary": "s", "metric_value": [1, {"a": 2}]}
    assert schemas.DoctorCheckModel.model_validate(check).metric_value == [1, {"a": 2}]
    flags = {"overall_status": "OK", "summary": {"total_checks": 0, "ok": 0, "warn": 0, "crit": 0}, "active_alerts": []}
    assert schemas.SystemHealthFlagsModel.model_validate({**flags, "invariants_summary": None}).invariants_summary is None


def test_policy_less_trial_portfolio_page_has_no_limits(seeded_client: TestClient) -> None:
    """``risk_profile: none`` (forward-trial arm A) has no risk policy; its page used to fail with a 500."""
    resp = seeded_client.get("/api/v1/portfolios/pf_trial_a")
    assert resp.status_code == 200
    assert resp.json()["spec"]["limits"] is None


def test_epoch_analytics_keeps_its_etag_header(seeded_client: TestClient) -> None:
    resp = seeded_client.get("/api/v1/analytics?window=24h&epoch_id=e1")
    assert resp.status_code == 200 and resp.headers["etag"].startswith('W/"')
    again = seeded_client.get("/api/v1/analytics?window=24h&epoch_id=e1", headers={"If-None-Match": resp.headers["etag"]})
    assert again.status_code == 304


def test_models_are_documentation_only_and_bytes_are_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Outside the model (missing required blocks, int where the model says float, keys out of model order).
    raw: dict[str, Any] = {"zeta": 1, "observed_at_utc": "t", "order_ledger": {"total_events": 3, "extra": [1, 2.5]}}
    monkeypatch.setattr(api_app, "build_v2_architecture_payload", lambda _root: raw)
    client = TestClient(create_app(data_root=tmp_path, warmup=False))
    resp = client.get("/api/v1/v2/architecture")
    assert resp.status_code == 200
    assert resp.content == b'{"zeta":1,"observed_at_utc":"t","order_ledger":{"total_events":3,"extra":[1,2.5]}}'
    assert resp.headers.get_list("cache-control") == ["no-store"]
