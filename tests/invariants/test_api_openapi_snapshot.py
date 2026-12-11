"""Golden snapshot of the FastAPI surface: OpenAPI schema, ordered routes, middleware, exception handlers.

Guards purely structural refactorings of ``hl_quant.api`` (e.g. splitting ``create_app()`` into
``APIRouter`` modules): the OpenAPI document, the *ordered* route table (path matching and
OpenAPI ordering depend on registration order), every endpoint signature, the middleware stack
and the exception handlers must stay byte-identical.

Regenerate only for an intentional API change::

    API_SNAPSHOT_UPDATE=1 .venv/bin/pytest -q tests/invariants/test_api_openapi_snapshot.py
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.routing import APIRoute
import pytest

from hl_quant.api.app import create_app

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
OPENAPI_SNAPSHOT_PATH = FIXTURES_DIR / "openapi_snapshot.json"
ROUTES_SNAPSHOT_PATH = FIXTURES_DIR / "api_routes_snapshot.json"

_ENV_KEYS = ("HL_ENABLE_API_DOCS", "HL_CORS_ORIGINS")

# Environments that change the app shape: docs routes are mounted only with HL_ENABLE_API_DOCS,
# CORSMiddleware only with HL_CORS_ORIGINS.
SCENARIOS: dict[str, dict[str, str]] = {
    "default": {},
    "docs_and_cors_enabled": {
        "HL_ENABLE_API_DOCS": "true",
        "HL_CORS_ORIGINS": "https://desk.example.test, https://grafana.example.test",
    },
}


def _stable_json(doc: Any) -> str:
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _build_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> FastAPI:
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    data_root = tmp_path / "data"
    data_root.mkdir(parents=True)
    return create_app(data_root=data_root, build_sha="snapshot", built_at="", warmup=False)


def _describe_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_describe_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(str(_describe_value(v)) for v in value)
    if isinstance(value, dict):
        return {str(k): _describe_value(v) for k, v in value.items()}
    return f"<{type(value).__name__}>"


def _describe_route(route: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "kind": type(route).__name__,
        "path": route.path,
        "methods": sorted(getattr(route, "methods", None) or []),
        "name": route.name,
    }
    if isinstance(route, APIRoute):
        model = route.response_model
        response_class = getattr(route.response_class, "value", route.response_class)  # unwrap DefaultPlaceholder
        entry.update(
            {
                "endpoint": route.endpoint.__name__,
                "endpoint_params": list(inspect.signature(route.endpoint).parameters),
                "dependencies": len(route.dependencies),
                "response_model": (
                    None if model is None else model.__name__ if isinstance(model, type) else repr(model)
                ),
                "response_class": getattr(response_class, "__name__", repr(response_class)),
                "status_code": route.status_code,
                "include_in_schema": route.include_in_schema,
                "operation_id": route.unique_id,
            }
        )
    return entry


def _describe_exception_key(key: Any) -> str:
    if isinstance(key, int):
        return str(key)
    return f"{key.__module__}.{key.__qualname__}"


def _describe_app_surface(app: FastAPI) -> dict[str, Any]:
    return {
        "routes": [_describe_route(r) for r in app.routes],
        "middleware": [
            {
                "cls": mw.cls.__name__,  # type: ignore[attr-defined]
                "args": _describe_value(list(mw.args)),
                "kwargs": _describe_value(dict(mw.kwargs)),
            }
            for mw in app.user_middleware
        ],
        "exception_handlers": {
            _describe_exception_key(key): getattr(handler, "__name__", repr(handler))
            for key, handler in app.exception_handlers.items()
        },
    }


def _collect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], dict[str, Any]]:
    openapi_docs: dict[str, Any] = {}
    surfaces: dict[str, Any] = {}
    for idx, (scenario, env) in enumerate(SCENARIOS.items()):
        with monkeypatch.context() as mp:
            app = _build_app(tmp_path / f"s{idx}", mp, env)
            openapi_docs[scenario] = app.openapi()
            surfaces[scenario] = _describe_app_surface(app)
    return openapi_docs, surfaces


def _assert_matches_golden(path: Path, actual: str) -> None:
    if os.environ.get("API_SNAPSHOT_UPDATE") == "1":
        path.write_text(actual, encoding="utf-8")
    assert path.is_file(), f"Missing golden snapshot {path}; regenerate with API_SNAPSHOT_UPDATE=1"
    expected = path.read_text(encoding="utf-8")
    assert actual == expected, (
        f"{path.name} drifted from the committed golden snapshot. If the API change is intentional, "
        "regenerate with API_SNAPSHOT_UPDATE=1 and review the diff."
    )


def test_openapi_and_route_surface_match_golden_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    openapi_docs, surfaces = _collect(tmp_path, monkeypatch)
    _assert_matches_golden(OPENAPI_SNAPSHOT_PATH, _stable_json(openapi_docs))
    _assert_matches_golden(ROUTES_SNAPSHOT_PATH, _stable_json(surfaces))


def test_route_table_covers_non_api_endpoints_in_registration_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, surfaces = _collect(tmp_path, monkeypatch)
    routes = [(r["path"], tuple(r["methods"])) for r in surfaces["default"]["routes"]]
    # Stacked decorators register the inner (/api/v1/...) alias first.
    assert routes[:6] == [
        ("/api/v1/healthz", ("GET",)),
        ("/healthz", ("GET",)),
        ("/api/v1/build-info.json", ("GET",)),
        ("/build-info.json", ("GET",)),
        ("/api/v1/metrics", ("GET",)),
        ("/metrics", ("GET",)),
    ]
    assert len(routes) == len(set(routes)), "duplicate (path, methods) registrations"
    docs_paths = {r["path"] for r in surfaces["docs_and_cors_enabled"]["routes"]}
    assert {"/api/openapi.json", "/api/docs"} <= docs_paths
    cors = [mw for mw in surfaces["docs_and_cors_enabled"]["middleware"] if mw["cls"] == "CORSMiddleware"]
    assert cors and cors[0]["kwargs"]["allow_credentials"] is False
    assert cors[0]["kwargs"]["allow_methods"] == ["GET"]
