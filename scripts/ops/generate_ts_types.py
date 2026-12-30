#!/usr/bin/env python3
"""Generate ``frontend/src/types.generated.ts`` from the OpenAPI ``response_model``s of the FastAPI app.

Offline and deterministic: the schema comes from ``create_app().openapi()`` on an empty temporary data root,
interfaces are sorted by name and fields keep the order of their Pydantic model (``hl_quant.api.schemas``).
Every component a documented response reaches becomes one ``export interface``. Model docstrings and
``Field(description=...)`` become JSDoc comments.

Two kinds of types stay hand-written in ``frontend/src/types/*.ts``:

* ``HANDWRITTEN``: models that describe only a part of a wide payload. References to them are imported.
* ``OPAQUE_FIELD_TYPES``: fields the model declares as a plain ``dict[str, Any]`` (or ``dict[str, bool]``). The
  generated field points to the hand-written type of that object; arrays, maps and ``null`` around it still come
  from OpenAPI.

An entry of these tables that no longer matches OpenAPI is an error, so they can only describe real gaps.

    make update-api-types                                      # rewrite the file
    .venv/bin/python scripts/ops/generate_ts_types.py --check  # exit 1 when it is stale
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hl_quant.api.app import create_app  # noqa: E402

GENERATED_TS = REPO_ROOT / "frontend" / "src" / "types.generated.ts"
UPDATE_COMMAND = "make update-api-types"

HEADER = f"""\
// Generated from the FastAPI OpenAPI schema by scripts/ops/generate_ts_types.py. Do not edit by hand:
// change the Pydantic model in src/hl_quant/api/schemas.py and run `{UPDATE_COMMAND}`.
"""

# TS names that do not follow the default rule (drop ``Model``; ``...Response`` -> ``...Payload``).
TS_NAMES: dict[str, str] = {
    "DeployEpochModel": "DeployEpochInfo",
    "DoctorCheckModel": "DoctorCheckItem",
    "SystemInvariantModel": "SystemInvariantItem",
    "TradeTimelineResponse": "TradeTimelineResponse",
}

# Components whose TS interface says more than the model does.
HANDWRITTEN: frozenset[str] = frozenset(
    {
        "ActiveAnomalyModel",  # some anomalies carry extra keys that the model may not declare (they would become null)
        "OverviewResponse",
        "PaybackStrategyRowModel",
        "SystemInvariantModel",  # TS keeps an optional `name` that the backend does not send
    }
)

# Interfaces with ``[key: string]: unknown``. Every model allows extra fields, but an index signature turns off typo
# checks in the SPA, so only the interfaces that had one when they were hand-written keep it.
OPEN_INTERFACES: frozenset[str] = frozenset(
    {"DeployEpochSegmentModel", "PortfolioDetailStateModel", "PortfolioRebalanceRecordModel"}
)

# (component, field) -> hand-written type of the plain object inside the field.
OPAQUE_FIELD_TYPES: dict[tuple[str, str], str] = {
    ("AnalyticsResponse", "tier0_benchmark"): "Tier0BenchmarkSummary",
    ("AnalyticsResponse", "leaderboard"): "LeaderboardRow",
    ("AnalyticsResponse", "curves"): "AnalyticsCurve",
    ("AnalyticsResponse", "market_exposure"): "AnalyticsFactorExposure",
    ("AnalyticsResponse", "strategy_readiness"): "AnalyticsStrategyReadinessRow",
    ("AnalyticsRiskExposureModel", "leverage_by_strategy"): "StrategyLeverageRow",
    ("AnalyticsRiskExposureModel", "venue_concentration"): "RiskConcentrationRow",
    ("AnalyticsRiskExposureModel", "asset_tier_concentration"): "RiskConcentrationRow",
    ("DoctorDiagnosticsResponse", "invariants_summary"): "InvariantsSummary",
    ("ForwardPaperSummaryModel", "venue_health"): "ForwardPaperVenueHealth",
    ("MmDiagnosticsResponse", "feature_health"): "MmFeatureHealth",
    ("MmDiagnosticsResponse", "fill_toxicity_matrix"): "MmFillToxicityMatrix",
    ("MmDiagnosticsResponse", "testnet_live"): "MmTestnetLive",
    ("MmDiagnosticsResponse", "venue_fee_viability"): "Record<string, MmVenueFeeViability>",
    ("PaybackGoLiveGateModel", "criteria"): "PaybackGoLiveCriterion",
    ("PaybackResponse", "open_positions"): "PaybackOpenPositionRow",
    ("PaybackResponse", "fund_positions"): "FundPositionRow",
    ("PaybackResponse", "churn_detectors"): "PaybackChurnRow",
    ("PaybackResponse", "closed_summary"): "PaybackClosedSummaryRow",
    ("PaybackResponse", "recent_closed_deals"): "PaybackClosedDealRow",
    ("PaybackResponse", "boros_locks"): "PaybackBorosLockRow",
    ("PortfolioCompareResponse", "trial"): "AutopilotTrial",
    ("PortfolioCompareResponse", "ai_arena"): "AiArenaPayload",
    ("PortfolioCompareResponse", "v6_study"): "PortfolioV6Study",
    ("PortfolioDetailResponse", "risk_watch"): "PaperRiskWatch",
    ("PortfolioDetailSpecModel", "limits"): "Record<string, number | boolean | string>",
    ("PortfolioDetailStateModel", "sleeves"): "AutopilotSleeveRow",
    ("PortfolioDetailStateModel", "risk_telemetry"): 'AutopilotState["risk_telemetry"]',
    ("ReconciliationBridgeResponse", "data_completeness"): "BridgeDataCompleteness",
    ("SystemHealthFlagsModel", "invariants_summary"): "Partial<InvariantsSummary> & Record<string, unknown>",
    ("TradesResponse", "summary_by_strategy"): "TradeStrategySummary",
    ("UwFeedSummaryModel", "crypto_proxy_gex"): "UwCryptoProxyGex",
    ("UwFeedSummaryModel", "etf_gex"): "UwEtfGex",
    ("UwFeedSummaryModel", "vintage_audit"): "UwVintageAuditDataset",
    ("UwFeedSummaryModel", "active_earnings_blackouts"): "UwEarningsEvent",
    ("UwFeedSummaryModel", "hard_to_borrow_tickers"): "UwHardToBorrowTicker",
    ("UwFeedSummaryModel", "upcoming_earnings"): "UwEarningsEvent",
}

_ANY_OBJECT = "Record<string, unknown>"
_OPAQUE_RE = re.compile(r"Record<string, (?:unknown|boolean)>")
_IDENT_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_TS_BUILTINS = frozenset({"Record", "Partial", "Array", "string", "number", "boolean", "null", "unknown"})
_REF_PREFIX = "#/components/schemas/"


def ts_name(schema_name: str) -> str:
    if (explicit := TS_NAMES.get(schema_name)) is not None:
        return explicit
    name = schema_name.removesuffix("Model")
    return name.removesuffix("Response") + "Payload" if name.endswith("Response") else name


def _refs(node: Any) -> set[str]:
    if isinstance(node, dict):
        own = {node["$ref"].removeprefix(_REF_PREFIX)} if isinstance(node.get("$ref"), str) else set()
        return own.union(*(_refs(v) for v in node.values()))
    return set().union(*(_refs(v) for v in node)) if isinstance(node, list) else set()


def response_components(openapi_schema: dict[str, Any]) -> list[str]:
    """Components reachable from the 2xx JSON responses of the public API (request bodies and 422 are not)."""
    components = openapi_schema.get("components", {}).get("schemas", {})
    queue = sorted(
        ref
        for path, operations in openapi_schema.get("paths", {}).items()
        if path.startswith("/api/v1/")
        for operation in operations.values()
        for status, response in operation.get("responses", {}).items()
        if status.startswith("2")
        for ref in _refs(response)
    )
    seen: set[str] = set()
    while queue:
        name = queue.pop()
        if name not in seen:
            seen.add(name)
            queue.extend(_refs(components[name]) - seen)
    return sorted(seen, key=lambda n: (ts_name(n), n))


def ts_type(schema: dict[str, Any], where: str) -> str:
    """TS type of a JSON-schema node; an unknown construct is an error rather than a silent ``unknown``."""
    if "$ref" in schema:
        return ts_name(schema["$ref"].removeprefix(_REF_PREFIX))
    if "anyOf" in schema:
        members = list(dict.fromkeys(ts_type(option, where) for option in schema["anyOf"]))
        return "unknown" if "unknown" in members else " | ".join(members)
    if "const" in schema:
        return json.dumps(schema["const"], ensure_ascii=False)
    if "enum" in schema:
        return " | ".join(json.dumps(value, ensure_ascii=False) for value in schema["enum"])
    kind = schema.get("type")
    if kind in {"string", "boolean", "null"}:
        return str(kind)
    if kind in {"integer", "number"}:
        return "number"
    if kind == "array":
        if "prefixItems" in schema:
            return "[" + ", ".join(ts_type(item, where) for item in schema["prefixItems"]) + "]"
        item = ts_type(schema.get("items", {}), where)
        return f"Array<{item}>" if " | " in item else f"{item}[]"
    if kind == "object" and "properties" not in schema:
        values = schema.get("additionalProperties", True)
        return _ANY_OBJECT if values is True else f"Record<string, {ts_type(values, where)}>"
    if kind is None and not set(schema) - {"title", "description", "default"}:
        return "unknown"
    raise ValueError(f"{where}: no TypeScript rule for the OpenAPI schema {json.dumps(schema, sort_keys=True)[:200]}")


def _jsdoc(text: str | None, indent: str) -> list[str]:
    if not text:
        return []
    lines = [line.rstrip() for line in text.replace("``", "`").replace("*/", "* /").strip().splitlines()]
    if len(lines) == 1:
        return [f"{indent}/** {lines[0]} */"]
    return [f"{indent}/**", *(f"{indent} * {line}".rstrip() for line in lines), f"{indent} */"]


def _field_type(schema_name: str, field: str, schema: dict[str, Any]) -> str:
    where = f"{schema_name}.{field}"
    text = ts_type(schema, where)
    handwritten = OPAQUE_FIELD_TYPES.get((schema_name, field))
    if handwritten is None:
        return text
    narrowed, count = _OPAQUE_RE.subn(lambda _m: handwritten, text)
    if count != 1:
        raise ValueError(f"OPAQUE_FIELD_TYPES[{where}]: OpenAPI declares {text!r}, not one plain object")
    return narrowed


def _interface(schema_name: str, schema: dict[str, Any]) -> list[str]:
    required = set(schema.get("required", []))
    lines = [*_jsdoc(schema.get("description"), ""), f"export interface {ts_name(schema_name)} {{"]
    for field, spec in schema.get("properties", {}).items():
        key = field if _IDENT_RE.fullmatch(field) else json.dumps(field, ensure_ascii=False)
        lines += _jsdoc(spec.get("description"), "  ")
        lines.append(f"  {key}{'' if field in required else '?'}: {_field_type(schema_name, field, spec)};")
    if schema_name in OPEN_INTERFACES:
        lines.append("  [key: string]: unknown;")
    return [*lines, "}"]


def _check_tables(components: dict[str, Any], reachable: list[str]) -> None:
    generated = set(reachable) - HANDWRITTEN
    stale = sorted(
        [f"HANDWRITTEN: {n}" for n in HANDWRITTEN - set(reachable)]
        + [f"TS_NAMES: {n}" for n in set(TS_NAMES) - set(reachable)]
        + [f"OPEN_INTERFACES: {n}" for n in OPEN_INTERFACES - generated]
        + [
            f"OPAQUE_FIELD_TYPES: {n}.{field}"
            for n, field in OPAQUE_FIELD_TYPES
            if n not in generated or field not in components[n].get("properties", {})
        ]
    )
    if stale:
        raise ValueError(f"table entries without a generated OpenAPI component or field, drop them: {stale}")
    names = [ts_name(n) for n in reachable]
    if clashes := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"several OpenAPI components map to one TS name, add them to TS_NAMES: {clashes}")


def generated_interface_names(openapi_schema: dict[str, Any]) -> dict[str, str]:
    """OpenAPI component -> generated TS interface."""
    return {n: ts_name(n) for n in response_components(openapi_schema) if n not in HANDWRITTEN}


def handwritten_imports(openapi_schema: dict[str, Any]) -> list[str]:
    """Hand-written TS types the generated interfaces refer to."""
    components = openapi_schema.get("components", {}).get("schemas", {})
    referenced = set().union(*(_refs(components[name]) for name in generated_interface_names(openapi_schema)))
    named = {word for text in OPAQUE_FIELD_TYPES.values() for word in _IDENT_RE.findall(re.sub(r'"[^"]*"', "", text))}
    return sorted({ts_name(name) for name in referenced & HANDWRITTEN} | (named - _TS_BUILTINS))


def render_types(openapi_schema: dict[str, Any]) -> str:
    """The whole ``types.generated.ts`` for an OpenAPI document."""
    components = openapi_schema.get("components", {}).get("schemas", {})
    _check_tables(components, response_components(openapi_schema))
    body = [_interface(name, components[name]) for name in generated_interface_names(openapi_schema)]
    imports = handwritten_imports(openapi_schema)
    head = [HEADER]
    if imports:
        head.append("import type {\n" + "".join(f"  {name},\n" for name in imports) + '} from "./types";\n')
    return "\n".join([*head, *("\n".join(block) + "\n" for block in body)])


def openapi_document() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="hl_ts_types_") as tmp_dir:
        return create_app(data_root=Path(tmp_dir), build_sha="types", built_at="", warmup=False).openapi()


def staleness_error(openapi_schema: dict[str, Any], path: Path = GENERATED_TS) -> str | None:
    """Why the committed file differs from OpenAPI, with the update command; ``None`` when it matches."""
    expected = render_types(openapi_schema)
    actual = path.read_text(encoding="utf-8") if path.is_file() else ""
    if actual == expected:
        return None
    old, new = actual.splitlines(), expected.splitlines()
    line = next((i for i, (a, b) in enumerate(zip(old, new, strict=False)) if a != b), min(len(old), len(new)))
    found, wanted = (rows[line].strip() if line < len(rows) else "<end of file>" for rows in (old, new))
    return (
        f"{path.name} is out of date with OpenAPI (line {line + 1}: {found!r}, expected {wanted!r}). "
        f"Run `{UPDATE_COMMAND}` and commit the result"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate frontend/src/types.generated.ts from OpenAPI.")
    parser.add_argument("--check", action="store_true", help="do not write; exit 1 when the file is out of date")
    args = parser.parse_args(argv)
    schema = openapi_document()
    if args.check:
        if (error := staleness_error(schema)) is not None:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        print(f"OK: {GENERATED_TS.name} matches OpenAPI")
        return 0
    GENERATED_TS.write_text(render_types(schema), encoding="utf-8")
    print(f"Wrote {GENERATED_TS.relative_to(REPO_ROOT)} ({len(generated_interface_names(schema))} interfaces)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
