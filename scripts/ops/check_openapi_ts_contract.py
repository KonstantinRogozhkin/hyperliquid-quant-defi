"""Offline OpenAPI <-> TypeScript contract verifier for FastAPI & Live Desk SPA.

Introspects ``create_app().openapi()`` against an isolated temporary ``data_root``
(zero network calls, zero repo state mutation) and verifies:
1. Public ``GET /api/v1/*`` OpenAPI routes match ``API_ENDPOINTS`` in ``ApiWorkspace.tsx``.
2. Core response payload interfaces exist in ``frontend/src/types.ts``.
3. Key read-only endpoints return every non-optional top-level key declared in their
   corresponding ``frontend/src/types.ts`` interface.
4. Nested contracts: on a data root seeded by the real fund/portfolio engine, the payloads of
   ``/api/v1/portfolios``, ``/api/v1/portfolios/{id}`` and ``/overview``'s ``fund_portfolios`` carry every
   required key of every nested TS interface, recursively (arrays, ``Record<string, T>``, inline
   ``{ ... }`` objects and ``T | null`` unions are followed).
5. Response models: the OpenAPI component schema of each documented ``response_model`` declares the
   same fields as its TS interface (TS-required fields required, no undeclared required fields).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

from fastapi.testclient import TestClient

from hl_quant.api.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TYPES_TS = REPO_ROOT / "frontend" / "src" / "types.ts"
DEFAULT_API_WORKSPACE_TSX = REPO_ROOT / "frontend" / "src" / "components" / "ApiWorkspace.tsx"

# Interactive SIWE browser session routes intentionally excluded from public API reference table.
INTERNAL_SIWE_SESSION_GET_ROUTES: frozenset[str] = frozenset({"/api/v1/auth/nonce", "/api/v1/auth/session"})

CORE_TS_INTERFACES: tuple[str, ...] = (
    "OverviewPayload",
    "AnalyticsPayload",
    "PaybackPayload",
    "TradesPayload",
    "DoctorDiagnosticsPayload",
    "ReconciliationBridgePayload",
    "MmDiagnosticsPayload",
    "ActivityLogPayload",
    "V2ArchitecturePayload",
    "AuthSessionPayload",
    "BuildInfo",
)

ENDPOINT_INTERFACE_CONTRACTS: tuple[tuple[str, str], ...] = (
    ("/api/v1/overview", "OverviewPayload"),
    ("/api/v1/analytics", "AnalyticsPayload"),
    ("/api/v1/payback", "PaybackPayload"),
    ("/api/v1/trades", "TradesPayload"),
    ("/api/v1/diagnostics/doctor", "DoctorDiagnosticsPayload"),
    ("/api/v1/v2/architecture", "V2ArchitecturePayload"),
    ("/api/v1/live/reconciliation-bridge", "ReconciliationBridgePayload"),
    ("/api/v1/mm/diagnostics", "MmDiagnosticsPayload"),
    ("/api/v1/activity", "ActivityLogPayload"),
    ("/api/v1/auth/session", "AuthSessionPayload"),
    ("/api/v1/build-info.json", "BuildInfo"),
)

_COMMENT_OR_STR_RE = re.compile(
    r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`)|//[^\n]*|/\*[\s\S]*?\*/'
)
_IFACE_HEADER_RE = re.compile(r"\bexport\s+interface\s+([A-Za-z_][A-Za-z0-9_]*)[^{]*\{")
_TYPE_ALIAS_RE = re.compile(r"\bexport\s+type\s+([A-Za-z_][A-Za-z0-9_]*)\s*=")
_FIELD_RE = re.compile(r'^(?:readonly\s+)?(?:"([^"]+)"|\'([^\']+)\'|([A-Za-z_$][A-Za-z0-9_$]*))\s*(\?)?\s*:')
_CONVERTER_RE = re.compile(r"\{([A-Za-z0-9_]+):[^}]+\}")


@dataclass(frozen=True)
class TsInterfaceSpec:
    name: str
    required_fields: tuple[str, ...]
    optional_fields: tuple[str, ...]
    field_types: dict[str, str] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class TsSchemaIndex:
    interfaces: dict[str, TsInterfaceSpec]
    type_aliases: frozenset[str]


@dataclass
class ContractReport:
    openapi_v1_get_routes: set[str] = field(default_factory=set)
    documented_v1_get_routes: set[str] = field(default_factory=set)
    checked_endpoints: list[str] = field(default_factory=list)
    checked_nested_paths: list[str] = field(default_factory=list)
    checked_schema_pairs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _strip_ts_comments(source: str) -> str:
    return _COMMENT_OR_STR_RE.sub(lambda m: m.group(1) if m.group(1) is not None else "", source)


def _find_matching_brace(text: str, open_idx: int) -> int:
    depth, quote, escaped = 0, None, False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ('"', "'", "`"):
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    raise ValueError(f"Unclosed '{{' starting at offset {open_idx}")


def _extract_top_level_fields(body: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract top-level (required, optional) field names from a TS interface body."""
    required, optional, _types = _extract_fields_with_types(body)
    return required, optional


def _extract_fields_with_types(body: str) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, str]]:
    """Top-level (required, optional) field names of a TS interface/object body and each field's type text."""
    statements: list[str] = []
    buf: list[str] = []
    brace = paren = bracket = angle = 0
    quote: str | None = None
    escaped = False
    prev = ""

    for ch in body:
        if quote is not None:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            prev = ch
            continue
        if ch in ('"', "'", "`"):
            quote = ch
            buf.append(ch)
            prev = ch
            continue
        if ch in "{([<":
            if ch == "{":
                brace += 1
            elif ch == "(":
                paren += 1
            elif ch == "[":
                bracket += 1
            else:
                angle += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == ">" and prev != "=" and angle > 0:
            angle -= 1

        if ch == ";" and brace == 0 and paren == 0 and bracket == 0 and angle == 0:
            if stmt := "".join(buf).strip():
                statements.append(stmt)
            buf.clear()
        else:
            buf.append(ch)
        prev = ch
    if tail := "".join(buf).strip():
        statements.append(tail)

    required: list[str] = []
    optional: list[str] = []
    types: dict[str, str] = {}
    for stmt in statements:
        cleaned = stmt.lstrip(",; \t\r\n")
        if not cleaned or cleaned.startswith("["):
            continue
        if (m := _FIELD_RE.match(cleaned)) is None:
            continue
        name = m.group(1) or m.group(2) or m.group(3)
        if name:
            (optional if m.group(4) == "?" else required).append(name)
            types[name] = cleaned[m.end() :].strip().rstrip(",").strip()
    return tuple(required), tuple(optional), types


def parse_ts_interfaces(ts_source: str) -> TsSchemaIndex:
    """Parse exported ``interface`` definitions and ``type`` alias names from TypeScript source."""
    stripped = _strip_ts_comments(ts_source)
    interfaces: dict[str, TsInterfaceSpec] = {}
    for m in _IFACE_HEADER_RE.finditer(stripped):
        name = m.group(1)
        close_idx = _find_matching_brace(stripped, m.end() - 1)
        req, opt, types = _extract_fields_with_types(stripped[m.end() : close_idx])
        interfaces[name] = TsInterfaceSpec(name=name, required_fields=req, optional_fields=opt, field_types=types)
    return TsSchemaIndex(
        interfaces=interfaces,
        type_aliases=frozenset(m.group(1) for m in _TYPE_ALIAS_RE.finditer(stripped)),
    )


def normalize_api_path(path: str) -> str:
    return _CONVERTER_RE.sub(r"{\1}", path)


def parse_api_workspace_routes(tsx_source: str) -> set[str]:
    """Extract documented GET ``/api/v1/*`` paths from ``API_ENDPOINTS`` in ``ApiWorkspace.tsx``."""
    m_block = re.search(
        r"export\s+const\s+API_ENDPOINTS\s*:\s*EndpointDoc\[\]\s*=\s*\[(?P<body>.*?)\n\];",
        tsx_source,
        flags=re.DOTALL,
    )
    if m_block is None:
        raise ValueError("Could not locate exported API_ENDPOINTS array in ApiWorkspace.tsx")
    body = _strip_ts_comments(m_block.group("body"))
    routes: set[str] = set()
    idx = 0
    while (open_idx := body.find("{", idx)) != -1:
        close_idx = _find_matching_brace(body, open_idx)
        chunk = body[open_idx : close_idx + 1]
        idx = close_idx + 1
        m_path = re.search(r'path:\s*"([^"]+)"', chunk)
        m_method = re.search(r'method:\s*"([^"]+)"', chunk)
        if m_path is not None and (m_method is None or m_method.group(1).upper() == "GET"):
            routes.add(normalize_api_path(m_path.group(1)))
    return routes


def extract_openapi_v1_get_routes(openapi_schema: dict[str, Any]) -> set[str]:
    """Extract public ``GET /api/v1/*`` paths from a FastAPI OpenAPI schema."""
    raw_paths = openapi_schema.get("paths")
    if not isinstance(raw_paths, dict):
        return set()
    routes: set[str] = set()
    for raw_path, ops in raw_paths.items():
        if not isinstance(raw_path, str) or not raw_path.startswith("/api/v1/"):
            continue
        if isinstance(ops, dict) and "get" in {str(k).lower() for k in ops}:
            norm = normalize_api_path(raw_path)
            if norm not in INTERNAL_SIWE_SESSION_GET_ROUTES:
                routes.add(norm)
    return routes


def _check_required_keys(
    label: str,
    interface_name: str,
    payload: Any,
    ts_index: TsSchemaIndex,
    errors: list[str],
) -> None:
    spec = ts_index.interfaces.get(interface_name)
    if spec is None:
        errors.append(f"{label}: TypeScript interface {interface_name!r} not found in types.ts")
        return
    if not isinstance(payload, dict):
        errors.append(f"{label}: expected JSON object payload, got {type(payload).__name__}")
        return
    if missing := [key for key in spec.required_fields if key not in payload]:
        errors.append(f"{label} ({interface_name}): missing required TS top-level keys {missing}")


# --------------------------------------------------------------------------- nested contracts

# (endpoint, path into the payload ("" = whole payload), TS interface). ``{pf}`` is replaced by every
# portfolio id the seeded ``/api/v1/portfolios`` lists, so each fund portfolio page is checked.
NESTED_PAYLOAD_CONTRACTS: tuple[tuple[str, str, str], ...] = (
    ("/api/v1/portfolios", "", "PortfolioComparePayload"),
    ("/api/v1/portfolios/{pf}", "", "PortfolioDetailPayload"),
    ("/api/v1/overview", "fund_portfolios", "FundPortfoliosSummary"),
)

# Payload blocks the backend serves without a TS interface yet: documented by their OpenAPI model and
# checked against it on live payloads, reported as notes until ``frontend/src/types.ts`` types them.
TS_GAPS_CHECKED_AGAINST_OPENAPI: dict[str, str] = {
    "FundPortfoliosSummary": "FundPortfoliosSummaryModel",
}

# TS interface <-> OpenAPI component of the documented ``response_model``s (``hl_quant.api.schemas``).
# ``full``: the model declares exactly the TS fields. ``subset``: the model types only some fields of a
# very wide payload (each must exist in TS) but still requires every TS-required field.
SCHEMA_INTERFACE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("OverviewPayload", "OverviewResponse", "subset"),
    ("AnalyticsPayload", "AnalyticsResponse", "full"),
    ("PaybackPayload", "PaybackResponse", "full"),
    ("PaybackGoLiveGate", "PaybackGoLiveGateModel", "full"),
    ("TradesPayload", "TradesResponse", "full"),
    ("V2ArchitecturePayload", "V2ArchitectureResponse", "full"),
    ("V2OrderLedgerSummary", "V2OrderLedgerSummaryModel", "full"),
    ("V2MarketDataBusSummary", "V2MarketDataBusSummaryModel", "full"),
    ("V2LowLatencyRunnerSummary", "V2LowLatencyRunnerSummaryModel", "full"),
    ("BuildInfo", "BuildInfoModel", "full"),
    ("SystemHealthFlags", "SystemHealthFlagsModel", "full"),
    ("PortfolioComparePayload", "PortfolioCompareResponse", "full"),
    ("PortfolioCompareRow", "PortfolioCompareRowModel", "full"),
    ("PortfolioPosition", "PortfolioPositionModel", "full"),
    ("PortfolioCurve", "PortfolioCurveModel", "full"),
    ("PortfolioPromotion", "PortfolioPromotionModel", "full"),
    ("PortfolioBenchmark", "PortfolioBenchmarkModel", "full"),
    ("PortfolioDetailPayload", "PortfolioDetailResponse", "full"),
    ("PortfolioDetailSpec", "PortfolioDetailSpecModel", "full"),
    ("PortfolioDetailState", "PortfolioDetailStateModel", "full"),
    ("PortfolioRebalanceRecord", "PortfolioRebalanceRecordModel", "full"),
)

# Fields the backend serves and documents in OpenAPI that ``frontend/src/types.ts`` does not type yet
# (the SPA does not read them). Reported as notes, not errors; add the TS type and drop the entry.
OPENAPI_FIELDS_PENDING_IN_TS: frozenset[tuple[str, str]] = frozenset({("OverviewPayload", "fund_portfolios")})

_MAX_NESTED_DEPTH = 8
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split ``text`` on ``sep`` outside of ``{}``/``()``/``[]``/``<>`` and string literals."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str | None = None
    prev = ""
    for ch in text:
        if quote is not None:
            buf.append(ch)
            if ch == quote and prev != "\\":
                quote = None
            prev = ch
            continue
        if ch in ('"', "'", "`"):
            quote = ch
        elif ch in "{([<":
            depth += 1
        elif ch in "})]" or (ch == ">" and prev != "="):
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf.clear()
        else:
            buf.append(ch)
        prev = ch
    if tail := "".join(buf).strip():
        parts.append(tail)
    return parts


@dataclass(frozen=True)
class _TsShape:
    """Resolved shape of a TS type: an object (named or inline), an array or a string-keyed map of one."""

    kind: str  # "object" | "array" | "map"
    spec: TsInterfaceSpec | None = None
    item: _TsShape | None = None


def _resolve_ts_type(type_text: str, ts_index: TsSchemaIndex) -> _TsShape | None:
    """Shape of a field type, or ``None`` when there is nothing structural to check (primitives, unions)."""
    members = [
        m
        for m in _split_top_level(type_text.strip(), "|")
        if m and m not in {"null", "undefined"} and not m.startswith(('"', "'"))
    ]
    shapes = [shape for m in members if (shape := _resolve_ts_member(m, ts_index)) is not None]
    return shapes[0] if len(shapes) == 1 and len(members) == 1 else None


def _resolve_ts_member(text: str, ts_index: TsSchemaIndex) -> _TsShape | None:
    text = text.strip()
    if text.startswith("(") and text.endswith(")"):
        return _resolve_ts_type(text[1:-1], ts_index)
    if text.endswith("[]"):
        inner = _resolve_ts_type(text[:-2], ts_index)
        return _TsShape("array", item=inner) if inner is not None else None
    for prefix, kind in (("Array<", "array"), ("Record<string,", "map")):
        if text.startswith(prefix) and text.endswith(">"):
            inner = _resolve_ts_type(text[len(prefix) : -1], ts_index)
            return _TsShape(kind, item=inner) if inner is not None else None
    if text.startswith("{") and text.endswith("}"):
        req, opt, types = _extract_fields_with_types(text[1:-1])
        return _TsShape("object", spec=TsInterfaceSpec("<inline>", req, opt, types))
    if _IDENT_RE.match(text) and text in ts_index.interfaces:
        return _TsShape("object", spec=ts_index.interfaces[text])
    return None


def check_nested_payload(
    label: str,
    payload: Any,
    shape: _TsShape,
    ts_index: TsSchemaIndex,
    errors: list[str],
    *,
    path: str = "",
    depth: int = 0,
) -> None:
    """Recursively report TS-required keys missing anywhere in ``payload`` (objects, arrays, maps)."""
    if depth > _MAX_NESTED_DEPTH or payload is None:
        return
    where = path or "<root>"
    if shape.kind in {"array", "map"}:
        items = payload if shape.kind == "array" else payload.values() if isinstance(payload, dict) else None
        if items is None or not isinstance(payload, (list, dict)):
            errors.append(f"{label}: {where} expected {'array' if shape.kind == 'array' else 'object map'}")
            return
        keys = range(len(payload)) if shape.kind == "array" else list(payload)
        for key, item in zip(keys, items, strict=False):
            sub = f"{path}[{key}]" if shape.kind == "array" else f"{path}[{key!r}]"
            if shape.item is not None:
                check_nested_payload(label, item, shape.item, ts_index, errors, path=sub, depth=depth + 1)
        return
    spec = shape.spec
    if spec is None:
        return
    if not isinstance(payload, dict):
        errors.append(f"{label}: {where} ({spec.name}) expected a JSON object, got {type(payload).__name__}")
        return
    if missing := [key for key in spec.required_fields if key not in payload]:
        errors.append(f"{label}: {where} ({spec.name}) missing required TS keys {missing}")
    for name in (*spec.required_fields, *spec.optional_fields):
        if name not in payload:
            continue
        sub_shape = _resolve_ts_type(spec.field_types.get(name, ""), ts_index)
        if sub_shape is not None:
            sub = f"{path}.{name}" if path else name
            check_nested_payload(label, payload[name], sub_shape, ts_index, errors, path=sub, depth=depth + 1)


def _payload_at(payload: Any, path: str) -> Any:
    for part in (p for p in path.split(".") if p):
        payload = payload.get(part) if isinstance(payload, dict) else None
    return payload


def _check_against_openapi_model(
    label: str, payload: Any, schema_name: str, openapi_schema: dict[str, Any], errors: list[str]
) -> None:
    """Required properties of an OpenAPI component (recursively via ``$ref``) present in ``payload``."""
    components = openapi_schema.get("components", {}).get("schemas", {})

    def _walk(value: Any, schema: dict[str, Any], where: str, depth: int) -> None:
        if depth > _MAX_NESTED_DEPTH or value is None:
            return
        if "$ref" in schema:
            name = schema["$ref"].rsplit("/", 1)[-1]
            _walk(value, components.get(name, {}), where, depth + 1)
            return
        for option in schema.get("anyOf", []):
            if option.get("type") != "null":
                _walk(value, option, where, depth + 1)
                return
        if isinstance(value, dict) and "properties" in schema:
            if missing := [k for k in schema.get("required", []) if k not in value]:
                errors.append(f"{label}: {where} ({schema.get('title')}) missing required OpenAPI keys {missing}")
            for key, sub in schema["properties"].items():
                if key in value:
                    _walk(value[key], sub, f"{where}.{key}", depth + 1)
        elif isinstance(value, dict) and isinstance(schema.get("additionalProperties"), dict):
            for key, item in value.items():
                _walk(item, schema["additionalProperties"], f"{where}[{key!r}]", depth + 1)
        elif isinstance(value, list) and isinstance(schema.get("items"), dict):
            for idx, item in enumerate(value):
                _walk(item, schema["items"], f"{where}[{idx}]", depth + 1)

    _walk(payload, {"$ref": f"#/components/schemas/{schema_name}"}, "<root>", 0)


def check_schema_interface_pairs(
    openapi_schema: dict[str, Any], ts_index: TsSchemaIndex, report: ContractReport
) -> None:
    """Each documented ``response_model`` declares the fields of its TS interface (see SCHEMA_INTERFACE_PAIRS)."""
    components = openapi_schema.get("components", {}).get("schemas", {})
    for ts_name, schema_name, mode in SCHEMA_INTERFACE_PAIRS:
        spec = ts_index.interfaces.get(ts_name)
        schema = components.get(schema_name)
        label = f"{schema_name} <-> {ts_name}"
        if spec is None or schema is None:
            report.errors.append(f"{label}: {'TS interface' if spec is None else 'OpenAPI schema'} not found")
            continue
        report.checked_schema_pairs.append(label)
        props = set(schema.get("properties", {}))
        required = set(schema.get("required", []))
        ts_fields = {*spec.required_fields, *spec.optional_fields}
        if missing := sorted(set(spec.required_fields) - props):
            report.errors.append(f"{label}: TS-required fields not declared in OpenAPI: {missing}")
        if not_required := sorted((set(spec.required_fields) & props) - required):
            report.errors.append(f"{label}: TS-required fields optional in OpenAPI: {not_required}")
        if mode == "full" and (undocumented := sorted(set(spec.optional_fields) - props)):
            report.errors.append(f"{label}: TS fields not declared in OpenAPI: {undocumented}")
        untyped = sorted(props - ts_fields)
        if pending := [f for f in untyped if (ts_name, f) in OPENAPI_FIELDS_PENDING_IN_TS]:
            report.notes.append(f"{label}: documented in OpenAPI, not yet typed in types.ts: {pending}")
        if untyped := [f for f in untyped if (ts_name, f) not in OPENAPI_FIELDS_PENDING_IN_TS]:
            report.errors.append(f"{label}: OpenAPI fields missing in types.ts: {untyped}")


def seed_contract_data_root(data_root: Path) -> None:
    """Fill ``data_root`` by running the real fund engine: 3 Autopilot ticks plus every enabled portfolio.

    Offline and deterministic (fixed clock, synthetic market snapshot, the repository's portfolio
    configs), so ``/api/v1/portfolios``, ``/api/v1/portfolios/{id}`` and ``/overview``'s
    ``fund_portfolios`` return non-empty nested payloads to check.
    """
    from hl_quant.autopilot.config import AutopilotConfig
    from hl_quant.autopilot.portfolios import load_portfolio_specs, run_portfolio_ticks
    from hl_quant.autopilot.portfolios.spec import primary_policy
    from hl_quant.autopilot.tick import run_autopilot_tick
    from hl_quant.common.io import write_json_atomic

    config_root = REPO_ROOT / "config"
    positions = {"BTC": {"hl_notional_usd": 30000, "cex_notional_usd": 30000, "hl_sign": -1}}
    write_json_atomic(
        data_root / "hl_cex_dex_paper" / "state.json", {"equity_usd": 100000, "cum_costs_usd": 40, "positions": positions}
    )
    for book in ("xs_funding_shock_paper", "promoted_alpha_pool_paper"):  # a tick refuses a funded basket without state
        write_json_atomic(
            data_root / f"hl_{book}" / "state.json",
            {"equity_usd": 60000, "cum_costs_usd": 15, "positions": {"ETH": {"signed_notional_usd": -9000}}},
        )
    cfg = AutopilotConfig(enforce_readiness_caps=True)
    specs = load_portfolio_specs(config_root)
    t0_ms = 20_500 * 86_400_000 + 3_600_000
    for hour in range(3):
        market = {
            "closes": {"BTC": [100.0 + i for i in range(75)], "ETH": [50.0 - i / 10 for i in range(75)]},
            "mids": {"BTC": 175.0, "ETH": 42.0},
            "funding": {"BTC": 10.0, "ETH": -5.0},
        }
        res = run_autopilot_tick(
            data_root=data_root,
            cfg=cfg,
            now_ms=t0_ms + hour * 3_600_000,
            risk_policy=primary_policy(config_root),
            market_snapshot={k: dict(v) for k, v in market.items()},
        )
        ticks = run_portfolio_ticks(data_root, cfg, market, specs, now_ms=res["state"]["last_tick_ms"])
        if failed := sorted(pid for pid, tick in ticks.items() if tick.get("status") == "failed"):
            raise RuntimeError(f"portfolio ticks failed on the seeded data, so their payloads would go unchecked: {failed}")


def check_nested_contracts(client: TestClient, ts_index: TsSchemaIndex, report: ContractReport) -> None:
    """Run NESTED_PAYLOAD_CONTRACTS against a client of an app on a seeded data root."""
    openapi_schema = client.app.openapi()  # type: ignore[attr-defined]
    compare = client.get("/api/v1/portfolios")
    portfolio_ids = [
        str(row["id"])
        for row in (compare.json().get("portfolios") or [] if compare.status_code == 200 else [])
        if isinstance(row, dict) and (row.get("id") == "autopilot" or str(row.get("id", "")).startswith("pf_"))
    ]
    if not any(pid.startswith("pf_") for pid in portfolio_ids):
        report.errors.append("seeded /api/v1/portfolios lists no virtual fund portfolio (pf_*) to check")
    for endpoint, path, iface_name in NESTED_PAYLOAD_CONTRACTS:
        endpoints = [endpoint.replace("{pf}", pid) for pid in portfolio_ids] if "{pf}" in endpoint else [endpoint]
        for url in endpoints:
            resp = client.get(url)
            label = f"GET {url}" + (f" {path}" if path else "")
            if resp.status_code != 200:
                report.errors.append(f"{label}: HTTP {resp.status_code} on the seeded data root (expected 200)")
                continue
            payload = _payload_at(resp.json(), path)
            if payload is None:
                report.errors.append(f"{label}: empty on the seeded data root, nothing to check")
                continue
            report.checked_nested_paths.append(label)
            if iface_name in ts_index.interfaces:
                shape = _TsShape("object", spec=ts_index.interfaces[iface_name])
                check_nested_payload(label, payload, shape, ts_index, report.errors)
            elif (model := TS_GAPS_CHECKED_AGAINST_OPENAPI.get(iface_name)) is not None:
                report.notes.append(
                    f"{label}: no TS interface {iface_name!r} in types.ts; checked against OpenAPI {model} only"
                )
                _check_against_openapi_model(label, payload, model, openapi_schema, report.errors)
            else:
                report.errors.append(f"{label}: TypeScript interface {iface_name!r} not found in types.ts")


def verify_openapi_ts_contract(
    *,
    types_ts_path: Path = DEFAULT_TYPES_TS,
    api_workspace_path: Path = DEFAULT_API_WORKSPACE_TSX,
) -> ContractReport:
    """Run all deterministic offline OpenAPI <-> TypeScript contract checks."""
    report = ContractReport()
    ts_index = parse_ts_interfaces(types_ts_path.read_text(encoding="utf-8"))
    report.documented_v1_get_routes = parse_api_workspace_routes(api_workspace_path.read_text(encoding="utf-8"))

    for iface_name in CORE_TS_INTERFACES:
        if iface_name not in ts_index.interfaces:
            report.errors.append(f"types.ts missing required exported interface: {iface_name}")

    with tempfile.TemporaryDirectory(prefix="hl_openapi_contract_") as tmp_dir:
        data_root = Path(tmp_dir)
        app = create_app(data_root=data_root, build_sha="contract-check", built_at="2026-01-01T00:00:00Z", warmup=False)
        report.openapi_v1_get_routes = extract_openapi_v1_get_routes(app.openapi())

        if missing_docs := sorted(report.openapi_v1_get_routes - report.documented_v1_get_routes):
            report.errors.append(f"OpenAPI GET /api/v1/* routes missing in ApiWorkspace.tsx: {missing_docs}")
        if stale_docs := sorted(report.documented_v1_get_routes - report.openapi_v1_get_routes):
            report.errors.append(f"Stale routes in ApiWorkspace.tsx absent from OpenAPI: {stale_docs}")

        client = TestClient(app)
        for endpoint, iface_name in ENDPOINT_INTERFACE_CONTRACTS:
            resp = client.get(endpoint)
            if resp.status_code != 200:
                report.errors.append(f"GET {endpoint} returned HTTP {resp.status_code} (expected 200)")
                continue
            report.checked_endpoints.append(endpoint)
            _check_required_keys(f"GET {endpoint}", iface_name, resp.json(), ts_index, report.errors)

        check_schema_interface_pairs(app.openapi(), ts_index, report)

    with tempfile.TemporaryDirectory(prefix="hl_openapi_contract_seeded_") as tmp_dir:
        data_root = Path(tmp_dir)
        seed_contract_data_root(data_root)
        app = create_app(data_root=data_root, build_sha="contract-check", built_at="2026-01-01T00:00:00Z", warmup=False)
        check_nested_contracts(TestClient(app), ts_index, report)

    return report


def main() -> int:
    report = verify_openapi_ts_contract()
    if report.ok:
        print(
            "OK: OpenAPI <-> TypeScript contract verified "
            f"({len(report.openapi_v1_get_routes)} GET /api/v1/* routes documented, "
            f"{len(report.checked_endpoints)} live payload contracts, "
            f"{len(report.checked_nested_paths)} nested payloads, "
            f"{len(report.checked_schema_pairs)} response models checked)."
        )
        for note in report.notes:
            print(f"NOTE: {note}")
        return 0
    print("FAIL: OpenAPI <-> TypeScript contract mismatches detected:", file=sys.stderr)
    for err in report.errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
