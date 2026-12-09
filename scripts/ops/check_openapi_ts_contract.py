"""Offline OpenAPI <-> TypeScript contract verifier for FastAPI & Live Desk SPA.

Introspects ``create_app().openapi()`` against an isolated temporary ``data_root``
(zero network calls, zero repo state mutation) and verifies:
1. Public ``GET /api/v1/*`` OpenAPI routes match ``API_ENDPOINTS`` in ``ApiWorkspace.tsx``.
2. Core response payload interfaces exist in ``frontend/src/types.ts``.
3. Key read-only endpoints return every non-optional top-level key declared in their
   corresponding ``frontend/src/types.ts`` interface (including seeded ``promotion_gate``
   on ``/api/v1/v2/architecture``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

from fastapi.testclient import TestClient

from hl_quant.api.app import create_app
from hl_quant.shadow.promotion_gate import evaluate_unified_portfolio_promotion_gate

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
    "UnifiedPortfolioPromotionGate",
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


@dataclass(frozen=True)
class TsSchemaIndex:
    interfaces: dict[str, TsInterfaceSpec]
    type_aliases: frozenset[str]


@dataclass
class ContractReport:
    openapi_v1_get_routes: set[str] = field(default_factory=set)
    documented_v1_get_routes: set[str] = field(default_factory=set)
    checked_endpoints: list[str] = field(default_factory=list)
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
    for stmt in statements:
        cleaned = stmt.lstrip(",; \t\r\n")
        if not cleaned or cleaned.startswith("["):
            continue
        if (m := _FIELD_RE.match(cleaned)) is None:
            continue
        name = m.group(1) or m.group(2) or m.group(3)
        if name:
            (optional if m.group(4) == "?" else required).append(name)
    return tuple(required), tuple(optional)


def parse_ts_interfaces(ts_source: str) -> TsSchemaIndex:
    """Parse exported ``interface`` definitions and ``type`` alias names from TypeScript source."""
    stripped = _strip_ts_comments(ts_source)
    interfaces: dict[str, TsInterfaceSpec] = {}
    for m in _IFACE_HEADER_RE.finditer(stripped):
        name = m.group(1)
        close_idx = _find_matching_brace(stripped, m.end() - 1)
        req, opt = _extract_top_level_fields(stripped[m.end() : close_idx])
        interfaces[name] = TsInterfaceSpec(name=name, required_fields=req, optional_fields=opt)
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

        up_dir = data_root / "hl_unified_portfolio"
        up_dir.mkdir(parents=True, exist_ok=True)
        seed_state: dict[str, Any] = {
            "observed_at_ms": 1_796_200_000_000, "equity_usd": 250_000.0, "intents_count": 4,
            "pretrade_netting_efficiency_pct": 18.5, "estimated_fee_savings_usd": 12.5,
            "net_dollar_frac": 0.002, "net_btc_beta": 0.01, "gross_leverage": 1.1,
            "solve_ms": 1.4, "converged": True,
            "treasury": {
                "hlp_weight": 0.04, "unswept_cash_pct": 0.1,
                "blended_idle_apr_pct": 8.5, "free_collateral_usd": 150_000.0,
            },
        }
        seed_state["promotion_gate"] = evaluate_unified_portfolio_promotion_gate(seed_state).to_dict()
        (up_dir / "state.json").write_text(json.dumps(seed_state), encoding="utf-8")

        seeded_resp = client.get("/api/v1/v2/architecture")
        if seeded_resp.status_code != 200:
            report.errors.append(f"GET /api/v1/v2/architecture (seeded) returned HTTP {seeded_resp.status_code}")
        else:
            body = seeded_resp.json()
            up_block = body.get("unified_portfolio") if isinstance(body, dict) else None
            pg_block = up_block.get("promotion_gate") if isinstance(up_block, dict) else None
            _check_required_keys("GET /api/v1/v2/architecture (seeded)", "V2ArchitecturePayload", body, ts_index, report.errors)
            _check_required_keys("GET /api/v1/v2/architecture.unified_portfolio", "V2UnifiedPortfolioSummary", up_block, ts_index, report.errors)
            _check_required_keys("GET /api/v1/v2/architecture.unified_portfolio.promotion_gate", "UnifiedPortfolioPromotionGate", pg_block, ts_index, report.errors)

    return report


def main() -> int:
    report = verify_openapi_ts_contract()
    if report.ok:
        print(
            "OK: OpenAPI <-> TypeScript contract verified "
            f"({len(report.openapi_v1_get_routes)} GET /api/v1/* routes documented, "
            f"{len(report.checked_endpoints)} live payload contracts + promotion_gate checked)."
        )
        return 0
    print("FAIL: OpenAPI <-> TypeScript contract mismatches detected:", file=sys.stderr)
    for err in report.errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
