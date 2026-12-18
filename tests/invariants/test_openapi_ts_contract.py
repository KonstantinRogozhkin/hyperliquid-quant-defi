"""Permanent invariant tests guarding FastAPI OpenAPI <-> frontend/src/types.ts contract parity."""

from __future__ import annotations

from pathlib import Path
import re

import pytest
import yaml

from scripts.ops import check_openapi_ts_contract as contract_checker


def test_openapi_typescript_contract_parity() -> None:
    """FastAPI OpenAPI, ApiWorkspace.tsx, and frontend/src/types.ts stay permanently synchronized."""
    report = contract_checker.verify_openapi_ts_contract()
    assert report.ok, "OpenAPI <-> TypeScript contract mismatches:\n" + "\n".join(report.errors)
    assert report.openapi_v1_get_routes == report.documented_v1_get_routes
    assert len(report.openapi_v1_get_routes) >= 20
    for expected_ep in (
        "/api/v1/overview",
        "/api/v1/analytics",
        "/api/v1/payback",
        "/api/v1/trades",
        "/api/v1/diagnostics/doctor",
        "/api/v1/v2/architecture",
    ):
        assert expected_ep in report.checked_endpoints
    nested = set(report.checked_nested_paths)
    assert "GET /api/v1/portfolios" in nested
    assert "GET /api/v1/portfolios/autopilot" in nested
    assert any(p.startswith("GET /api/v1/portfolios/pf_") for p in nested)
    assert "GET /api/v1/overview fund_portfolios" in nested
    assert "PortfolioCompareRowModel <-> PortfolioCompareRow" in report.checked_schema_pairs
    assert len(report.checked_schema_pairs) >= 20


def test_openapi_ts_contract_cli_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    rc = contract_checker.main()
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert "OK:" in captured.out


def test_ts_parser_handles_nested_braces_comments_optional_and_arrows() -> None:
    sample_ts = """
    // Leading comment
    export type SampleAlias = "A" | "B";
    export interface SamplePayload {
      /* block comment with { fake: string; } */
      required_id: string;
      "7d": number | null;
      nested: {
        inner_only: number;
        deep: { deepest: boolean };
      };
      callback_map: Record<string, (x: number) => void>;
      optional_note?: string | null;
      [key: string]: unknown;
    }
    """
    idx = contract_checker.parse_ts_interfaces(sample_ts)
    assert "SampleAlias" in idx.type_aliases
    spec = idx.interfaces["SamplePayload"]
    assert spec.required_fields == ("required_id", "7d", "nested", "callback_map")
    assert spec.optional_fields == ("optional_note",)


def test_contract_checker_detects_schema_drift_and_missing_route(tmp_path: Path) -> None:
    bad_types = tmp_path / "types.ts"
    orig_types = contract_checker.DEFAULT_TYPES_TS.read_text(encoding="utf-8")
    mutated_types = orig_types.replace(
        "export interface V2ArchitecturePayload {\n",
        "export interface V2ArchitecturePayload {\n  phantom_missing_field: string;\n",
        1,
    )
    assert mutated_types != orig_types
    bad_types.write_text(mutated_types, encoding="utf-8")

    bad_workspace = tmp_path / "ApiWorkspace.tsx"
    orig_ws = contract_checker.DEFAULT_API_WORKSPACE_TSX.read_text(encoding="utf-8")
    mutated_ws = orig_ws.replace('path: "/api/v1/v2/architecture"', 'path: "/api/v1/v2/removed-stale"', 1)
    assert mutated_ws != orig_ws
    bad_workspace.write_text(mutated_ws, encoding="utf-8")

    report = contract_checker.verify_openapi_ts_contract(
        types_ts_path=bad_types,
        api_workspace_path=bad_workspace,
    )
    assert not report.ok
    joined = "\n".join(report.errors)
    assert "phantom_missing_field" in joined
    assert "/api/v1/v2/architecture" in joined
    assert "/api/v1/v2/removed-stale" in joined


def test_ci_python_job_runs_contract_check_on_frontend_contract_file_changes() -> None:
    """A PR touching only the TS side of the contract must still trigger the pytest job that verifies it."""
    repo_root = Path(__file__).resolve().parents[2]
    ci_wf = yaml.safe_load((repo_root / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    step = next(s for s in ci_wf["jobs"]["changes"]["steps"] if s.get("id") == "changes")
    run_py_line = next(
        line for line in step["run"].splitlines() if "grep -Eq" in line and "src/" in line and "tests/" in line
    )
    pattern = re.search(r"grep -Eq '([^']+)'", run_py_line)
    assert pattern is not None
    run_py_re = re.compile(pattern.group(1))
    for changed in (
        "frontend/src/types.ts",
        "frontend/src/components/ApiWorkspace.tsx",
        "src/hl_quant/api/app.py",
        "scripts/ops/check_openapi_ts_contract.py",
    ):
        assert run_py_re.search(changed), changed
    # Unrelated frontend-only edits keep skipping the Python job.
    assert not run_py_re.search("frontend/src/components/OverviewTab.tsx")
    assert not run_py_re.search("frontend/src/types.ts.bak")


def test_contract_checker_detects_nested_and_response_model_drift(tmp_path: Path) -> None:
    """Drift deep inside the portfolio payloads, or between a response_model and its TS type, fails the check."""
    orig = contract_checker.DEFAULT_TYPES_TS.read_text(encoding="utf-8")
    mutations = (
        # Nested arrays: portfolios[].positions[] and the detail page's row.positions[].
        ("export interface PortfolioPosition {\n", "export interface PortfolioPosition {\n  phantom_position_key: string;\n"),
        # Optional nested object: portfolios[].promotion.
        ("export interface PortfolioPromotion {\n", "export interface PortfolioPromotion {\n  phantom_promotion_key: number;\n"),
        # Inline object type of a field.
        ("  summary: { portfolios: number;", "  summary: { phantom_summary_key: number; portfolios: number;"),
        # A TS-only optional field missing from the documented response_model.
        ("export interface PortfolioDetailSpec {\n", "export interface PortfolioDetailSpec {\n  phantom_optional_spec?: string;\n"),
    )
    mutated = orig
    for old, new in mutations:
        assert old in mutated, old
        mutated = mutated.replace(old, new, 1)
    bad_types = tmp_path / "types.ts"
    bad_types.write_text(mutated, encoding="utf-8")

    report = contract_checker.verify_openapi_ts_contract(types_ts_path=bad_types)
    joined = "\n".join(report.errors)
    assert not report.ok
    assert "portfolios[0].positions[0] (PortfolioPosition) missing required TS keys ['phantom_position_key']" in joined
    assert "row.positions[0] (PortfolioPosition)" in joined
    assert "promotion (PortfolioPromotion) missing required TS keys ['phantom_promotion_key']" in joined
    assert "summary (<inline>) missing required TS keys ['phantom_summary_key']" in joined
    assert "PortfolioPositionModel <-> PortfolioPosition: TS-required fields not declared in OpenAPI" in joined
    assert "PortfolioDetailSpecModel <-> PortfolioDetailSpec: TS fields not declared in OpenAPI: ['phantom_optional_spec']" in joined


def test_ts_type_resolution_follows_arrays_maps_unions_and_inline_objects() -> None:
    idx = contract_checker.parse_ts_interfaces(
        """
        export interface Leaf { id: string; note?: string }
        export interface Root {
          one: Leaf | null;
          many: Leaf[];
          generic: Array<Leaf>;
          by_id: Record<string, Leaf>;
          inline: { a: number; b?: Leaf };
          scalar: number | null;
          either: Leaf | string;
        }
        """
    )
    resolve = contract_checker._resolve_ts_type
    types = idx.interfaces["Root"].field_types
    assert resolve(types["one"], idx).spec.name == "Leaf"  # type: ignore[union-attr]
    assert resolve(types["many"], idx).kind == "array"  # type: ignore[union-attr]
    assert resolve(types["generic"], idx).item.spec.name == "Leaf"  # type: ignore[union-attr]
    assert resolve(types["by_id"], idx).kind == "map"  # type: ignore[union-attr]
    inline = resolve(types["inline"], idx)
    assert inline is not None and inline.spec is not None and inline.spec.required_fields == ("a",)
    assert resolve(types["scalar"], idx) is None
    assert resolve(types["either"], idx) is None  # ambiguous union: nothing structural to check

    errors: list[str] = []
    payload = {
        "one": {"id": "x"},
        "many": [{"id": "y"}, {"note": "no id"}],
        "generic": [],
        "by_id": {"k": {}},
        "inline": {"a": 1, "b": {"note": "n"}},
        "scalar": None,
        "either": "s",
    }
    contract_checker.check_nested_payload("T", payload, contract_checker._TsShape("object", spec=idx.interfaces["Root"]), idx, errors)
    assert errors == [
        "T: many[1] (Leaf) missing required TS keys ['id']",
        "T: by_id['k'] (Leaf) missing required TS keys ['id']",
        "T: inline.b (Leaf) missing required TS keys ['id']",
    ]
