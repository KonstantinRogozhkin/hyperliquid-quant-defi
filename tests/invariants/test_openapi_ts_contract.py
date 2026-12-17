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
