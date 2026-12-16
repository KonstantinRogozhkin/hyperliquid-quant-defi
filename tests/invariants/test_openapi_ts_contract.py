"""Permanent invariant tests guarding FastAPI OpenAPI <-> frontend/src/types.ts contract parity."""

from __future__ import annotations

import json
from pathlib import Path
import re

from fastapi.testclient import TestClient
import pytest
import yaml

from hl_quant.api.app import create_app
from hl_quant.shadow.promotion_gate import evaluate_unified_portfolio_promotion_gate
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


def test_v2_architecture_surfaces_promotion_gate_when_present(tmp_path: Path) -> None:
    app = create_app(data_root=tmp_path, build_sha="deadbeef", warmup=False)
    client = TestClient(app)

    # 1. Empty data root: promotion_gate defaults to absent/None
    r_empty = client.get("/api/v1/v2/architecture")
    assert r_empty.status_code == 200
    assert r_empty.json()["unified_portfolio"].get("promotion_gate") is None

    # 2. Seed hl_unified_portfolio/state.json with promotion_gate from evaluate_unified_portfolio_promotion_gate
    up_dir = tmp_path / "hl_unified_portfolio"
    up_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "observed_at_ms": 1_796_200_000_000,
        "equity_usd": 250_000.0,
        "intents_count": 6,
        "pretrade_netting_efficiency_pct": 22.0,
        "estimated_fee_savings_usd": 14.0,
        "net_dollar_frac": 0.001,
        "net_btc_beta": 0.008,
        "gross_leverage": 1.2,
        "solve_ms": 1.8,
        "converged": True,
        "treasury": {
            "hlp_weight": 0.04,
            "unswept_cash_pct": 0.15,
            "blended_idle_apr_pct": 8.4,
            "free_collateral_usd": 160_000.0,
        },
    }
    verdict = evaluate_unified_portfolio_promotion_gate(state).to_dict()
    state["promotion_gate"] = verdict
    (up_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")

    r_seeded = client.get("/api/v1/v2/architecture")
    assert r_seeded.status_code == 200
    pg = r_seeded.json()["unified_portfolio"]["promotion_gate"]
    assert pg == verdict
    assert pg["status"] in {"READY", "NOT_READY", "BLOCKED"}
    assert isinstance(pg["eligible_for_cutover"], bool)
    assert isinstance(pg["checks"], list) and len(pg["checks"]) > 0

    # 3. Explicit null promotion_gate in state.json -> exposed as None
    state["promotion_gate"] = None
    (up_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    r_null = client.get("/api/v1/v2/architecture")
    assert r_null.status_code == 200
    assert "promotion_gate" in r_null.json()["unified_portfolio"]
    assert r_null.json()["unified_portfolio"]["promotion_gate"] is None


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
