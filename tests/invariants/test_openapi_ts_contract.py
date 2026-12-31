"""Permanent invariant tests guarding FastAPI OpenAPI <-> frontend/src/types.ts contract parity.

``types.ts`` is the entry point: it re-exports ``types.generated.ts`` (rendered from OpenAPI by
``scripts/ops/generate_ts_types.py``) and the hand-written ``types/*.ts``.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
from typing import Any

import pytest
import yaml

from scripts.ops import check_openapi_ts_contract as contract_checker
from scripts.ops import generate_ts_types as generator
from scripts.lib.ts_type_sources import load_ts_types

FRONTEND_SRC = contract_checker.DEFAULT_TYPES_TS.parent


@pytest.fixture(scope="module")
def seeded_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """What the check seeds before it reads the portfolio payloads: three fund ticks and every enabled portfolio."""
    root = tmp_path_factory.mktemp("seeded")
    contract_checker.seed_contract_data_root(root)
    return root


@pytest.fixture(autouse=True)
def seed_once(seeded_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Five tests run the whole check. Each gets its own copy of the seeded files instead of 40 ticks of its own."""
    monkeypatch.setattr(contract_checker, "seed_contract_data_root", lambda root: shutil.copytree(seeded_root, root, dirs_exist_ok=True))


def _copy_types(tmp_path: Path, mutations: dict[str, list[tuple[str, str]]] | None = None) -> Path:
    """A copy of the SPA's type files with ``{file: [(old, new), ...]}`` replaced; returns the copied ``types.ts``."""
    tmp_path.mkdir(exist_ok=True)
    for name in ("types.ts", "types.generated.ts"):
        shutil.copy(FRONTEND_SRC / name, tmp_path / name)
    shutil.copytree(FRONTEND_SRC / "types", tmp_path / "types")
    for name, replacements in (mutations or {}).items():
        text = (tmp_path / name).read_text(encoding="utf-8")
        for old, new in replacements:
            assert old in text, (name, old)
            text = text.replace(old, new, 1)
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path / "types.ts"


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
    assert len(report.generated_interfaces) >= 46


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
    header = "export interface V2ArchitecturePayload {\n"
    bad_types = _copy_types(
        tmp_path, {"types.generated.ts": [(header, header + "  phantom_missing_field: string;\n")]}
    )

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
        "frontend/src/types.generated.ts",
        "frontend/src/types/overview.ts",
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
    mutations = [
        # Nested arrays: portfolios[].positions[] and the detail page's row.positions[].
        ("export interface PortfolioPosition {\n", "export interface PortfolioPosition {\n  phantom_position_key: string;\n"),
        # Optional nested object: portfolios[].promotion.
        ("export interface PortfolioPromotion {\n", "export interface PortfolioPromotion {\n  phantom_promotion_key: number;\n"),
        # Inline object type of a field.
        (
            "  summary: PortfolioCompareSummary;",
            "  summary: { phantom_summary_key: number; portfolios: number; running: number; best_id: string | null };",
        ),
        # A TS-only optional field missing from the documented response_model.
        ("export interface PortfolioDetailSpec {\n", "export interface PortfolioDetailSpec {\n  phantom_optional_spec?: string;\n"),
    ]
    bad_types = _copy_types(tmp_path, {"types.generated.ts": mutations})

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


# --------------------------------------------------------------------------- split type files


def test_checker_sees_every_split_type_file(tmp_path: Path) -> None:
    """A field broken in any hand-written file under ``types/`` fails the check like it did in one big ``types.ts``."""

    def _phantom(interface: str) -> list[tuple[str, str]]:
        header = f"export interface {interface} {{\n"
        return [(header, f"{header}  phantom_{interface}: number;\n")]

    broken = {
        "types/overview.ts": "OverviewPayload",  # top-level payload
        "types/auth.ts": "AuthSessionPayload",
        "types/activity.ts": "ActivityLogPayload",
        "types/autopilot.ts": "AutopilotSleeveRow",  # /portfolios/{id} state.sleeves[], through a generated interface
        "types/diagnostics.ts": "ActiveAnomaly",  # hand-written side of a response model
    }
    mutations = {name: _phantom(interface) for name, interface in broken.items()}
    mutations["types.generated.ts"] = [("  sha: string;\n", "  sha: number;\n")]
    bad_types = _copy_types(tmp_path, mutations)
    report = contract_checker.verify_openapi_ts_contract(types_ts_path=bad_types)
    joined = "\n".join(report.errors)
    for interface in broken.values():
        assert f"phantom_{interface}" in joined, interface
    assert "state.sleeves[0] (AutopilotSleeveRow) missing required TS keys ['phantom_AutopilotSleeveRow']" in joined
    assert "'sha: number;'" in joined and "make update-api-types" in joined  # a hand edit of the generated file


def test_type_loader_reports_what_would_hide_a_type_from_the_check(tmp_path: Path) -> None:
    index, errors = load_ts_types(contract_checker.DEFAULT_TYPES_TS)
    assert errors == []
    declared = {
        name
        for path in (contract_checker.DEFAULT_GENERATED_TS, *sorted((FRONTEND_SRC / "types").glob("*.ts")))
        for name in re.findall(r"^export (?:interface|type) (\w+)", path.read_text(encoding="utf-8"), re.MULTILINE)
    }
    assert {*index.interfaces, *index.type_aliases} == declared and len(declared) >= 190

    entry = _copy_types(tmp_path, {"types.ts": [('export type * from "./types/overview";\n', "")]})
    index, errors = load_ts_types(entry)
    assert "OverviewPayload" not in index.interfaces
    assert any("does not re-export" in e and "overview.ts" in e for e in errors)

    entry.write_text(
        'export type * from "./types/auth";\nexport type * from "./types/gone";\nexport type { A } from "./types/live";\n'
        "export interface AuthSessionPayload { address: string }\n",
        encoding="utf-8",
    )
    joined = "\n".join(load_ts_types(entry)[1])
    assert "types/gone.ts: re-exported by the types.ts chain but the file does not exist" in joined
    assert "only `export type * from" in joined
    assert "AuthSessionPayload is declared in both types.ts and types/auth.ts" in joined


# --------------------------------------------------------------------------- generated types


def test_generated_types_match_openapi() -> None:
    """``types.generated.ts`` is what the Pydantic response models render to; the failure names the update command."""
    error = generator.staleness_error(generator.openapi_document())
    assert error is None, error


def test_stale_generated_types_fail_with_the_update_command(tmp_path: Path) -> None:
    schema = generator.openapi_document()
    rendered = generator.render_types(schema)
    assert rendered == generator.render_types(generator.openapi_document()), "the generator must be deterministic"
    stale = tmp_path / "types.generated.ts"
    assert "make update-api-types" in str(generator.staleness_error(schema, stale))  # missing file

    # A new field of a model and a hand edit of the file are both caught.
    stale.write_text(rendered, encoding="utf-8")
    assert generator.staleness_error(schema, stale) is None
    schema["components"]["schemas"]["BuildInfoModel"]["properties"]["region"] = {"type": "string"}
    error = str(generator.staleness_error(schema, stale))
    assert "region?: string;" in error and "make update-api-types" in error

    stale.write_text(rendered.replace("  sha: string;\n", "  sha: number;\n"), encoding="utf-8")
    assert "'sha: number;'" in str(generator.staleness_error(generator.openapi_document(), stale))


def test_checker_rejects_a_generated_reference_to_a_missing_handwritten_type(tmp_path: Path) -> None:
    entry = _copy_types(tmp_path, {"types/analytics.ts": [("export interface AnalyticsCurve {", "export interface Curve {")]})
    report = contract_checker.ContractReport()
    contract_checker.check_generated_types(
        generator.openapi_document(), entry.with_name("types.generated.ts"), load_ts_types(entry)[0], report
    )
    assert report.errors == [
        "types.generated.ts refers to hand-written types that types.ts does not export: ['AnalyticsCurve']"
    ]


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"type": "integer"}, "number"),
        ({"title": "Value"}, "unknown"),
        ({"anyOf": [{"type": "integer"}, {"type": "number"}, {"type": "null"}]}, "number | null"),
        ({"anyOf": [{}, {"type": "null"}]}, "unknown"),
        ({"enum": ["a", "b"], "type": "string"}, '"a" | "b"'),
        ({"type": "array", "items": {"anyOf": [{"type": "number"}, {"type": "null"}]}}, "Array<number | null>"),
        ({"type": "array", "items": {"$ref": "#/components/schemas/PortfolioPositionModel"}}, "PortfolioPosition[]"),
        ({"type": "array", "prefixItems": [{"type": "number"}, {"type": "string"}]}, "[number, string]"),
        ({"type": "object", "additionalProperties": True}, "Record<string, unknown>"),
        ({"type": "object", "additionalProperties": {"type": "boolean"}}, "Record<string, boolean>"),
    ],
)
def test_openapi_to_typescript_types(schema: dict[str, Any], expected: str) -> None:
    assert generator.ts_type(schema, "Model.field") == expected


def test_generator_refuses_unknown_schemas_and_stale_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Model.field: no TypeScript rule"):
        generator.ts_type({"allOf": [{"type": "string"}]}, "Model.field")

    schema = generator.openapi_document()
    tables = generator.OPAQUE_FIELD_TYPES
    monkeypatch.setattr(generator, "OPAQUE_FIELD_TYPES", {**tables, ("BuildInfoModel", "gone"): "Row"})
    with pytest.raises(ValueError, match="BuildInfoModel.gone"):
        generator.render_types(schema)
    # A field the model types itself must leave the table, or the hand-written type would silently win.
    monkeypatch.setattr(generator, "OPAQUE_FIELD_TYPES", {**tables, ("BuildInfoModel", "sha"): "Row"})
    with pytest.raises(ValueError, match="BuildInfoModel.sha.*not one plain object"):
        generator.render_types(schema)
