"""Scripts import ``hl_quant`` only after putting ``src/`` on ``sys.path``.

The worker image installs the dependencies but not the project (``uv sync --no-install-project``), so a
script finds ``hl_quant`` only through its own ``sys.path.insert(0, SRC)``. A developer venv has the project
installed, so an import placed above that line works locally and in most tests, then crashes the job on
prod. This pins the order for every script.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Developer/CI tools run from the project venv (``make check-api-types``), never in the worker image.
DEV_TOOLS_RUN_FROM_PROJECT_VENV: frozenset[str] = frozenset({"scripts/ops/check_openapi_ts_contract.py"})


def _is_sys_path_setup(node: ast.stmt) -> bool:
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr in {"insert", "append"}
            and isinstance(sub.func.value, ast.Attribute)
            and sub.func.value.attr == "path"
            and isinstance(sub.func.value.value, ast.Name)
            and sub.func.value.value.id == "sys"
        ):
            return True
    return False


def _imports_hl_quant(node: ast.stmt) -> bool:
    if isinstance(node, ast.Import):
        return any(a.name == "hl_quant" or a.name.startswith("hl_quant.") for a in node.names)
    if isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        return node.level == 0 and (mod == "hl_quant" or mod.startswith("hl_quant."))
    return False


def test_scripts_import_hl_quant_after_the_src_path_setup() -> None:
    offenders: list[str] = []
    for path in sorted((ROOT / "scripts").rglob("*.py")):
        if str(path.relative_to(ROOT)) in DEV_TOOLS_RUN_FROM_PROJECT_VENV:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        setup_line = next((n.lineno for n in tree.body if _is_sys_path_setup(n)), None)
        for node in tree.body:
            if not _imports_hl_quant(node):
                continue
            if setup_line is None or node.lineno < setup_line:
                where = "no sys.path setup" if setup_line is None else f"sys.path setup at line {setup_line}"
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} imports hl_quant before src/ is on sys.path ({where})")
    assert not offenders, (
        "Scripts must put src/ on sys.path before importing hl_quant (the worker image does not install the "
        "project):\n" + "\n".join(offenders)
    )


def test_dev_tool_exemptions_still_exist() -> None:
    missing = sorted(rel for rel in DEV_TOOLS_RUN_FROM_PROJECT_VENV if not (ROOT / rel).is_file())
    assert not missing, f"Stale exemptions: {missing}"
