"""Check all Python application and CLI modules on pull requests and releases."""

from __future__ import annotations

from pathlib import Path
import tomllib

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_pyright_covers_entire_backend() -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pyright"]
    assert {"src", "scripts"} <= set(cfg["include"])
    assert not cfg.get("exclude")
    assert not cfg.get("ignore")
    assert cfg["typeCheckingMode"] in {"basic", "standard", "strict"}
    assert not any(k.startswith("report") and v in (False, "none", "warning") for k, v in cfg.items())


def test_ci_and_release_run_pyright_before_pytest() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "PYRIGHT := .venv/bin/pyright" in makefile
    assert "typecheck:\n\t$(PYRIGHT)" in makefile
    for workflow, job in (("ci", "tests"), ("release", "verify-python")):
        path = ROOT / ".github/workflows" / f"{workflow}.yml"
        steps = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"][job]["steps"]
        lines = [line.strip() for step in steps for line in step.get("run", "").splitlines()]
        assert "make typecheck" in lines
        pytest_idx = next(i for i, line in enumerate(lines) if line.startswith(".venv/bin/pytest"))
        assert lines.index("make typecheck") < pytest_idx
