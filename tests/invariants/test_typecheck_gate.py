"""Check all Python application and CLI modules on pull requests and releases."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tomllib

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_pyright_covers_entire_backend() -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pyright"]
    assert {"src", "scripts"} <= set(cfg["include"])
    assert not cfg.get("exclude")
    assert not cfg.get("ignore")
    assert cfg["typeCheckingMode"] in {"basic", "standard", "strict"}
    assert not any(k.startswith("report") and v in (False, "none", "warning") for k, v in cfg.items())


def _run_lines(job: dict) -> list[str]:
    return [line.strip() for step in job["steps"] for line in step.get("run", "").splitlines()]


def test_ci_and_release_gate_on_pyright_and_pytest() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "PYRIGHT := .venv/bin/pyright" in makefile
    assert "typecheck:\n\tPYRIGHT=$(PYRIGHT) zsh scripts/ops/typecheck_sharded.sh" in makefile

    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    assert "make typecheck" in _run_lines(ci["typecheck"])
    assert any(line.startswith(".venv/bin/pytest") for line in _run_lines(ci["unit"]))
    # The required `tests` check aggregates both jobs and must fail unless each one succeeded.
    agg = ci["tests"]
    assert agg["if"] == "always()"
    assert {"changes", "typecheck", "unit", "docker-smoke"} <= set(agg["needs"])
    agg_run = "\n".join(_run_lines(agg))
    assert 'require typecheck "$TYPECHECK" "$RUN_PY"' in agg_run
    assert 'require unit "$UNIT" "$RUN_PY"' in agg_run
    assert 'require docker-smoke "$DOCKER_SMOKE" "$RUN_DOCKER"' in agg_run
    assert 'if [ "$CHANGES" != "success" ]' in agg_run

    rel = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"))["jobs"]
    assert "make typecheck" in _run_lines(rel["verify-typecheck"])
    assert any(line.startswith(".venv/bin/pytest") for line in _run_lines(rel["verify-unit"]))
    required = {"verify-typecheck", "verify-unit", "verify-frontend"}
    # Images are pushed only after every verification job succeeded, and deploy needs them directly.
    steps = rel["build-and-push"]["steps"]
    names = [step.get("name", "") for step in steps]
    wait_idx = next(i for i, name in enumerate(names) if name.startswith("Wait for verify"))
    push_idx = next(i for i, name in enumerate(names) if name.startswith("Push verified"))
    assert wait_idx < push_idx
    # The API lists every part of verify-unit as its own job: all of them must be waited for, by their exact names.
    unit = rel["verify-unit"]
    assert unit["name"] == "verify-unit-${{ matrix.shard }}"
    parts = {f"verify-unit-{shard}" for shard in unit["strategy"]["matrix"]["shard"]}
    waited = steps[wait_idx]["env"]["REQUIRED_JOBS"].split()
    assert len(waited) == len(set(waited))
    assert set(waited) == (required - {"verify-unit"}) | parts
    assert required <= set(rel["deploy-dokploy"]["needs"])


@pytest.mark.skipif(shutil.which("zsh") is None, reason="zsh is not installed on this runner")
def test_sharded_typecheck_covers_exactly_the_pyright_include_set() -> None:
    out = subprocess.run(
        ["zsh", str(ROOT / "scripts/ops/typecheck_sharded.sh"), "--print-shards"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    shards: dict[str, list[str]] = {"heavy": [], "rest": []}
    for line in out.splitlines():
        shard, path = line.split("\t", 1)
        shards[shard].append(path)
    assert shards["heavy"], "at least one heavy shard file"
    assert not set(shards["heavy"]) & set(shards["rest"])
    include = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pyright"]["include"]
    expected = {
        p.relative_to(ROOT).as_posix()
        for d in include
        for p in (ROOT / d).rglob("*.py")
        if "__pycache__" not in p.parts and not any(part.startswith(".") for part in p.relative_to(ROOT).parts)
    }
    assert set(shards["heavy"]) | set(shards["rest"]) == expected
