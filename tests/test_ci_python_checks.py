"""CI runs the whole Python suite once: in parallel parts, and on ``main`` either in ci.yml or in release.yml."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "ops" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jobs(workflow: str) -> dict[str, Any]:
    return yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))["jobs"]


# ------------------------------------------------------------------------------------ parts of the suite


@pytest.mark.parametrize("parts", [1, 2, 3, 5])
def test_parts_hold_every_test_file_exactly_once(parts: int, pytestconfig: pytest.Config) -> None:
    # The script finds files by the default rules of pytest, so the project must keep those rules.
    assert pytestconfig.getini("python_files") == ["test_*.py", "*_test.py"]
    assert pytestconfig.getini("testpaths") == ["tests"]
    skipped = [p for d in (ROOT / "tests").rglob("*") if d.is_dir() for p in pytestconfig.getini("norecursedirs") if d.match(p)]
    assert not skipped, "pytest does not enter these directories, the parts would"

    shard = _script("ci_test_shard")
    files = shard.test_files()
    expected = {p.relative_to(ROOT) for p in (ROOT / "tests").rglob("*.py") if p.name.startswith("test_") or p.stem.endswith("_test")}
    assert set(files) == expected and len(files) > 400
    split = shard.split(shard.weights(files, shard.read_durations()), parts)
    assert len(split) == parts and all(split)
    assert sorted(p for part in split for p in part) == sorted(files)


def test_parts_carry_the_same_work(tmp_path: Path) -> None:
    """By size one part had two and a half times the work of the others: its slowest file is not its largest."""
    shard = _script("ci_test_shard")
    files, recorded = shard.test_files(), shard.read_durations()
    gone = sorted(set(recorded) - {p.as_posix() for p in files})
    assert recorded and not gone, f"renamed or deleted: fix these lines of tests/fixtures/test_durations.json: {gone}"
    load = [sum(shard.weights(part, recorded).values()) for part in shard.split(shard.weights(files, recorded), 3)]
    assert max(load) < 1.05 * min(load)
    # A new file is a quick one until it is recorded, and a broken record still deals out every file.
    assert shard.weights([Path("tests/test_new.py")], recorded) == {Path("tests/test_new.py"): shard.QUICK_FILE_S}
    broken = tmp_path / "durations.json"
    for text in ("{", "[1]", '{"tests/test_a.py": "slow"}'):
        broken.write_text(text, encoding="utf-8")
        assert shard.read_durations(broken) == {}
    assert shard.read_durations(tmp_path / "missing.json") == {}


def test_a_partial_recording_keeps_the_other_files() -> None:
    recorder = importlib.import_module("scripts.lib.record_test_durations")
    here, other = "tests/test_ci_python_checks.py", "tests/test_common_io_num.py"
    old = {here: 9.0, other: 4.0, "tests/test_deleted.py": 7.0}
    assert recorder.merged(old, {here: 2.04}) == {here: 2.0, other: 4.0}
    assert recorder.merged(old, {here: 0.4}) == {other: 4.0}  # quick now, so it needs no record


def test_a_part_out_of_range_or_empty_fails(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty answer would make the step call bare ``pytest``; a wrong number would silently skip tests."""
    shard = _script("ci_test_shard")
    for argv in (["0", "3"], ["4", "3"], ["1", "0"]):
        with pytest.raises(SystemExit) as exc:
            shard.main(argv)
        assert exc.value.code == 2
    monkeypatch.setattr(shard, "test_files", lambda: [])
    with pytest.raises(SystemExit):
        shard.main(["1", "3"])
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(("workflow", "job"), [("ci.yml", "unit"), ("release.yml", "verify-unit")])
def test_every_part_is_run_and_lint_runs_once(workflow: str, job: str) -> None:
    unit = _jobs(workflow)[job]
    shards = unit["strategy"]["matrix"]["shard"]
    assert shards == list(range(1, len(shards) + 1))
    assert unit["strategy"]["fail-fast"] is False
    lint, tests = unit["steps"][-2:]
    assert lint["if"] == "matrix.shard == 1"
    assert lint["run"].split("\n")[:2] == [".venv/bin/ruff check src scripts tests", "make check-portfolio"]
    # The number of parts is the size of the matrix, so the two cannot disagree.
    assert tests["env"] == {"SHARD": "${{ matrix.shard }}", "SHARDS": "${{ strategy.job-total }}"}
    assert "if" not in tests and "continue-on-error" not in unit and "continue-on-error" not in tests


def test_release_repeats_exactly_the_python_checks_of_ci() -> None:
    """ci.yml leaves these checks to release.yml on main, so the two must stay the same."""
    ci, release = _jobs("ci.yml"), _jobs("release.yml")
    for ci_job, release_job in (("typecheck", "verify-typecheck"), ("unit", "verify-unit")):
        a, b = ci[ci_job], release[release_job]
        assert b["steps"][0]["with"].pop("ref") == "${{ needs.gate.outputs.sha }}"  # the exact released commit
        for key in ("env", "strategy", "timeout-minutes", "runs-on", "steps"):
            assert a.get(key) == b.get(key), (ci_job, key)


# ------------------------------------------------------------------------- which workflow verifies a push


def _git(cwd: Path, *args: str) -> str:
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", *ident, *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    out = tmp_path / "repo"
    for rel in (".github/workflows/release.yml", "scripts/ops/check_prod_drift.py", "scripts/ops/release_verifies_push.py"):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, out / rel)
    _git(out, "init", "-q", "-b", "main")
    _git(out, "add", "-A")
    _git(out, "commit", "-q", "-m", "base")
    return out


def _changes(repo: Path, paths: list[str], *, event: str = "push", before: str | None = None) -> dict[str, str]:
    """Outputs of the ``changes`` step of ci.yml for a commit that touches ``paths``."""
    base = _git(repo, "rev-parse", "HEAD")
    for path in paths:
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        with (repo / path).open("a", encoding="utf-8") as fh:
            fh.write("# x\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")
    step = next(s for s in _jobs("ci.yml")["changes"]["steps"] if s.get("id") == "changes")
    out = repo.parent / "output"
    out.write_text("", encoding="utf-8")
    env = {**os.environ, "GITHUB_OUTPUT": str(out), "EVENT_NAME": event, "BASE_SHA": base, "BEFORE_SHA": before or base}
    subprocess.run(["bash", "-e", "-c", step["run"]], cwd=repo, check=True, capture_output=True, env=env)
    return dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())


@pytest.mark.parametrize(
    ("paths", "run_py"),
    [
        (["src/hl_quant/a.py"], "false"),  # release.yml starts and verifies the whole tree
        (["src/hl_quant/a.py", "tests/test_a.py"], "false"),
        (["docs/wiki/Home.md", "docker-compose.dokploy.yml"], "false"),
        ([".github/workflows/release.yml"], "false"),
        (["tests/test_a.py"], "true"),  # release.yml does not start on these
        (["Makefile"], "true"),
        (["docs/grafana/a.json"], "true"),
        (["docker-compose.yml"], "true"),
        ([".github/workflows/ci.yml"], "true"),
    ],
)
def test_a_push_to_main_is_verified_by_exactly_one_workflow(repo: Path, paths: list[str], run_py: str) -> None:
    assert _changes(repo, paths) == {"run_py": run_py, "run_docker": "false"}


def test_pull_requests_and_doubtful_pushes_are_always_checked_in_ci(repo: Path) -> None:
    changed = ["src/hl_quant/a.py", "docker/x"]
    assert _changes(repo, changed, event="pull_request") == {"run_py": "true", "run_docker": "true"}
    assert _changes(repo, changed, event="workflow_dispatch")["run_py"] == "true"
    assert _changes(repo, changed, before="0" * 40)["run_py"] == "true"
    assert _changes(repo, changed, before="1" * 40)["run_py"] == "true"  # not in the shallow checkout
    (repo / "scripts/ops/release_verifies_push.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
    assert _changes(repo, changed)["run_py"] == "true"


def test_release_path_filter_is_read_like_github_reads_it() -> None:
    sys.path.insert(0, str(ROOT / "scripts" / "ops"))
    try:
        mod = _script("release_verifies_push")
    finally:
        sys.path.pop(0)
    patterns = mod.release_paths((WORKFLOWS / "release.yml").read_text(encoding="utf-8"))
    assert mod.release_starts(["src/x.py"], patterns) and mod.release_starts(["README.md", "uv.lock"], patterns)
    assert not mod.release_starts(["srcs/x.py", "tests/src/x.py", "uv.lock.bak", ""], patterns)
    assert not mod.release_starts([f"docs/{i}" for i in range(mod.MAX_FILES)] + ["src/x.py"], patterns)
    for unsupported in ("src/*.py", "**/x.py", "src**"):
        with pytest.raises(ValueError, match="unsupported path filter"):
            mod.matches("src/x.py", unsupported)
