"""Which release may go out: a newer docs commit of ``main`` must not cancel the release of the code before it."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / ".github" / "workflows" / "release.yml"


def _git(cwd: Path, *args: str) -> str:
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", *ident, *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, path: str) -> str:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    with (repo / path).open("a", encoding="utf-8") as fh:
        fh.write("x\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", path)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def main(tmp_path: Path) -> Path:
    repo = tmp_path / "origin"
    for rel in (".github/workflows/release.yml", "scripts/ops/check_prod_drift.py", "scripts/ops/check_release_tip.py"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, repo / rel)
    _git(repo, "init", "-q", "-b", "main")
    _commit(repo, "src/a.py")
    return repo


def _checkout(origin: Path, dest: Path, sha: str, depth: int) -> Path:
    """What actions/checkout leaves behind: one shallow, detached commit."""
    dest.mkdir()
    _git(dest, "init", "-q")
    _git(dest, "remote", "add", "origin", origin.as_uri())
    _git(dest, "fetch", "-q", f"--depth={depth}", "origin", sha)
    _git(dest, "checkout", "-q", "FETCH_HEAD")
    return dest


def _step(job: str, step_id: str) -> dict[str, Any]:
    steps = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))["jobs"][job]["steps"]
    return next(s for s in steps if s.get("id") == step_id)


def _run(cwd: Path, job: str, step_id: str, **env: str) -> dict[str, str]:
    out = cwd.parent / f"{cwd.name}.output"
    out.write_text("", encoding="utf-8")
    subprocess.run(
        ["bash", "-c", _step(job, step_id)["run"]],
        cwd=cwd, check=True, capture_output=True, env={**os.environ, "GITHUB_OUTPUT": str(out), "REPO_OWNER": "Owner", **env},
    )
    return dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())


def _gate(origin: Path, tmp: Path, sha: str) -> bool:
    return _run(_checkout(origin, tmp, _git(origin, "rev-parse", "main"), 300), "gate", "check", TARGET_SHA=sha)["ready"] == "true"


def _rollout(origin: Path, tmp: Path, sha: str) -> bool:
    return _run(_checkout(origin, tmp, sha, 1), "deploy-dokploy", "tip", SHA=sha)["is_tip"] == "true"


def test_docs_commit_does_not_cancel_the_release_before_it(main: Path, tmp_path: Path) -> None:
    code = _git(main, "rev-parse", "HEAD")
    assert _gate(main, tmp_path / "g0", code) and _rollout(main, tmp_path / "d0", code)
    docs = _commit(main, "docs/wiki/Home.md")
    # The docs commit starts no release (paths of release.yml), so giving way to it would lose this code.
    assert _gate(main, tmp_path / "g1", code) and _rollout(main, tmp_path / "d1", code)
    assert _gate(main, tmp_path / "g2", docs)  # a release started by hand on the tip of main


def test_newer_code_still_supersedes_the_release(main: Path, tmp_path: Path) -> None:
    old = _git(main, "rev-parse", "HEAD")
    _commit(main, "docs/wiki/Home.md")
    new = _commit(main, "src/b.py")
    assert not _gate(main, tmp_path / "g1", old) and not _rollout(main, tmp_path / "d1", old)
    assert _gate(main, tmp_path / "g2", new) and _rollout(main, tmp_path / "d2", new)


def test_commit_outside_main_is_not_released(main: Path, tmp_path: Path) -> None:
    _git(main, "checkout", "-q", "-b", "feature")
    feature = _commit(main, "src/c.py")
    assert not _gate(main, tmp_path / "g", feature)
    assert not _rollout(main, tmp_path / "d", feature)


def test_only_the_publishing_jobs_may_write() -> None:
    """verify-* run code of npm and PyPI packages: their token must not be able to replace images or deployments."""
    wf = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))
    assert wf["permissions"] == {"contents": "read"}
    write = {
        (name, scope)
        for name, job in wf["jobs"].items()
        for scope, level in (job.get("permissions") or {}).items()
        if level != "read"
    }
    assert write == {("build-and-push", "packages"), ("deploy-dokploy", "deployments")}
    # A job block replaces the workflow one, so it repeats what the job reads.
    assert wf["jobs"]["build-and-push"]["permissions"] == {"actions": "read", "contents": "read", "packages": "write"}
    assert wf["jobs"]["deploy-dokploy"]["permissions"] == {"contents": "read", "deployments": "write"}
