"""Fail when production does not run the latest deployable commit of ``main``.

A release can fail for reasons unrelated to the merged code (a flaky test, a registry hiccup). The next
merge then deploys and hides it, or nothing does and production silently stays behind ``main``. So the
``sha`` of ``/api/v1/build-info.json`` must contain the newest commit of ``main`` that touches a path of
``release.yml`` (within the grace period its release may still be running).
Stdlib only; run from a checkout of ``main`` with enough history (``fetch-depth`` of a few hundred).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"
DEFAULT_GRACE_MIN = 45


@dataclass(frozen=True)
class Verdict:
    ok: bool
    message: str


def release_paths(workflow_text: str) -> list[str]:
    """The ``on.push.paths`` globs of the release workflow (a plain list of quoted strings)."""
    block = re.search(r"^\s*paths:\s*\n((?:\s+-\s*\"[^\"]+\"\s*\n)+)", workflow_text, re.M)
    if block is None:
        raise ValueError("release workflow has no on.push.paths list")
    return re.findall(r"-\s*\"([^\"]+)\"", block.group(1))


def judge(*, prod_sha: str | None, expected_sha: str, expected_ts: int, now_ts: int, grace_min: int) -> Verdict:
    """Pure decision: is production on the newest deployable commit (or is that commit still in its grace)?"""
    if prod_sha and prod_sha == expected_sha:
        return Verdict(True, f"production contains {expected_sha[:7]}, the latest deployable commit of main")
    age_min = (now_ts - expected_ts) / 60.0
    if age_min < grace_min:
        return Verdict(True, f"{expected_sha[:7]} merged {age_min:.0f} min ago; its release may still be running")
    behind = f"production runs {(prod_sha or 'unknown')[:7]} but main's latest deployable commit {expected_sha[:7]} merged "
    return Verdict(False, f"{behind}{age_min:.0f} min ago; check its 'Release Docker Images & Deploy Dokploy' run")


def latest_deployable_commit(paths: list[str]) -> tuple[str, int]:
    cmd = ["git", "log", "-1", "--format=%H %ct", "HEAD", "--", *paths]
    out = subprocess.run(cmd, cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout.split()
    if len(out) != 2:
        raise RuntimeError("no deployable commit found in the fetched history")
    return out[0], int(out[1])


def contains(newer: str | None, older: str) -> bool:
    if not newer or not re.fullmatch(r"[0-9a-f]{40}", newer):
        return False
    cmd = ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", older, newer]
    return subprocess.run(cmd, check=False, capture_output=True).returncode == 0


def prod_sha(url: str, timeout_s: float = 15.0) -> str | None:
    req = urllib.request.Request(url.rstrip("/") + "/api/v1/build-info.json", headers={"User-Agent": "prod-drift-check"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - fixed https URL from the workflow
        doc = json.loads(resp.read().decode("utf-8"))
    sha = doc.get("sha") if isinstance(doc, dict) else None
    return str(sha) if sha else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail when production does not run the latest deployable commit of main.")
    ap.add_argument("--url", required=True, help="production base URL")
    ap.add_argument("--grace-min", type=int, default=DEFAULT_GRACE_MIN)
    args = ap.parse_args(argv)
    expected_sha, expected_ts = latest_deployable_commit(release_paths(RELEASE_WORKFLOW.read_text(encoding="utf-8")))
    try:
        running = prod_sha(args.url)
    except Exception as exc:  # noqa: BLE001 - an unreachable site is itself a finding
        print(f"::error title=Production unreachable::{type(exc).__name__}: {exc}")
        return 1
    verdict = judge(  # a manual release deploys the tip of main, which may be a docs commit after the expected one
        prod_sha=expected_sha if contains(running, expected_sha) else running,
        expected_sha=expected_sha, expected_ts=expected_ts, now_ts=int(time.time()), grace_min=args.grace_min,
    )
    print(("::notice title=Production up to date::" if verdict.ok else "::error title=Production behind main::") + verdict.message)
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    sys.exit(main())
