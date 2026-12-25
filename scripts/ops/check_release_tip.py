"""Print ``true`` when ``main`` has nothing to deploy that the given release does not contain, else ``false``.

A commit outside the paths of ``release.yml`` (docs) starts no release of its own. A release that gives way to any
newer tip of ``main`` would leave the merged code undeployed until the next one, so it gives way only to a commit
that will be released itself. A commit outside ``main`` is never released.
Stdlib only; run from a checkout with enough history of ``main`` (``fetch-depth`` of a few hundred).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_prod_drift import RELEASE_WORKFLOW, REPO_ROOT, contains, release_paths  # noqa: E402


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout.strip()


def is_current(sha: str, main_ref: str) -> bool:
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"expected a full commit SHA, got {sha!r}")
    tip = _git("rev-parse", "--verify", f"{main_ref}^{{commit}}")
    newest = _git("log", "-1", "--format=%H", tip, "--", *release_paths(RELEASE_WORKFLOW.read_text(encoding="utf-8")))
    if not newest:
        raise RuntimeError("no deployable commit found in the fetched history")
    return contains(tip, sha) and contains(sha, newest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Print true when the release SHA still has all the code main would deploy.")
    ap.add_argument("sha", help="full SHA of the release")
    ap.add_argument("main_ref", help="git ref of the fetched main, e.g. HEAD or FETCH_HEAD")
    args = ap.parse_args(argv)
    print("true" if is_current(args.sha, args.main_ref) else "false")
    return 0


if __name__ == "__main__":
    sys.exit(main())
