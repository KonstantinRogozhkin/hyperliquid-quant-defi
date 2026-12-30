"""Print ``true`` when ``release.yml`` starts on a push to ``main`` that changed the files listed on stdin.

``release.yml`` runs the same Python checks (``verify-typecheck``, ``verify-unit``) on the exact SHA of such a
push and publishes nothing unless they pass, so ``ci.yml`` does not repeat them. In any doubt the answer is
``false`` or an error, and ``ci.yml`` runs the checks itself. Stdlib only.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_prod_drift import RELEASE_WORKFLOW, release_paths  # noqa: E402

# GitHub matches a ``paths`` filter against the first 3,000 files of a push only.
MAX_FILES = 3_000


def matches(path: str, pattern: str) -> bool:
    """``dir/**`` or an exact path, the two forms ``release.yml`` uses."""
    prefix = pattern.removesuffix("**")
    if "*" in prefix or (prefix != pattern and not prefix.endswith("/")):
        raise ValueError(f"unsupported path filter {pattern!r}")
    return path.startswith(prefix) if prefix != pattern else path == pattern


def release_starts(changed: Iterable[str], patterns: list[str]) -> bool:
    files = [f for f in (line.strip() for line in changed) if f]
    return len(files) <= MAX_FILES and any(matches(f, p) for f in files for p in patterns)


def main() -> int:
    patterns = release_paths(RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    print("true" if release_starts(sys.stdin, patterns) else "false")
    return 0


if __name__ == "__main__":
    sys.exit(main())
