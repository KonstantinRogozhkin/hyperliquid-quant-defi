"""Print the pytest files of one of N parts of the suite, one path per line (the parallel ``unit`` jobs of CI).

The parts never overlap and together hold exactly the files pytest collects by default from ``tests/``
(``test_*.py`` and ``*_test.py``), so a new test file lands in one of them without any list to maintain.
Files are dealt out slowest first, each to the part with the least work so far. The seconds of the slow files are
recorded in ``tests/fixtures/test_durations.json`` (``scripts/lib/record_test_durations.py``); any other file, a new one included,
counts as a quick one. An old record only makes the parts less even, never incomplete. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
DURATIONS = REPO_ROOT / "tests/fixtures/test_durations.json"
QUICK_FILE_S = 0.3


def test_files(root: Path = REPO_ROOT) -> list[Path]:
    found = {p for pattern in ("test_*.py", "*_test.py") for p in (root / "tests").rglob(pattern) if p.is_file()}
    return sorted(p.relative_to(root) for p in found)


def read_durations(path: Path = DURATIONS) -> dict[str, float]:
    """Seconds by test file; an unreadable record is an empty one, so CI still runs every file."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return {str(name): max(0.0, float(seconds)) for name, seconds in doc.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def weights(files: list[Path], durations: dict[str, float]) -> dict[Path, float]:
    return {p: durations.get(p.as_posix(), QUICK_FILE_S) for p in files}


def split(sizes: dict[Path, float], parts: int) -> list[list[Path]]:
    if parts < 1:
        raise ValueError(f"expected at least one part, got {parts}")
    out: list[list[Path]] = [[] for _ in range(parts)]
    load = [0.0] * parts
    for path in sorted(sizes, key=lambda p: (-sizes[p], p)):
        lightest = load.index(min(load))
        out[lightest].append(path)
        load[lightest] += sizes[path]
    return [sorted(part) for part in out]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Print the test files of one part of the suite.")
    ap.add_argument("part", type=int, help="1-based number of the part")
    ap.add_argument("parts", type=int, help="number of parts")
    args = ap.parse_args(argv)
    if not 1 <= args.part <= args.parts:
        ap.error(f"part {args.part} is not in 1..{args.parts}")
    files = split(weights(test_files(), read_durations()), args.parts)[args.part - 1]
    if not files:
        ap.error(f"part {args.part} of {args.parts} has no test files")  # bare ``pytest`` would run everything
    print("\n".join(p.as_posix() for p in files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
