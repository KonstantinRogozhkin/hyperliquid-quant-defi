"""Single ``.env`` loader for the ``scripts/analytics`` / ``scripts/ops`` CLI entrypoints.

Before this module every CLI carried its own ``_load_dotenv`` copy. They all share one contract,
kept here unchanged for production:

* only keys that are unset **or empty** in ``os.environ`` are filled (the real environment and
  Dokploy-injected variables always win);
* ``export KEY=...`` prefixes, ``#`` comment lines and blank lines are accepted;
* a value wrapped in matching quotes is taken verbatim; an unquoted value drops an inline
  ``  # comment`` (``#`` preceded by whitespace) and stray surrounding quotes.

``HL_DISABLE_DOTENV=1`` turns every ``.env`` read off for the whole process: :func:`load_dotenv`
and :func:`read_dotenv` then never open the file. ``tests/conftest.py`` sets it for the pytest
session so a developer's local ``.env`` (Testnet private key included) never reaches the test
process environment, snapshots or logs, and test outcomes never depend on it.
"""

from __future__ import annotations

import os
from pathlib import Path

DOTENV_DISABLE_ENV = "HL_DISABLE_DOTENV"

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def dotenv_disabled() -> bool:
    """Return ``True`` when ``HL_DISABLE_DOTENV`` forbids reading ``.env`` files in this process."""
    return os.environ.get(DOTENV_DISABLE_ENV, "").strip().lower() in _TRUTHY


def parse_dotenv_value(raw_val: str) -> str:
    """Normalise one raw ``.env`` value: matching quotes kept verbatim, else inline comment dropped."""
    val = raw_val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
        return val[1:-1]
    for idx, ch in enumerate(val):
        if ch == "#" and (idx == 0 or val[idx - 1].isspace()):
            val = val[:idx].strip()
            break
    return val.strip('"').strip("'")


def read_dotenv(path: Path) -> dict[str, str]:
    """Parse ``path`` into ``{key: value}`` without touching ``os.environ``.

    Returns ``{}`` when the file is missing or ``HL_DISABLE_DOTENV`` is set (the file is not opened).
    The first non-empty occurrence of a key wins (same as the per-script loaders it replaces).
    """
    if dotenv_disabled() or not path.is_file():
        return {}
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("export ", "export\t")):
            line = line[len("export") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key and not out.get(key):
            out[key] = parse_dotenv_value(val)
    return out


def load_dotenv(path: Path) -> None:
    """Fill unset or empty ``os.environ`` keys from ``path``; no-op under ``HL_DISABLE_DOTENV``."""
    for key, val in read_dotenv(path).items():
        if not os.environ.get(key):
            os.environ[key] = val


__all__ = [
    "DOTENV_DISABLE_ENV",
    "dotenv_disabled",
    "load_dotenv",
    "parse_dotenv_value",
    "read_dotenv",
]
