"""Docs drift guard: structural counts quoted in README/AGENTS/wiki/skills match the live code.

Fast-moving counts (pytest/Vitest totals, module counts) must not be hard-coded in docs at all:
they went stale within days (`1,999` vs `2,627+` vs real `2,730`). Counts that describe the
architecture (scheduler jobs, public API routes, wiki pages, agent skills) are allowed but must
stay in sync with the code.
"""

from __future__ import annotations

import os
from pathlib import Path
import re

from fastapi.routing import APIRoute
import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC_FILES: tuple[Path, ...] = (
    ROOT / "README.md",
    ROOT / "AGENTS.md",
    ROOT / "docs" / "DEPLOYMENT_DOKPLOY.md",
    *sorted((ROOT / "docs" / "wiki").glob("*.md")),
    *sorted((ROOT / ".agents" / "skills").glob("*/SKILL.md")),
)

JOB_RE = re.compile(r"\b(\d+)(?:-job\b| UTC jobs\b| UTC worker jobs\b| jobs,)")
ROUTE_RE = re.compile(r"\b(\d+)(?:-route\b| FastAPI/ops routes\b)")
WIKI_PAGES_RE = re.compile(r"\b(\d+)(?:-page\b| pages\))")
SKILLS_RE = re.compile(r"\b(\d+) (?:specialized project skills|progressive-disclosure)")
VOLATILE_RE = re.compile(
    r"\b\d[\d,]*\+? (?:passing |automated )?`?(?:pytest|Vitest|unit tests|reusable modules|automated)\b"
)


def _doc_texts() -> dict[str, str]:
    return {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in DOC_FILES if p.exists()}


def _mentions(pattern: re.Pattern[str]) -> list[tuple[str, int]]:
    return [(name, int(m.group(1))) for name, text in _doc_texts().items() for m in pattern.finditer(text)]


def test_doc_job_counts_match_default_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("HL_"):
            monkeypatch.delenv(key, raising=False)
    from hl_quant.scheduler import build_job_specs

    n_jobs = len(build_job_specs())
    mentions = _mentions(JOB_RE)
    assert mentions, "expected at least one scheduler job count in docs"
    stale = [(doc, n) for doc, n in mentions if n != n_jobs]
    assert not stale, f"docs quote stale scheduler job counts (live default = {n_jobs}): {stale}"


def test_scheduler_docstring_job_count_matches_default_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ``hl_quant.scheduler`` module docstring quoted 21 UTC jobs long after there were 36."""
    for key in list(os.environ):
        if key.startswith("HL_"):
            monkeypatch.delenv(key, raising=False)
    from hl_quant import scheduler

    counts = [int(m.group(1)) for m in JOB_RE.finditer(scheduler.__doc__ or "")]
    assert counts == [len(scheduler.build_job_specs())]


def test_doc_route_counts_match_public_api_routes(tmp_path: Path) -> None:
    from hl_quant.api.app import create_app

    app = create_app(data_root=tmp_path)
    n_routes = sum(1 for r in app.routes if isinstance(r, APIRoute) and r.path.startswith("/api/v1/"))
    mentions = _mentions(ROUTE_RE)
    assert mentions
    stale = [(doc, n) for doc, n in mentions if n != n_routes]
    assert not stale, f"docs quote stale /api/v1 route counts (live = {n_routes}): {stale}"


def test_doc_wiki_page_and_skill_counts_match_repo() -> None:
    n_pages = sum(1 for p in (ROOT / "docs" / "wiki").glob("*.md") if not p.name.startswith("_"))
    n_skills = sum(1 for p in (ROOT / ".agents" / "skills").glob("*/SKILL.md"))
    stale_pages = [(doc, n) for doc, n in _mentions(WIKI_PAGES_RE) if n != n_pages]
    stale_skills = [(doc, n) for doc, n in _mentions(SKILLS_RE) if n != n_skills]
    assert not stale_pages, f"docs quote stale wiki page counts (live = {n_pages}): {stale_pages}"
    assert not stale_skills, f"docs quote stale skill counts (live = {n_skills}): {stale_skills}"


def test_docs_do_not_hardcode_volatile_test_or_module_counts() -> None:
    hits = [(name, m.group(0)) for name, text in _doc_texts().items() for m in VOLATILE_RE.finditer(text)]
    assert not hits, f"remove fast-drifting counts from docs (they go stale every PR): {hits}"
