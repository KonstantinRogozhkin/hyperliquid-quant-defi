"""Docs drift guard: README/AGENTS/wiki/skills describe the live code without totals that change every PR.

Fast-moving counts (scheduler jobs, API routes, pytest/Vitest totals, module counts) must not be hard-coded in
docs: they went stale within days (`1,999` vs `2,627+` vs real `2,730`), and one new job meant editing 16 files
only to replace 47 with 48 (#546). The lists themselves are checked instead: the Runbook table names every job
(below), and ``ApiWorkspace.tsx`` documents every route (``test_openapi_ts_contract.py``).

Counts that rarely change (wiki pages, agent skills) are allowed but must stay in sync with the repository.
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
    ROOT / "docs" / "threat-model.md",
    *sorted((ROOT / "docs" / "wiki").glob("*.md")),
    *sorted((ROOT / ".agents" / "skills").glob("*/SKILL.md")),
)

# Counts may be wrapped in backticks or bold (`32` UTC-задачи), and the wiki is in Russian.
_Q = r"[`*]*"
JOB_RE = re.compile(
    rf"\b(\d+){_Q}(?:-job\b| UTC jobs\b| UTC worker jobs\b| scheduled (?:UTC )?jobs\b| jobs,"
    rf"| UTC-задач| контейнерных задач| задач[аи]? (?:`worker`|воркера)|-джобов| джоб)",
    re.IGNORECASE,
)
ROUTE_RE = re.compile(rf"\b(\d+){_Q}(?:-route\b| routes\b| FastAPI/ops routes\b| маршрут)", re.IGNORECASE)
WIKI_PAGES_RE = re.compile(r"\b(\d+)(?:-page\b| pages\))")
SKILLS_RE = re.compile(
    rf"\b(\d+){_Q} (?:specialized project skills|progressive-disclosure|(?:[\w-]+ )?скилл|(?:модульных |специализированных )\S*скилл)"
)
VOLATILE_RE = re.compile(
    rf"\b\d[\d,\u00a0\u202f ]*\+?{_Q} (?:passing |automated )?`?"
    r"(?:pytest|Vitest|unit tests|unit-тест|Python unit tests|Frontend Vitest|тест(?:ов|а)\b|модул(?:ей|я|ь)\b"
    r"|reusable modules|automated)"
    rf"|\b\d+{_Q}(?:-panel\b|-панельн)",
)
# Files only the owner edits (AGENTS.md, "Code & Security Review Guidelines"). A job or route total may stay there
# while it is true; once the phrase is gone, a new job or route needs no edit in them.
OWNER_DOCS = ("AGENTS.md", "docs/threat-model.md", ".agents/skills/")
WORKER_TABLE_PAGE = ROOT / "docs" / "wiki" / "Operations-Crons-and-Runbook.md"
WORKER_ROW_RE = re.compile(r"^\|[^|]*\| `(\w+)` \| `([^`]+)` \|", re.MULTILINE)


def _doc_texts() -> dict[str, str]:
    return {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in DOC_FILES if p.exists()}


def _mentions(pattern: re.Pattern[str]) -> list[tuple[str, int]]:
    return [(name, int(m.group(1))) for name, text in _doc_texts().items() for m in pattern.finditer(text)]


def _quoted_totals(pattern: re.Pattern[str], live: int) -> list[str]:
    """Totals to delete: any in the ordinary docs, only the wrong ones in ``OWNER_DOCS``."""
    return [
        f"{name}: {m.group(0)!r}"
        for name, text in _doc_texts().items()
        for m in pattern.finditer(text)
        if not (name.startswith(OWNER_DOCS) and int(m.group(1)) == live)
    ]


def test_docs_do_not_quote_job_or_route_totals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("HL_"):
            monkeypatch.delenv(key, raising=False)
    from hl_quant import scheduler
    from hl_quant.api.app import create_app

    routes = create_app(data_root=tmp_path).routes
    n_routes = sum(1 for r in routes if isinstance(r, APIRoute) and r.path.startswith("/api/v1/"))
    n_jobs = len(scheduler.build_job_specs())
    quoted = _quoted_totals(JOB_RE, n_jobs) + _quoted_totals(ROUTE_RE, n_routes)
    quoted += [f"hl_quant/scheduler.py docstring: {m.group(0)!r}" for m in JOB_RE.finditer(scheduler.__doc__ or "")]
    assert not quoted, (
        f"delete these totals instead of updating them (live: {n_jobs} jobs, {n_routes} routes); "
        f"the Runbook table lists the jobs, the API page lists the routes: {quoted}"
    )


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


def test_runbook_job_table_lists_every_default_job(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("HL_"):
            monkeypatch.delenv(key, raising=False)
    from hl_quant.scheduler import build_job_specs

    documented = dict(WORKER_ROW_RE.findall(WORKER_TABLE_PAGE.read_text(encoding="utf-8")))
    assert documented == {job.name: job.cron_expr for job in build_job_specs()}


def test_drift_patterns_catch_the_wordings_that_went_stale() -> None:
    for text in ("**`worker` (`32` UTC-задачи)**", "Worker (32 UTC Jobs)", "all 32 scheduled jobs", "с 32 джобами", "21-джобовый"):
        assert JOB_RE.search(text), text
    for text in ("(`40` маршрутов)", "**25 маршрутов**", "40 Routes"):
        assert ROUTE_RE.search(text), text
    for text in ("**4 модульных runbook-скилла**", "**4 специализированных скилла"):
        assert SKILLS_RE.search(text), text
    for text in ("1,999 Python unit tests", "**1 999 тестов**", "`70` модулей", "104 Frontend Vitest", "30-панельная"):
        assert VOLATILE_RE.search(text), text
