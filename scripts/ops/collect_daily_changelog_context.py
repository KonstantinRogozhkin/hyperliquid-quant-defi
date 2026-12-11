#!/usr/bin/env python3
"""Collect uncovered merged PRs and git commits for the /whats-new daily chronicle.

Read-only helper used by the daily end-of-day What's New automation (and manual
backfills) to gather exact commit stats, PR summaries, domain breakdowns, and
missing dates without duplicating already-tracked PRs or triggering self-loops
on pure changelog-update commits.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

CHANGELOG_CATEGORIES = ("yield", "architecture", "ui", "safety")

# Pure daily-entry updates touching only these files do not trigger a new
# /whats-new entry on their own (prevents daily self-loop noise).
CHANGELOG_ONLY_PATHS = frozenset(
    {
        "frontend/src/changelogData.ts",
        "frontend/src/changelogMeta.ts",
        "frontend/src/__tests__/ChangelogWorkspace.test.tsx",
    }
)

_PR_SUFFIX_RE = re.compile(r"\(#(\d+)\)\s*$")
_PR_NUMBER_RE = re.compile(r"\bnumber:\s*(\d+)\b")
_COMMIT_SHA_RE = re.compile(r'\bsha:\s*"([0-9a-fA-F]{6,40})"')
_VELOCITY_BLOCK_RE = re.compile(
    r"export const DAILY_VELOCITY\s*:\s*DailyVelocityPoint\[\]\s*=\s*\[(?P<body>.*?)\n\];",
    re.DOTALL,
)
_ERAS_BLOCK_RE = re.compile(
    r"export const CHANGELOG_ERAS\s*:\s*ChangelogEraMeta\[\]\s*=\s*\[(?P<body>.*?)\n\];",
    re.DOTALL,
)
_ISO_DATE_RE = re.compile(r'\bdate:\s*"(\d{4}-\d{2}-\d{2})"')
_ERA_ID_RE = re.compile(r'\bid:\s*"([a-z0-9-]+)"')
_LATEST_ID_RE = re.compile(r'export const LATEST_CHANGELOG_ID\s*=\s*"([^"]+)"')
_CONVENTIONAL_PREFIX_RE = re.compile(r"^(?P<type>[a-z]+)(?:\((?P<scope>[^)]+)\))?!?:\s*")

_GIT_RECORD_SEP = "\x1e"
_GIT_FIELD_SEP = "\x1f"


@dataclass(frozen=True)
class ChangelogState:
    tracked_prs: set[int]
    tracked_commits: set[str]
    tracked_velocity_dates: list[str]
    eras: list[str]
    latest_changelog_id: str | None


@dataclass
class ChangeItem:
    sha: str
    short_sha: str
    committed_at_iso: str
    local_date: str
    subject: str
    body: str
    pr_number: int | None
    additions: int
    deletions: int
    changed_files: int
    files: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    primary_category: str = "architecture"
    already_tracked: bool = False
    changelog_only: bool = False
    pr_title: str | None = None
    pr_url: str | None = None
    pr_body: str | None = None
    pr_labels: list[str] = field(default_factory=list)
    pr_merged_at: str | None = None


def parse_changelog_state(changelog_data_path: Path, changelog_meta_path: Path) -> ChangelogState:
    """Extract already-tracked PR numbers, commit SHAs, dates, eras, and latest marker."""
    data_text = changelog_data_path.read_text(encoding="utf-8") if changelog_data_path.exists() else ""
    meta_text = changelog_meta_path.read_text(encoding="utf-8") if changelog_meta_path.exists() else ""

    tracked_prs = {int(m.group(1)) for m in _PR_NUMBER_RE.finditer(data_text)}
    tracked_commits = {m.group(1).lower() for m in _COMMIT_SHA_RE.finditer(data_text)}

    velocity_match = _VELOCITY_BLOCK_RE.search(data_text)
    tracked_dates = _ISO_DATE_RE.findall(velocity_match.group("body")) if velocity_match else []

    eras_match = _ERAS_BLOCK_RE.search(data_text)
    eras = _ERA_ID_RE.findall(eras_match.group("body")) if eras_match else []

    latest_match = _LATEST_ID_RE.search(meta_text)
    latest_id = latest_match.group(1) if latest_match else None

    return ChangelogState(
        tracked_prs=tracked_prs,
        tracked_commits=tracked_commits,
        tracked_velocity_dates=tracked_dates,
        eras=eras,
        latest_changelog_id=latest_id,
    )


def normalize_numstat_path(raw_path: str) -> str:
    """Normalize git --numstat paths, including rename syntax (`a/{b => c}/d` or `a => b`)."""
    cleaned = raw_path.strip()
    if " => " not in cleaned:
        return cleaned
    if "{" in cleaned and "}" in cleaned:
        prefix, rest = cleaned.split("{", 1)
        inside, suffix = rest.split("}", 1)
        if " => " in inside:
            _, new_part = inside.split(" => ", 1)
            combined = f"{prefix}{new_part}{suffix}"
            return re.sub(r"//+", "/", combined).lstrip("/")
    _, new_path = cleaned.split(" => ", 1)
    return new_path.strip()


def is_changelog_only_files(files: list[str]) -> bool:
    """Return True iff the commit touches at least one file and all files are pure changelog data/tests."""
    return bool(files) and all(path in CHANGELOG_ONLY_PATHS for path in files)


def classify_change(subject: str, files: list[str]) -> tuple[list[str], str]:
    """Infer matching /whats-new categories and the dominant primary category."""
    scores: Counter[str] = Counter()
    lowered = subject.lower()
    m = _CONVENTIONAL_PREFIX_RE.match(lowered)
    commit_type = m.group("type") if m else ""
    scope = (m.group("scope") or "") if m else ""
    header_tokens = f"{commit_type} {scope} {lowered}"

    if commit_type == "perf":
        scores["architecture"] += 5
    if any(k in scope for k in ("ui", "frontend", "ux", "whats-new", "changelog")):
        scores["ui"] += 5
    elif commit_type != "perf" and any(k in header_tokens for k in ("ui", "frontend", "ux", "whats-new", "changelog", "zero-noise", "board")):
        scores["ui"] += 3

    if any(k in scope for k in ("gate", "gates", "audit", "security", "risk", "safety", "shadow")):
        scores["safety"] += 5
    elif any(
        k in header_tokens
        for k in (
            "gate",
            "gates",
            "audit",
            "fail-closed",
            "safety",
            "risk",
            "security",
            "guard",
            "invariant",
            "cusum",
            "cohort",
            "bootstrap",
        )
    ):
        scores["safety"] += 3

    if any(k in scope for k in ("alpha", "alphas", "autopilot", "yield", "carry", "hip3", "boros", "xsec", "stat-arb", "quant")):
        scores["yield"] += 4
    elif any(
        k in header_tokens
        for k in (
            "alpha",
            "alphas",
            "autopilot",
            "yield",
            "apy",
            "carry",
            "hip3",
            "boros",
            "xsec",
            "stat-arb",
            "pnl",
            "pool",
            "sandbox",
        )
    ):
        scores["yield"] += 3

    if any(k in scope for k in ("perf", "api", "ops", "infra", "docker", "scheduler", "metrics", "ci", "live-desk")):
        scores["architecture"] += 4
    elif any(
        k in header_tokens
        for k in (
            "speed",
            "swr",
            "cache",
            "bundle",
            "api",
            "ops",
            "infra",
            "docker",
            "scheduler",
            "metrics",
            "v2",
            "engine",
        )
    ):
        scores["architecture"] += 3

    file_scores: Counter[str] = Counter()
    for path in files:
        if path.startswith("frontend/"):
            file_scores["ui"] += 1
        elif path.startswith("config/promoted_alphas/"):
            file_scores["yield"] += 2
        elif path.startswith(("src/hl_quant/shadow/", "src/hl_quant/diagnostics/", "tests/invariants/")) or path in (
            "SECURITY.md",
            "docs/threat-model.md",
        ):
            file_scores["safety"] += 2
        elif path.startswith(
            ("src/hl_quant/api/", "src/hl_quant/common/", "src/hl_quant/telemetry/", "docker/", "scripts/ops/", ".github/")
        ) or path in (
            "src/hl_quant/metrics.py",
            "src/hl_quant/scheduler.py",
            "docker-compose.dokploy.yml",
            "docker-compose.yml",
        ):
            file_scores["architecture"] += 2
        elif path.startswith(("src/hl_quant/", "scripts/analytics/", "config/strategies/")):
            file_scores["yield"] += 1

    # Cap per-category file score so large multi-file test suites do not swamp explicit commit intent.
    for cat, pts in file_scores.items():
        scores[cat] += min(4, pts)

    if not scores:
        return ["architecture"], "architecture"

    ordered = sorted(
        (cat for cat in CHANGELOG_CATEGORIES if scores[cat] > 0),
        key=lambda c: (-scores[c], CHANGELOG_CATEGORIES.index(c)),
    )
    primary = ordered[0]
    top_score = scores[primary]
    selected = [cat for cat in ordered if scores[cat] >= max(3, (top_score + 1) // 2)]
    if not selected:
        selected = [primary]
    return selected, primary


def _to_local_date(iso_ts: str, tz: ZoneInfo) -> str:
    parsed = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    return parsed.astimezone(tz).strftime("%Y-%m-%d")


def parse_git_log_output(raw_output: str, tz: ZoneInfo) -> list[ChangeItem]:
    """Parse structured git log output (custom separators + --numstat) into ChangeItem records."""
    items: list[ChangeItem] = []
    for record in raw_output.split(_GIT_RECORD_SEP):
        chunk = record.strip()
        if not chunk:
            continue
        parts = chunk.split(_GIT_FIELD_SEP)
        if len(parts) < 5:
            continue
        sha = parts[0].strip()
        committed_at_iso = parts[1].strip()
        subject = parts[2].strip()
        body = parts[3].strip()
        numstat_block = parts[4]

        files: list[str] = []
        additions = 0
        deletions = 0
        for line in numstat_block.splitlines():
            line = line.strip()
            if not line or "\t" not in line:
                continue
            cols = line.split("\t", 2)
            if len(cols) != 3:
                continue
            add_s, del_s, path_raw = cols
            if add_s.isdigit():
                additions += int(add_s)
            if del_s.isdigit():
                deletions += int(del_s)
            files.append(normalize_numstat_path(path_raw))

        pr_match = _PR_SUFFIX_RE.search(subject)
        pr_number = int(pr_match.group(1)) if pr_match else None
        categories, primary = classify_change(subject, files)
        items.append(
            ChangeItem(
                sha=sha,
                short_sha=sha[:7],
                committed_at_iso=committed_at_iso,
                local_date=_to_local_date(committed_at_iso, tz),
                subject=subject,
                body=body,
                pr_number=pr_number,
                additions=additions,
                deletions=deletions,
                changed_files=len(files),
                files=files,
                categories=categories,
                primary_category=primary,
                changelog_only=is_changelog_only_files(files),
            )
        )
    return items


def _resolve_git_ref(repo_root: Path, preferred_ref: str) -> str:
    check = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", preferred_ref],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode == 0:
        return preferred_ref
    return "HEAD"


def fetch_git_commits(repo_root: Path, ref: str, since_iso: str, tz: ZoneInfo) -> list[ChangeItem]:
    """Read first-parent commits and numstats from git log."""
    resolved_ref = _resolve_git_ref(repo_root, ref)
    fmt = f"{_GIT_RECORD_SEP}%H{_GIT_FIELD_SEP}%cI{_GIT_FIELD_SEP}%s{_GIT_FIELD_SEP}%b{_GIT_FIELD_SEP}"
    cmd = [
        "git",
        "log",
        resolved_ref,
        "--first-parent",
        f"--since={since_iso}",
        "--numstat",
        f"--format={fmt}",
    ]
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=True)
    return parse_git_log_output(proc.stdout, tz)


def fetch_gh_merged_prs(repo_root: Path, limit: int = 60) -> dict[int, dict[str, Any]]:
    """Fetch recent merged PR metadata via gh CLI, returning empty dict on unavailability."""
    cmd = [
        "gh",
        "pr",
        "list",
        "--state",
        "merged",
        "--limit",
        str(limit),
        "--json",
        "number,title,body,mergedAt,url,labels,additions,deletions,changedFiles",
    ]
    try:
        proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, timeout=20, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return {}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    try:
        rows = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}
    result: dict[int, dict[str, Any]] = {}
    for row in rows:
        num = row.get("number")
        if isinstance(num, int):
            result[num] = row
    return result


def build_daily_context(
    commits: list[ChangeItem],
    state: ChangelogState,
    gh_prs: dict[int, dict[str, Any]],
    tz: ZoneInfo,
    target_date: str | None = None,
    include_historical_direct: bool = False,
) -> dict[str, Any]:
    """Combine git commits, GitHub PR metadata, and existing changelog state into a daily summary."""
    latest_velocity_date = state.tracked_velocity_dates[-1] if state.tracked_velocity_dates else None
    enriched: list[ChangeItem] = []
    for item in commits:
        copy = ChangeItem(**asdict(item))
        if copy.pr_number is not None:
            copy.already_tracked = copy.pr_number in state.tracked_prs
            pr_meta = gh_prs.get(copy.pr_number)
            if pr_meta:
                copy.pr_title = pr_meta.get("title")
                copy.pr_url = pr_meta.get("url")
                copy.pr_body = (pr_meta.get("body") or "").strip()
                copy.pr_merged_at = pr_meta.get("mergedAt")
                copy.pr_labels = [
                    str(lbl.get("name"))
                    for lbl in (pr_meta.get("labels") or [])
                    if isinstance(lbl, dict) and lbl.get("name")
                ]
                if copy.pr_merged_at:
                    copy.local_date = _to_local_date(copy.pr_merged_at, tz)
        else:
            copy.already_tracked = any(
                copy.sha.lower().startswith(tracked) or tracked.startswith(copy.short_sha.lower())
                for tracked in state.tracked_commits
            )
            # Direct non-PR bootstrap commits from already-summarized past days
            # should not re-open ancient days unless explicitly requested.
            if (
                not copy.already_tracked
                and not include_historical_direct
                and target_date is None
                and latest_velocity_date is not None
                and copy.local_date < latest_velocity_date
            ):
                copy.already_tracked = True
        if target_date is not None and copy.local_date != target_date:
            continue
        enriched.append(copy)

    by_date: dict[str, list[ChangeItem]] = defaultdict(list)
    for item in enriched:
        by_date[item.local_date].append(item)

    days_summary: list[dict[str, Any]] = []
    for day in sorted(by_date.keys(), reverse=True):
        day_items = by_date[day]
        uncovered = [it for it in day_items if not it.already_tracked]
        actionable = [it for it in uncovered if not it.changelog_only]
        if target_date is None and not actionable:
            continue

        primary_counts: Counter[str] = Counter(it.primary_category for it in actionable)
        all_cat_counts: Counter[str] = Counter(cat for it in actionable for cat in it.categories)
        pr_items = [it for it in actionable if it.pr_number is not None]
        direct_items = [it for it in actionable if it.pr_number is None]

        days_summary.append(
            {
                "date": day,
                "in_daily_velocity": day in state.tracked_velocity_dates,
                "total_commits_on_day": len(day_items),
                "uncovered_count": len(uncovered),
                "actionable_count": len(actionable),
                "actionable_pr_count": len(pr_items),
                "actionable_direct_commit_count": len(direct_items),
                "changelog_only_skipped": len(uncovered) - len(actionable),
                "additions": sum(it.additions for it in actionable),
                "deletions": sum(it.deletions for it in actionable),
                "changed_files_sum": sum(it.changed_files for it in actionable),
                "unique_changed_files": len({f for it in actionable for f in it.files}),
                "primary_domain_breakdown": {
                    cat: primary_counts[cat] for cat in CHANGELOG_CATEGORIES if primary_counts[cat] > 0
                },
                "category_mentions": {
                    cat: all_cat_counts[cat] for cat in CHANGELOG_CATEGORIES if all_cat_counts[cat] > 0
                },
                "items": [asdict(it) for it in actionable],
            }
        )

    total_actionable = sum(d["actionable_count"] for d in days_summary)
    return {
        "timezone": tz.key,
        "target_date": target_date,
        "needs_update": total_actionable > 0,
        "latest_changelog_id": state.latest_changelog_id,
        "tracked_pr_count": len(state.tracked_prs),
        "latest_tracked_velocity_date": state.tracked_velocity_dates[-1] if state.tracked_velocity_dates else None,
        "existing_eras": state.eras,
        "actionable_days": days_summary,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Format the daily changelog context report into concise Markdown for agent/human review."""
    lines: list[str] = [
        "# Daily /whats-new Changelog Context",
        "",
        f"- **Timezone:** `{report['timezone']}`",
        f"- **Needs update:** `{report['needs_update']}`",
        f"- **Latest changelog entry:** `{report['latest_changelog_id']}`",
        f"- **Tracked PRs:** `{report['tracked_pr_count']}` (latest velocity day: `{report['latest_tracked_velocity_date']}`)",
    ]
    if report["target_date"]:
        lines.append(f"- **Target date filter:** `{report['target_date']}`")

    days = report["actionable_days"]
    if not days or not report["needs_update"]:
        lines.extend(["", "NO_OP: no uncovered non-changelog PRs or commits found."])
        return "\n".join(lines)

    for day in days:
        lines.extend(
            [
                "",
                f"## {day['date']} ({day['actionable_pr_count']} PRs, {day['actionable_direct_commit_count']} direct commits)",
                f"- **Diff:** `+{day['additions']} / -{day['deletions']}` across `{day['unique_changed_files']}` unique files (`{day['changed_files_sum']}` file edits)",
                f"- **Already in DAILY_VELOCITY:** `{day['in_daily_velocity']}`",
                f"- **Primary domain breakdown:** `{json.dumps(day['primary_domain_breakdown'])}`",
            ]
        )
        for item in day["items"]:
            pr_tag = f"PR #{item['pr_number']}" if item["pr_number"] is not None else f"commit `{item['short_sha']}`"
            title = item["pr_title"] or item["subject"]
            cats = ", ".join(item["categories"])
            lines.append(
                f"- **{pr_tag}** (`{item['short_sha']}`, `{item['primary_category']}` | {cats}, `+{item['additions']}/-{item['deletions']}`, {item['changed_files']}f): {title}"
            )
            detail_text = item["pr_body"] or item["body"]
            if detail_text:
                excerpt = " ".join(detail_text.splitlines()[:8]).strip()
                if len(excerpt) > 420:
                    excerpt = excerpt[:417].rstrip() + "..."
                lines.append(f"  > {excerpt}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect uncovered git commits & PRs for /whats-new.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to the repository root.",
    )
    parser.add_argument(
        "--ref",
        default="origin/main",
        help="Git ref to inspect (falls back to HEAD if missing).",
    )
    parser.add_argument(
        "--tz",
        default="America/Sao_Paulo",
        help="IANA timezone used to bucket commits/PRs into calendar days.",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Optional YYYY-MM-DD calendar date filter (in --tz). Omit to collect all uncovered days.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=14,
        help="Number of days of git history to inspect.",
    )
    parser.add_argument(
        "--no-gh",
        action="store_true",
        help="Skip GitHub CLI (gh pr list) enrichment and use git history only.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    tz = ZoneInfo(args.tz)
    changelog_data = repo_root / "frontend" / "src" / "changelogData.ts"
    changelog_meta = repo_root / "frontend" / "src" / "changelogMeta.ts"
    state = parse_changelog_state(changelog_data, changelog_meta)

    since_dt = datetime.now(tz) - timedelta(days=max(1, args.lookback_days))
    commits = fetch_git_commits(repo_root, args.ref, since_dt.isoformat(), tz)
    gh_prs = {} if args.no_gh else fetch_gh_merged_prs(repo_root)
    report = build_daily_context(commits, state, gh_prs, tz, target_date=args.date)

    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
