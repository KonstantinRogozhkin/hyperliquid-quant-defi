from __future__ import annotations

from pathlib import Path
from zoneinfo import ZoneInfo

from scripts.ops.collect_daily_changelog_context import (
    ChangelogState,
    build_daily_context,
    classify_change,
    is_changelog_only_files,
    normalize_numstat_path,
    parse_changelog_state,
    parse_git_log_output,
    render_markdown,
)


def test_parse_changelog_state_reads_prs_commits_dates_eras_and_latest(tmp_path: Path) -> None:
    data_file = tmp_path / "changelogData.ts"
    meta_file = tmp_path / "changelogMeta.ts"
    data_file.write_text(
        """
export const CHANGELOG_ERAS: ChangelogEraMeta[] = [
  { id: "alpha-pool-live", range: { en: "Dec 09", ru: "9 дек" } },
  { id: "v2-waves", range: { en: "Dec 08", ru: "8 дек" } },
];

export const DAILY_VELOCITY: DailyVelocityPoint[] = [
  { date: "2026-12-08", shortLabel: "08 Dec", prs: 3, devWaves: 6, era: "v2-waves" },
  { date: "2026-12-09", shortLabel: "09 Dec", prs: 10, devWaves: 0, era: "alpha-pool-live" },
];

export const CHANGELOG_ENTRIES: ChangelogEntry[] = [
  {
    id: "daily-2026-12-09",
    prs: [
      { number: 176, title: "graduation", date: "2026-12-09" },
      { number: 167, title: "audit", date: "2026-12-09" },
    ],
    commits: [{ sha: "5be48e7", label: "waves" }],
  },
];
""",
        encoding="utf-8",
    )
    meta_file.write_text('export const LATEST_CHANGELOG_ID = "daily-2026-12-09";\n', encoding="utf-8")

    state = parse_changelog_state(data_file, meta_file)
    assert state.tracked_prs == {167, 176}
    assert state.tracked_commits == {"5be48e7"}
    assert state.tracked_velocity_dates == ["2026-12-08", "2026-12-09"]
    assert state.eras == ["alpha-pool-live", "v2-waves"]
    assert state.latest_changelog_id == "daily-2026-12-09"


def test_normalize_numstat_path_handles_renames() -> None:
    assert normalize_numstat_path("frontend/src/helpers.ts") == "frontend/src/helpers.ts"
    assert normalize_numstat_path("src/{old => new}/mod.py") == "src/new/mod.py"
    assert normalize_numstat_path("a/old.py => b/new.py") == "b/new.py"


def test_is_changelog_only_files_prevents_self_loop_only_for_pure_data_updates() -> None:
    assert is_changelog_only_files(["frontend/src/changelogData.ts", "frontend/src/changelogMeta.ts"])
    assert is_changelog_only_files(
        [
            "frontend/src/changelogData.ts",
            "frontend/src/changelogMeta.ts",
            "frontend/src/__tests__/ChangelogWorkspace.test.tsx",
        ]
    )
    assert not is_changelog_only_files([])
    assert not is_changelog_only_files(
        ["frontend/src/changelogData.ts", "frontend/src/components/ChangelogWorkspace.tsx"]
    )
    assert not is_changelog_only_files(["scripts/ops/collect_daily_changelog_context.py"])


def test_classify_change_separates_perf_safety_yield_and_ui() -> None:
    cats_perf, primary_perf = classify_change(
        "perf(live-desk): SWR cache & bundle split (#169)",
        ["src/hl_quant/api/app.py", "docker/nginx.conf", "frontend/src/App.tsx"],
    )
    assert primary_perf == "architecture"
    assert "architecture" in cats_perf

    cats_safety, primary_safety = classify_change(
        "fix(gates,shadow,mm): fail-closed promotion gates (#173)",
        ["src/hl_quant/shadow/promotion_gate.py", "src/hl_quant/shadow/promoter.py"],
    )
    assert primary_safety == "safety"
    assert "safety" in cats_safety

    cats_ui, primary_ui = classify_change(
        "fix(ui): narrow NNBSP thousands separator (#175)",
        ["frontend/src/helpers.ts", "frontend/src/styles.css"],
    )
    assert primary_ui == "ui"
    assert "ui" in cats_ui

    cats_yield, primary_yield = classify_change(
        "feat(autopilot,alpha-pool): Shadow to Core graduation (#176)",
        ["src/hl_quant/hl_autopilot.py", "src/hl_quant/hl_promoted_alpha_pool.py"],
    )
    assert primary_yield == "yield"
    assert "yield" in cats_yield


def test_parse_git_log_and_build_daily_context_buckets_by_sao_paulo_and_skips_changelog_only() -> None:
    tz = ZoneInfo("America/Sao_Paulo")
    # 2026-12-10T02:47:53Z is 2026-12-09 23:47:53 in America/Sao_Paulo (-03:00).
    raw_log = (
        "\x1e"
        "dc3d2787fbce3446b11a34ab6f9f5dfc59534f65\x1f"
        "2026-12-10T02:47:53Z\x1f"
        "feat(autopilot,alpha-pool): graduation (#176)\x1f"
        "Detailed summary\x1f"
        "\n100\t5\tsrc/hl_quant/hl_autopilot.py\n"
        "-\t-\tfrontend/src/assets/icon.woff2\n"
        "\x1e"
        "aaaaaaa111111111111111111111111111111111\x1f"
        "2026-12-10T02:55:00Z\x1f"
        "chore(whats-new): daily update 2026-12-09 (#177)\x1f"
        "Automated daily update\x1f"
        "\n45\t2\tfrontend/src/changelogData.ts\n"
        "1\t1\tfrontend/src/changelogMeta.ts\n"
        "\x1e"
        "bbbbbbb222222222222222222222222222222222\x1f"
        "2026-12-08T18:00:00Z\x1f"
        "feat(frontend): already tracked (#164)\x1f"
        "\x1f"
        "\n12\t3\tfrontend/src/App.tsx\n"
    )
    commits = parse_git_log_output(raw_log, tz)
    assert len(commits) == 3
    assert commits[0].local_date == "2026-12-09"
    assert commits[0].additions == 100
    assert commits[0].deletions == 5
    assert commits[0].changed_files == 2
    assert commits[1].changelog_only is True

    state = ChangelogState(
        tracked_prs={164},
        tracked_commits=set(),
        tracked_velocity_dates=["2026-12-08"],
        eras=["v2-waves"],
        latest_changelog_id="v2-waves-1-3-5be48e7",
    )
    report = build_daily_context(commits, state, gh_prs={}, tz=tz)
    assert report["needs_update"] is True
    assert len(report["actionable_days"]) == 1
    day = report["actionable_days"][0]
    assert day["date"] == "2026-12-09"
    assert day["actionable_pr_count"] == 1
    assert day["changelog_only_skipped"] == 1
    assert [it["pr_number"] for it in day["items"]] == [176]

    md = render_markdown(report)
    assert "PR #176" in md
    assert "PR #177" not in md

    # Once #176 is tracked, only changelog-only #177 remains -> NO_OP!
    state_after = ChangelogState(
        tracked_prs={164, 176},
        tracked_commits=set(),
        tracked_velocity_dates=["2026-12-08", "2026-12-09"],
        eras=["v2-waves"],
        latest_changelog_id="daily-2026-12-09",
    )
    noop_report = build_daily_context(commits, state_after, gh_prs={}, tz=tz)
    assert noop_report["needs_update"] is False
    assert noop_report["actionable_days"] == []
    assert "NO_OP" in render_markdown(noop_report)
