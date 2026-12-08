import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  CHANGELOG_ENTRIES,
  CHANGELOG_ERAS,
  LATEST_CHANGELOG_ID,
  REPO_BASE_URL,
  TOTAL_TRACKED_PRS,
} from "../changelogData";
import { ChangelogWorkspace } from "../components/ChangelogWorkspace";
import { LangProvider } from "../i18n";
import { pathToRoute, routeToPath } from "../routes";

function renderChangelog(props?: {
  sha?: string;
  onNavigate?: (ws: any, sub?: string) => void;
}) {
  window.localStorage.setItem("hl_desk_lang", "ru");
  return render(
    <LangProvider>
      <ChangelogWorkspace
        data={null}
        feBuild={
          props?.sha
            ? { service: "hl-frontend", sha: props.sha, built_at: "2026-12-08T21:21:00Z" }
            : { service: "hl-frontend", sha: "5be48e7", built_at: "2026-12-08T21:21:00Z" }
        }
        onNavigate={props?.onNavigate}
      />
    </LangProvider>,
  );
}

describe("ChangelogWorkspace & Release Timeline", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it("maintains unique chronological PR ledger across all eras", () => {
    expect(CHANGELOG_ERAS.length).toBe(6);
    expect(CHANGELOG_ENTRIES.length).toBeGreaterThanOrEqual(10);
    expect(TOTAL_TRACKED_PRS).toBeGreaterThanOrEqual(150);

    const seenPrs = new Set<number>();
    for (const entry of CHANGELOG_ENTRIES) {
      for (const pr of entry.prs) {
        expect(seenPrs.has(pr.number)).toBe(false);
        seenPrs.add(pr.number);
      }
    }
    expect(seenPrs.has(1)).toBe(true);
    expect(seenPrs.has(165)).toBe(true);
    expect(LATEST_CHANGELOG_ID).toBe(CHANGELOG_ENTRIES[0].id);
  });

  it("maps /whats-new and /changelog routes bidirectionally", () => {
    expect(routeToPath({ workspace: "changelog" })).toBe("/whats-new");
    expect(pathToRoute("/whats-new")).toEqual({ workspace: "changelog" });
    expect(pathToRoute("/changelog")).toEqual({ workspace: "changelog" });
    expect(pathToRoute("/ops/changelog")).toEqual({ workspace: "changelog" });
  });

  it("renders hero, velocity chart, running build SHA, and filters by category, era, and PR search", async () => {
    const user = userEvent.setup();
    const onNavigate = vi.fn();
    renderChangelog({ sha: "5be48e7", onNavigate });

    const root = screen.getByTestId("changelog-workspace");
    expect(within(root).getByText(/АКТИВНЫЙ БИЛД · 5be48e7/i)).toBeInTheDocument();
    expect(screen.getByTestId("changelog-velocity-chart")).toBeInTheDocument();
    expect(screen.getByTestId(`changelog-entry-${LATEST_CHANGELOG_ID}`)).toBeInTheDocument();

    // Quick CTA navigation from Hero
    await user.click(within(root).getByRole("button", { name: /Открыть радар 17 бирж/i }));
    expect(onNavigate).toHaveBeenCalledWith("radar", "spreads");

    // Filter by Era via left rail
    await user.click(screen.getByTestId("era-rail-genesis"));
    expect(screen.getByTestId("changelog-entry-genesis-core-platform")).toBeInTheDocument();
    expect(screen.queryByTestId(`changelog-entry-${LATEST_CHANGELOG_ID}`)).not.toBeInTheDocument();

    // Clicking active era again resets back to all
    await user.click(screen.getByTestId("era-rail-genesis"));
    expect(screen.getByTestId(`changelog-entry-${LATEST_CHANGELOG_ID}`)).toBeInTheDocument();

    // Search by PR number (#164) auto-expands the PR ledger with clickable GitHub link
    const search = screen.getByTestId("changelog-search-input");
    await user.type(search, "#164");
    const prLink = screen.getByRole("link", { name: /#164/i });
    expect(prLink).toHaveAttribute("href", `${REPO_BASE_URL}/pull/164`);
    expect(prLink).toHaveAttribute("target", "_blank");

    // Unmatched query shows actionable empty state & reset restores full timeline
    await user.clear(search);
    await user.type(search, "nonexistent-feature-xyz-999");
    expect(screen.getByText(/По этому фильтру релизов не найдено/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Показать всю историю/i }));
    expect(screen.getByTestId(`changelog-entry-${LATEST_CHANGELOG_ID}`)).toBeInTheDocument();
  });
});
