import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  CHANGELOG_ENTRIES,
  CHANGELOG_ERAS,
  CHANGELOG_HERO_METRICS,
  DAILY_VELOCITY,
  LATEST_CHANGELOG_ID,
  REPO_BASE_URL,
  TOTAL_TRACKED_PRS,
} from "../changelogData";
import { ChangelogWorkspace } from "../components/ChangelogWorkspace";
import { fmtInt } from "../helpers";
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
            ? { service: "hl-frontend", sha: props.sha, built_at: "2026-12-10T02:47:53Z" }
            : { service: "hl-frontend", sha: "dc3d278", built_at: "2026-12-10T02:47:53Z" }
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

  it("maintains unique chronological PR ledger across all eras including Dec 8-10 releases", () => {
    expect(CHANGELOG_ERAS.length).toBeGreaterThanOrEqual(7);
    expect(CHANGELOG_ENTRIES.length).toBeGreaterThanOrEqual(12);
    expect(TOTAL_TRACKED_PRS).toBeGreaterThanOrEqual(185);

    const seenPrs = new Set<number>();
    for (const entry of CHANGELOG_ENTRIES) {
      for (const pr of entry.prs) {
        expect(seenPrs.has(pr.number)).toBe(false);
        seenPrs.add(pr.number);
      }
    }
    expect(seenPrs.has(1)).toBe(true);
    expect(seenPrs.has(166)).toBe(true);
    for (let pr = 167; pr <= 189; pr += 1) {
      expect(seenPrs.has(pr)).toBe(true);
    }
    expect(CHANGELOG_ENTRIES.filter((entry) => entry.isFeatured)).toEqual([CHANGELOG_ENTRIES[0]]);
    for (const entry of CHANGELOG_ENTRIES.filter((item) => item.id.startsWith("daily-"))) {
      expect(entry.id).toBe(`daily-${entry.date}`);
      expect(DAILY_VELOCITY.filter((d) => d.date === entry.date)).toEqual([
        expect.objectContaining({ prs: entry.prs.length, era: entry.era }),
      ]);
      const breakdown = entry.visuals?.find((v) => v.kind === "breakdown");
      expect(breakdown?.segments.reduce((total, part) => total + part.count, 0)).toBe(entry.prs.length);
      expect(entry.visuals?.some((v) => v.kind === "flow" || v.kind === "comparison")).toBe(true);
    }
    const [entryId, revision] = LATEST_CHANGELOG_ID.split(":");
    expect(entryId).toBe(CHANGELOG_ENTRIES[0].id);
    if (revision) expect(Number(revision)).toBe(Math.max(...CHANGELOG_ENTRIES[0].prs.map((pr) => pr.number)));
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-09" && d.prs === 10)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-10" && d.prs === 13)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-16" && d.prs === 29)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-17" && d.prs === 38)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-18" && d.prs === 34)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-19" && d.prs === 16)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-20" && d.prs === 4)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-21" && d.prs === 16)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-22" && d.prs === 13)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-23" && d.prs === 13)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-24" && d.prs === 42)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-25" && d.prs === 4)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-26" && d.prs === 1)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-27" && d.prs === 7)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-28" && d.prs === 6)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-29" && d.prs === 7)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-30" && d.prs === 23)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2026-12-31" && d.prs === 4)).toBe(true);
    expect(DAILY_VELOCITY.some((d) => d.date === "2027-01-01" && d.prs === 4)).toBe(true);
  });

  it("maps /whats-new and /changelog routes bidirectionally", () => {
    expect(routeToPath({ workspace: "changelog" })).toBe("/whats-new");
    expect(pathToRoute("/whats-new")).toEqual({ workspace: "changelog" });
    expect(pathToRoute("/changelog")).toEqual({ workspace: "changelog" });
    expect(pathToRoute("/ops/changelog")).toEqual({ workspace: "changelog" });
  });

  it("renders hero, dynamic velocity chart, Dec 9 visualizations, and filters by category, era, and PR search", async () => {
    const user = userEvent.setup();
    const onNavigate = vi.fn();
    renderChangelog({ sha: "dc3d278", onNavigate });

    const root = screen.getByTestId("changelog-workspace");
    expect(within(root).getByText(/АКТИВНЫЙ БИЛД · dc3d278/i)).toBeInTheDocument();
    expect(
      within(root).getAllByText(fmtInt(CHANGELOG_HERO_METRICS.automatedTests), {
        normalizer: (text) => text.trim(),
      })[0],
    ).toBeInTheDocument();
    expect(screen.getByTestId("changelog-velocity-chart")).toBeInTheDocument();
    expect(
      within(screen.getByTestId("changelog-velocity-chart")).getByText(/ТЕМП РАЗРАБОТКИ ЗА \d+ Д(?:ЕНЬ|НЯ|НЕЙ)/i),
    ).toBeInTheDocument();
    expect(screen.getByTestId(`changelog-entry-${CHANGELOG_ENTRIES[0].id}`)).toBeInTheDocument();

    const jan1 = screen.getByTestId("changelog-entry-daily-2027-01-01");
    expect(within(jan1).getByText("1 янв 2027")).toBeVisible();
    const grid = within(jan1).getByTestId("changelog-vis-comparison-daily-2027-01-01");
    expect(within(grid).getByText("75%")).toBeVisible();
    expect(within(grid).getByText("50%")).toBeVisible();
    const activity = within(jan1).getByTestId("changelog-vis-flow-daily-2027-01-01");
    expect(within(activity).getByText("144 из 180")).toBeVisible();
    expect(within(jan1).getByTestId("changelog-vis-breakdown-daily-2027-01-01")).toBeInTheDocument();

    const dec31 = screen.getByTestId("changelog-entry-daily-2026-12-31");
    const traffic = within(dec31).getByTestId("changelog-vis-comparison-daily-2026-12-31");
    expect(within(traffic).getByText("147 КБ")).toBeVisible();
    expect(within(traffic).getByText("40 КБ")).toBeVisible();
    const quotes = within(dec31).getByTestId("changelog-vis-flow-daily-2026-12-31");
    expect(within(quotes).getByText("Нет новой цены")).toBeVisible();
    expect(within(quotes).getByText("Через 2 ч 30 мин")).toBeVisible();
    expect(within(dec31).getByTestId("changelog-vis-breakdown-daily-2026-12-31")).toBeInTheDocument();

    const dec30 = screen.getByTestId("changelog-entry-daily-2026-12-30");
    const reserves = within(dec30).getByTestId("changelog-vis-flow-daily-2026-12-30");
    expect(within(reserves).getByText("Дата покупки")).toBeVisible();
    expect(within(reserves).getByText("Архив по часам")).toBeVisible();
    expect(within(reserves).getByText("Строка «Итого»")).toBeVisible();
    expect(within(dec30).getByTestId("changelog-vis-breakdown-daily-2026-12-30")).toBeInTheDocument();

    const dec29 = screen.getByTestId("changelog-entry-daily-2026-12-29");
    const v6 = within(dec29).getByTestId("changelog-vis-flow-daily-2026-12-29");
    expect(within(v6).getByText("Дней в работе")).toBeVisible();
    expect(within(v6).getByText("Общие полные дни UTC")).toBeVisible();
    expect(within(v6).getByText("30 общих дней")).toBeVisible();
    expect(within(dec29).getByTestId("changelog-vis-breakdown-daily-2026-12-29")).toBeInTheDocument();

    const dec28 = screen.getByTestId("changelog-entry-daily-2026-12-28");
    const cycles = within(dec28).getByTestId("changelog-vis-flow-daily-2026-12-28");
    expect(within(cycles).getByText("35")).toBeVisible();
    expect(within(cycles).getByText("29")).toBeVisible();
    expect(within(cycles).getByText("6 из 90")).toBeVisible();
    expect(within(dec28).getByTestId("changelog-vis-breakdown-daily-2026-12-28")).toBeInTheDocument();

    const dec27 = screen.getByTestId("changelog-entry-daily-2026-12-27");
    const pages = within(dec27).getByTestId("changelog-vis-comparison-daily-2026-12-27");
    expect(within(pages).getByText("Высота «Пула моделей»")).toBeVisible();
    expect(within(pages).getByText("Высота «OOS-трекера»")).toBeVisible();
    const trials = within(dec27).getByTestId("changelog-vis-flow-daily-2026-12-27");
    expect(within(trials).getByText("Журнал попыток")).toBeVisible();
    expect(within(trials).getByText("Роль случая")).toBeVisible();
    expect(within(dec27).getByTestId("changelog-vis-breakdown-daily-2026-12-27")).toBeInTheDocument();

    const dec26 = screen.getByTestId("changelog-entry-daily-2026-12-26");
    const recovery = within(dec26).getByTestId("changelog-vis-flow-daily-2026-12-26");
    expect(within(recovery).getByText("Как прошёл тест с частичным сбоем")).toBeVisible();
    expect(within(recovery).getByText("5 из 5")).toBeVisible();
    expect(within(dec26).getByTestId("changelog-vis-breakdown-daily-2026-12-26")).toBeInTheDocument();

    const dec25 = screen.getByTestId("changelog-entry-daily-2026-12-25");
    const attribution = within(dec25).getByTestId("changelog-vis-flow-daily-2026-12-25");
    expect(within(attribution).getByText("Фактическая доля")).toBeVisible();
    expect(within(attribution).getByText("Новый отсчёт")).toBeVisible();
    expect(within(dec25).getByTestId("changelog-vis-breakdown-daily-2026-12-25")).toBeInTheDocument();

    // Dec 24 daily entry renders comparison, flow, and breakdown visualizations
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-24")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-daily-2026-12-24")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-daily-2026-12-24")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-daily-2026-12-24")).toBeInTheDocument();

    // Dec 23 daily entry renders comparison, flow, and breakdown visualizations
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-23")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-daily-2026-12-23")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-daily-2026-12-23")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-daily-2026-12-23")).toBeInTheDocument();

    // Dec 22 daily entry renders comparison, flow, and breakdown visualizations
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-22")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-daily-2026-12-22")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-daily-2026-12-22")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-daily-2026-12-22")).toBeInTheDocument();

    // Dec 21 daily entry renders comparison, flow, and breakdown visualizations
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-21")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-daily-2026-12-21")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-daily-2026-12-21")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-daily-2026-12-21")).toBeInTheDocument();

    // Dec 20 daily entry renders comparison, flow, and breakdown visualizations
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-20")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-daily-2026-12-20")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-daily-2026-12-20")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-daily-2026-12-20")).toBeInTheDocument();

    // Dec 19 daily entry renders comparison, flow, and breakdown visualizations
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-19")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-daily-2026-12-19")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-daily-2026-12-19")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-daily-2026-12-19")).toBeInTheDocument();

    // Dec 18 daily entry renders comparison, flow, and breakdown visualizations
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-18")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-daily-2026-12-18")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-daily-2026-12-18")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-daily-2026-12-18")).toBeInTheDocument();

    // Dec 17 daily entry renders comparison, flow, and breakdown visualizations
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-17")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-daily-2026-12-17")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-daily-2026-12-17")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-daily-2026-12-17")).toBeInTheDocument();

    // Dec 16 daily entry renders comparison, flow, and breakdown visualizations
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-16")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-daily-2026-12-16")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-daily-2026-12-16")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-daily-2026-12-16")).toBeInTheDocument();

    const bar = screen.getByRole("button", { name: /^12 Dec:/ });
    await user.click(bar);
    expect(within(root).getByRole("heading", { level: 2, name: /Какой запас/ })).toBeVisible();
    expect(screen.queryByTestId("changelog-entry-daily-2026-12-11")).toBeNull();
    await user.keyboard("{Enter}");
    expect(screen.getByTestId("changelog-entry-daily-2026-12-11")).toBeInTheDocument();

    // Dec 10 daily entry renders all 3 animated business-friendly visualization blocks
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-10")).toBeInTheDocument();
    const dec10Breakdown = screen.getByTestId("changelog-vis-breakdown-daily-2026-12-10");
    expect(dec10Breakdown).toBeInTheDocument();
    const dec10Flow = screen.getByTestId("changelog-vis-flow-daily-2026-12-10");
    expect(dec10Flow).toBeInTheDocument();
    expect(within(dec10Flow).getByText("До 20%")).toBeInTheDocument();
    const dec10Comp = screen.getByTestId("changelog-vis-comparison-daily-2026-12-10");
    expect(dec10Comp).toBeInTheDocument();
    expect(within(dec10Comp).getAllByText("Было").length).toBeGreaterThanOrEqual(5);
    expect(within(dec10Comp).getAllByText("Стало").length).toBeGreaterThanOrEqual(5);

    // Dec 9 daily entry renders all 3 animated business-friendly visualization blocks
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-09")).toBeInTheDocument();
    const breakdownVis = screen.getByTestId("changelog-vis-breakdown-daily-2026-12-09");
    expect(breakdownVis).toBeInTheDocument();
    const flowVis = screen.getByTestId("changelog-vis-flow-daily-2026-12-09");
    expect(flowVis).toBeInTheDocument();
    expect(within(flowVis).getByText("До 15% фонда")).toBeInTheDocument();
    const compVis = screen.getByTestId("changelog-vis-comparison-daily-2026-12-09");
    expect(compVis).toBeInTheDocument();
    expect(within(compVis).getAllByText("Было").length).toBeGreaterThanOrEqual(5);
    expect(within(compVis).getAllByText("Стало").length).toBeGreaterThanOrEqual(5);

    // Interactive breakdown highlight syncs bar segment with legend row
    const firstLegendRow = breakdownVis.querySelector(".cl-breakdown-item");
    expect(firstLegendRow).not.toBeNull();
    await user.hover(firstLegendRow!);
    expect(firstLegendRow).toHaveClass("cl-breakdown-item-active");
    expect(breakdownVis.querySelector(".cl-breakdown-seg-active")).not.toBeNull();

    // Earlier major milestones also include executive visuals
    expect(screen.getByTestId("changelog-vis-flow-architecture-v2-1-v2-2")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-wave-4-5-sleeves-and-venues")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-12-invariants-doctor-and-timelines")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-cexdex-statarb-payback-safety")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-genesis-core-platform")).toBeInTheDocument();

    // Quick CTA navigation from Hero
    await user.click(within(root).getByRole("button", { name: /Открыть радар 17 бирж/i }));
    expect(onNavigate).toHaveBeenCalledWith("radar", "spreads");

    // Filter by Era via left rail
    await user.click(screen.getByTestId("era-rail-genesis"));
    expect(screen.getByTestId("changelog-entry-genesis-core-platform")).toBeInTheDocument();
    expect(screen.queryByTestId(`changelog-entry-${CHANGELOG_ENTRIES[0].id}`)).not.toBeInTheDocument();

    // Clicking active era again resets back to all
    await user.click(screen.getByTestId("era-rail-genesis"));
    expect(screen.getByTestId(`changelog-entry-${CHANGELOG_ENTRIES[0].id}`)).toBeInTheDocument();

    // Dec 16 daily entry renders comparison, flow, and breakdown visualizations
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-16")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-daily-2026-12-16")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-daily-2026-12-16")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-daily-2026-12-16")).toBeInTheDocument();

    // Search by PR number (#176) auto-expands the PR ledger with clickable GitHub link
    const search = screen.getByTestId("changelog-search-input");
    await user.type(search, "#176");
    const prLink = screen.getByRole("link", { name: /#176/i });
    expect(prLink).toHaveAttribute("href", `${REPO_BASE_URL}/pull/176`);
    expect(prLink).toHaveAttribute("target", "_blank");

    // Search matches plain-language content inside per-entry visualizations
    await user.clear(search);
    await user.type(search, "Лидеры роста");
    expect(screen.getByTestId("changelog-entry-daily-2026-12-10")).toBeInTheDocument();

    await user.clear(search);
    await user.type(search, "Основной пул");
    expect(screen.getByTestId("changelog-entry-daily-2026-12-09")).toBeInTheDocument();

    // Unmatched query shows actionable empty state & reset restores full timeline
    await user.clear(search);
    await user.type(search, "nonexistent-feature-xyz-999");
    expect(screen.getByText(/По этому фильтру релизов не найдено/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Показать всю историю/i }));
    expect(screen.getByTestId(`changelog-entry-${CHANGELOG_ENTRIES[0].id}`)).toBeInTheDocument();

    // Dec 16 daily entry renders comparison, flow, and breakdown visualizations
    expect(screen.getByTestId("changelog-visuals-daily-2026-12-16")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-comparison-daily-2026-12-16")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-flow-daily-2026-12-16")).toBeInTheDocument();
    expect(screen.getByTestId("changelog-vis-breakdown-daily-2026-12-16")).toBeInTheDocument();
  // Renders the whole release history several times: close to the default 5 s even on an idle machine
  }, 30_000);
});
