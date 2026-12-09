import { useMemo, useState } from "react";
import {
  CHANGELOG_CATEGORIES,
  CHANGELOG_ENTRIES,
  CHANGELOG_ERAS,
  DAILY_VELOCITY,
  REPO_BASE_URL,
  TOTAL_TRACKED_PRS,
  type ChangelogCategory,
  type ChangelogEntry,
  type ChangelogEraId,
  type DailyVelocityPoint,
} from "../changelogData";
import { shortSha } from "../helpers";
import { useLang } from "../i18n";
import type { BuildInfo, OverviewPayload, WorkspaceId } from "../types";

const RU_MONTHS = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"];
const EN_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function formatReleaseDate(isoDate: string, lang: "en" | "ru"): string {
  const parts = isoDate.split("-");
  if (parts.length !== 3) return isoDate;
  const year = Number(parts[0]);
  const monthIdx = Number(parts[1]) - 1;
  const day = Number(parts[2]);
  if (!Number.isFinite(year) || monthIdx < 0 || monthIdx > 11 || !Number.isFinite(day)) return isoDate;
  return lang === "ru" ? `${day} ${RU_MONTHS[monthIdx]} ${year}` : `${EN_MONTHS[monthIdx]} ${day}, ${year}`;
}

function categoryMeta(cat: ChangelogCategory): { en: string; ru: string; cls: string } {
  switch (cat) {
    case "yield":
      return { en: "Alpha & Yield", ru: "Альфа и доходность", cls: "cl-cat-yield" };
    case "architecture":
      return { en: "Engine", ru: "Архитектура", cls: "cl-cat-arch" };
    case "ui":
      return { en: "Interface", ru: "Интерфейс", cls: "cl-cat-ui" };
    case "safety":
      return { en: "Risk & Audit", ru: "Риски и аудит", cls: "cl-cat-safety" };
  }
}

function entryMatchesQuery(entry: ChangelogEntry, rawQuery: string): { matched: boolean; prMatched: boolean } {
  const q = rawQuery.trim().toLowerCase();
  if (!q) return { matched: true, prMatched: false };
  const prNum = q.startsWith("#") ? q.slice(1) : q;
  const prMatched = entry.prs.some(
    (pr) => String(pr.number) === prNum || pr.title.toLowerCase().includes(q),
  );
  if (prMatched) return { matched: true, prMatched: true };
  const commitMatched = (entry.commits ?? []).some(
    (c) => c.sha.toLowerCase().includes(q) || c.label.toLowerCase().includes(q),
  );
  if (commitMatched) return { matched: true, prMatched: true };
  const textBlob = [
    entry.versionTag,
    entry.date,
    entry.title.en,
    entry.title.ru,
    entry.summary.en,
    entry.summary.ru,
    ...entry.highlights.flatMap((h) => [h.en, h.ru]),
    ...entry.impacts.flatMap((im) => [im.label.en, im.label.ru, im.value]),
  ]
    .join(" ")
    .toLowerCase();
  return { matched: textBlob.includes(q), prMatched: false };
}

function ReleaseVelocityChart({
  selectedEra,
  onSelectDay,
}: {
  selectedEra: ChangelogEraId | "all";
  onSelectDay: (pt: DailyVelocityPoint) => void;
}) {
  const { lang, t } = useLang();
  const [hoveredIdx, setHoveredIdx] = useState<number>(DAILY_VELOCITY.length - 1);
  const maxTotal = useMemo(
    () => Math.max(...DAILY_VELOCITY.map((d) => d.prs + d.devWaves), 1),
    [],
  );

  const activePoint = DAILY_VELOCITY[hoveredIdx] ?? DAILY_VELOCITY[DAILY_VELOCITY.length - 1];
  const svgW = 540;
  const svgH = 88;
  const padX = 12;
  const padTop = 10;
  const padBottom = 20;
  const chartH = svgH - padTop - padBottom;
  const slotW = (svgW - padX * 2) / DAILY_VELOCITY.length;
  const barW = Math.max(14, slotW - 10);

  return (
    <div className="cl-velocity-card" data-testid="changelog-velocity-chart">
      <div className="cl-velocity-header">
        <span className="cl-eyebrow">
          {t("13-DAY BUILD VELOCITY", "ТЕМП РАЗРАБОТКИ ЗА 13 ДНЕЙ")}
        </span>
        <span className="cl-velocity-legend">
          <span className="cl-legend-item">
            <span className="cl-legend-dot cl-dot-pr" />
            {t("Merged PRs", "Слитые PR")}
          </span>
          <span className="cl-legend-item">
            <span className="cl-legend-dot cl-dot-dev" />
            {t("v2 / dev waves", "Волны v2 / dev")}
          </span>
        </span>
      </div>

      <svg
        viewBox={`0 0 ${svgW} ${svgH}`}
        className="cl-velocity-svg"
        role="img"
        aria-label={t(
          "Daily release velocity from Nov 26 to Dec 8",
          "График релизов по дням с 26 ноября по 8 декабря",
        )}
      >
        <line
          x1={padX}
          y1={padTop + chartH}
          x2={svgW - padX}
          y2={padTop + chartH}
          stroke="rgba(148, 163, 184, 0.2)"
          strokeWidth="1"
        />
        <line
          x1={padX}
          y1={padTop + chartH * 0.5}
          x2={svgW - padX}
          y2={padTop + chartH * 0.5}
          stroke="rgba(148, 163, 184, 0.1)"
          strokeDasharray="3 3"
          strokeWidth="1"
        />

        {DAILY_VELOCITY.map((pt, idx) => {
          const total = pt.prs + pt.devWaves;
          const totalH = Math.max(4, (total / maxTotal) * chartH);
          const prH = total > 0 ? (pt.prs / total) * totalH : 0;
          const devH = totalH - prH;
          const x = padX + idx * slotW + (slotW - barW) / 2;
          const prY = padTop + chartH - prH;
          const devY = prY - devH;
          const isHovered = idx === hoveredIdx;
          const isEraMatch = selectedEra === "all" || pt.era === selectedEra;
          const isLatest = idx === DAILY_VELOCITY.length - 1;

          return (
            <g
              key={pt.date}
              className="cl-vel-bar-group"
              tabIndex={0}
              role="button"
              aria-label={`${pt.shortLabel}: ${pt.prs} PRs, ${pt.devWaves} dev waves — ${lang === "ru" ? pt.note.ru : pt.note.en}`}
              onMouseEnter={() => setHoveredIdx(idx)}
              onFocus={() => setHoveredIdx(idx)}
              onClick={() => {
                setHoveredIdx(idx);
                onSelectDay(pt);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  setHoveredIdx(idx);
                  onSelectDay(pt);
                }
              }}
              style={{ opacity: isEraMatch ? 1 : 0.34 }}
            >
              <rect
                x={x - 3}
                y={padTop}
                width={barW + 6}
                height={chartH + padBottom}
                fill={isHovered ? "rgba(56, 189, 248, 0.08)" : "transparent"}
                rx="4"
              />
              {prH > 0 && (
                <rect
                  x={x}
                  y={prY}
                  width={barW}
                  height={prH}
                  rx="3"
                  fill={isHovered ? "#38bdf8" : "rgba(56, 189, 248, 0.72)"}
                />
              )}
              {devH > 0 && (
                <rect
                  x={x}
                  y={devY}
                  width={barW}
                  height={Math.max(3, devH)}
                  rx="3"
                  fill={isHovered ? "#34d399" : "rgba(16, 185, 129, 0.85)"}
                />
              )}
              {isLatest && (
                <circle
                  cx={x + barW / 2}
                  cy={Math.max(4, devY - 5)}
                  r="3"
                  fill="#10b981"
                  className="cl-pulse-dot"
                />
              )}
              <text
                x={x + barW / 2}
                y={svgH - 4}
                textAnchor="middle"
                fontSize="8.5"
                fontFamily="var(--mono)"
                fill={isHovered ? "#e2e8f0" : "#64748b"}
              >
                {pt.date.slice(8)}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="cl-velocity-readout" aria-live="polite">
        <span className="mono cl-readout-date">{formatReleaseDate(activePoint.date, lang)}</span>
        <span className="cl-readout-counts mono">
          {activePoint.prs > 0 ? `${activePoint.prs} PR` : ""}
          {activePoint.prs > 0 && activePoint.devWaves > 0 ? " + " : ""}
          {activePoint.devWaves > 0
            ? `${activePoint.devWaves} ${t("dev waves", "волн dev")}`
            : ""}
        </span>
        <span className="cl-readout-note">
          {lang === "ru" ? activePoint.note.ru : activePoint.note.en}
        </span>
      </div>
    </div>
  );
}

export function ChangelogWorkspace({
  data,
  feBuild,
  onNavigate,
}: {
  data: OverviewPayload | null;
  feBuild: BuildInfo | null;
  onNavigate?: (ws: WorkspaceId, sub?: string) => void;
}) {
  const { lang, t } = useLang();
  const [selectedCategory, setSelectedCategory] = useState<"all" | ChangelogCategory>("all");
  const [selectedEra, setSelectedEra] = useState<"all" | ChangelogEraId>("all");
  const [query, setQuery] = useState<string>("");
  const [expandedPrCards, setExpandedPrCards] = useState<Record<string, boolean>>({
    [CHANGELOG_ENTRIES[0]?.id ?? ""]: true,
  });

  const runningSha = feBuild?.sha || data?.worker_status?.build_sha || "5be48e7";

  const categoryCounts = useMemo(() => {
    const counts: Record<"all" | ChangelogCategory, number> = {
      all: CHANGELOG_ENTRIES.length,
      yield: 0,
      architecture: 0,
      ui: 0,
      safety: 0,
    };
    for (const entry of CHANGELOG_ENTRIES) {
      for (const c of entry.categories) {
        counts[c] += 1;
      }
    }
    return counts;
  }, []);

  const eraCounts = useMemo(() => {
    const map: Record<ChangelogEraId, { milestones: number; prs: number }> = {
      "v2-waves": { milestones: 0, prs: 0 },
      "v2-engine": { milestones: 0, prs: 0 },
      "alpha-expansion": { milestones: 0, prs: 0 },
      "scale-diagnostics": { milestones: 0, prs: 0 },
      "live-desk": { milestones: 0, prs: 0 },
      genesis: { milestones: 0, prs: 0 },
    };
    for (const entry of CHANGELOG_ENTRIES) {
      map[entry.era].milestones += 1;
      map[entry.era].prs += entry.prs.length + (entry.commits?.length ?? 0);
    }
    return map;
  }, []);

  const filtered = useMemo(() => {
    const list: Array<{ entry: ChangelogEntry; prMatched: boolean }> = [];
    for (const entry of CHANGELOG_ENTRIES) {
      if (selectedCategory !== "all" && !entry.categories.includes(selectedCategory)) continue;
      if (selectedEra !== "all" && entry.era !== selectedEra) continue;
      const match = entryMatchesQuery(entry, query);
      if (!match.matched) continue;
      list.push({ entry, prMatched: match.prMatched });
    }
    return list;
  }, [selectedCategory, selectedEra, query]);

  const groupedByEra = useMemo(() => {
    const groups: Array<{
      era: (typeof CHANGELOG_ERAS)[number];
      items: Array<{ entry: ChangelogEntry; prMatched: boolean }>;
    }> = [];
    for (const era of CHANGELOG_ERAS) {
      const items = filtered.filter((f) => f.entry.era === era.id);
      if (items.length > 0) groups.push({ era, items });
    }
    return groups;
  }, [filtered]);

  const hasFilters = selectedCategory !== "all" || selectedEra !== "all" || query.trim().length > 0;

  const togglePrList = (id: string) => {
    setExpandedPrCards((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const handleSelectEra = (eraId: "all" | ChangelogEraId) => {
    setSelectedEra((prev) => (prev === eraId && eraId !== "all" ? "all" : eraId));
  };

  const resetFilters = () => {
    setSelectedCategory("all");
    setSelectedEra("all");
    setQuery("");
  };

  return (
    <div className="stack cl-root" data-testid="changelog-workspace">
      {/* Editorial Hero Banner */}
      <section className="cl-hero">
        <div className="cl-hero-grid">
          <div className="cl-hero-copy">
            <div className="cl-hero-badges">
              <span className="pill pill-ok">
                <span className="cl-live-indicator" aria-hidden="true" />
                {t("LIVE BUILD", "АКТИВНЫЙ БИЛД")} · {shortSha(runningSha)}
              </span>
              <span className="pill pill-info">
                {TOTAL_TRACKED_PRS} {t("Merged PRs", "Слитых PR")} · 6 {t("Eras", "Эпох")}
              </span>
            </div>

            <h2 className="cl-hero-title">
              {t("What's New in Hyperliquid Quant DeFi", "Что нового в Hyperliquid Quant DeFi")}
            </h2>
            <p className="cl-hero-lead">
              {t(
                "A chronological chronicle of every major upgrade — from day-one Genesis to 13 live strategies, 17 venues, 3-plane Architecture v2.2, and Waves 1–3 alpha & speed breakthroughs.",
                "Хронология развития платформы: от первого запуска до 13 живых стратегий, 17 бирж, 3-контурной архитектуры v2.2 и последних волн роста доходности и скорости.",
              )}
            </p>

            <div className="cl-hero-stats">
              <div className="cl-stat-box">
                <span className="cl-stat-value mono">13</span>
                <span className="cl-stat-label">{t("Active Sleeves", "Стратегий")}</span>
              </div>
              <div className="cl-stat-box">
                <span className="cl-stat-value mono">17</span>
                <span className="cl-stat-label">{t("CEX & DEX Venues", "Бирж в радаре")}</span>
              </div>
              <div className="cl-stat-box">
                <span className="cl-stat-value mono">12</span>
                <span className="cl-stat-label">{t("Quant Invariants", "Инвариантов Doctor")}</span>
              </div>
              <div className="cl-stat-box">
                <span className="cl-stat-value mono">2,745</span>
                <span className="cl-stat-label">{t("Automated Tests", "Автотестов")}</span>
              </div>
            </div>

            {onNavigate && (
              <div className="cl-hero-actions">
                <button
                  type="button"
                  className="btn btn-sm cl-cta-btn"
                  onClick={() => onNavigate("radar", "spreads")}
                >
                  {t("⚡ Open 17-Venue Radar", "⚡ Открыть радар 17 бирж")}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onNavigate("strategies", "showcase")}
                >
                  {t("🤖 Strategy Catalog", "🤖 Каталог стратегий")}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onNavigate("activity")}
                >
                  {t("📜 Live Activity Log", "📜 Лог работы")}
                </button>
              </div>
            )}
          </div>

          <ReleaseVelocityChart
            selectedEra={selectedEra}
            onSelectDay={(pt) => setSelectedEra(pt.era)}
          />
        </div>
      </section>

      {/* Filter & Search Bar */}
      <section className="card cl-controls" aria-label={t("Filter changelog", "Фильтры истории изменений")}>
        <div className="cl-cat-row" role="group" aria-label={t("Category filter", "Фильтр по категориям")}>
          {CHANGELOG_CATEGORIES.map((cat) => {
            const active = selectedCategory === cat.id;
            return (
              <button
                key={cat.id}
                type="button"
                aria-pressed={active}
                className={`cl-cat-pill ${active ? "cl-cat-pill-active" : ""}`}
                onClick={() => setSelectedCategory(cat.id)}
              >
                <span aria-hidden="true">{cat.icon}</span>
                <span>{lang === "ru" ? cat.ru : cat.en}</span>
                <span className="mono cl-cat-count">{categoryCounts[cat.id]}</span>
              </button>
            );
          })}
        </div>

        <div className="cl-search-row">
          <div className="cl-search-wrap">
            <span className="cl-search-icon" aria-hidden="true">
              🔍
            </span>
            <input
              type="search"
              className="input cl-search-input"
              data-testid="changelog-search-input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t(
                "Search releases, strategies, features or #PR (e.g. XSec, #164, SIWE, Boros)...",
                "Поиск по релизам, стратегиям, фичам или #PR (например: XSec, #164, SIWE, Boros)...",
              )}
              aria-label={t("Search changelog", "Поиск по чейнджлогу")}
            />
          </div>

          {hasFilters && (
            <button type="button" className="btn btn-sm" onClick={resetFilters}>
              {t("Reset filters", "Сбросить фильтры")}
            </button>
          )}
        </div>

        {/* Mobile / Tablet horizontal Era Jump Strip */}
        <div className="cl-era-chips-mobile" role="group" aria-label={t("Era filter", "Фильтр по эпохам")}>
          <button
            type="button"
            className={`cl-era-chip ${selectedEra === "all" ? "cl-era-chip-active" : ""}`}
            onClick={() => setSelectedEra("all")}
          >
            {t("All eras", "Все эпохи")}
          </button>
          {CHANGELOG_ERAS.map((era) => (
            <button
              key={era.id}
              type="button"
              className={`cl-era-chip ${selectedEra === era.id ? "cl-era-chip-active" : ""}`}
              onClick={() => handleSelectEra(era.id)}
            >
              {lang === "ru" ? era.label.ru : era.label.en}
            </button>
          ))}
        </div>
      </section>

      {/* Main Asymmetric Era Rail + Chronological Spine */}
      <div className="cl-layout">
        {/* Left Sticky Desktop Era Scrubber */}
        <aside className="cl-era-rail" aria-label={t("Release eras", "Эпохи релизов")}>
          <div className="cl-rail-title">
            <span>{t("TIMELINE ERAS", "ЭПОХИ РАЗВИТИЯ")}</span>
            {selectedEra !== "all" && (
              <button
                type="button"
                className="cl-rail-clear"
                onClick={() => setSelectedEra("all")}
              >
                {t("All", "Все")}
              </button>
            )}
          </div>

          <div className="cl-rail-list">
            {CHANGELOG_ERAS.map((era, idx) => {
              const active = selectedEra === era.id;
              const stats = eraCounts[era.id];
              return (
                <button
                  key={era.id}
                  type="button"
                  aria-pressed={active}
                  data-testid={`era-rail-${era.id}`}
                  className={`cl-rail-item ${active ? "cl-rail-item-active" : ""}`}
                  onClick={() => handleSelectEra(era.id)}
                >
                  <span className={`cl-rail-dot cl-accent-${era.accent}`} aria-hidden="true" />
                  <span className="cl-rail-body">
                    <span className="cl-rail-top">
                      <span className="mono cl-rail-range">
                        {lang === "ru" ? era.range.ru : era.range.en}
                      </span>
                      {idx === 0 && (
                        <span className="cl-rail-latest mono">{t("NOW", "СЕЙЧАС")}</span>
                      )}
                    </span>
                    <span className="cl-rail-name">
                      {lang === "ru" ? era.label.ru : era.label.en}
                    </span>
                    <span className="cl-rail-meta mono">
                      {stats.milestones} {t("drops", "вех")} · {stats.prs}{" "}
                      {t("PRs/commits", "PR/комм.")}
                    </span>
                  </span>
                </button>
              );
            })}
          </div>
        </aside>

        {/* Right Chronological Timeline */}
        <div className="cl-timeline" data-testid="changelog-timeline">
          {groupedByEra.length === 0 ? (
            <div className="card cl-empty">
              <div className="cl-empty-icon" aria-hidden="true">
                🔭
              </div>
              <h3>{t("No matching releases found", "По этому фильтру релизов не найдено")}</h3>
              <p className="muted">
                {t(
                  "Try clearing the search query or switching back to all categories and eras.",
                  "Попробуйте очистить строку поиска или сбросить выбранную категорию и эпоху.",
                )}
              </p>
              <button type="button" className="btn cl-cta-btn" onClick={resetFilters}>
                {t("Show full history", "Показать всю историю")}
              </button>
            </div>
          ) : (
            groupedByEra.map(({ era, items }) => (
              <section key={era.id} className="cl-era-section" data-era={era.id}>
                <header className="cl-era-chapter">
                  <div className={`cl-chapter-marker cl-accent-${era.accent}`} aria-hidden="true" />
                  <div className="cl-chapter-copy">
                    <div className="cl-chapter-eyebrow mono">
                      {lang === "ru" ? era.range.ru : era.range.en}
                    </div>
                    <h3 className="cl-chapter-title">
                      {lang === "ru" ? era.label.ru : era.label.en}
                    </h3>
                    <div className="cl-chapter-sub">
                      {lang === "ru" ? era.subtitle.ru : era.subtitle.en}
                    </div>
                  </div>
                </header>

                <div className="cl-spine-list">
                  {items.map(({ entry, prMatched }) => {
                    const prTotal = entry.prs.length;
                    const commitTotal = entry.commits?.length ?? 0;
                    const hasLedger = prTotal > 0 || commitTotal > 0;
                    const isOpen = Boolean(expandedPrCards[entry.id]) || prMatched;
                    const primaryCat = entry.categories[0] ?? "architecture";

                    return (
                      <article
                        key={entry.id}
                        data-testid={`changelog-entry-${entry.id}`}
                        className={`cl-card ${entry.isFeatured ? "cl-card-featured" : ""}`}
                      >
                        <div
                          className={`cl-node cl-node-${primaryCat} ${entry.isFeatured ? "cl-node-featured" : ""}`}
                          aria-hidden="true"
                        />

                        <div className="cl-card-head">
                          <div className="cl-card-meta">
                            <time className="mono cl-card-date" dateTime={entry.date}>
                              {formatReleaseDate(entry.date, lang)}
                            </time>
                            <span className="cl-version-tag mono">{entry.versionTag}</span>
                            {entry.isFeatured && (
                              <span className="cl-latest-pill mono">
                                {t("LATEST RELEASE", "СВЕЖИЙ РЕЛИЗ")}
                              </span>
                            )}
                          </div>

                          <div className="cl-card-cats">
                            {entry.categories.map((c) => {
                              const m = categoryMeta(c);
                              return (
                                <span key={c} className={`cl-cat-tag ${m.cls}`}>
                                  {lang === "ru" ? m.ru : m.en}
                                </span>
                              );
                            })}
                          </div>
                        </div>

                        <h4 className="cl-card-title">
                          {lang === "ru" ? entry.title.ru : entry.title.en}
                        </h4>
                        <p className="cl-card-summary">
                          {lang === "ru" ? entry.summary.ru : entry.summary.en}
                        </p>

                        {entry.impacts.length > 0 && (
                          <div className="cl-impacts">
                            {entry.impacts.map((imp, idx) => (
                              <div
                                key={`${entry.id}-imp-${idx}`}
                                className={`cl-impact-chip cl-tone-${imp.tone ?? "info"}`}
                              >
                                <span className="cl-impact-label">
                                  {lang === "ru" ? imp.label.ru : imp.label.en}
                                </span>
                                <span className="cl-impact-val mono">{imp.value}</span>
                              </div>
                            ))}
                          </div>
                        )}

                        <ul className="cl-bullets">
                          {entry.highlights.map((hl, idx) => (
                            <li key={`${entry.id}-hl-${idx}`} className="cl-bullet-item">
                              <span
                                className={`cl-bullet-dot cl-bullet-${hl.category ?? primaryCat}`}
                                aria-hidden="true"
                              />
                              <span>{lang === "ru" ? hl.ru : hl.en}</span>
                            </li>
                          ))}
                        </ul>

                        {hasLedger && (
                          <div className="cl-ledger">
                            <button
                              type="button"
                              className="cl-ledger-toggle"
                              aria-expanded={isOpen}
                              onClick={() => togglePrList(entry.id)}
                            >
                              <span className="mono">
                                {prTotal > 0 &&
                                  `${prTotal} Pull ${prTotal === 1 ? "Request" : "Requests"}`}
                                {prTotal > 0 && commitTotal > 0 ? " · " : ""}
                                {commitTotal > 0 &&
                                  `${commitTotal} ${t("dev commits", "коммитов dev")}`}
                              </span>
                              <span className="cl-ledger-chevron">
                                {isOpen
                                  ? t("Hide details ▴", "Скрыть список ▴")
                                  : t("Inspect PRs & commits ▾", "Показать PR и коммиты ▾")}
                              </span>
                            </button>

                            {isOpen && (
                              <div className="cl-ledger-body">
                                {entry.commits && entry.commits.length > 0 && (
                                  <div className="cl-commit-row">
                                    {entry.commits.map((cm) => (
                                      <a
                                        key={cm.sha}
                                        href={`${REPO_BASE_URL}/commit/${cm.sha}`}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="cl-commit-link"
                                      >
                                        <span className="mono cl-commit-sha">{cm.sha}</span>
                                        <span className="cl-commit-label">{cm.label}</span>
                                      </a>
                                    ))}
                                  </div>
                                )}

                                {entry.prs.length > 0 && (
                                  <div className="cl-pr-list">
                                    {entry.prs.map((pr) => (
                                      <a
                                        key={pr.number}
                                        href={`${REPO_BASE_URL}/pull/${pr.number}`}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="cl-pr-row"
                                      >
                                        <span className="mono cl-pr-num">#{pr.number}</span>
                                        <span className="cl-pr-title">{pr.title}</span>
                                        <span className="mono cl-pr-date">{pr.date.slice(5)}</span>
                                      </a>
                                    ))}
                                  </div>
                                )}
                              </div>
                            )}
                          </div>
                        )}
                      </article>
                    );
                  })}
                </div>
              </section>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
