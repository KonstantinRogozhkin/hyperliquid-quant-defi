import { type CSSProperties, useMemo, useState } from "react";
import {
  CHANGELOG_CATEGORIES,
  CHANGELOG_ENTRIES,
  CHANGELOG_ERAS,
  CHANGELOG_HERO_METRICS,
  DAILY_VELOCITY,
  REPO_BASE_URL,
  TOTAL_TRACKED_PRS,
  type ChangelogCategory,
  type ChangelogEntry,
  type ChangelogEraId,
  type ChangelogVisual,
  type DailyVelocityPoint,
} from "../changelogData";
import { fmtInt, shortSha } from "../helpers";
import { useLang } from "../i18n";
import type { BuildInfo, OverviewPayload, WorkspaceId } from "../types";

const RU_MONTHS = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"];
const EN_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const MAX_VELOCITY_BARS = 21;

function ruPlural(n: number, one: string, few: string, many: string): string {
  const abs = Math.abs(n) % 100;
  const last = abs % 10;
  if (abs >= 11 && abs <= 19) return many;
  if (last === 1) return one;
  if (last >= 2 && last <= 4) return few;
  return many;
}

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
  const visualText = (entry.visuals ?? []).flatMap((vis) => {
    const base = [vis.title.en, vis.title.ru, vis.subtitle?.en ?? "", vis.subtitle?.ru ?? ""];
    if (vis.kind === "flow") {
      return [
        ...base,
        ...vis.steps.flatMap((s) => {
          const valParts =
            typeof s.value === "string"
              ? [s.value]
              : s.value
                ? [s.value.en, s.value.ru]
                : [];
          return [s.label.en, s.label.ru, ...valParts, s.detail?.en ?? "", s.detail?.ru ?? ""];
        }),
      ];
    }
    if (vis.kind === "comparison") {
      return [
        ...base,
        ...vis.rows.flatMap((r) => [
          r.label.en,
          r.label.ru,
          r.beforeLabel,
          r.afterLabel,
          r.deltaLabel.en,
          r.deltaLabel.ru,
        ]),
      ];
    }
    return [
      ...base,
      vis.diffSummary ?? "",
      ...vis.segments.flatMap((seg) => [seg.detail?.en ?? "", seg.detail?.ru ?? ""]),
    ];
  });
  const textBlob = [
    entry.versionTag,
    entry.date,
    entry.title.en,
    entry.title.ru,
    entry.summary.en,
    entry.summary.ru,
    ...entry.highlights.flatMap((h) => [h.en, h.ru]),
    ...entry.impacts.flatMap((im) => [im.label.en, im.label.ru, im.value]),
    ...visualText,
  ]
    .join(" ")
    .toLowerCase();
  return { matched: textBlob.includes(q), prMatched: false };
}

function EntryVisualDeck({ entryId, visuals }: { entryId: string; visuals: ChangelogVisual[] }) {
  const { lang } = useLang();
  if (visuals.length === 0) return null;

  return (
    <div className="cl-visuals" data-testid={`changelog-visuals-${entryId}`}>
      {visuals.map((vis, vIdx) => {
        const key = `${entryId}-vis-${vis.kind}-${vIdx}`;
        if (vis.kind === "breakdown") {
          const total = vis.segments.reduce((acc, s) => acc + Math.max(0, s.count), 0) || 1;
          return (
            <div key={key} className="cl-vis-card cl-vis-breakdown" data-testid={`changelog-vis-breakdown-${entryId}`}>
              <div className="cl-vis-head">
                <div>
                  <div className="cl-vis-title">{lang === "ru" ? vis.title.ru : vis.title.en}</div>
                  {vis.subtitle && (
                    <div className="cl-vis-sub">{lang === "ru" ? vis.subtitle.ru : vis.subtitle.en}</div>
                  )}
                </div>
                <div className="cl-vis-badges">
                  {vis.totalLabel && (
                    <span className="cl-vis-pill mono">
                      {lang === "ru" ? vis.totalLabel.ru : vis.totalLabel.en}
                    </span>
                  )}
                  {vis.diffSummary && <span className="cl-vis-pill cl-vis-pill-diff mono">{vis.diffSummary}</span>}
                </div>
              </div>

              <div
                className="cl-breakdown-track"
                role="img"
                aria-label={lang === "ru" ? vis.title.ru : vis.title.en}
              >
                {vis.segments.map((seg, sIdx) => {
                  const pct = Math.max(6, Math.round((Math.max(0, seg.count) / total) * 100));
                  const meta = categoryMeta(seg.category);
                  const segStyle = {
                    flexGrow: Math.max(1, seg.count),
                    minWidth: `${Math.min(pct, 14)}%`,
                    "--cl-idx": sIdx,
                  } as CSSProperties;
                  return (
                    <div
                      key={`${key}-seg-${sIdx}`}
                      className={`cl-breakdown-seg cl-seg-${seg.category}`}
                      style={segStyle}
                      title={`${lang === "ru" ? meta.ru : meta.en}: ${seg.count}`}
                    >
                      <span className="mono">{seg.count}</span>
                    </div>
                  );
                })}
              </div>

              <div className="cl-breakdown-legend">
                {vis.segments.map((seg, sIdx) => {
                  const meta = categoryMeta(seg.category);
                  return (
                    <div key={`${key}-leg-${sIdx}`} className="cl-breakdown-item">
                      <span className={`cl-bullet-dot cl-bullet-${seg.category}`} aria-hidden="true" />
                      <span className="cl-breakdown-cat">{lang === "ru" ? meta.ru : meta.en}</span>
                      <span className="mono cl-breakdown-num">{seg.count}</span>
                      {seg.detail && (
                        <span className="cl-breakdown-detail">
                          · {lang === "ru" ? seg.detail.ru : seg.detail.en}
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          );
        }

        if (vis.kind === "flow") {
          return (
            <div key={key} className="cl-vis-card cl-vis-flow" data-testid={`changelog-vis-flow-${entryId}`}>
              <div className="cl-vis-head">
                <div>
                  <div className="cl-vis-title">{lang === "ru" ? vis.title.ru : vis.title.en}</div>
                  {vis.subtitle && (
                    <div className="cl-vis-sub">{lang === "ru" ? vis.subtitle.ru : vis.subtitle.en}</div>
                  )}
                </div>
              </div>

              <div className="cl-flow-track" role="list" aria-label={lang === "ru" ? vis.title.ru : vis.title.en}>
                {vis.steps.map((step, sIdx) => {
                  const stepVal =
                    typeof step.value === "string"
                      ? step.value
                      : step.value
                        ? lang === "ru"
                          ? step.value.ru
                          : step.value.en
                        : null;
                  const itemStyle = { "--cl-idx": sIdx } as CSSProperties;
                  return (
                    <div key={`${key}-step-${sIdx}`} className="cl-flow-item" role="listitem" style={itemStyle}>
                      <div className={`cl-flow-node cl-flow-tone-${step.tone ?? "info"}`}>
                        <div className="cl-flow-label">{lang === "ru" ? step.label.ru : step.label.en}</div>
                        {stepVal && <div className="cl-flow-val mono">{stepVal}</div>}
                        {step.detail && (
                          <div className="cl-flow-detail">{lang === "ru" ? step.detail.ru : step.detail.en}</div>
                        )}
                      </div>
                      {sIdx < vis.steps.length - 1 && (
                        <span className="cl-flow-arrow" aria-hidden="true">
                          →
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          );
        }

        return (
          <div key={key} className="cl-vis-card cl-vis-comp" data-testid={`changelog-vis-comparison-${entryId}`}>
            <div className="cl-vis-head">
              <div>
                <div className="cl-vis-title">{lang === "ru" ? vis.title.ru : vis.title.en}</div>
                {vis.subtitle && (
                  <div className="cl-vis-sub">{lang === "ru" ? vis.subtitle.ru : vis.subtitle.en}</div>
                )}
              </div>
            </div>

            <div className="cl-comp-list">
              {vis.rows.map((row, rIdx) => {
                const beforeW = Math.min(100, Math.max(4, row.beforePct));
                const afterW = Math.min(100, Math.max(3, row.afterPct));
                const rowStyle = { "--cl-idx": rIdx } as CSSProperties;
                return (
                  <div key={`${key}-row-${rIdx}`} className="cl-comp-row" style={rowStyle}>
                    <div className="cl-comp-row-head">
                      <span className="cl-comp-label">{lang === "ru" ? row.label.ru : row.label.en}</span>
                      <span className="cl-comp-vals mono">
                        <span className="cl-comp-before">{row.beforeLabel}</span>
                        <span className="cl-comp-sep" aria-hidden="true">
                          →
                        </span>
                        <span className={`cl-comp-after cl-tone-${row.tone ?? "ok"}`}>{row.afterLabel}</span>
                        <span className={`cl-comp-delta cl-delta-${row.tone ?? "ok"}`}>
                          {lang === "ru" ? row.deltaLabel.ru : row.deltaLabel.en}
                        </span>
                      </span>
                    </div>
                    <div className="cl-comp-bars" aria-hidden="true">
                      <div className="cl-comp-track">
                        <div className="cl-comp-bar cl-comp-bar-before" style={{ width: `${beforeW}%` }} />
                      </div>
                      <div className="cl-comp-track">
                        <div
                          className={`cl-comp-bar cl-comp-bar-after cl-bar-${row.tone ?? "ok"}`}
                          style={{ width: `${afterW}%` }}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function ReleaseVelocityChart({
  selectedEra,
  onSelectDay,
}: {
  selectedEra: ChangelogEraId | "all";
  onSelectDay: (pt: DailyVelocityPoint) => void;
}) {
  const { lang, t } = useLang();
  const [showAllDays, setShowAllDays] = useState(false);
  const canToggleWindow = DAILY_VELOCITY.length > MAX_VELOCITY_BARS;
  const visiblePoints = useMemo(
    () =>
      !showAllDays && canToggleWindow
        ? DAILY_VELOCITY.slice(-MAX_VELOCITY_BARS)
        : DAILY_VELOCITY,
    [showAllDays, canToggleWindow],
  );
  const [hoveredDate, setHoveredDate] = useState<string>(
    DAILY_VELOCITY[DAILY_VELOCITY.length - 1]?.date ?? "",
  );
  const maxTotal = useMemo(
    () => Math.max(...visiblePoints.map((d) => d.prs + d.devWaves), 1),
    [visiblePoints],
  );

  const activePoint =
    visiblePoints.find((p) => p.date === hoveredDate) ??
    visiblePoints[visiblePoints.length - 1];
  const dayCount = visiblePoints.length;
  const firstPoint = visiblePoints[0];
  const lastPoint = visiblePoints[visiblePoints.length - 1];
  const svgW = Math.max(540, dayCount * 28);
  const svgH = 88;
  const padX = 12;
  const padTop = 10;
  const padBottom = 20;
  const chartH = svgH - padTop - padBottom;
  const slotW = (svgW - padX * 2) / Math.max(1, dayCount);
  const barW = Math.min(28, Math.max(10, slotW - 8));

  return (
    <div className="cl-velocity-card" data-testid="changelog-velocity-chart">
      <div className="cl-velocity-header">
        <span className="cl-eyebrow">
          {t(
            `${dayCount}-DAY BUILD VELOCITY`,
            `ТЕМП РАЗРАБОТКИ ЗА ${dayCount} ${ruPlural(dayCount, "ДЕНЬ", "ДНЯ", "ДНЕЙ")}`,
          )}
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
          {canToggleWindow && (
            <button
              type="button"
              className="cl-rail-clear mono"
              onClick={() => setShowAllDays((prev) => !prev)}
            >
              {showAllDays
                ? t(`Last ${MAX_VELOCITY_BARS}d`, `Посл. ${MAX_VELOCITY_BARS}д`)
                : t(`All ${DAILY_VELOCITY.length}d`, `Все ${DAILY_VELOCITY.length}д`)}
            </button>
          )}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${svgW} ${svgH}`}
        className="cl-velocity-svg"
        role="img"
        aria-label={t(
          `Daily release velocity from ${firstPoint?.shortLabel ?? ""} to ${lastPoint?.shortLabel ?? ""}`,
          `График релизов по дням с ${firstPoint ? formatReleaseDate(firstPoint.date, "ru") : ""} по ${lastPoint ? formatReleaseDate(lastPoint.date, "ru") : ""}`,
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

        {visiblePoints.map((pt, idx) => {
          const total = pt.prs + pt.devWaves;
          const totalH = Math.max(4, (total / maxTotal) * chartH);
          const prH = total > 0 ? (pt.prs / total) * totalH : 0;
          const devH = totalH - prH;
          const x = padX + idx * slotW + (slotW - barW) / 2;
          const prY = padTop + chartH - prH;
          const devY = prY - devH;
          const isHovered = pt.date === activePoint?.date;
          const isEraMatch = selectedEra === "all" || pt.era === selectedEra;
          const isLatest = pt.date === DAILY_VELOCITY[DAILY_VELOCITY.length - 1]?.date;

          return (
            <g
              key={pt.date}
              className="cl-vel-bar-group"
              tabIndex={0}
              role="button"
              aria-label={`${pt.shortLabel}: ${pt.prs} PRs, ${pt.devWaves} dev waves — ${lang === "ru" ? pt.note.ru : pt.note.en}`}
              onMouseEnter={() => setHoveredDate(pt.date)}
              onFocus={() => setHoveredDate(pt.date)}
              onClick={() => {
                setHoveredDate(pt.date);
                onSelectDay(pt);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  setHoveredDate(pt.date);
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

      {activePoint && (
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
      )}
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
    const map = {} as Record<ChangelogEraId, { milestones: number; prs: number }>;
    for (const era of CHANGELOG_ERAS) {
      map[era.id] = { milestones: 0, prs: 0 };
    }
    for (const entry of CHANGELOG_ENTRIES) {
      const bucket = map[entry.era];
      if (!bucket) continue;
      bucket.milestones += 1;
      bucket.prs += entry.prs.length + (entry.commits?.length ?? 0);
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
                {fmtInt(TOTAL_TRACKED_PRS)} {t("Merged PRs", "Слитых PR")} · {CHANGELOG_ERAS.length}{" "}
                {t("Eras", ruPlural(CHANGELOG_ERAS.length, "Эпоха", "Эпохи", "Эпох"))}
              </span>
            </div>

            <h2 className="cl-hero-title">
              {t("What's New in Hyperliquid Quant DeFi", "Что нового в Hyperliquid Quant DeFi")}
            </h2>
            <p className="cl-hero-lead">
              {t(
                "Daily progress summary written in plain business language with visual highlights — tracking profitability, risk protection, speed, and usability across 14 live strategies and 17 exchanges.",
                "Ежедневная хронология развития платформы простым и понятным языком с наглядной визуализацией: рост доходности, защита капитала, скорость работы и удобство отчётности по 14 стратегиям и 17 биржам.",
              )}
            </p>

            <div className="cl-hero-stats">
              <div className="cl-stat-box">
                <span className="cl-stat-value mono">{fmtInt(CHANGELOG_HERO_METRICS.activeSleeves)}</span>
                <span className="cl-stat-label">{t("Active Sleeves", "Стратегий")}</span>
              </div>
              <div className="cl-stat-box">
                <span className="cl-stat-value mono">{fmtInt(CHANGELOG_HERO_METRICS.venues)}</span>
                <span className="cl-stat-label">{t("CEX & DEX Venues", "Бирж в радаре")}</span>
              </div>
              <div className="cl-stat-box">
                <span className="cl-stat-value mono">{fmtInt(CHANGELOG_HERO_METRICS.invariants)}</span>
                <span className="cl-stat-label">{t("Quant Invariants", "Инвариантов Doctor")}</span>
              </div>
              <div className="cl-stat-box">
                <span className="cl-stat-value mono">{fmtInt(CHANGELOG_HERO_METRICS.automatedTests)}</span>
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

                        {entry.visuals && entry.visuals.length > 0 && (
                          <EntryVisualDeck entryId={entry.id} visuals={entry.visuals} />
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
