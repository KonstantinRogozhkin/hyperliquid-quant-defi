import { useMemo, useState } from "react";
import { fmtPct, fmtUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import {
  STRATEGY_GUIDE_GROUPS,
  STRATEGY_GUIDES,
  type StrategyGuide,
  type StrategyGuideGroup,
} from "../strategyGuides";
import type { AnalyticsPayload, LeaderboardRow, OverviewPayload } from "../types";

const GROUP_BADGE_CLASS: Record<StrategyGuideGroup, string> = {
  master: "badge-cyan",
  carry: "badge-ok",
  alpha: "badge-cyan",
  hedge: "badge-ok",
  reserve: "",
  sandbox: "badge-warn",
};

function groupLabel(group: StrategyGuideGroup, lang: "en" | "ru"): string {
  const found = STRATEGY_GUIDE_GROUPS.find((g) => g.id === group);
  return found ? (lang === "ru" ? found.ru : found.en) : group;
}

/**
 * Reusable plain-language breakdown of one strategy.
 * Rendered both in the Strategies -> "Strategy Guide" section and inside StrategyDetailModal -> "How it works".
 */
export function StrategyGuideBody({ guide }: { guide: StrategyGuide }) {
  const { lang, t } = useLang();
  const earns = lang === "ru" ? guide.howItEarns.ru : guide.howItEarns.en;

  return (
    <div className="sg-body">
      <div className="sg-neutrality">
        <span className="sg-neutrality-dot" aria-hidden="true" />
        <span>{lang === "ru" ? guide.neutrality.ru : guide.neutrality.en}</span>
      </div>

      <div className="sg-block">
        <div className="sg-block-title">{t("How it works (in plain words)", "Как работает простыми словами")}</div>
        <p className="sg-text">{lang === "ru" ? guide.howItWorks.ru : guide.howItWorks.en}</p>
      </div>

      <div className="sg-block">
        <div className="sg-block-title">{t("Where the profit comes from", "На чём зарабатывает")}</div>
        <ul className="sg-bullets">
          {earns.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </div>

      <div className="sg-example">
        <div className="sg-block-title">{t("Simple trade example", "Простой пример")}</div>
        <p className="sg-text">{lang === "ru" ? guide.example.ru : guide.example.en}</p>
      </div>

      <div className="sg-two-col">
        <div className="sg-subbox">
          <div className="sg-block-title">{t("When it shines", "Когда работает лучше всего")}</div>
          <p className="sg-text">{lang === "ru" ? guide.whenItShines.ru : guide.whenItShines.en}</p>
        </div>
        <div className="sg-subbox sg-subbox-risk">
          <div className="sg-block-title">{t("Main risks & safeguards", "Главные риски и защита")}</div>
          <p className="sg-text">{lang === "ru" ? guide.risksAndGuards.ru : guide.risksAndGuards.en}</p>
        </div>
      </div>
    </div>
  );
}

interface LiveGuideStats {
  targetWeightPct: number | null;
  actualWeightPct: number | null;
  equityUsd: number | null;
  netReturnPct: number | null;
  openPositions: number | null;
}

function resolveLiveStats(
  guide: StrategyGuide,
  data: OverviewPayload | null,
  leaderboardById: ReadonlyMap<string, LeaderboardRow>,
): LiveGuideStats {
  const keys = [guide.id, ...(guide.aliases ?? [])];
  const sleeve = data?.autopilot?.sleeves?.find((sl) => keys.includes(sl.name));
  const pb = data?.payback?.strategies?.find((s) => keys.includes(s.strategy_id));
  const lb = keys.map((k) => leaderboardById.get(k)).find(Boolean);

  return {
    targetWeightPct: sleeve ? sleeve.target_weight_pct : null,
    actualWeightPct: sleeve ? sleeve.actual_weight_pct : null,
    equityUsd: pb?.current_equity_usd ?? lb?.equity_usd ?? null,
    netReturnPct: lb?.net_returns?.all_time ?? pb?.net_delta_pct ?? null,
    openPositions: pb ? pb.open_positions_count : null,
  };
}

/**
 * Full "Strategy Guide" section inside StrategiesWorkspace.
 * Lets users filter by category or search and read plain-language explanations for every engine.
 */
export function StrategyGuideSection({
  data,
  analytics,
  onOpenDetail,
}: {
  data: OverviewPayload | null;
  analytics: AnalyticsPayload | null;
  onOpenDetail: (strategyId: string) => void;
}) {
  const { lang, t } = useLang();
  const [groupFilter, setGroupFilter] = useState<"all" | StrategyGuideGroup>("all");
  const [query, setQuery] = useState<string>("");

  const leaderboardById = useMemo(() => {
    const m = new Map<string, LeaderboardRow>();
    for (const row of analytics?.leaderboard ?? []) {
      if (!row.is_benchmark) m.set(row.id, row);
    }
    return m;
  }, [analytics]);

  const countsByGroup = useMemo(() => {
    const counts: Record<string, number> = { all: STRATEGY_GUIDES.length };
    for (const g of STRATEGY_GUIDES) {
      counts[g.group] = (counts[g.group] ?? 0) + 1;
    }
    return counts;
  }, []);

  const filteredGuides = useMemo(() => {
    const q = query.trim().toLowerCase();
    return STRATEGY_GUIDES.filter((guide) => {
      if (groupFilter !== "all" && guide.group !== groupFilter) return false;
      if (!q) return true;
      const haystack = [
        guide.id,
        ...(guide.aliases ?? []),
        guide.title.ru,
        guide.title.en,
        guide.tagline.ru,
        guide.tagline.en,
        guide.howItWorks.ru,
        guide.howItWorks.en,
        ...guide.howItEarns.ru,
        ...guide.howItEarns.en,
        guide.example.ru,
        guide.example.en,
      ]
        .join(" ")
        .toLowerCase();
      return haystack.includes(q);
    });
  }, [groupFilter, query]);

  return (
    <div className="stack" data-testid="strategy-guide-section">
      <section className="card sg-intro">
        <div className="sg-intro-head">
          <div>
            <h2 className="section-title" style={{ fontSize: 17 }}>
              {t("Plain-Language Strategy Guide", "Описание стратегий простыми словами")}
            </h2>
            <p className="sg-intro-sub">
              {t(
                "How every strategy on the desk actually works, where the profit comes from, a concrete trade example, and what protects capital when markets get rough.",
                "Как устроена каждая стратегия на деске, на чём именно она зарабатывает, живой пример сделки и какая защита стоит от просадок — без лишнего квант-жаргона.",
              )}
            </p>
          </div>
          <span className="badge badge-cyan">
            {STRATEGY_GUIDES.length} {t("engines explained", "стратегий и резервов")}
          </span>
        </div>

        <div className="sg-toolbar">
          <div className="segmented" role="group" aria-label={t("Filter strategies by type", "Фильтр стратегий по типу")}>
            {STRATEGY_GUIDE_GROUPS.map((grp) => (
              <button
                key={grp.id}
                type="button"
                className={`btn btn-sm ${groupFilter === grp.id ? "tab-active" : ""}`}
                aria-pressed={groupFilter === grp.id}
                onClick={() => setGroupFilter(grp.id)}
              >
                {lang === "ru" ? grp.ru : grp.en} ({countsByGroup[grp.id] ?? 0})
              </button>
            ))}
          </div>
          <input
            type="search"
            className="input sg-search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t("Search by name, coin, or edge…", "Поиск по названию, монете или механике…")}
            aria-label={t("Search strategies", "Поиск по стратегиям")}
          />
        </div>
      </section>

      {filteredGuides.length === 0 ? (
        <section className="card muted">
          {t("No strategies match your search filter.", "По этому запросу стратегий не найдено.")}
        </section>
      ) : (
        <div className="sg-list">
          {filteredGuides.map((guide) => {
            const stats = resolveLiveStats(guide, data, leaderboardById);
            const targetW = stats.targetWeightPct ?? 0;
            const actualW = stats.actualWeightPct ?? 0;
            const hasWeight = targetW > 0.01 || actualW > 0.01;
            const weightText =
              targetW > 0.01
                ? `${t("Autopilot", "Автопилот")}: ${fx(targetW, 0, "%")}`
                : `${t("Autopilot", "Автопилот")}: ${fx(actualW, 0, "%")} (${t("target 0%", "цель 0%")})`;
            return (
              <article key={guide.id} className="card sg-card" data-testid={`strategy-guide-card-${guide.id}`}>
                <div className="sg-card-head">
                  <div style={{ minWidth: 0 }}>
                    <div className="sg-card-title-row">
                      <h3 className="sg-card-title">
                        {guide.group === "sandbox" ? "🧪 " : ""}
                        {lang === "ru" ? guide.title.ru : guide.title.en}
                      </h3>
                      <span className={`badge ${GROUP_BADGE_CLASS[guide.group]}`.trim()}>
                        {groupLabel(guide.group, lang)}
                      </span>
                      {hasWeight && <span className="badge badge-ok">{weightText}</span>}
                      {guide.group === "sandbox" && !hasWeight && (
                        <span className="badge badge-warn">
                          {t("0% Autopilot · Sandbox", "0% в Автопилоте · Песочница")}
                        </span>
                      )}
                    </div>
                    <p className="sg-tagline">{lang === "ru" ? guide.tagline.ru : guide.tagline.en}</p>
                  </div>

                  <div className="sg-card-head-right">
                    {stats.equityUsd !== null && (
                      <div className="sg-live-pill">
                        <span className="muted">{t("Capital", "Капитал")}</span>
                        <strong className="mono">{fmtUsd(stats.equityUsd, 0)}</strong>
                        {stats.netReturnPct !== null && (
                          <span className={`mono ${signCls(stats.netReturnPct)}`}>{fmtPct(stats.netReturnPct, 2)}</span>
                        )}
                      </div>
                    )}
                    {guide.hasDetailModal && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => onOpenDetail(guide.id)}
                      >
                        {t("Charts & metrics →", "Графики и метрики →")}
                      </button>
                    )}
                  </div>
                </div>

                <StrategyGuideBody guide={guide} />
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
