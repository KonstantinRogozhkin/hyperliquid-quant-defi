import { useMemo, useState } from "react";
import { fmtPct, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { STRATEGY_GUIDE_GROUPS, type StrategyGuideGroup } from "../strategyGuides";
import type { AnalyticsPayload, OverviewPayload } from "../types";
import { MiniSpark } from "./HomeVisuals";
import { buildCatalogRows, type CatalogStrategyItem } from "./StrategyCatalogTable";
import type { ModalTab } from "./StrategyDetailModal";

export type RiskLevel = "low" | "medium" | "high";

const DAY_MS = 86_400_000;
const HIGH_YIELD_APR = 20;
const NEAR_FULL_CAPACITY = 85;

/**
 * Plain risk tier from the strategy's realized max net drawdown (%), falling back to its family when the
 * history is too short to have one. Sandbox strategies run on paper with 0% capital and get no tier.
 */
export function strategyRisk(item: CatalogStrategyItem): RiskLevel | null {
  if (item.isExperimental) return null;
  const dd = item.maxDdPct === null ? null : Math.abs(item.maxDdPct);
  if (dd !== null) return dd < 2 ? "low" : dd < 6 ? "medium" : "high";
  return item.group === "reserve" || item.group === "master" ? "low" : "medium";
}

/** Last 30 days of the strategy's NAV curve (dated when available) and its % change over that window. */
export function trailing30d(item: CatalogStrategyItem): { values: number[]; changePct: number | null } {
  const curve = item.curve;
  let values = item.sparkPoints;
  if (curve && curve.dates.length === curve.net_shares.length && curve.dates.length >= 2) {
    const end = Date.parse(`${curve.dates[curve.dates.length - 1]}T00:00:00Z`);
    const dated = curve.dates
      .map((d, i) => ({ ts: Date.parse(`${d}T00:00:00Z`), v: curve.net_shares[i] }))
      .filter((p) => Number.isFinite(p.ts) && p.ts >= end - 30 * DAY_MS && typeof p.v === "number" && p.v > 0);
    if (dated.length >= 2) values = dated.map((p) => p.v);
  } else {
    values = values.slice(-30);
  }
  const first = values[0];
  const last = values[values.length - 1];
  return { values, changePct: values.length >= 2 && first > 0 ? (last / first - 1) * 100 : null };
}

function RiskBadge({ level }: { level: RiskLevel | null }) {
  const { t } = useLang();
  if (!level) return <span className="sc2-risk is-sandbox">{t("Paper only", "Только на бумаге")}</span>;
  const label =
    level === "low" ? t("Low risk", "Низкий риск") : level === "medium" ? t("Medium risk", "Средний риск") : t("High risk", "Высокий риск");
  return (
    <span
      className={`sc2-risk is-${level}`}
      title={t("Based on the strategy's maximum net drawdown so far", "По максимальной просадке стратегии за всё время")}
    >
      {label}
    </span>
  );
}

function Trend30({ item }: { item: CatalogStrategyItem }) {
  const { t } = useLang();
  const { values, changePct } = trailing30d(item);
  if (values.length < 3) return <span className="muted">—</span>;
  return (
    <span className="sc2-trend">
      <MiniSpark values={values} label={t("NAV, last 30 days", "Капитал за 30 дней")} />
      {changePct !== null && <span className={`sc2-trend-chip ${signCls(changePct)}`}>{fmtPct(changePct, 2)}</span>}
    </span>
  );
}

function aprLabel(item: CatalogStrategyItem, suffix: string): string {
  return item.currentAprPct === null ? "—" : `${fmtPct(item.currentAprPct, 2, false)}${suffix}`;
}

function shortTagline(item: CatalogStrategyItem, lang: "en" | "ru"): string {
  const text = item.guide ? (lang === "ru" ? item.guide.tagline.ru : item.guide.tagline.en) : "";
  const first = text.split(/(?<=[.!?])\s/)[0] ?? "";
  return first.replace(/[.!?]$/, "");
}

const GROUP_INFO: Record<StrategyGuideGroup, { en: string; ru: string }> = {
  master: {
    en: "Automatically allocates capital across strategies and reserves for diversified management",
    ru: "Автоматически распределяет капитал между стратегиями и резервами для диверсифицированного управления",
  },
  carry: {
    en: "Earn from funding-rate gaps between venues and markets while keeping the position hedged",
    ru: "Зарабатывают на разнице ставок фандинга между биржами и рынками, держа позицию захеджированной",
  },
  alpha: {
    en: "Market-neutral models that profit from relative moves between coins, not from market direction",
    ru: "Рыночно-нейтральные модели: доход от относительных движений монет, а не от направления рынка",
  },
  hedge: {
    en: "Fixed rates and a trend hedge that protect the fund in sharp market drops",
    ru: "Фиксированные ставки и трендовая защита на случай резких падений рынка",
  },
  reserve: {
    en: "Low-risk passive reserves: lending and vaults that keep capital liquid",
    ru: "Пассивные резервы с низким риском: кредитование и хранилища, капитал остаётся ликвидным",
  },
  sandbox: {
    en: "Experimental strategies trade on paper with 0% of fund capital until they prove their returns",
    ru: "Экспериментальные стратегии торгуют на бумаге с 0% капитала фонда, пока не докажут доходность",
  },
};

type Props = {
  data: OverviewPayload | null;
  analytics: AnalyticsPayload | null;
  proMode: boolean;
  onOpenModal: (id: string, tab: ModalTab) => void;
  onOpenGuide: () => void;
  onNavigateFund?: () => void;
  /** Open the full strategy page; falls back to the detail modal when absent. */
  onOpenStrategy?: (id: string) => void;
};

function useCatalog(data: OverviewPayload | null, analytics: AnalyticsPayload | null) {
  return useMemo(() => buildCatalogRows(data, analytics), [data, analytics]);
}

function matchesQuery(item: CatalogStrategyItem, q: string): boolean {
  if (!q) return true;
  const hay = `${item.nameEn} ${item.nameRu} ${item.id}`.toLowerCase();
  return hay.includes(q.toLowerCase());
}

export function StrategyShowcase(props: Props) {
  return props.proMode ? <ProShowcase {...props} /> : <SimpleShowcase {...props} />;
}

function SearchBox({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const { t } = useLang();
  return (
    <input
      type="search"
      className="sc2-search"
      value={value}
      onChange={(e) => onChange(e.target.value)}
      aria-label={t("Search strategies", "Поиск стратегий")}
      placeholder={t("Search strategies…", "Поиск стратегий…")}
    />
  );
}

function DetailButton({ item, onOpenModal, onOpenGuide, onOpenStrategy }: { item: CatalogStrategyItem } & Pick<Props, "onOpenModal" | "onOpenGuide" | "onOpenStrategy">) {
  const { t, lang } = useLang();
  const name = lang === "ru" ? item.nameRu : item.nameEn;
  return (
    <button
      type="button"
      className="sc2-btn"
      aria-label={`${t("Details", "Подробнее")}: ${name}`}
      onClick={() =>
        item.hasDetailModal
          ? onOpenStrategy
            ? onOpenStrategy(item.detailId)
            : onOpenModal(item.detailId, "about")
          : onOpenGuide()
      }
    >
      {t("Details", "Подробнее")}
    </button>
  );
}

type SimpleFilter = "all" | "portfolio" | "low" | "medium" | "yield";

function SimpleShowcase({ data, analytics, onOpenModal, onOpenGuide, onNavigateFund, onOpenStrategy }: Props) {
  const { t, lang } = useLang();
  const items = useCatalog(data, analytics);
  const [filter, setFilter] = useState<SimpleFilter>("all");
  const [query, setQuery] = useState("");
  const master = items.find((i) => i.isMaster && !i.isExperimental) ?? null;
  const core = items.filter((i) => !i.isMaster && !i.isExperimental);
  const sandbox = items.filter((i) => i.isExperimental);
  const activeSleeves = items.filter((i) => !i.isMaster && (i.actualWeightPct ?? 0) >= 0.5).length;

  const rows = core.filter((item) => {
    if (!matchesQuery(item, query)) return false;
    const risk = strategyRisk(item);
    if (filter === "low") return risk === "low";
    if (filter === "medium") return risk === "medium";
    if (filter === "yield") return (item.currentAprPct ?? -Infinity) >= HIGH_YIELD_APR;
    return filter !== "portfolio";
  });
  const showMaster = master && (filter === "all" || filter === "portfolio" || (filter === "low" && strategyRisk(master) === "low")) && matchesQuery(master, query);

  const chips: Array<[SimpleFilter, string]> = [
    ["all", t("All", "Все")],
    ["portfolio", t("Ready-made portfolios", "Готовые портфели")],
    ["low", t("Low risk", "Низкий риск")],
    ["medium", t("Balanced", "Сбалансированные")],
    ["yield", t("High yield", "Высокий доход")],
  ];
  const yearly = t(" a year", " годовых");

  return (
    <div className="sc2" data-testid="strategy-showcase">
      <div className="sc2-toolbar">
        <div className="sc2-chips" role="group" aria-label={t("Strategy filter", "Фильтр стратегий")}>
          {chips.map(([id, label]) => (
            <button key={id} type="button" aria-pressed={filter === id} onClick={() => setFilter(id)}>
              {label}
            </button>
          ))}
        </div>
        <SearchBox value={query} onChange={setQuery} />
      </div>

      {showMaster && master && (
        <section aria-labelledby="sc2-featured">
          <h3 className="sc2-h" id="sc2-featured">{t("Recommended portfolio", "Рекомендуемый портфель")}</h3>
          <div className="sc2-featured" data-testid="showcase-featured">
            <div className="sc2-featured-head">
              <h4>{t("Autopilot fund", "Автопилот-фонд")}</h4>
              <span className="sc2-tag">{t("Recommended", "Рекомендуем")}</span>
            </div>
            <p className="sc2-sub">
              {t("Automatically spreads capital across the best-performing strategies", "Автоматическое распределение средств между лучшими стратегиями")}
            </p>
            <div className="sc2-featured-grid">
              <div>
                <b className="sc2-apr">{aprLabel(master, yearly)}</b>
                <span>{t("Return", "Доходность")}</span>
              </div>
              <div>
                <RiskBadge level={strategyRisk(master)} />
                <span>{t("Risk", "Риск")}</span>
              </div>
              <div>
                <Trend30 item={master} />
                <span>{t("30-day trend", "Динамика за 30д")}</span>
              </div>
              <div>
                <b>{fmtUsd(master.equityUsd)}</b>
                <span>{t("Fund capital (demo)", "Капитал фонда (демо)")}</span>
              </div>
              <div>
                <b>{activeSleeves}</b>
                <span>{t("Strategies at work", "Стратегий в работе")}</span>
              </div>
              <div className="sc2-featured-actions">
                {onNavigateFund && (
                  <button type="button" className="sc2-btn is-primary" onClick={onNavigateFund}>
                    {t("Open fund", "Открыть фонд")}
                  </button>
                )}
                <DetailButton item={master} onOpenModal={onOpenModal} onOpenGuide={onOpenGuide} onOpenStrategy={onOpenStrategy} />
              </div>
            </div>
          </div>
        </section>
      )}

      <section aria-labelledby="sc2-list">
        <h3 className="sc2-h" id="sc2-list">{t("Investment strategies", "Инвестиционные стратегии")}</h3>
        {filter !== "portfolio" && (
          <div className="sc2-table sc2-simple" role="table" aria-label={t("Investment strategies", "Инвестиционные стратегии")}>
            <div className="sc2-row sc2-head" role="row">
              <span role="columnheader">{t("Strategy", "Стратегия")}</span>
              <span role="columnheader">{t("Return", "Доходность")}</span>
              <span role="columnheader">{t("Risk", "Риск")}</span>
              <span role="columnheader">{t("30-day trend", "Динамика за 30д")}</span>
              <span role="columnheader">{t("Share of fund", "Доля в фонде")}</span>
              <span role="columnheader">{t("Action", "Действие")}</span>
            </div>
            {rows.map((item) => (
              <div className="sc2-row" role="row" key={item.id} data-testid={`showcase-row-${item.id}`}>
                <span role="cell" className="sc2-name">
                  <b>{lang === "ru" ? item.nameRu : item.nameEn}</b>
                  <small>{shortTagline(item, lang)}</small>
                </span>
                <span role="cell" data-label={t("Return", "Доходность")} className={`sc2-apr ${signCls(item.currentAprPct, 1)}`}>{aprLabel(item, yearly)}</span>
                <span role="cell" data-label={t("Risk", "Риск")}><RiskBadge level={strategyRisk(item)} /></span>
                <span role="cell" data-label={t("30-day trend", "Динамика за 30д")}><Trend30 item={item} /></span>
                <span role="cell" data-label={t("Share of fund", "Доля в фонде")}>
                  {(item.actualWeightPct ?? 0) >= 0.5 ? fx(item.actualWeightPct, 0, "%") : t("Not allocated", "Не в фонде")}
                </span>
                <span role="cell" className="sc2-action"><DetailButton item={item} onOpenModal={onOpenModal} onOpenGuide={onOpenGuide} onOpenStrategy={onOpenStrategy} /></span>
              </div>
            ))}
            {rows.length === 0 && <div className="sc2-empty">{t("No strategies match the filter", "Нет стратегий под этот фильтр")}</div>}
          </div>
        )}
      </section>

      {sandbox.length > 0 && filter === "all" && (
        <section className="sc2-sandbox" data-testid="showcase-experiments-section">
          <h3 className="sc2-h">{t("Experimental (0% of capital)", "Экспериментальные (0% капитала)")}</h3>
          <p className="sc2-sub">{lang === "ru" ? GROUP_INFO.sandbox.ru : GROUP_INFO.sandbox.en}</p>
          <div className="sc2-sandbox-list">
            {sandbox.map((item) => (
              <span key={item.id}>{lang === "ru" ? item.nameRu : item.nameEn}</span>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

const PRO_GROUP_ORDER: StrategyGuideGroup[] = ["master", "carry", "alpha", "hedge", "reserve", "sandbox"];

function ProShowcase({ data, analytics, onOpenModal, onOpenGuide, onOpenStrategy }: Props) {
  const { t, lang } = useLang();
  const items = useCatalog(data, analytics);
  const [group, setGroup] = useState<"all" | StrategyGuideGroup>("all");
  const [query, setQuery] = useState("");
  const counts = useMemo(() => {
    const c: Partial<Record<StrategyGuideGroup, number>> = {};
    for (const i of items) c[i.group] = (c[i.group] ?? 0) + 1;
    return c;
  }, [items]);
  const visibleGroups = PRO_GROUP_ORDER.filter((g) => counts[g] && (group === "all" || group === g));
  const label = (g: StrategyGuideGroup) => {
    const meta = STRATEGY_GUIDE_GROUPS.find((x) => x.id === g);
    return meta ? (lang === "ru" ? meta.ru : meta.en) : g;
  };

  return (
    <div className="sc2" data-testid="strategy-showcase">
      <div className="sc2-toolbar">
        <div className="sc2-chips" role="group" aria-label={t("Strategy family", "Семейство стратегий")}>
          <button type="button" aria-pressed={group === "all"} onClick={() => setGroup("all")}>
            {t("All strategies", "Все стратегии")} <small>{items.length}</small>
          </button>
          {PRO_GROUP_ORDER.filter((g) => counts[g]).map((g) => (
            <button key={g} type="button" aria-pressed={group === g} onClick={() => setGroup(g)}>
              {label(g)} <small>{counts[g]}</small>
            </button>
          ))}
        </div>
        <SearchBox value={query} onChange={setQuery} />
      </div>

      {visibleGroups.map((g) => {
        const rows = items.filter((i) => i.group === g && matchesQuery(i, query));
        if (rows.length === 0) return null;
        return (
          <section
            key={g}
            className={`sc2-group${g === "sandbox" ? " is-sandbox" : ""}`}
            data-testid={g === "sandbox" ? "showcase-experiments-section" : `showcase-group-${g}`}
          >
            <div className="sc2-group-head">
              <h3>
                {label(g)}
                <button type="button" className="sc2-link" onClick={onOpenGuide}>
                  {t("Learn more", "Подробнее")} ↗
                </button>
              </h3>
              <p>{lang === "ru" ? GROUP_INFO[g].ru : GROUP_INFO[g].en}</p>
            </div>
            <div className="sc2-table sc2-pro" role="table" aria-label={label(g)}>
              <div className="sc2-row sc2-head" role="row">
                <span role="columnheader">{t("Strategy", "Стратегия")}</span>
                <span role="columnheader">{t("Autopilot weight", "Вес в Автопилоте")}</span>
                <span role="columnheader">{t("Net APR", "Доходность APR")}</span>
                <span role="columnheader">{t("Performance (30d)", "Динамика (30д)")}</span>
                <span role="columnheader">{t("Capital / capacity", "Капитал / загрузка")}</span>
                <span role="columnheader">{t("Max drawdown", "Макс. просадка")}</span>
                <span role="columnheader">{t("Positions", "Позиции")}</span>
                <span role="columnheader">{t("Action", "Действие")}</span>
              </div>
              {rows.map((item) => {
                const cap = item.capacityUtilPct;
                const capital = item.equityUsd ?? item.allocationUsd;
                return (
                  <div className="sc2-row" role="row" key={item.id} data-testid={`showcase-row-${item.id}`}>
                    <span role="cell" className="sc2-name">
                      <b>{lang === "ru" ? item.nameRu : item.nameEn}</b>
                      <small>{label(item.group)}</small>
                    </span>
                    <span role="cell" className="mono" data-label={t("Autopilot weight", "Вес в Автопилоте")}>
                      {item.isMaster
                        ? t("Whole fund", "Весь фонд")
                        : item.isExperimental
                          ? "0%"
                          : (item.actualWeightPct ?? 0) >= 0.01
                            ? fx(item.actualWeightPct, 1, "%")
                            : "—"}
                    </span>
                    <span role="cell" data-label={t("Net APR", "Доходность APR")} className={`sc2-apr ${signCls(item.currentAprPct, 1)}`}>{aprLabel(item, "")}</span>
                    <span role="cell" data-label={t("Performance (30d)", "Динамика (30д)")}><Trend30 item={item} /></span>
                    <span role="cell" className="sc2-cap" data-label={t("Capital / capacity", "Капитал / загрузка")}>
                      <b className="mono">{fmtUsd(capital)}</b>
                      {cap !== null && (
                        <span className="sc2-cap-bar" title={t("Capacity used", "Загрузка ёмкости")}>
                          <span style={{ width: `${Math.min(100, Math.max(2, cap))}%` }} className={cap >= NEAR_FULL_CAPACITY ? "is-full" : ""} />
                        </span>
                      )}
                      {cap !== null && (
                        <small className={cap >= NEAR_FULL_CAPACITY ? "warn" : ""}>
                          {cap >= NEAR_FULL_CAPACITY ? t("Nearly full", "Почти заполнен") : `${fx(cap, 0, "%")} ${t("used", "загрузка")}`}
                        </small>
                      )}
                    </span>
                    <span role="cell" className="mono" data-label={t("Max drawdown", "Макс. просадка")}>{item.maxDdPct === null ? "—" : fmtPct(-Math.abs(item.maxDdPct), 1)}</span>
                    <span role="cell" className="mono" data-label={t("Positions", "Позиции")}>{num(item.openPositionsCount) ?? "—"}</span>
                    <span role="cell" className="sc2-action"><DetailButton item={item} onOpenModal={onOpenModal} onOpenGuide={onOpenGuide} onOpenStrategy={onOpenStrategy} /></span>
                  </div>
                );
              })}
            </div>
          </section>
        );
      })}
    </div>
  );
}
