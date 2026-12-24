import { ArrowLeftIcon } from "@phosphor-icons/react/dist/csr/ArrowLeft";
import { useMemo } from "react";
import { fmtPct, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { strategyRisk, type CatalogStrategyItem } from "../strategyCatalog";
import { STRATEGY_GUIDE_GROUPS, type StrategyGuide } from "../strategyGuides";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import type { MonthlyReturnRow, OverviewPayload } from "../types";
import { GlossarySortTh } from "./SortTh";
import { StrategyGuideBody } from "./StrategyGuidePanel";
import { RiskBadge } from "./StrategyShowcaseParts";

export function MonthlyTable({ rows }: { rows: MonthlyReturnRow[] }) {
  const { t, lang } = useLang();
  const months = Array.from(new Set(rows.flatMap((r) => Object.keys(r.months)))).sort((a, b) => Number(a) - Number(b));
  if (rows.length === 0 || months.length === 0) {
    return <div className="sp-empty">{t("No full months of history yet.", "Полных месяцев истории пока нет.")}</div>;
  }
  const monthName = (m: string) =>
    new Date(Date.UTC(2026, Number(m) - 1, 1)).toLocaleDateString(lang, { month: "short", timeZone: "UTC" }).replace(".", "");
  return (
    <div className="table-wrap">
      <table className="sp-monthly">
        <thead>
          <tr>
            <th>{t("Year", "Год")}</th>
            {months.map((m) => <th key={m} className="num">{monthName(m)}</th>)}
            <th className="num">YTD</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.year}>
              <td>{r.year}</td>
              {months.map((m) => {
                const v = r.months[m];
                return (
                  <td key={m} className={`num mono ${signCls(v)}`}>
                    {v === undefined ? "·" : fmtPct(v, 2)}
                    {v !== undefined && r.partial_first_month === m ? "*" : ""}
                  </td>
                );
              })}
              <td className="num"><span className={`sp-ytd ${signCls(r.ytd)}`}>{fmtPct(r.ytd, 2)}</span></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function StrategyNotFoundPage({
  strategyId,
  onBack,
}: {
  strategyId: string;
  onBack: () => void;
}) {
  const { t } = useLang();
  return (
    <div className="sp" data-testid="strategy-not-found">
      <div className="sp-main">
        <button type="button" className="sp-back" onClick={onBack}>
          <ArrowLeftIcon size={16} aria-hidden="true" /> {t("Strategy catalog", "Каталог стратегий")}
        </button>
        <section className="sp-card" style={{ padding: "32px 24px", textAlign: "center" }}>
          <h2 style={{ margin: "0 0 8px" }}>{t("Strategy not found", "Стратегия не найдена")}</h2>
          <p className="sp-text muted" style={{ maxWidth: 480, margin: "0 auto 18px" }}>
            {t(
              `No strategy or reserve with identifier "${strategyId}" exists in the catalog.`,
              `Стратегия или резерв с идентификатором «${strategyId}» отсутствует в каталоге.`,
            )}
          </p>
          <button
            type="button"
            className="sp-btn is-primary"
            style={{ width: "auto", margin: "0 auto" }}
            onClick={onBack}
          >
            {t("Back to strategy catalog", "Вернуться в каталог стратегий")}
          </button>
        </section>
      </div>
    </div>
  );
}

export function ReserveStrategyPage({
  strategyId,
  item,
  guide,
  data,
  activeSleeves,
  onBack,
  onNavigateFund,
}: {
  strategyId: string;
  item: CatalogStrategyItem | null;
  guide: StrategyGuide;
  data: OverviewPayload | null;
  activeSleeves: number;
  onBack: () => void;
  onNavigateFund?: () => void;
}) {
  const { t, lang } = useLang();
  const name = item ? (lang === "ru" ? item.nameRu : item.nameEn) : lang === "ru" ? guide.title.ru : guide.title.en;
  const groupMeta = STRATEGY_GUIDE_GROUPS.find((g) => g.id === guide.group);
  const apr = item?.displayAprPct ?? null;
  const allocUsd = item?.allocationUsd ?? item?.equityUsd ?? null;
  const weightPct = item?.actualWeightPct ?? null;
  const risk = item ? strategyRisk(item) : "unrated";
  const leveraged = Boolean(item?.hasLeveragedReserve);
  const heldLots =
    strategyId === "hyperevm_yield_stack" && data?.autopilot?.yield_stack_held_lots
      ? Object.entries(data.autopilot.yield_stack_held_lots)
      : [];

  const lotSpec = useMemo<Record<string, ColumnAccessor<(typeof heldLots)[number]>>>(
    () => ({
      instrument: { value: ([k, l]) => l.instrument ?? k, defaultDir: "asc" },
      chain: { value: ([, l]) => l.chain ?? null, defaultDir: "asc" },
      entry: ([, l]) => num(l.entry_apr_pct),
      mark: ([, l]) => num(l.mark_apr_pct),
      borrow: ([, l]) => num(l.borrow_apr_pct),
    }),
    [],
  );
  const lotSort = useColumnSort(heldLots, lotSpec, { lang });

  return (
    <div className="sp" data-testid="strategy-page">
      <div className="sp-main">
        <button type="button" className="sp-back" onClick={onBack}>
          <ArrowLeftIcon size={16} aria-hidden="true" /> {t("Strategy catalog", "Каталог стратегий")}
        </button>

        <section className="sp-hero">
          <div className="sp-hero-head">
            <div className="sp-hero-title">
              <h2>{name}</h2>
              <div className="sp-chips">
                {groupMeta && <span className="sp-chip is-accent">{lang === "ru" ? groupMeta.ru : groupMeta.en}</span>}
                <span className="sp-chip">{t("Passive reserve pool", "Пассивный резервный пул")}</span>
                <RiskBadge level={risk} leveragedReserve={leveraged} />
              </div>
            </div>
            <div className="sp-hero-apy">
              <div>
                <b className={signCls(apr, 1)}>{apr === null ? "—" : `${fmtPct(apr, 2, false)} APR`}</b>
                <span>{t("Current live rate", "Текущая ставка")}</span>
              </div>
            </div>
          </div>
          <p className="sp-tagline">{lang === "ru" ? guide.tagline.ru : guide.tagline.en}</p>

          <div className="sp-kpis">
            <div className="sp-kpi">
              <span>{t("Allocated capital", "Капитал в фонде")}</span>
              <b>{allocUsd === null ? "—" : fmtUsd(allocUsd, 0)}</b>
              <small>{t("Demo fund reserve", "Резерв демофонда")}</small>
            </div>
            <div className="sp-kpi">
              <span>{t("Share of fund", "Доля в фонде")}</span>
              <b>{weightPct === null ? "—" : fx(weightPct, 1, "%")}</b>
              <small>{activeSleeves} {t("active sleeves total", "рукавов в работе")}</small>
            </div>
            <div className="sp-kpi">
              <span>{t("Live rate", "Текущая ставка")}</span>
              <b className={signCls(apr, 1)}>{apr === null ? "—" : fmtPct(apr, 2, false)}</b>
              <small>{t("Annualized, net of borrow", "Годовых, после заимствования")}</small>
            </div>
            <div className="sp-kpi">
              <span>{t("Drawdown tracking", "Просадка (DD)")}</span>
              <b style={{ fontSize: 16 }}>
                <RiskBadge level={risk} leveragedReserve={leveraged} />
              </b>
              <small>{t("No standalone NAV curve", "Нет отдельной кривой NAV")}</small>
            </div>
          </div>
        </section>

        {heldLots.length > 0 && (
          <section className="sp-card">
            <h3 className="sp-card-title">{t("Current held instruments", "Текущие позиции пула")}</h3>
            <p className="sp-card-sub">
              {t(
                "Live Yield Stack positions held inside the Autopilot fund.",
                "Текущие инструменты в составе Yield Stack внутри Автопилот-фонда.",
              )}
            </p>
            <div className="table-wrap" style={{ marginTop: 12 }}>
              <table className="sp-monthly">
                <thead>
                  <tr>
                    <GlossarySortTh label={t("Instrument", "Инструмент")} {...lotSort.thProps("instrument")} />
                    <GlossarySortTh label={t("Chain", "Сеть")} {...lotSort.thProps("chain")} />
                    <GlossarySortTh label={t("Entry APR", "Вход APR")} {...lotSort.thProps("entry", true)} />
                    <GlossarySortTh label={t("Mark APR", "Текущий APR")} {...lotSort.thProps("mark", true)} />
                    <GlossarySortTh label={t("Borrow APR", "Ставка займа")} {...lotSort.thProps("borrow", true)} />
                  </tr>
                </thead>
                <tbody>
                  {lotSort.sorted.map(([key, lot]) => (
                    <tr key={key}>
                      <td>{lot.instrument ?? key}</td>
                      <td className="muted">{lot.chain ?? "—"}</td>
                      <td className="num mono">{num(lot.entry_apr_pct) === null ? "—" : fmtPct(lot.entry_apr_pct, 2, false)}</td>
                      <td className={`num mono ${signCls(lot.mark_apr_pct, 1)}`}>
                        {num(lot.mark_apr_pct) === null ? "—" : fmtPct(lot.mark_apr_pct, 2, false)}
                      </td>
                      <td className="num mono muted">
                        {num(lot.borrow_apr_pct) === null ? "—" : fmtPct(lot.borrow_apr_pct, 2, false)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        <section className="sp-card">
          <StrategyGuideBody guide={guide} />
        </section>
      </div>

      <aside className="sp-side">
        <section className="sp-card">
          <h3 className="sp-card-title">{t("In the Autopilot fund", "В Автопилот-фонде")}</h3>
          {weightPct !== null && weightPct >= 0.01 ? (
            <dl className="sp-facts">
              <div><dt>{t("Weight", "Вес")}</dt><dd>{fx(weightPct, 1, "%")}</dd></div>
              <div><dt>{t("Allocated capital", "Выделенный капитал")}</dt><dd>{fmtUsd(allocUsd, 0)}</dd></div>
              <div><dt>{t("Live rate", "Текущая ставка")}</dt><dd className={signCls(apr, 1)}>{apr === null ? "—" : `${fmtPct(apr, 2, false)} APR`}</dd></div>
            </dl>
          ) : (
            <p className="sp-text muted">
              {t("Not allocated in the fund right now.", "Сейчас не получает капитал фонда.")}
            </p>
          )}
          {onNavigateFund && (
            <button type="button" className="sp-btn is-primary" onClick={onNavigateFund}>
              {t("Open fund", "Открыть фонд")}
            </button>
          )}
        </section>
      </aside>
    </div>
  );
}
