import { useEffect, useMemo, useRef, useState } from "react";
import { dealCategory, dealKey, isExpDeal, isFundRow, matchesSleeveDeal, modalDeal } from "../fundDeals";
import type { DealCategory, DealRow, FundDeals } from "../fundDeals";
import { fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { sleeveDisplayName } from "../strategyGuides";
import type { OverviewPayload } from "../types";
import { LegChip, parseLegs, PositionSpreadModal } from "./PositionSpreadModal";
import { StablecoinPriceBadge } from "./ReserveNotices";
import { GlossarySortTh } from "./SortTh";
import { SectionTitle, Tip } from "./Tooltip";
import { useColumnSort, type ColumnAccessor } from "../tableSort";

type DealSortKey = "default" | "notional_desc" | "carry_desc" | "apr_desc" | "pnl_desc" | "pnl_asc" | "payback_desc";

const SORT_FIELD: Record<Exclude<DealSortKey, "default">, (d: DealRow) => unknown> = {
  notional_desc: (d) => d.notional_usd,
  carry_desc: (d) => d.carry_per_day_usd,
  apr_desc: (d) => d.live_apr_pct,
  pnl_desc: (d) => d.net_pnl_usd,
  pnl_asc: (d) => d.net_pnl_usd,
  payback_desc: (d) => d.payback_pct,
};

/** Rows without a figure go last in either direction. */
function sortDeals(rows: DealRow[], sort: DealSortKey): DealRow[] {
  if (sort === "default") return rows;
  const value = SORT_FIELD[sort];
  const dir = sort === "pnl_asc" ? 1 : -1;
  return [...rows].sort((a, b) => dir * ((num(value(a)) ?? dir * Infinity) - (num(value(b)) ?? dir * Infinity)) || 0);
}

function DealStructure({ deal }: { deal: DealRow }) {
  const legs = parseLegs(deal.direction);
  if (legs) {
    return (
      <span className="deal-legs">
        {legs.map((l) => (
          <LegChip key={`${l.side}-${l.label}`} side={l.side} label={l.label} />
        ))}
      </span>
    );
  }
  if (isFundRow(deal) && deal.side) {
    return (
      <span className="deal-legs">
        <LegChip side={deal.side} label={deal.direction.replace(/^(long|short)\s+/i, "")} />
      </span>
    );
  }
  return <span className="mono muted">{deal.direction}</span>;
}

function DealStatusBadge({ deal }: { deal: DealRow }) {
  const { lang } = useLang();
  const label = lang === "ru" ? deal.status_ru : deal.status_en;
  const payback = num(deal.payback_pct);
  if (isFundRow(deal) && deal.asset_px) return <StablecoinPriceBadge price={deal.asset_px} />;
  // Basket and CTA legs have no fee payback: the badge only names their state.
  if (payback === null) return <span className="badge">{label}</span>;
  return (
    <span className={`badge ${payback >= 100 ? "badge-ok" : payback >= 40 ? "badge-cyan" : "badge-warn"}`}>
      {label} ({fx(payback, 0, "%")})
    </span>
  );
}

function DealsTotalRow({ rows, simpleFund }: { rows: DealRow[]; simpleFund: boolean }) {
  const { t } = useLang();
  const sum = (pick: (d: DealRow) => unknown) => rows.reduce((acc, d) => acc + (num(pick(d)) ?? 0), 0);
  const carryDay = sum((d) => d.carry_per_day_usd);
  const deals = rows.filter((d) => dealCategory(d) !== "reserve");
  const reserveRows = rows.filter((d) => dealCategory(d) === "reserve");
  // A deal without a figure is not a zero: the total says how many it leaves out.
  const missing = (pick: (d: DealRow) => unknown) => deals.filter((d) => num(pick(d)) === null).length;
  const note = (n: number) => n > 0 && <div className="section-sub">{t(`no data: ${n}`, `нет данных: ${n}`)}</div>;
  const noCarry = missing((d) => d.carry_per_day_usd);
  const noPnl = missing((d) => d.net_pnl_usd);
  // A reserve only earns interest, so the total without it is still shown, but it says so.
  const noReservePnl = reserveRows.filter((d) => num(d.net_pnl_usd) === null).length;
  // The P&L of the known part can have the other sign, so a part of it is not shown as the total.
  const netPnl = noPnl > 0 || rows.every((d) => num(d.net_pnl_usd) === null) ? null : sum((d) => d.net_pnl_usd);
  return (
    <tfoot>
      <tr className="deals-total-row" data-testid="deals-total-row">
        <td colSpan={simpleFund ? 1 : 3}>
          <strong>
            {reserveRows.length > 0
              ? t(`Total (deals: ${deals.length}, reserves: ${reserveRows.length})`, `Итого (сделок: ${deals.length}, резервов: ${reserveRows.length})`)
              : t(`Total (deals: ${deals.length})`, `Итого (сделок: ${deals.length})`)}
          </strong>
        </td>
        {simpleFund && <td className="fund-total-spacer" />}
        <td className="num">
          <strong>{fmtUsd(sum((d) => d.notional_usd), 0)}</strong>
        </td>
        <td className={`num ${signCls(carryDay)}`}>
          <strong>{fmtSignedUsd(carryDay)}</strong>
          {note(noCarry)}
        </td>
        <td className="num muted">—</td>
        <td className={`num ${signCls(netPnl)}`}>
          <strong>{fmtSignedUsd(netPnl)}</strong>
          {note(noPnl)}
          {netPnl !== null && noReservePnl > 0 && (
            <div className="section-sub">{t(`without reserves: ${noReservePnl}`, `без резервов: ${noReservePnl}`)}</div>
          )}
        </td>
        <td colSpan={simpleFund ? 1 : 2} />
      </tr>
    </tfoot>
  );
}

function ExperimentalDeals({ rows }: { rows: DealRow[] }) {
  const { lang, t } = useLang();
  const [open, setOpen] = useState(false);
  const expSpec = useMemo<Record<string, ColumnAccessor<DealRow>>>(
    () => ({
      asset: { value: (d) => d.symbol, defaultDir: "asc" },
      sleeve: { value: (d) => (lang === "ru" ? d.strategy_label_ru : d.strategy_label_en), defaultDir: "asc" },
      direction: { value: (d) => d.direction, defaultDir: "asc" },
      notional: (d) => num(d.notional_usd),
      pnl: (d) => num(d.net_pnl_usd),
    }),
    [lang],
  );
  const expSort = useColumnSort(rows, expSpec, { lang });
  if (rows.length === 0) return null;
  return (
    <div
      data-testid="portfolio-experiments-card"
      style={{ marginTop: 14, paddingTop: 12, borderTop: "1px dashed var(--border)" }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <span className="section-sub">
          🧪{" "}
          {t(
            `Experiments & R&D Sandbox: ${rows.length} isolated legs (0% Autopilot weight)`,
            `Эксперименты и Песочница: ${rows.length} изолированных позиций (0% вес в Автопилоте)`,
          )}
        </span>
        <button type="button" className="btn btn-sm" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
          {open
            ? t("Hide experimental positions", "Скрыть экспериментальные позиции")
            : t(`Show experimental positions (${rows.length})`, `Показать экспериментальные позиции (${rows.length})`)}
        </button>
      </div>
      {open && (
        <div className="table-wrap" style={{ marginTop: 10 }}>
          <table>
            <thead>
              <tr>
                <GlossarySortTh label={t("Asset", "Актив")} {...expSort.thProps("asset")} />
                <GlossarySortTh label={t("Sandbox Sleeve", "Рукав песочницы")} {...expSort.thProps("sleeve")} />
                <GlossarySortTh label={t("Position Structure", "Структура сделки")} {...expSort.thProps("direction")} />
                <GlossarySortTh label={t("Notional", "Объём")} {...expSort.thProps("notional", true)} />
                <GlossarySortTh label={t("Net PnL", "Чистый PnL")} {...expSort.thProps("pnl", true)} />
              </tr>
            </thead>
            <tbody>
              {expSort.sorted.slice(0, 20).map((d, idx) => (
                <tr key={`exp-${dealKey(d)}-${idx}`}>
                  <td className="mono">
                    <strong>{d.symbol}</strong>
                  </td>
                  <td>🧪 {lang === "ru" ? d.strategy_label_ru : d.strategy_label_en}</td>
                  <td className="mono muted">{d.direction}</td>
                  <td className="num">{fmtUsd(d.notional_usd, 0)}</td>
                  <td className={`num ${signCls(d.net_pnl_usd)}`}>{fmtSignedUsd(d.net_pnl_usd)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** "Open positions" card of the fund page: the fund's own positions, or strategy accounts on an older backend. */
export function OpenDealsSection({
  data,
  deals,
  simpleFund,
  stratFilter,
  onStratFilterChange,
  onNavigateRadar,
  onNavigateStrategies,
  initialDealKey,
  onInitialDealConsumed,
}: {
  data: OverviewPayload | null;
  deals: FundDeals;
  simpleFund: boolean;
  stratFilter: string;
  onStratFilterChange: (next: string) => void;
  onNavigateRadar: () => void;
  onNavigateStrategies: () => void;
  initialDealKey?: string | null;
  onInitialDealConsumed?: () => void;
}) {
  const { lang, t } = useLang();
  const [openDealKey, setOpenDealKey] = useState<string | null>(null);
  const [catFilter, setCatFilter] = useState<DealCategory | "all">("all");
  const [query, setQuery] = useState<string>("");
  const [sort, setSort] = useState<DealSortKey>("default");
  const [showAll, setShowAll] = useState<boolean>(false);
  const sectionRef = useRef<HTMLElement>(null);
  const { rows: openDeals, inFundDollars, dealCount } = deals;

  const accountDeals = data?.payback?.open_positions ?? [];
  const expDeals = useMemo(() => accountDeals.filter((d) => isExpDeal(d, data)), [accountDeals, data]);

  const catCounts = useMemo(() => {
    const counts = { all: openDeals.length, spread: 0, leg: 0, cta: 0, reserve: 0 };
    for (const d of openDeals) counts[dealCategory(d)] += 1;
    return counts;
  }, [openDeals]);

  const strategyOptions = useMemo(() => {
    const seen = new Map<string, string>();
    for (const d of openDeals) {
      if (!seen.has(d.strategy_id)) seen.set(d.strategy_id, lang === "ru" ? d.strategy_label_ru : d.strategy_label_en);
    }
    if (stratFilter !== "all" && !seen.has(stratFilter)) seen.set(stratFilter, sleeveDisplayName(stratFilter, lang));
    return Array.from(seen.entries());
  }, [openDeals, stratFilter, lang]);

  const filteredDeals = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = openDeals.filter((d) => {
      if (catFilter !== "all" && dealCategory(d) !== catFilter) return false;
      if (stratFilter !== "all" && !matchesSleeveDeal(stratFilter, d)) return false;
      if (q) {
        const hay = `${d.symbol} ${d.strategy_id} ${d.strategy_label_en} ${d.strategy_label_ru} ${d.direction}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    return sortDeals(list, sort);
  }, [openDeals, catFilter, stratFilter, query, sort]);

  const dealColSpec = useMemo<Record<string, ColumnAccessor<DealRow>>>(
    () => ({
      asset: { value: (d) => d.symbol, defaultDir: "asc" },
      strategy: { value: (d) => (lang === "ru" ? d.strategy_label_ru : d.strategy_label_en), defaultDir: "asc" },
      structure: { value: (d) => d.direction, defaultDir: "asc" },
      notional: (d) => num(d.notional_usd),
      carry: (d) => num(d.carry_per_day_usd),
      apr: (d) => num(d.live_apr_pct),
      pnl: (d) => num(d.net_pnl_usd),
      payback: (d) => num(d.payback_pct),
    }),
    [lang],
  );
  const colSort = useColumnSort(filteredDeals, dealColSpec, { lang });
  // One order at a time: a choice in the list replaces a clicked column, and the other way round.
  const sortByList = (next: DealSortKey) => {
    setSort(next);
    colSort.setSort(null);
  };
  const resetFilters = () => {
    setCatFilter("all");
    onStratFilterChange("all");
    setQuery("");
    sortByList("default");
  };

  useEffect(() => {
    if (!initialDealKey) return;
    // Clear any conflicting filters and expand the full list so a Cmd+K selection
    // past row 20 or outside the current filter is revealed rather than dropped.
    resetFilters();
    setShowAll(true);
    const row = openDeals.find((d) => dealKey(d) === initialDealKey);
    if (row && modalDeal(row) === null) {
      // A basket leg has no chart to open: leave its rows in the table instead.
      setQuery(row.symbol);
      sectionRef.current?.scrollIntoView?.({ block: "start" });
    } else {
      setOpenDealKey(initialDealKey);
    }
    onInitialDealConsumed?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialDealKey, onInitialDealConsumed]);

  const visibleDeals = showAll ? colSort.sorted : colSort.sorted.slice(0, 20);
  const steppable = visibleDeals.filter((d) => modalDeal(d) !== null);
  const hasActiveFilters = catFilter !== "all" || stratFilter !== "all" || query.trim() !== "" || sort !== "default" || colSort.sort !== null;

  // Track the selected deal by identity, not row index: an overview refresh can drop / reorder positions.
  // Fall back to the strategy accounts when a deal was opened from Cmd+K (e.g. an isolated sandbox position).
  const openIdx = openDealKey !== null ? steppable.findIndex((d) => dealKey(d) === openDealKey) : -1;
  const activeDeal: DealRow | null =
    openIdx >= 0
      ? modalDeal(steppable[openIdx])
      : openDealKey !== null
        ? (accountDeals.find((d) => dealKey(d) === openDealKey) ?? null)
        : null;
  const dealsLoaded = data !== null;
  useEffect(() => {
    if (openDealKey !== null && dealsLoaded && activeDeal === null) setOpenDealKey(null);
  }, [openDealKey, activeDeal, dealsLoaded]);
  const stepDeal = (delta: number) => {
    if (openIdx < 0 || steppable.length === 0) return;
    setOpenDealKey(dealKey(steppable[(openIdx + delta + steppable.length) % steppable.length]));
  };

  return (
    <>
      <section className="card" ref={sectionRef} style={{ scrollMarginTop: 84 }}>
        <div className="section-header">
          <div>
            <SectionTitle k="secActiveDeals" suffix={dealCount === null ? undefined : ` (${fmtInt(dealCount)})`} />
            <div className="section-sub">
              {inFundDollars
                ? t(
                    "What the fund itself holds, in fund dollars · select a pair to see its legs and spread chart",
                    "Что держит сам фонд, в долларах фонда · выберите пару, чтобы увидеть её состав и график спреда",
                  )
                : t(
                    "Select a position to see its legs and spread chart",
                    "Выберите сделку, чтобы увидеть её состав и график спреда",
                  )}
            </div>
            {!inFundDollars && openDeals.length > 0 && (
              <div className="section-sub warn" data-testid="deals-scale-note">
                {t(
                  "Strategy accounts, not fund scale: amounts are in each account's own dollars, and basket books and the Yield Stack are not listed, so no total is shown.",
                  "Счета стратегий, не масштаб фонда: суммы в долларах отдельных счетов, позиций XS-корзин и Yield Stack здесь нет, поэтому общий итог не показан.",
                )}
              </div>
            )}
          </div>
          <div className="controls">
            <button type="button" className="btn btn-sm" onClick={onNavigateRadar}>
              {t("⚡ Market Radar →", "⚡ Сканер рынка →")}
            </button>
            <button type="button" className="btn btn-sm" onClick={onNavigateStrategies}>
              {t("🤖 All Strategies →", "🤖 Все стратегии →")}
            </button>
          </div>
        </div>

        {openDeals.length > 0 && (
          <div className="deals-toolbar" data-testid="deals-toolbar">
            <div className="segmented" role="group" aria-label={t("Filter deals by type", "Фильтр сделок по типу")}>
              {(
                [
                  ["all", t("All", "Все")],
                  ["spread", t("Spread / Carry", "Спред / Carry")],
                  ["leg", t("Basket legs", "Ноги корзин")],
                  ["cta", t("CTA / Trend", "CTA / Тренд")],
                  ["reserve", t("Reserves", "Резервы")],
                ] as const
              )
                .filter(([key]) => key === "all" || catCounts[key] > 0)
                .map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    className={`btn btn-sm ${catFilter === key ? "tab-active" : ""}`}
                    aria-pressed={catFilter === key}
                    onClick={() => setCatFilter(key)}
                  >
                    {label} ({catCounts[key]})
                  </button>
                ))}
            </div>

            <div className="deals-toolbar-right">
              {strategyOptions.length > 1 && (
                <select
                  className="select"
                  aria-label={t("Filter by strategy", "Фильтр по стратегии")}
                  value={stratFilter}
                  onChange={(e) => onStratFilterChange(e.target.value)}
                >
                  <option value="all">{t("All strategies", "Все стратегии")}</option>
                  {strategyOptions.map(([id, label]) => (
                    <option key={id} value={id}>
                      {label}
                    </option>
                  ))}
                </select>
              )}

              <select
                className="select"
                aria-label={t("Sort open deals", "Сортировка сделок")}
                value={colSort.sort ? "column" : sort}
                onChange={(e) => sortByList(e.target.value as DealSortKey)}
              >
                {colSort.sort && <option value="column" disabled>{t("Sort: By column", "Сортировка: По столбцу")}</option>}
                <option value="default">{t("Sort: Default", "Сортировка: По умолчанию")}</option>
                <option value="notional_desc">{t("Notional ↓", "Объём ↓")}</option>
                <option value="carry_desc">{t("Carry / Day ↓", "Доход / день ↓")}</option>
                <option value="apr_desc">{t("Live APR ↓", "Live APR ↓")}</option>
                <option value="pnl_desc">{t("Net PnL ↓", "Чистый PnL ↓")}</option>
                <option value="pnl_asc">{t("Net PnL ↑", "Чистый PnL ↑")}</option>
                <option value="payback_desc">{t("Payback % ↓", "Окупаемость ↓")}</option>
              </select>

              <input
                type="search"
                className="input deals-search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder={t("Search coin or leg…", "Поиск монеты или ноги…")}
                aria-label={t("Search open deals", "Поиск по открытым сделкам")}
              />

              {hasActiveFilters && (
                <button type="button" className="btn btn-sm" onClick={resetFilters}>
                  {t("Reset", "Сбросить")}
                </button>
              )}
            </div>
          </div>
        )}

        {openDeals.length === 0 ? (
          <div className="muted">
            {data === null
              ? t(
                  "Telemetry currently unavailable — awaiting response from /api/v1/overview.",
                  "Телеметрия временно недоступна — ожидание ответа /api/v1/overview.",
                )
              : t(
                  "Strategies are currently parked in safe yield reserves waiting for high-conviction spreads.",
                  "Капитал сейчас размещён в защитном резерве (HLP / лендинг) в ожидании устойчивых спредов.",
                )}
          </div>
        ) : filteredDeals.length === 0 ? (
          <div className="muted" style={{ padding: "12px 0" }}>
            {t("No open positions match the current filter.", "Нет открытых позиций под выбранные фильтры.")}
          </div>
        ) : (
          <>
            <div className="table-wrap">
              <table className={simpleFund ? "fund-deals" : undefined}>
                <thead>
                  <tr>
                    <GlossarySortTh k="colDealAsset" {...colSort.thProps("asset")} />
                    <GlossarySortTh k="colDealStrategy" {...colSort.thProps("strategy")} />
                    <GlossarySortTh k="colDealStructure" {...colSort.thProps("structure")} />
                    <GlossarySortTh k="colDealNotional" {...colSort.thProps("notional", true)} />
                    <GlossarySortTh k="colDealCarryDay" {...colSort.thProps("carry", true)} />
                    <GlossarySortTh k="colDealLiveApr" {...colSort.thProps("apr", true)} />
                    {simpleFund ? <GlossarySortTh label={t("Result", "Итог")} {...colSort.thProps("pnl", true)} /> : <GlossarySortTh k="colDealNetPnl" {...colSort.thProps("pnl", true)} />}
                    <GlossarySortTh k="colDealPayback" {...colSort.thProps("payback", true)} />
                    <th aria-hidden="true" />
                  </tr>
                </thead>
                <tbody>
                  {visibleDeals.map((d, idx) => {
                    const opens = modalDeal(d) !== null;
                    const aprSpike = Math.abs(num(d.live_apr_pct) ?? 0) >= 200;
                    return (
                      <tr
                        key={`${dealKey(d)}-${idx}`}
                        className={opens ? "deal-row" : undefined}
                        data-cat={dealCategory(d)}
                        {...(opens && {
                          tabIndex: 0,
                          "aria-label": t(`Open chart for ${d.symbol}`, `Открыть график ${d.symbol}`),
                          onClick: () => setOpenDealKey(dealKey(d)),
                          onKeyDown: (e: React.KeyboardEvent) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              setOpenDealKey(dealKey(d));
                            }
                          },
                        })}
                      >
                        <td className="mono">
                          <strong>{d.symbol}</strong>
                        </td>
                        <td>{lang === "ru" ? d.strategy_label_ru : d.strategy_label_en}</td>
                        <td>
                          <DealStructure deal={d} />
                        </td>
                        <td className="num">{fmtUsd(d.notional_usd, 0)}</td>
                        <td className={`num ${signCls(d.carry_per_day_usd)}`}>{fmtSignedUsd(d.carry_per_day_usd)}</td>
                        <td className={`num ${signCls(d.live_apr_pct, 1)}`}>
                          {fmtPct(d.live_apr_pct, 1)}
                          {aprSpike && (
                            <Tip
                              className="apr-spike"
                              focusable={false}
                              text={t(
                                "Funding spike: this APR is from the last hour only and usually fades within hours. Judge the deal by Net PnL and Daily Carry over several days.",
                                "Всплеск фандинга: этот APR посчитан по последнему часу и обычно угасает за несколько часов. Оценивайте сделку по чистому PnL и доходу за несколько дней.",
                              )}
                            >
                              ⚡
                            </Tip>
                          )}
                        </td>
                        <td className={`num ${signCls(d.net_pnl_usd)}`}>{fmtSignedUsd(d.net_pnl_usd)}</td>
                        <td>
                          <DealStatusBadge deal={d} />
                        </td>
                        <td className="deal-chevron" aria-hidden="true">
                          {opens ? "›" : ""}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
                {inFundDollars && filteredDeals.length > 1 && <DealsTotalRow rows={filteredDeals} simpleFund={simpleFund} />}
              </table>
            </div>
            {inFundDollars && (
              <div className="section-sub" style={{ marginTop: 8 }}>
                {t(
                  "Net PnL is what the fund itself earned on a position since it last entered the sleeve. Closed positions are not in it, so it is not the whole result of the sleeve. A Yield Stack lot is counted from the day the fund bought it; a PT that lost its leverage, from the day it did. A dash means the figure is not known.",
                  "Чистый PnL показывает, сколько на позиции заработал сам фонд с последнего входа в рукав. Закрытых позиций в нём нет, поэтому это не весь результат рукава. Лот Yield Stack считается со дня, когда фонд его купил, а PT, с которого сняли плечо, со дня снятия плеча. Прочерк значит, что цифра неизвестна.",
                )}
              </div>
            )}
            {filteredDeals.length > 20 && (
              <div style={{ marginTop: 10, display: "flex", justifyContent: "center" }}>
                <button type="button" className="btn btn-sm" onClick={() => setShowAll((v) => !v)}>
                  {showAll
                    ? t("Show top 20", "Показать первые 20")
                    : t(`Show all ${filteredDeals.length} deals`, `Показать все: ${filteredDeals.length}`)}
                </button>
              </div>
            )}
          </>
        )}

        <ExperimentalDeals rows={expDeals} />
      </section>
      {activeDeal && (
        <PositionSpreadModal
          deal={activeDeal}
          onClose={() => setOpenDealKey(null)}
          onPrev={openIdx >= 0 ? () => stepDeal(-1) : undefined}
          onNext={openIdx >= 0 ? () => stepDeal(1) : undefined}
          position={openIdx >= 0 ? { index: openIdx, total: steppable.length } : undefined}
        />
      )}
    </>
  );
}
