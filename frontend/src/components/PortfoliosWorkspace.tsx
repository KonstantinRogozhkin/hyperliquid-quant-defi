import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiJson } from "../apiClient";
import { FETCH_TIMEOUT_MS, fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import {
  ago,
  applyLive,
  basisBadge,
  BOOK_GROUPS,
  bookGroup,
  bookGroupTitle,
  exposureByCoin,
  groupLabel,
  isFundPortfolio,
  liveStatus,
  portfolioSortValue,
  promotionCell,
  statusBadge,
  type CoinExposure,
  type PortfolioSortKey,
  type T,
} from "../portfoliosHelpers";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import type { PortfolioCompareRow, PortfolioComparePayload, PortfolioLivePayload } from "../types";
import { startVisiblePolling } from "../visibilityPolling";
import { AiArenaBoard } from "./AiArenaBoard";
import { AutopilotTrialBoard } from "./AutopilotTrialBoard";
import { MultiSeriesChart, type SeriesLine } from "./Charts";
import { PortfolioPositionsTable } from "./PortfolioPositionsTable";
import { GlossarySortTh } from "./SortTh";

export { ago, applyLive, basisBadge, groupLabel, isFundPortfolio, liveStatus, PortfolioPositionsTable, statusBadge, type T };

const REFRESH_MS = 60_000;
/** Live prices between ticks: the backend recomputes at most every 2 s. */
const LIVE_REFRESH_MS = 5_000;
const MAX_DEFAULT_LINES = 6;
const COLORS = [
  "#10b981",
  "#38bdf8",
  "#a855f7",
  "#f59e0b",
  "#ec4899",
  "#f97316",
  "#22d3ee",
  "#84cc16",
  "#eab308",
  "#f43f5e",
  "#6366f1",
  "#14b8a6",
];
const BENCH_COLORS: Record<string, string> = { bench_tier0: "#94a3b8", bench_btc: "#fbbf24" };

/** Filter of the strategy-books table; fund portfolios have their own table above it. */
type GroupFilter = "all" | "book" | "live" | "sandbox";

function matchesGroup(row: PortfolioCompareRow, filter: GroupFilter): boolean {
  if (filter === "all") return true;
  if (filter === "book") return bookGroup(row) === "book" || bookGroup(row) === "fund_sleeve";
  return bookGroup(row) === filter;
}

const COIN_SORT_SPEC: Record<string, ColumnAccessor<CoinExposure>> = {
  coin: { value: (c) => c.coin, defaultDir: "asc" },
  long: (c) => c.long,
  short: (c) => c.short,
  net: (c) => c.net,
  books: (c) => c.books.length,
};

function defaultSelection(rows: PortfolioCompareRow[]): string[] {
  const picked = rows.filter((r) => r.group === "fund" || r.group === "fund_sleeve").map((r) => r.id);
  const books = rows
    .filter((r) => r.group !== "fund" && r.group !== "fund_sleeve" && r.status === "running" && (r.fund_weight_pct ?? 0) > 0)
    .sort((a, b) => (b.fund_weight_pct ?? 0) - (a.fund_weight_pct ?? 0));
  for (const r of books) {
    if (picked.length >= MAX_DEFAULT_LINES) break;
    picked.push(r.id);
  }
  return picked;
}

export function PortfoliosWorkspace({
  onOpenStrategy, onOpenPortfolio, onOpenArena,
}: {
  onOpenStrategy?: (id: string) => void;
  onOpenPortfolio?: (id: string) => void;
  onOpenArena?: () => void;
}) {
  const { t, lang } = useLang();
  const [payload, setPayload] = useState<PortfolioComparePayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState<string[] | null>(null);
  const [focusId, setFocusId] = useState<string | null>(null);
  const [group, setGroup] = useState<GroupFilter>("all");
  const [runningOnly, setRunningOnly] = useState(false);
  const [bench, setBench] = useState<Record<string, boolean>>({ bench_tier0: true, bench_btc: false });
  const [sort, setSort] = useState<{ key: PortfolioSortKey; desc: boolean }>({ key: "return_pct", desc: true });
  const [showAllCoins, setShowAllCoins] = useState(false);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [live, setLive] = useState<PortfolioLivePayload | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const liveAbortRef = useRef<AbortController | null>(null);

  const load = useCallback(async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const timeoutId = window.setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
    try {
      const body = await apiJson<PortfolioComparePayload>("/api/v1/portfolios", { signal: controller.signal });
      if (controller.signal.aborted) return;
      setPayload(body);
      setError(null);
      setNowMs(Date.now());
    } catch (e: unknown) {
      if (controller.signal.aborted && abortRef.current !== controller) return;
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      window.clearTimeout(timeoutId);
      if (abortRef.current === controller) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
    return () => abortRef.current?.abort();
  }, [load]);
  useEffect(() => startVisiblePolling(() => void load(), REFRESH_MS), [load]);

  const loadLive = useCallback(async () => {
    liveAbortRef.current?.abort();
    const controller = new AbortController();
    liveAbortRef.current = controller;
    const timeoutId = window.setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
    try {
      const body = await apiJson<PortfolioLivePayload>("/api/v1/portfolios/live", { signal: controller.signal });
      if (controller.signal.aborted) return;
      // A response without the live shape (older backend) leaves the tick values in place.
      setLive(body && body.marks && body.portfolios && !Array.isArray(body.portfolios) ? body : null);
    } catch {
      if (controller.signal.aborted && liveAbortRef.current !== controller) return;
      setLive(null);
    } finally {
      window.clearTimeout(timeoutId);
    }
  }, []);
  useEffect(() => {
    void loadLive();
    return () => liveAbortRef.current?.abort();
  }, [loadLive]);
  useEffect(() => startVisiblePolling(() => void loadLive(), LIVE_REFRESH_MS), [loadLive]);

  const rows = useMemo(() => applyLive(payload?.portfolios ?? [], live), [payload, live]);
  const liveBadge = liveStatus(live, t);
  const colorOf = useMemo(() => {
    const m = new Map<string, string>();
    rows.forEach((r, i) => m.set(r.id, COLORS[i % COLORS.length]));
    return m;
  }, [rows]);
  const chosen = useMemo(() => selected ?? defaultSelection(rows), [selected, rows]);

  const sorted = useMemo(() => {
    const list = rows.filter((r) => !runningOnly || r.status === "running");
    const dir = sort.desc ? -1 : 1;
    return [...list].sort((a, b) => {
      const va = portfolioSortValue(a, sort.key);
      const vb = portfolioSortValue(b, sort.key);
      if (va === null && vb === null) return 0;
      if (va === null) return 1;
      if (vb === null) return -1;
      return va < vb ? -dir : va > vb ? dir : 0;
    });
  }, [rows, runningOnly, sort]);
  const fundRows = useMemo(() => sorted.filter(isFundPortfolio), [sorted]);
  const bookSections = useMemo(
    () =>
      BOOK_GROUPS.map((g) => ({ group: g, rows: sorted.filter((r) => !isFundPortfolio(r) && bookGroup(r) === g && matchesGroup(r, group)) })).filter(
        (sec) => sec.rows.length > 0,
      ),
    [sorted, group],
  );

  const chartSeries = useMemo<SeriesLine[]>(() => {
    const lines: SeriesLine[] = [];
    for (const id of chosen) {
      const row = rows.find((r) => r.id === id);
      if (!row?.curve || row.curve.return_pct.length < 2) continue;
      lines.push({ id: row.id, name: row.name, color: colorOf.get(row.id) ?? COLORS[0], values: row.curve.return_pct, dates: row.curve.dates });
    }
    for (const b of payload?.benchmarks ?? []) {
      if (!bench[b.id] || b.curve.return_pct.length < 2) continue;
      lines.push({ id: b.id, name: b.id === "bench_tier0" ? t("Tier-0 lending", "Tier-0 лендинг") : b.name, color: BENCH_COLORS[b.id] ?? "#64748b", values: b.curve.return_pct, dates: b.curve.dates });
    }
    return lines;
  }, [chosen, rows, colorOf, payload, bench, t]);
  const chartDates = useMemo(() => chartSeries.reduce<string[]>((acc, s) => ((s.dates?.length ?? 0) > acc.length ? (s.dates ?? []) : acc), []), [chartSeries]);

  const focus = rows.find((r) => r.id === focusId) ?? null;
  const coins = useMemo(() => exposureByCoin(rows.filter((r) => r.status === "running")), [rows]);
  const coinSort = useColumnSort(coins, COIN_SORT_SPEC, { lang });

  const toggle = (id: string) => {
    const cur = new Set(chosen);
    if (cur.has(id)) cur.delete(id);
    else cur.add(id);
    setSelected([...cur]);
  };
  const sortBy = (key: PortfolioSortKey) => setSort((s) => (s.key === key ? { key, desc: !s.desc } : { key, desc: key !== "name" && key !== "max_drawdown_pct" }));
  const th = (key: PortfolioSortKey, en: string, ru: string, title?: string) => (
    <GlossarySortTh
      label={lang === "ru" ? ru : en}
      tip={title}
      num={key !== "name"}
      active={sort.key === key}
      dir={sort.key === key ? (sort.desc ? "desc" : "asc") : key !== "name" && key !== "max_drawdown_pct" ? "desc" : "asc"}
      onSort={() => sortBy(key)}
    />
  );

  const headRow = (variant: "fund" | "book") => (
    <tr>
      <th aria-label={t("On chart", "На графике")} />
      {th("name", "Portfolio", "Портфель")}
      {th("days_tracked", "Days live", "Дней в работе", t("Days the portfolio has been running", "Сколько дней портфель находится в работе"))}
      {variant === "fund" ? th("equity_usd", "Net equity", "Капитал нетто") : th("equity_usd", "Equity", "Капитал")}
      {th("pnl_usd", "P&L", "Результат", variant === "fund" ? undefined : t("Before the fund's fee model", "До модели комиссий фонда"))}
      {th("return_pct", "Return", "Доходность", t("After the fund's fee model", "С учётом модели комиссий фонда"))}
      {th("excess_vs_tier0_pct", "Over Tier-0", "Сверх Tier-0", t("Return above Tier-0 lending over the same days", "Доходность выше Tier-0 лендинга за те же дни"))}
      {th("return_7d_pct", "7d", "7 дн")}
      {th("sharpe", "Sharpe", "Шарп")}
      {th("max_drawdown_pct", "Max DD", "Макс. просадка")}
      {variant === "fund"
        ? th("promotion", "Promotion", "Продвижение", t("Promotion Gate against the live fund", "Promotion Gate против живого фонда"))
        : th("fund_weight_pct", "In fund", "Доля в фонде")}
      {th("positions_count", "Positions", "Позиций")}
      {th("gross_exposure_usd", "Exposure", "Экспозиция", variant === "fund" ? t("Market positions inside the sleeves; reserves are not counted", "Рыночные позиции внутри рукавов, без резервов") : undefined)}
      {th("open_pnl_usd", "Open P&L", "PnL открытых", variant === "fund" ? t("What the portfolio itself earned on the positions open now", "Сколько сам портфель заработал на открытых сейчас позициях") : undefined)}
    </tr>
  );

  const renderRow = (r: PortfolioCompareRow, variant: "fund" | "book") => {
    const st = statusBadge(r.status, t);
    const basis = basisBadge(r.pnl_basis, t);
    const onChart = chosen.includes(r.id);
    const promo = variant === "fund" ? promotionCell(r, t) : null;
    return (
      <tr
        key={r.id}
        className={`pf-row ${focusId === r.id ? "is-focus" : ""}`}
        onClick={() => setFocusId(focusId === r.id ? null : r.id)}
        data-testid={`portfolio-row-${r.id}`}
      >
        <td onClick={(e) => e.stopPropagation()}>
          <input
            type="checkbox"
            checked={onChart}
            aria-label={t(`Show ${r.name} on chart`, `Показать ${r.name} на графике`)}
            onChange={() => toggle(r.id)}
            style={{ accentColor: colorOf.get(r.id) }}
          />
        </td>
        <td>
          <span className="pf-dot" style={{ background: colorOf.get(r.id) }} aria-hidden="true" />
          {variant === "fund" ? (
            <a
              className="pf-link"
              href={`/portfolio/${r.id}`}
              data-testid={`portfolio-link-${r.id}`}
              onClick={(e) => {
                e.stopPropagation();
                if (!onOpenPortfolio || e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
                e.preventDefault();
                onOpenPortfolio(r.id);
              }}
            >
              <b>{r.name}</b>
            </a>
          ) : (
            <button type="button" className="pf-link" aria-expanded={focusId === r.id}><b>{r.name}</b></button>
          )}
          <div className="pf-tags">
            <span className={`badge ${st.cls}`}>{st.text}</span>
            {basis && (
              <span className={`badge ${basis.cls}`} title={basis.title}>
                {basis.text}
              </span>
            )}
          </div>
        </td>
        <td className="num">{r.days_tracked === null || r.days_tracked === undefined ? "—" : fmtInt(r.days_tracked)}</td>
        <td className="num">{fmtUsd(r.net_equity_usd ?? r.equity_usd, 0)}</td>
        <td className={`num ${signCls(r.pnl_usd)}`}>{fmtSignedUsd(r.pnl_usd)}</td>
        <td className={`num ${signCls(r.return_pct)}`}>{fmtPct(r.return_pct)}</td>
        <td className={`num ${signCls(r.excess_vs_tier0_pct)}`}>{fmtPct(r.excess_vs_tier0_pct)}</td>
        <td className={`num ${signCls(r.return_7d_pct)}`}>{fmtPct(r.return_7d_pct)}</td>
        <td className="num">{r.sharpe === null ? "—" : fx(r.sharpe, 2)}</td>
        <td className="num">{fmtPct(r.max_drawdown_pct, 2, false)}</td>
        {promo ? (
          <td className="num" title={promo.title || undefined} data-testid={`portfolio-promotion-${r.id}`}>
            {promo.cls ? <span className={`badge ${promo.cls}`}>{promo.text}</span> : promo.text}
          </td>
        ) : (
          <td className="num">{r.fund_weight_pct === null ? "—" : fmtPct(r.fund_weight_pct, 2, false)}</td>
        )}
        <td className="num">{fmtInt(r.positions_count)}</td>
        <td className="num">{fmtUsd(r.gross_exposure_usd, 0)}</td>
        <td className={`num ${signCls(r.open_pnl_usd)}`}>{fmtSignedUsd(r.open_pnl_usd)}</td>
      </tr>
    );
  };

  const summary = payload?.summary;
  const best = rows.find((r) => r.id === summary?.best_id);
  const tier0 = payload?.benchmarks.find((b) => b.id === "bench_tier0");

  return (
    <div className="stack" data-testid="portfolios-workspace">
      <section className="card" style={{ padding: "12px 16px" }}>
        <div className="section-header" style={{ marginBottom: 0 }}>
          <div>
            <h2 className="section-title">{t("Compare portfolios", "Сравнение портфелей")}</h2>
            <div className="section-sub">
              {t(
                "Every running book side by side: results, equity curves and the positions open right now.",
                "Все работающие портфели рядом: результаты, кривые капитала и позиции, открытые прямо сейчас.",
              )}
            </div>
          </div>
          <div className="controls">
            <span className={`badge ${liveBadge.cls}`} title={liveBadge.title} data-testid="portfolios-live-status">
              {liveBadge.text}
            </span>
            <label className="pf-check">
              <input type="checkbox" checked={runningOnly} onChange={(e) => setRunningOnly(e.target.checked)} />
              {t("Running only", "Только работающие")}
            </label>
            {payload && <span className="muted mono">{payload.generated_at_utc}</span>}
            <button type="button" className="btn btn-sm" onClick={() => void load()}>
              {t("Refresh", "Обновить")}
            </button>
          </div>
        </div>
      </section>

      {error && (
        <div className="error-box" role="alert">
          <strong>{t("Portfolio data unavailable:", "Данные по портфелям недоступны:")}</strong> {error}
        </div>
      )}
      {loading && !payload && <div className="muted">{t("Loading portfolios…", "Загружаем портфели…")}</div>}

      {payload && (
        <>
          <section className="kpi-grid pf-kpis" aria-label={t("Summary", "Сводка")}>
            <div className="card">
              <div className="kpi-label">{t("Portfolios", "Портфелей")}</div>
              <div className="kpi-value">{fmtInt(summary?.portfolios)}</div>
              <div className="kpi-sub">
                {t("running", "работают")}: {fmtInt(summary?.running)}
              </div>
            </div>
            <div className="card">
              <div className="kpi-label">{t("Open positions", "Открытых позиций")}</div>
              <div className="kpi-value">{fmtInt(rows.reduce((sum, r) => sum + (r.group === "fund" ? 0 : r.positions_count), 0))}</div>
              <div className="kpi-sub">{t("in strategy books; the fund holds shares of them", "в книгах стратегий; фонд держит их доли")}</div>
            </div>
            <div className="card">
              <div className="kpi-label">{t("Best return", "Лучшая доходность")}</div>
              <div className={`kpi-value ${signCls(best?.return_pct)}`}>{best ? fmtPct(best.return_pct) : "—"}</div>
              <div className="kpi-sub">{best?.name ?? "—"}</div>
            </div>
            <div className="card">
              <div className="kpi-label">{t("Tier-0 lending", "Tier-0 лендинг")}</div>
              <div className="kpi-value">{tier0 ? fmtPct(tier0.return_pct) : "—"}</div>
              <div className="kpi-sub">
                {tier0?.apr_pct ? `${fmtPct(tier0.apr_pct, 2, false)} APR` : t("risk-free yardstick", "безрисковая планка")}
              </div>
            </div>
          </section>

          <section className="card" data-testid="portfolios-chart">
            <div className="section-header">
              <div>
                <h3 className="section-title">{t("Equity curves", "Кривые капитала")}</h3>
                <div className="section-sub">
                  {t(
                    "Return from each portfolio's start, by UTC day. Tick a row in the table to add or remove it.",
                    "Доходность с начала работы каждого портфеля, по дням UTC. Отметьте строку в таблице, чтобы добавить или убрать её.",
                  )}
                </div>
              </div>
              <div className="segmented" role="group" aria-label={t("Benchmarks", "Бенчмарки")}>
                {(payload.benchmarks ?? []).map((b) => (
                  <button
                    key={b.id}
                    type="button"
                    className={`btn btn-sm ${bench[b.id] ? "tab-active" : ""}`}
                    aria-pressed={!!bench[b.id]}
                    onClick={() => setBench((cur) => ({ ...cur, [b.id]: !cur[b.id] }))}
                  >
                    {b.id === "bench_tier0" ? t("Tier-0 lending", "Tier-0 лендинг") : b.name}
                  </button>
                ))}
              </div>
            </div>
            <MultiSeriesChart series={chartSeries} dates={chartDates} height={240} label={t("Portfolio equity curves", "Кривые капитала портфелей")} />
            <div className="pf-legend">
              {chartSeries.map((s) => (
                <span key={s.id} className="pf-legend-item">
                  <span className="pf-dot" style={{ background: s.color }} aria-hidden="true" />
                  {s.name}
                </span>
              ))}
            </div>
          </section>

          <section className="card" data-testid="portfolios-fund-table">
            <div className="section-header">
              <div>
                <h3 className="section-title">{t("Fund portfolios", "Портфели фонда")}</h3>
                <div className="section-sub">
                  {t(
                    "The live fund and its virtual copies with other allocators. Open one for its own page: weights, limits, risk watch and rebalances.",
                    "Живой фонд и его виртуальные копии с другими аллокаторами. Откройте портфель, чтобы увидеть его страницу: веса, лимиты, контроль риска и ребалансы.",
                  )}
                </div>
              </div>
            </div>
            {fundRows.length ? (
              <div className="table-wrap">
                <table className="pf-table">
                  <thead>{headRow("fund")}</thead>
                  <tbody>{fundRows.map((r) => renderRow(r, "fund"))}</tbody>
                </table>
              </div>
            ) : (
              <div className="muted">{t("No fund portfolios match the filter.", "Под фильтр не попал ни один портфель фонда.")}</div>
            )}
          </section>

          <section className="card" data-testid="portfolios-books-table">
            <div className="section-header">
              <div>
                <h3 className="section-title">{t("Strategy books", "Книги стратегий")}</h3>
                <div className="section-sub">
                  {t(
                    "Raw books of single strategies, before fund weights. Testnet and Sandbox stay apart from the paper books.",
                    "Сырые книги отдельных стратегий, без весов фонда. Testnet и песочница отделены от бумажных книг.",
                  )}
                </div>
              </div>
              <div className="controls">
                <div className="segmented" role="group" aria-label={t("Filter", "Фильтр")}>
                  {(
                    [
                      ["all", t("All", "Все")],
                      ["book", t("Books", "Книги")],
                      ["live", "Testnet"],
                      ["sandbox", t("Sandbox", "Песочница")],
                    ] as Array<[GroupFilter, string]>
                  ).map(([id, text]) => (
                    <button
                      key={id}
                      type="button"
                      className={`btn btn-sm ${group === id ? "tab-active" : ""}`}
                      aria-pressed={group === id}
                      onClick={() => setGroup(id)}
                    >
                      {text}
                    </button>
                  ))}
                </div>
              </div>
            </div>
            {bookSections.length ? (
              <div className="table-wrap">
                <table className="pf-table">
                  <thead>{headRow("book")}</thead>
                  {bookSections.map((sec) => (
                    <tbody key={sec.group} data-testid={`portfolios-books-${sec.group}`}>
                      <tr className="pf-group-row">
                        <th colSpan={14} scope="colgroup">
                          {bookGroupTitle(sec.group, t)} <span className="muted">({fmtInt(sec.rows.length)})</span>
                        </th>
                      </tr>
                      {sec.rows.map((r) => renderRow(r, "book"))}
                    </tbody>
                  ))}
                </table>
              </div>
            ) : (
              <div className="muted">{t("No strategy books match the filter.", "Под фильтр не попала ни одна книга.")}</div>
            )}
            <small className="muted">
              {t("Click a row to see its details and open positions.", "Нажмите на строку, чтобы увидеть детали и открытые позиции.")}
            </small>
          </section>

          {focus && (
            <section className="card pf-detail" data-testid="portfolio-detail">
              <div className="section-header">
                <div>
                  <h3 className="section-title">
                    <span className="pf-dot" style={{ background: colorOf.get(focus.id) }} aria-hidden="true" />
                    {focus.name}
                  </h3>
                  <div className="section-sub">
                    {groupLabel(focus.group, t)} · {focus.category} · {focus.mode} · {t("updated", "обновлён")}{" "}
                    {ago(focus.last_update_ms, nowMs, t)}
                  </div>
                </div>
                <div className="controls">
                  {isFundPortfolio(focus) && onOpenPortfolio && (
                    <button type="button" className="btn btn-sm" onClick={() => onOpenPortfolio(focus.id)}>
                      {t("Open portfolio page", "Открыть страницу портфеля")}
                    </button>
                  )}
                  {onOpenStrategy && !(isFundPortfolio(focus) && onOpenPortfolio) && (
                    <button type="button" className="btn btn-sm" onClick={() => onOpenStrategy(focus.id)}>
                      {t("Strategy details", "Карточка стратегии")}
                    </button>
                  )}
                  <button type="button" className="btn btn-sm" onClick={() => setFocusId(null)}>
                    {t("Close", "Закрыть")}
                  </button>
                </div>
              </div>
              <div className="pf-detail-grid">
                {(
                  [
                    [focus.net_equity_usd == null ? t("Equity", "Капитал") : t("Net equity", "Капитал нетто"), fmtUsd(focus.net_equity_usd ?? focus.equity_usd, 0), ""],
                    [t("Starting capital", "Стартовый капитал"), fmtUsd(focus.starting_capital_usd, 0), ""],
                    [t("P&L", "Результат"), fmtSignedUsd(focus.pnl_usd), signCls(focus.pnl_usd)],
                    [t("Return (net)", "Доходность (нетто)"), fmtPct(focus.return_pct), signCls(focus.return_pct)],
                    [t("Return (gross)", "Доходность (брутто)"), fmtPct(focus.return_gross_pct), signCls(focus.return_gross_pct)],
                    [t("Over Tier-0", "Сверх Tier-0"), fmtPct(focus.excess_vs_tier0_pct), signCls(focus.excess_vs_tier0_pct)],
                    [t("APY", "APY"), fmtPct(focus.apy_pct, 1), signCls(focus.apy_pct)],
                    [t("Sharpe / Sortino", "Шарп / Сортино"), `${focus.sharpe === null ? "—" : fx(focus.sharpe, 2)} / ${focus.sortino === null ? "—" : fx(focus.sortino, 2)}`, ""],
                    [t("Max / current drawdown", "Макс. / текущая просадка"), `${fmtPct(focus.max_drawdown_pct, 2, false)} / ${fmtPct(focus.current_drawdown_pct, 2, false)}`, ""],
                    [t("Positive days", "Дней в плюсе"), fmtPct(focus.positive_days_pct, 0, false), ""],
                    [t("Exposure gross / net", "Экспозиция брутто / нетто"), `${fmtUsd(focus.gross_exposure_usd, 0)} / ${fmtUsd(focus.net_exposure_usd, 0)}`, ""],
                    [t("Share of the fund", "Доля в фонде"), focus.fund_weight_pct === null ? "—" : fmtPct(focus.fund_weight_pct, 2, false), ""],
                  ] as Array<[string, string, string]>
                ).map(([label, value, cls]) => (
                  <div key={label}>
                    <div className="kpi-label">{label}</div>
                    <div className={`mono ${cls}`}>{value}</div>
                  </div>
                ))}
              </div>
              <h4 className="pf-subtitle">
                {focus.group === "fund"
                  ? t("Sleeves holding capital now", "Рукава, в которых сейчас капитал")
                  : t("Open positions", "Открытые позиции")}{" "}
                <span className="muted">({fmtInt(focus.positions_count)})</span>
              </h4>
              <PortfolioPositionsTable rows={focus.positions} truncated={focus.positions_truncated} />
            </section>
          )}

          {coins.length > 0 && (
            <section className="card" data-testid="portfolios-coins">
              <div className="section-header">
                <div>
                  <h3 className="section-title">{t("Exposure by asset", "Экспозиция по активам")}</h3>
                  <div className="section-sub">
                    {t(
                      "Signed position size summed across the running books and the CTA sleeve, before fund weights.",
                      "Сумма позиций со знаком по работающим книгам и рукаву CTA, без учёта весов фонда.",
                    )}
                  </div>
                </div>
              </div>
              <div className="table-wrap">
                <table className="pf-table">
                  <thead>
                    <tr>
                      <GlossarySortTh label={t("Asset", "Актив")} {...coinSort.thProps("coin")} />
                      <GlossarySortTh label={t("Long", "Лонг")} {...coinSort.thProps("long", true)} />
                      <GlossarySortTh label={t("Short", "Шорт")} {...coinSort.thProps("short", true)} />
                      <GlossarySortTh label={t("Net", "Нетто")} {...coinSort.thProps("net", true)} />
                      <GlossarySortTh label={t("Portfolios", "Портфели")} {...coinSort.thProps("books")} />
                    </tr>
                  </thead>
                  <tbody>
                    {(showAllCoins ? coinSort.sorted : coinSort.sorted.slice(0, 12)).map((c) => (
                      <tr key={c.coin}>
                        <td className="mono">{c.coin}</td>
                        <td className="num pos">{fmtUsd(c.long, 0)}</td>
                        <td className="num neg">{fmtUsd(c.short, 0)}</td>
                        <td className={`num ${signCls(c.net)}`}>{fmtSignedUsd(c.net, 0)}</td>
                        <td className="muted">{c.books.join(", ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {coins.length > 12 && (
                <button type="button" className="btn btn-sm" onClick={() => setShowAllCoins((v) => !v)}>
                  {showAllCoins ? t("Show fewer", "Свернуть") : t(`Show all ${coins.length}`, `Показать все ${coins.length}`)}
                </button>
              )}
            </section>
          )}

          {payload.trial && <AutopilotTrialBoard trial={payload.trial} />}
          {payload.ai_arena && <AiArenaBoard arena={payload.ai_arena} onOpenArena={onOpenArena} />}
          {payload.trial && (
            <p className="muted pf-note">
              {t(
                "Risk profiles A–F are virtual copies of the fund on the same capital; their positions are not published, only results.",
                "Профили риска A–F — виртуальные копии фонда на том же капитале; позиции по ним не публикуются, только результаты.",
              )}
            </p>
          )}
        </>
      )}
    </div>
  );
}
