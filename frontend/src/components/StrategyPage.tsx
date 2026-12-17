import { ArrowLeftIcon } from "@phosphor-icons/react/dist/csr/ArrowLeft";
import { CheckIcon } from "@phosphor-icons/react/dist/csr/Check";
import { CopyIcon } from "@phosphor-icons/react/dist/csr/Copy";
import { DownloadSimpleIcon } from "@phosphor-icons/react/dist/csr/DownloadSimple";
import { useEffect, useId, useMemo, useState } from "react";
import { fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { getStrategyGuide, STRATEGY_GUIDE_GROUPS } from "../strategyGuides";
import type { AnalyticsPayload, MonthlyReturnRow, OverviewPayload, StrategyDetailPayload } from "../types";
import { buildCatalogRows } from "./StrategyCatalogTable";
import { PnlWaterfall, PositionsTable, ScoreBar, tierLabel, underwaterSeries } from "./StrategyDetailModal";
import { StrategyGuideBody } from "./StrategyGuidePanel";

type Tab = "performance" | "about" | "risk" | "pnl" | "positions" | "terms";
type FeeMode = "net" | "gross";
type ChartMode = "return" | "drawdown";
type Range = 7 | 30 | 90 | 0;

const DAY_MS = 86_400_000;
const NEAR_FULL_CAPACITY = 85;

/** Dated chart points for a share-price series: cumulative return or drawdown from peak, in %. */
export function strategyChartPoints(
  series: StrategyDetailPayload["series"],
  fee: FeeMode,
  mode: ChartMode,
  rangeDays: Range,
): Array<{ ts: number; value: number }> {
  const priced = series
    .map((p) => ({ ts: Date.parse(`${p.date}T00:00:00Z`), price: fee === "net" ? p.net_share_price : p.gross_share_price }))
    .filter((p): p is { ts: number; price: number } => Number.isFinite(p.ts) && typeof p.price === "number" && p.price > 0);
  if (priced.length === 0) return [];
  const end = priced[priced.length - 1].ts;
  const inRange = rangeDays === 0 ? priced : priced.filter((p) => p.ts >= end - rangeDays * DAY_MS);
  if (mode === "drawdown") {
    const dd = underwaterSeries(inRange.map((p) => p.price));
    return inRange.map((p, i) => ({ ts: p.ts, value: dd[i] ?? 0 }));
  }
  const base = inRange[0].price;
  return inRange.map((p) => ({ ts: p.ts, value: (p.price / base - 1) * 100 }));
}

function PerformanceChart({ points, mode }: { points: Array<{ ts: number; value: number }>; mode: ChartMode }) {
  const { t, lang } = useLang();
  const gradId = useId();
  if (points.length < 2) {
    return <div className="sp-empty">{t("Not enough history for a chart yet.", "Для графика пока мало истории.")}</div>;
  }
  const w = 800;
  const h = 220;
  const pad = 12;
  const start = points[0].ts;
  const end = points[points.length - 1].ts;
  const span = Math.max(end - start, 1);
  const values = points.map((p) => p.value);
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const vspan = Math.max(max - min, 1e-6);
  const x = (ts: number) => ((ts - start) / span) * w;
  const y = (v: number) => h - pad - ((h - pad * 2) * (v - min)) / vspan;
  const coords = points.map((p) => [x(p.ts), y(p.value)] as const);
  // numeric-policy: svg
  const line = coords.map(([cx, cy], i) => `${i ? "L" : "M"}${cx.toFixed(1)},${cy.toFixed(1)}`).join(" ");
  const zero = y(0);
  const area = `${line} L${w},${zero} L0,${zero} Z`;
  const color = mode === "drawdown" ? "#ef4444" : values[values.length - 1] >= 0 ? "#10b981" : "#ef4444";
  const last = coords[coords.length - 1];
  const steps = 6;
  const labels = Array.from({ length: steps }, (_, i) => start + (span * i) / (steps - 1));
  return (
    <div className="sp-chart">
      <span
        className={`sp-chart-chip ${mode === "drawdown" ? "neg" : signCls(values[values.length - 1])}`}
        style={{ left: `${Math.min(88, (last[0] / w) * 100)}%` }}
      >
        {fmtPct(values[values.length - 1], 2)}
      </span>
      <div className="sp-chart-plot">
        <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" role="img"
          aria-label={mode === "drawdown" ? t("Drawdown from peak", "Просадка от пика") : t("Cumulative return", "Накопленная доходность")}>
          <defs>
            <linearGradient id={gradId} x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor={color} stopOpacity={mode === "drawdown" ? 0.05 : 0.35} />
              <stop offset="100%" stopColor={color} stopOpacity={mode === "drawdown" ? 0.3 : 0} />
            </linearGradient>
          </defs>
          {[0.25, 0.5, 0.75].map((f) => (
            <line key={f} x1="0" x2={w} y1={h * f} y2={h * f} className="fund-chart-grid" />
          ))}
          <line x1="0" x2={w} y1={zero} y2={zero} className="fund-chart-base" />
          <path d={area} fill={`url(#${gradId})`} />
          <path d={line} fill="none" stroke={color} strokeWidth="2.2" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
          <line x1={last[0]} x2={last[0]} y1="0" y2={h} className="fund-chart-base" />
        </svg>
        <span className="fund-chart-dot" style={{ left: `${(last[0] / w) * 100}%`, top: `${(last[1] / h) * 100}%`, background: color, color }} />
      </div>
      <div className="sp-chart-axis mono" aria-hidden="true">
        {labels.map((ts) => (
          <span key={ts}>{new Date(ts).toLocaleDateString(lang, { day: "numeric", month: "short", timeZone: "UTC" })}</span>
        ))}
      </div>
    </div>
  );
}

function MonthlyTable({ rows }: { rows: MonthlyReturnRow[] }) {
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

export function StrategyPage({
  strategyId,
  data,
  analytics,
  onBack,
  onNavigateFund,
}: {
  strategyId: string;
  data: OverviewPayload | null;
  analytics: AnalyticsPayload | null;
  onBack: () => void;
  onNavigateFund?: () => void;
}) {
  const { t, lang } = useLang();
  const [detail, setDetail] = useState<StrategyDetailPayload | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("performance");
  const [fee, setFee] = useState<FeeMode>("net");
  const [mode, setMode] = useState<ChartMode>("return");
  const [range, setRange] = useState<Range>(0);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    let alive = true;
    setDetail(null);
    setErr(null);
    setTab("performance");
    fetch(`/api/v1/strategies/${encodeURIComponent(strategyId)}`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json() as Promise<StrategyDetailPayload>;
      })
      .then((d) => alive && setDetail(d))
      .catch((e: unknown) => alive && setErr(e instanceof Error ? e.message : String(e)));
    return () => {
      alive = false;
    };
  }, [strategyId]);

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1500);
    return () => window.clearTimeout(timer);
  }, [copied]);

  const item = useMemo(
    () => buildCatalogRows(data, analytics).find((r) => r.detailId === strategyId || r.id === strategyId) ?? null,
    [data, analytics, strategyId],
  );
  const guide = getStrategyGuide(strategyId);
  const s = detail?.summary;
  const net = fee === "net";
  const ret = net ? s?.net_returns : s?.gross_returns;
  const apy = net ? s?.net_apy : s?.gross_apy;
  const sharpe = net ? s?.sharpe_net : s?.sharpe_gross;
  const sortino = net ? s?.sortino_net : s?.sortino_gross;
  const maxDd = net ? s?.max_dd_net_pct : s?.max_dd_gross_pct;
  const monthly = (net ? s?.monthly_net : s?.monthly_gross) ?? [];
  const cap = s?.capacity;
  const readiness = s?.readiness;
  const posDays = net ? (s?.positive_days_net_pct ?? s?.positive_days_pct) : s?.positive_days_pct;
  const days = s?.days_tracked ?? s?.elapsed_days ?? null;
  const phase = detail?.series?.[0]?.phase ?? (strategyId === "testnet_alo_live" ? "live" : "paper");
  const name = item ? (lang === "ru" ? item.nameRu : item.nameEn) : (detail?.name ?? strategyId);
  const activeSleeves = useMemo(
    () => (data?.autopilot?.sleeves ?? []).filter((sl) => (num(sl.actual_weight_pct) ?? 0) >= 0.5).length,
    [data],
  );
  const groupMeta = item ? STRATEGY_GUIDE_GROUPS.find((g) => g.id === item.group) : undefined;
  const points = useMemo(
    () => strategyChartPoints(detail?.series ?? [], fee, mode, range),
    [detail, fee, mode, range],
  );
  const capPct = num(cap?.utilization_pct);
  const leverage = num(item?.currentLeverage);

  const tabs: Array<[Tab, string]> = [
    ["performance", t("Performance", "Доходность")],
    ["about", t("About", "О стратегии")],
    ["risk", t("Risks", "Риски")],
    ["pnl", t("PnL breakdown", "Структура PnL")],
    ["positions", t("Positions", "Позиции")],
    ["terms", t("Terms & updates", "Условия и история")],
  ];

  const copyLink = () => {
    navigator.clipboard?.writeText(window.location.href).then(() => setCopied(true), () => undefined);
  };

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
                <span className="sp-chip">{phase === "live" ? t("On-chain live", "Ончейн Live") : t("Paper, demo capital", "Paper, демо-капитал")}</span>
                {readiness && (
                  <span className="sp-chip">{tierLabel(readiness.tier, t)} · {fx(readiness.score_pct, 0)}/100</span>
                )}
                {days !== null && <span className="sp-chip">{fx(days, 0)} {t("days of history", "дн. истории")}</span>}
              </div>
            </div>
            <div className="sp-hero-apy">
              <div>
                <b className={signCls(apy?.all_time, 1)}>{apy?.all_time == null ? "—" : `${fmtPct(apy.all_time, 2, false)} APY`}</b>
                <span>{net ? t("Net return, annualized", "Чистая доходность, годовых") : t("Gross return, annualized", "Валовая доходность, годовых")}</span>
              </div>
              {leverage !== null && leverage > 0.05 && (
                <span className="sp-lev" title={t("Current leverage", "Текущее плечо")}>{fx(leverage, 1)}x</span>
              )}
            </div>
          </div>
          {guide && <p className="sp-tagline">{lang === "ru" ? guide.tagline.ru : guide.tagline.en}</p>}

          <div className="sp-kpis">
            <div className="sp-kpi">
              <span>
                {t("Capital", "Капитал")}
                {capPct !== null && capPct >= NEAR_FULL_CAPACITY && <em className="sp-warn-chip">{t("Nearly full", "Почти заполнен")}</em>}
              </span>
              <b>
                {fmtUsd(s?.equity_usd ?? item?.equityUsd ?? null)}
                {cap && <small> / {fmtUsd(cap.capacity_cap_usd)}</small>}
              </b>
              {capPct !== null && (
                <span className="sp-meter" title={t("Capacity used", "Загрузка ёмкости")}>
                  <i className={capPct >= NEAR_FULL_CAPACITY ? "is-full" : ""} style={{ width: `${Math.min(100, Math.max(2, capPct))}%` }} />
                </span>
              )}
            </div>
            <div className="sp-kpi">
              <span>{t("Return since start", "Доходность за всё время")}</span>
              <b className={signCls(ret?.all_time)}>{fmtPct(ret?.all_time ?? null, 2)}</b>
              <small>30{t("d", "д")} {fmtPct(ret?.["30d"] ?? null, 2)}</small>
            </div>
            <div className="sp-kpi">
              <span>{t("Sharpe ratio", "Коэф. Шарпа")}</span>
              <b>{fx(sharpe ?? null, 2)}</b>
              <small>Sortino {fx(sortino ?? null, 2)}</small>
            </div>
            <div className="sp-kpi">
              <span>{t("Max drawdown", "Макс. просадка")}</span>
              <b className={maxDd ? "neg" : ""}>{maxDd == null ? "—" : fmtPct(-Math.abs(maxDd), 2)}</b>
              <small>{t("Positive days", "Дней в плюсе")} {posDays == null ? "—" : fx(posDays, 0, "%")}</small>
            </div>
          </div>
        </section>

        <div className="sp-tabs" role="tablist" aria-label={t("Strategy sections", "Разделы стратегии")}>
          {tabs.map(([id, label]) => (
            <button key={id} type="button" role="tab" aria-selected={tab === id} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </div>

        {err && <div className="error-box">{err}</div>}
        {!detail && !err && <div className="sp-card sp-empty">{t("Loading…", "Загрузка…")}</div>}

        {detail && tab === "performance" && (
          <>
            <section className="sp-card">
              <div className="sp-card-tools">
                <div className="sp-seg" role="group" aria-label={t("Chart", "График")}>
                  <button type="button" aria-pressed={mode === "return"} onClick={() => setMode("return")}>{t("Return", "Доходность")}</button>
                  <button type="button" aria-pressed={mode === "drawdown"} onClick={() => setMode("drawdown")}>{t("Drawdown", "Просадка")}</button>
                </div>
                <div className="sp-card-tools-right">
                  <div className="sp-seg" role="group" aria-label={t("Period", "Период")}>
                    {([[7, t("7D", "7Д")], [30, t("30D", "30Д")], [90, t("90D", "90Д")], [0, t("All", "Всё")]] as Array<[Range, string]>).map(([r, l]) => (
                      <button key={r} type="button" aria-pressed={range === r} onClick={() => setRange(r)}>{l}</button>
                    ))}
                  </div>
                  <a className="sp-icon-btn" href={`/api/v1/strategies/${encodeURIComponent(strategyId)}/export.csv`}
                    download={`${strategyId}.csv`} aria-label={t("Export CSV", "Экспорт CSV")} title={t("Export CSV", "Экспорт CSV")}>
                    <DownloadSimpleIcon size={16} />
                  </a>
                </div>
              </div>
              <PerformanceChart points={points} mode={mode} />
            </section>

            <section className="sp-card">
              <div className="sp-card-tools">
                <div>
                  <h3 className="sp-card-title">{t("Monthly returns", "Помесячная доходность")}</h3>
                  <p className="sp-card-sub">
                    {t("Since launch", "С момента запуска")}{" "}
                    <span className={signCls(ret?.all_time)}>{fmtPct(ret?.all_time ?? null, 2)}</span>
                  </p>
                </div>
                <div className="sp-seg" role="group" aria-label={t("Fees", "Комиссии")}>
                  <button type="button" aria-pressed={fee === "gross"} onClick={() => setFee("gross")}>{t("Gross", "Валовая")}</button>
                  <button type="button" aria-pressed={fee === "net"} onClick={() => setFee("net")}>{t("Net", "Чистая")}</button>
                </div>
              </div>
              <MonthlyTable rows={monthly} />
            </section>
          </>
        )}

        {detail && tab === "about" && (
          <section className="sp-card">
            {guide ? <StrategyGuideBody guide={guide} /> : (
              <div className="sp-empty">{t("Plain-language description is not available yet.", "Подробное описание пока не добавлено.")}</div>
            )}
          </section>
        )}

        {detail && tab === "risk" && (
          <section className="sp-card sp-grid-2">
            <div>
              <h3 className="sp-card-title">{t("Readiness score", "Оценка готовности")}</h3>
              {readiness ? (
                <div className="sd-scores">
                  <ScoreBar k="sdAxSharpe" value={readiness.axes.sharpe} />
                  <ScoreBar k="sdAxDrawdown" value={readiness.axes.drawdown} />
                  <ScoreBar k="sdAxNeutrality" value={readiness.axes.neutrality} />
                  <ScoreBar k="sdAxExecution" value={readiness.axes.execution} />
                  <ScoreBar k="sdAxPayback" value={readiness.axes.payback} />
                  <ScoreBar k="sdAxTrack" value={readiness.axes.track_record} />
                </div>
              ) : <div className="sp-empty">{t("Not computed yet.", "Ещё не рассчитана.")}</div>}
            </div>
            <div>
              <h3 className="sp-card-title">{t("Risks and protections", "Риски и защита")}</h3>
              {guide ? (
                <>
                  <p className="sp-text">{lang === "ru" ? guide.risksAndGuards.ru : guide.risksAndGuards.en}</p>
                  <p className="sp-text muted">{lang === "ru" ? guide.neutrality.ru : guide.neutrality.en}</p>
                </>
              ) : <div className="sp-empty">—</div>}
            </div>
          </section>
        )}

        {detail && tab === "pnl" && (
          <section className="sp-card">
            {s?.pnl_bridge ? <PnlWaterfall b={s.pnl_bridge} /> : (
              <div className="sp-empty">{t("No PnL breakdown yet.", "Структура PnL пока не рассчитана.")}</div>
            )}
          </section>
        )}

        {detail && tab === "positions" && (
          <section className="sp-card"><PositionsTable rows={detail.positions} /></section>
        )}

        {detail && tab === "terms" && (
          <section className="sp-card sp-grid-2">
            <dl className="sp-facts">
              <div><dt>{t("Max leverage", "Макс. плечо")}</dt><dd>{detail.mandate.max_leverage ?? "—"}</dd></div>
              <div><dt>{t("Drawdown limit", "Лимит просадки")}</dt><dd>{detail.mandate.max_dd_pct ?? "—"}</dd></div>
              <div><dt>{t("Venue caps", "Лимиты площадок")}</dt><dd>{detail.mandate.venue_caps ?? "—"}</dd></div>
              <div><dt>{t("Redemption window", "Окно вывода")}</dt><dd>{(lang === "ru" ? detail.mandate.redemption_window_ru : detail.mandate.redemption_window_en) ?? "—"}</dd></div>
              <div><dt>{t("Fee structure", "Комиссии")}</dt><dd>{detail.mandate.fee_structure ?? "—"}</dd></div>
            </dl>
            <div>
              <h3 className="sp-card-title">{t("History of events", "История событий")}</h3>
              {detail.updates.length === 0 ? <div className="sp-empty">{t("No events yet.", "Событий пока нет.")}</div> : (
                <ul className="sd-feed">
                  {detail.updates.map((u, idx) => (
                    <li key={`${u.ts_ms}-${idx}`}>
                      <span className="mono muted">{u.observed_at_utc}</span>
                      <span className="badge">{u.category}</span>
                      <span>{lang === "ru" ? u.title_ru : u.title_en}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </section>
        )}
      </div>

      <aside className="sp-side">
        <section className="sp-card">
          <h3 className="sp-card-title">{t("In the Autopilot fund", "В Автопилот-фонде")}</h3>
          {item?.isMaster ? (
            <dl className="sp-facts">
              <div><dt>{t("Fund capital (demo)", "Капитал фонда (демо)")}</dt><dd>{fmtUsd(item.equityUsd)}</dd></div>
              <div><dt>{t("Strategies at work", "Стратегий в работе")}</dt><dd>{activeSleeves}</dd></div>
              <div><dt>{t("Expected per day", "Ожидаемо в день")}</dt><dd className={signCls(item.dailyCarryUsd)}>{fmtSignedUsd(item.dailyCarryUsd)}</dd></div>
            </dl>
          ) : item && (item.actualWeightPct ?? 0) >= 0.01 ? (
            <dl className="sp-facts">
              <div><dt>{t("Weight", "Вес")}</dt><dd>{fx(item.actualWeightPct, 1, "%")}</dd></div>
              <div><dt>{t("Allocated capital", "Выделенный капитал")}</dt><dd>{fmtUsd(item.allocationUsd)}</dd></div>
              <div><dt>{t("Expected per day", "Ожидаемо в день")}</dt><dd className={signCls(item.dailyCarryUsd)}>{fmtSignedUsd(item.dailyCarryUsd)}</dd></div>
            </dl>
          ) : (
            <p className="sp-text muted">
              {item?.isExperimental
                ? t("Runs on paper with 0% of fund capital until it proves its returns.", "Торгует на бумаге с 0% капитала фонда, пока не докажет доходность.")
                : t("Not allocated in the fund right now.", "Сейчас не получает капитал фонда.")}
            </p>
          )}
          {onNavigateFund && (
            <button type="button" className="sp-btn is-primary" onClick={onNavigateFund}>{t("Open fund", "Открыть фонд")}</button>
          )}
        </section>

        <section className="sp-card">
          <h3 className="sp-card-title">{t("Redemption & fees", "Вывод и комиссии")}</h3>
          <dl className="sp-facts">
            <div><dt>{t("Redemption window", "Окно вывода")}</dt>
              <dd>{(lang === "ru" ? detail?.mandate.redemption_window_ru : detail?.mandate.redemption_window_en) ?? "—"}</dd></div>
            <div><dt>{t("Fees", "Комиссии")}</dt><dd>{detail?.mandate.fee_structure ?? s?.fee_schedule ?? "—"}</dd></div>
            {detail?.liquidity_ladder && (
              <div><dt>{t("Withdrawable instantly", "Доступно сразу")}</dt><dd>{fx(detail.liquidity_ladder.t0_instant_pct, 0, "%")}</dd></div>
            )}
          </dl>
          <p className="sp-note">{t("Demo fund: capital is virtual, deposits are not accepted.", "Демофонд: капитал виртуальный, пополнения не принимаются.")}</p>
        </section>

        <section className="sp-card">
          <h3 className="sp-card-title">{t("Share this strategy", "Поделиться стратегией")}</h3>
          <div className="sp-share">
            <button type="button" className="sp-btn" onClick={copyLink}>
              {copied ? <CheckIcon size={16} aria-hidden="true" /> : <CopyIcon size={16} aria-hidden="true" />}
              {copied ? t("Link copied", "Ссылка скопирована") : t("Copy link", "Копировать ссылку")}
            </button>
            <a className="sp-btn" href={`/api/v1/strategies/${encodeURIComponent(strategyId)}/export.csv`} download={`${strategyId}.csv`}>
              <DownloadSimpleIcon size={16} aria-hidden="true" /> CSV
            </a>
          </div>
        </section>
      </aside>
    </div>
  );
}
