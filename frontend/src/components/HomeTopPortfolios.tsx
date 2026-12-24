import { useEffect, useMemo, useState } from "react";
import { apiJson } from "../apiClient";
import { FETCH_TIMEOUT_MS, fmtInt, fmtPct, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { isFundPortfolioId, PORTFOLIO_SUB_PREFIX, routeToPath } from "../routes";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import type { PortfolioComparePayload, PortfolioCompareRow, PortfolioLivePayload, WorkspaceId } from "../types";
import { startVisiblePolling } from "../visibilityPolling";
import { HomePortfolioPreview } from "./HomePortfolioPreview";
import { MiniSpark } from "./HomeVisuals";
import { GlossarySortTh } from "./SortTh";

export const HOME_TOP_PORTFOLIOS = 20;
export const HOME_TOP_REFRESH_MS = 60_000;

/** Portfolios split capital between several strategies; a strategy book runs one strategy on its own account. */
export type TopKind = "portfolios" | "strategies";

/**
 * Running rows of one kind ranked by net return since launch, live prices over the last tick as on the compare page.
 * Sandbox and Testnet rows stay out: research sleeves never enter headline results.
 */
export function topPortfolios(
  rows: PortfolioCompareRow[],
  live: PortfolioLivePayload | null,
  kind: TopKind,
  limit = HOME_TOP_PORTFOLIOS,
): PortfolioCompareRow[] {
  return rows
    .filter((r) => r.status === "running" && r.group !== "sandbox" && r.group !== "live")
    .filter((r) => isFundPortfolioId(r.id) === (kind === "portfolios"))
    .map((r) => {
      const o = live?.portfolios?.[r.id];
      if (!o) return r;
      return {
        ...r,
        return_pct: o.return_pct ?? r.return_pct,
        pnl_usd: o.pnl_usd ?? r.pnl_usd,
        equity_usd: o.equity_usd ?? r.equity_usd,
        net_equity_usd: o.net_equity_usd ?? r.net_equity_usd,
      };
    })
    .filter((r) => num(r.return_pct) !== null)
    .sort((a, b) => (b.return_pct ?? 0) - (a.return_pct ?? 0))
    .slice(0, limit);
}

/**
 * Return since launch, % by day, for the row's trend line. Launch itself is 0%: some curves start at the first
 * day's close, so the zero point is added. The last point is the figure shown in the row, live price included.
 */
export function launchTrend(row: Pick<PortfolioCompareRow, "curve" | "return_pct">): number[] {
  const values = (row.curve?.return_pct ?? []).map(num).filter((v): v is number => v !== null);
  if (values.length === 0) return [];
  const last = num(row.return_pct);
  if (last !== null && values.length >= 1) values[values.length - 1] = last;
  return values[0] === 0 ? values : [0, ...values];
}

interface Snapshot {
  base: PortfolioComparePayload;
  live: PortfolioLivePayload | null;
}

/** Compare payload plus live overlay, refreshed while mounted. `failed` means the latest refresh did not succeed. */
function useTopPortfolios(): { snapshot: Snapshot | null; failed: boolean } {
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let current: AbortController | null = null;
    const load = async () => {
      current?.abort();
      const controller = new AbortController();
      current = controller;
      const timeoutId = window.setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
      const { signal } = controller;
      try {
        const [base, live] = await Promise.all([
          apiJson<PortfolioComparePayload>("/api/v1/portfolios", { signal }),
          // Without live prices the last tick's values stay in place.
          apiJson<PortfolioLivePayload>("/api/v1/portfolios/live", { signal }).catch(() => null),
        ]);
        if (current !== controller) return;
        if (!Array.isArray(base?.portfolios)) throw new Error("empty portfolios payload");
        setSnapshot({ base, live });
        setFailed(false);
      } catch {
        if (current === controller) setFailed(true);
      } finally {
        window.clearTimeout(timeoutId);
      }
    };
    void load();
    const stopPolling = startVisiblePolling(() => void load(), HOME_TOP_REFRESH_MS);
    return () => {
      stopPolling();
      const last = current;
      current = null;
      last?.abort();
    };
  }, []);
  return { snapshot, failed };
}

/** Ranked list plus a card of key figures: the leader by default, the pointed row while the cursor is over the block. */
export function HomeTopPortfolios({
  onNavigate,
  onOpenPortfolio,
}: {
  onNavigate: (ws: WorkspaceId, sub?: string) => void;
  /** Opens the details dialog of any row: a strategy book or a fund portfolio. */
  onOpenPortfolio?: (id: string) => void;
}) {
  const { t, lang } = useLang();
  const { snapshot, failed } = useTopPortfolios();
  const [kind, setKind] = useState<TopKind>("portfolios");
  const [pointedId, setPointedId] = useState<string | null>(null);
  const rows = snapshot ? topPortfolios(snapshot.base.portfolios, snapshot.live, kind) : [];
  const shown = rows.find((r) => r.id === pointedId) ?? rows[0] ?? null;
  // Portfolios younger than a week have no 7-day figure: no column of dashes.
  const showWeek = rows.some((r) => num(r.return_7d_pct) !== null);
  const tabs: Array<{ id: TopKind; label: string; title: string }> = [
    {
      id: "portfolios",
      label: t("Portfolios", "Портфели"),
      title: t("Capital split between several strategies", "Капитал распределён между несколькими стратегиями"),
    },
    {
      id: "strategies",
      label: t("Strategies", "Стратегии"),
      title: t("One strategy on its own demo account", "Одна стратегия на своём демо-счёте"),
    },
  ];

  const open = (id: string) => (onOpenPortfolio ? onOpenPortfolio(id) : onNavigate("portfolios"));

  // Plain clicks bubble to the row, which opens the details; fund portfolios also have a page for a new tab.
  const nameCell = (r: PortfolioCompareRow) =>
    isFundPortfolioId(r.id) ? (
      <a
        className="home-top-name"
        href={routeToPath({ workspace: "portfolios", sub: `${PORTFOLIO_SUB_PREFIX}${r.id}` })}
        title={r.name}
        onClick={(e) => {
          if (e.metaKey || e.ctrlKey || e.shiftKey) e.stopPropagation();
          else e.preventDefault();
        }}
      >
        {r.name}
      </a>
    ) : (
      <button type="button" className="home-top-name" title={r.name}>
        {r.name}
      </button>
    );

  const topSpec = useMemo<Record<string, ColumnAccessor<PortfolioCompareRow>>>(
    () => ({
      name: { value: (r) => r.name, defaultDir: "asc" },
      days: (r) => num(r.days_tracked),
      trend: (r) => {
        const pts = launchTrend(r);
        return pts.length >= 3 ? pts[pts.length - 1] : null;
      },
      week: (r) => num(r.return_7d_pct),
      since_launch: (r) => num(r.return_pct),
    }),
    [],
  );
  const topSort = useColumnSort(rows, topSpec, { lang });

  const emptyText = snapshot
    ? t("Nothing running with results yet.", "Пока нет работающих с результатом.")
    : failed
      ? t("Portfolio data is unavailable.", "Данные портфелей недоступны.")
      : t("Loading…", "Загрузка…");

  return (
    <div className="home-pillars" onMouseLeave={() => setPointedId(null)}>
      <HomePortfolioPreview row={shown} isLeader={shown !== null && shown === rows[0]} placeholder={emptyText} onOpen={open} />
      <section className="card home-pillar-card" data-testid="home-top-portfolios">
        <div className="home-pillar-head">
          <h2 className="home-pillar-title">
            {kind === "portfolios"
              ? t(`Top ${HOME_TOP_PORTFOLIOS} portfolios by return`, `Топ-${HOME_TOP_PORTFOLIOS} портфелей по доходности`)
              : t("Strategies by return", "Стратегии по доходности")}
          </h2>
          <div className="segmented" role="group" aria-label={t("What to rank", "Что показать в рейтинге")}>
            {tabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`btn btn-sm ${kind === tab.id ? "tab-active" : ""}`}
                aria-pressed={kind === tab.id}
                title={tab.title}
                onClick={() => {
                  setKind(tab.id);
                  setPointedId(null);
                }}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
        <div className="section-sub">{tabs.find((tab) => tab.id === kind)?.title}</div>

        {rows.length > 0 ? (
          <table className="home-top-table">
            <thead>
              <tr>
                <th className="num">#</th>
                <GlossarySortTh label={kind === "portfolios" ? t("Portfolio", "Портфель") : t("Strategy", "Стратегия")} {...topSort.thProps("name")} />
                <GlossarySortTh label={t("Days", "Дней")} {...topSort.thProps("days", true)} />
                <GlossarySortTh label={t("Trend", "Динамика")} {...topSort.thProps("trend", true)} />
                {showWeek && <GlossarySortTh label={t("7 days", "7 дней")} className="home-top-week" {...topSort.thProps("week", true)} />}
                <GlossarySortTh label={t("Since launch", "С запуска")} {...topSort.thProps("since_launch", true)} />
              </tr>
            </thead>
            <tbody>
              {topSort.sorted.map((r, i) => {
                const trend = launchTrend(r);
                return (
                  <tr
                    key={r.id}
                    className={`pf-row${shown?.id === r.id ? " is-focus" : ""}`}
                    onClick={() => open(r.id)}
                    onMouseEnter={() => setPointedId(r.id)}
                    onFocus={() => setPointedId(r.id)}
                  >
                    <td className="num muted">{i + 1}</td>
                    <td>{nameCell(r)}</td>
                    <td className="num muted">{fmtInt(r.days_tracked)}</td>
                    <td className="home-top-trend">
                      {trend.length < 3 ? (
                        <span className="muted">—</span>
                      ) : (
                        <MiniSpark values={trend} label={t(`${r.name}: return since launch`, `${r.name}: доходность с запуска`)} />
                      )}
                    </td>
                    {showWeek && <td className={`num home-top-week ${signCls(r.return_7d_pct)}`}>{fmtPct(r.return_7d_pct)}</td>}
                    <td className={`num ${signCls(r.return_pct)}`}>
                      <b>{fmtPct(r.return_pct)}</b>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        ) : (
          <p className="muted">{emptyText}</p>
        )}

        <div className="home-pillar-footer">
          <span className={`section-sub${failed && snapshot ? " warn" : ""}`}>
            {failed && snapshot
              ? t(`Refresh failed, data as of ${snapshot.base.generated_at_utc}`, `Не удалось обновить, данные на ${snapshot.base.generated_at_utc}`)
              : t("Demo, net of fees, not annualized. No Sandbox or Testnet", "Демо, после комиссий, не в годовых. Без песочницы и Testnet")}
          </span>
          <button
            type="button"
            className="btn btn-sm home-cta"
            onClick={() => (kind === "portfolios" ? onNavigate("portfolios") : onNavigate("strategies", "showcase"))}
          >
            {kind === "portfolios" ? t("All portfolios →", "Все портфели →") : t("All strategies →", "Все стратегии →")}
          </button>
        </div>
      </section>
    </div>
  );
}
