import { useEffect, useState } from "react";
import { apiJson } from "../apiClient";
import { FETCH_TIMEOUT_MS, fmtInt, fmtPct, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { isFundPortfolioId, PORTFOLIO_SUB_PREFIX, routeToPath } from "../routes";
import type { PortfolioComparePayload, PortfolioCompareRow, PortfolioLivePayload, WorkspaceId } from "../types";
import { startVisiblePolling } from "../visibilityPolling";
import { MiniSpark } from "./HomeVisuals";

export const HOME_TOP_PORTFOLIOS = 20;
export const HOME_TOP_REFRESH_MS = 60_000;

/**
 * Running portfolios ranked by net return since launch, live prices over the last tick as on the compare page.
 * Sandbox and Testnet rows stay out: research sleeves never enter headline results.
 */
export function topPortfolios(
  rows: PortfolioCompareRow[],
  live: PortfolioLivePayload | null,
  limit = HOME_TOP_PORTFOLIOS,
): PortfolioCompareRow[] {
  return rows
    .filter((r) => r.status === "running" && r.group !== "sandbox" && r.group !== "live")
    .map((r) => {
      const o = live?.portfolios?.[r.id];
      return o ? { ...r, return_pct: o.return_pct ?? r.return_pct } : r;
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
  if (last !== null && values.length > 1) values[values.length - 1] = last;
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

export function HomeTopPortfolios({
  onNavigate,
  onOpenPortfolio,
}: {
  onNavigate: (ws: WorkspaceId, sub?: string) => void;
  /** Opens the details dialog of any row: a strategy book or a fund portfolio. */
  onOpenPortfolio?: (id: string) => void;
}) {
  const { t } = useLang();
  const { snapshot, failed } = useTopPortfolios();
  const rows = snapshot ? topPortfolios(snapshot.base.portfolios, snapshot.live) : [];

  const kind = (r: PortfolioCompareRow) =>
    r.id === "autopilot"
      ? t("Demo fund", "Демо-фонд")
      : r.group === "fund"
        ? t("Fund variant", "Вариант фонда")
        : t("Strategy", "Стратегия");

  const open = (id: string) => (onOpenPortfolio ? onOpenPortfolio(id) : onNavigate("portfolios"));

  // Plain clicks bubble to the row, which opens the details; fund portfolios also have a page for a new tab.
  const nameCell = (r: PortfolioCompareRow) =>
    isFundPortfolioId(r.id) ? (
      <a
        className="home-top-name"
        href={routeToPath({ workspace: "portfolios", sub: `${PORTFOLIO_SUB_PREFIX}${r.id}` })}
        title={`${kind(r)}: ${r.name}`}
        onClick={(e) => {
          if (e.metaKey || e.ctrlKey || e.shiftKey) e.stopPropagation();
          else e.preventDefault();
        }}
      >
        {r.name}
      </a>
    ) : (
      <button type="button" className="home-top-name" title={`${kind(r)}: ${r.name}`}>
        {r.name}
      </button>
    );

  return (
    <section className="card home-pillar-card" data-testid="home-top-portfolios">
      <div className="home-pillar-head">
        <h2 className="home-pillar-title">
          {t(`Top ${HOME_TOP_PORTFOLIOS} portfolios by return`, `Топ-${HOME_TOP_PORTFOLIOS} портфелей по доходности`)}
        </h2>
        <span className="home-pill">{t("Paper · net of fees", "Демо · после комиссий")}</span>
      </div>

      {rows.length > 0 ? (
        <table className="home-top-table">
          <thead>
            <tr>
              <th className="num">#</th>
              <th>{t("Portfolio", "Портфель")}</th>
              <th className="num">{t("Days", "Дней")}</th>
              <th>{t("Trend", "Динамика")}</th>
              <th className="num home-top-week">{t("7 days", "7 дней")}</th>
              <th className="num">{t("Since launch", "С запуска")}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => {
              const trend = launchTrend(r);
              return (
                <tr key={r.id} className="pf-row" onClick={() => open(r.id)}>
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
                  <td className={`num home-top-week ${signCls(r.return_7d_pct)}`}>{fmtPct(r.return_7d_pct)}</td>
                  <td className={`num ${signCls(r.return_pct)}`}>
                    <b>{fmtPct(r.return_pct)}</b>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      ) : (
        <p className="muted">
          {snapshot
            ? t("No running portfolios with results yet.", "Пока нет работающих портфелей с результатом.")
            : failed
              ? t("Portfolio data is unavailable.", "Данные портфелей недоступны.")
              : t("Loading…", "Загрузка…")}
        </p>
      )}

      <div className="home-pillar-footer">
        <span className={`section-sub${failed && snapshot ? " warn" : ""}`}>
          {failed && snapshot
            ? t(`Refresh failed, data as of ${snapshot.base.generated_at_utc}`, `Не удалось обновить, данные на ${snapshot.base.generated_at_utc}`)
            : t("Not annualized; Sandbox and Testnet excluded", "Не в годовых; без песочницы и Testnet")}
        </span>
        <button type="button" className="btn btn-sm home-cta" onClick={() => onNavigate("portfolios")}>
          {t("All portfolios →", "Все портфели →")}
        </button>
      </div>
    </section>
  );
}
