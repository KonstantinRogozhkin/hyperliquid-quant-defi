import { useMemo, useState } from "react";
import { fmtInt, fmtPct, fmtUsd } from "../helpers";
import { useLang } from "../i18n";
import { brokenLimitText } from "../portfolioLimitLabels";
import { getStrategyGuide, sleeveDisplayName } from "../strategyGuides";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import type { PortfolioDetailState, PortfolioRebalanceRecord } from "../types";
import type { SleeveWeightRow } from "./PortfolioPage";
import { RebalanceSummary } from "./RebalanceSummary";
import { GlossarySortTh } from "./SortTh";

const REBALANCES_SHOWN = 10;

/** What the portfolio is. Config descriptions are in English; for the live fund the strategy guide has the Russian text. */
export function PortfolioAbout({ description, isPrimary }: { description?: string | null; isPrimary?: boolean }) {
  const { lang } = useLang();
  const text = (lang === "ru" && isPrimary && getStrategyGuide("autopilot")?.tagline.ru) || description;
  return text ? <div className="section-sub">{text}</div> : null;
}

const v6Books: Record<string, Record<string, string>> = {
  v6_nfrc: { xs_funding_vr_paper: "NFRC · Linear EMA" },
  v6_arbitrage: { cex_dex_basis_paper: "Basis · L2" },
  v6_multi_alpha: { xs_funding_shock_paper: "Ward Cluster", xs_clv_pressure_paper: "Liquidation Wick · BTC hedge", cex_dex_basis_paper: "Basis · L2" },
};

export function PortfolioWeightsCard({
  portfolioId,
  weights,
  state,
  onOpenStrategy,
}: {
  portfolioId?: string;
  weights: SleeveWeightRow[];
  state?: PortfolioDetailState | null;
  onOpenStrategy?: (id: string) => void;
}) {
  const { t, lang } = useLang();
  const overrides = v6Books[portfolioId ?? ""];
  const spec = useMemo<Record<string, ColumnAccessor<SleeveWeightRow>>>(
    () => ({
      name: { value: (w) => overrides?.[w.name] ?? sleeveDisplayName(w.name, lang), defaultDir: "asc" },
      target: (w) => w.target_pct,
      actual: (w) => w.actual_pct,
      drift: (w) => w.drift_pct,
      allocation: (w) => w.allocation_usd,
    }),
    [lang, overrides],
  );
  const sort = useColumnSort(weights, spec, { lang });

  return (
    <section className="card" data-testid="portfolio-weights">
      <div className="section-header">
        <div>
          <h3 className="section-title">{t("Strategies inside", "Состав: стратегии и веса")}</h3>
          <RebalanceSummary risk={state?.risk_telemetry} />
        </div>
      </div>
      {weights.length ? (
        <div className="table-wrap">
          <table className="pf-table">
            <thead>
              <tr>
                <GlossarySortTh label={t("Strategy", "Стратегия")} {...sort.thProps("name")} />
                <GlossarySortTh label={t("Target", "Цель")} {...sort.thProps("target", true)} />
                <GlossarySortTh label={t("Actual", "Факт")} {...sort.thProps("actual", true)} />
                <GlossarySortTh label={t("Drift", "Отклонение")} {...sort.thProps("drift", true)} />
                <GlossarySortTh label={t("Allocation", "Капитал")} {...sort.thProps("allocation", true)} />
              </tr>
            </thead>
            <tbody>
              {sort.sorted.map((w) => (
                <tr key={w.name} data-testid={`portfolio-weight-${w.name}`}>
                  <td>
                    {overrides?.[w.name] ?? (onOpenStrategy ? (
                      <button type="button" className="pf-link" onClick={() => onOpenStrategy(w.name)}>
                        {sleeveDisplayName(w.name, lang)}
                      </button>
                    ) : (
                      sleeveDisplayName(w.name, lang)
                    ))}
                  </td>
                  <td className="num">{fmtPct(w.target_pct, 2, false)}</td>
                  <td className="num">{fmtPct(w.actual_pct, 2, false)}</td>
                  <td className="num">{fmtPct(w.drift_pct)}</td>
                  <td className="num">{fmtUsd(w.allocation_usd, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="muted">{t("No sleeve weights yet: the portfolio has not ticked.", "Весов пока нет: портфель ещё не делал тик.")}</div>
      )}
    </section>
  );
}

export function PortfolioRebalancesCard({
  rebalances,
  totalCount,
  rebalanceTime,
  rebalanceReason,
}: {
  rebalances: PortfolioRebalanceRecord[];
  totalCount?: number | null;
  rebalanceTime: (r: PortfolioRebalanceRecord) => string;
  rebalanceReason: (raw: string | null | undefined, lang: "en" | "ru") => string;
}) {
  const { t, lang } = useLang();
  const [allRebalances, setAllRebalances] = useState(false);
  const spec = useMemo<Record<string, ColumnAccessor<PortfolioRebalanceRecord>>>(
    () => ({
      time: { value: (r) => r.tick_ms ?? null, defaultDir: "desc" },
      reason: { value: (r) => rebalanceReason(r.reason, lang), defaultDir: "asc" },
      trigger: { value: (r) => rebalanceReason(r.trigger_reason, lang), defaultDir: "asc" },
      turnover: (r) => r.turnover_usd ?? null,
      max_drift: (r) => r.max_drift_pct ?? null,
      cost: (r) => r.cost_usd ?? null,
    }),
    [lang, rebalanceReason],
  );
  const sort = useColumnSort(rebalances, spec, { lang });
  const shown = allRebalances ? sort.sorted : sort.sorted.slice(0, REBALANCES_SHOWN);

  return (
    <section className="card" data-testid="portfolio-rebalances">
      <div className="section-header">
        <div>
          <h3 className="section-title">
            {t("Recent rebalances", "Последние ребалансы")} <span className="muted">({fmtInt(totalCount ?? rebalances.length)})</span>
          </h3>
          <div className="section-sub">{t("Newest first.", "Сначала новые.")}</div>
        </div>
      </div>
      {rebalances.length ? (
        <>
          <div className="table-wrap">
            <table className="pf-table">
              <thead>
                <tr>
                  <GlossarySortTh label={t("Time", "Время")} {...sort.thProps("time", true)} />
                  <GlossarySortTh label={t("Reason", "Причина")} {...sort.thProps("reason")} />
                  <GlossarySortTh label={t("Trigger", "Триггер")} {...sort.thProps("trigger")} />
                  <GlossarySortTh label={t("Turnover", "Оборот")} {...sort.thProps("turnover", true)} />
                  <GlossarySortTh label={t("Max drift", "Макс. отклонение")} {...sort.thProps("max_drift", true)} />
                  <GlossarySortTh label={t("Cost", "Затраты")} {...sort.thProps("cost", true)} />
                </tr>
              </thead>
              <tbody>
                {shown.map((r, i) => (
                  <tr key={`${r.tick_ms ?? i}-${i}`}>
                    <td className="mono">{rebalanceTime(r)}</td>
                    <td>
                      {rebalanceReason(r.reason, lang)}
                      {r.risk_limit && <span className="muted"> · {brokenLimitText(r, lang)}</span>}
                    </td>
                    <td className="muted">{rebalanceReason(r.trigger_reason, lang)}</td>
                    <td className="num">
                      {fmtUsd(r.turnover_usd, 0)} · {fmtPct(r.turnover_pct, 2, false)}
                    </td>
                    <td className="num">{fmtPct(r.max_drift_pct, 2, false)}</td>
                    <td className="num">{fmtUsd(r.cost_usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {rebalances.length > REBALANCES_SHOWN && (
            <button type="button" className="btn btn-sm" onClick={() => setAllRebalances((v) => !v)}>
              {allRebalances ? t("Show fewer", "Свернуть") : t(`Show all ${fmtInt(rebalances.length)}`, `Показать все ${fmtInt(rebalances.length)}`)}
            </button>
          )}
        </>
      ) : (
        <div className="muted">{t("No rebalances yet.", "Ребалансов пока не было.")}</div>
      )}
    </section>
  );
}
