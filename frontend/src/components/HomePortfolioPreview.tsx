import { fmtInt, fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { liveHistory, rowHoldings, rowReturnPct } from "../portfolioHistory";
import { pnlPct } from "../portfoliosHelpers";
import { isFundPortfolioId } from "../routes";
import { humanSleeveName } from "../strategyGuideMeta";
import type { PortfolioCompareRow } from "../types";
import { EquityHistoryChart } from "./EquityHistoryChart";

const COLORS = ["#8b5cf6", "#14b8a6", "#ec4899", "#2dd4bf", "#3b82f6", "#f97316"];

/** Key figures of one ranked row: the leader by default, the row under the cursor while hovering the list. */
export function HomePortfolioPreview({
  row,
  isLeader,
  placeholder,
  onOpen,
}: {
  row: PortfolioCompareRow | null;
  isLeader: boolean;
  /** Shown instead of figures while there is no row: loading or unavailable. */
  placeholder: string;
  onOpen: (id: string) => void;
}) {
  const { t, lang } = useLang();
  if (!row) {
    return (
      <section className="card home-pillar-card home-preview" data-testid="home-portfolio-preview">
        <p className="muted">{placeholder}</p>
      </section>
    );
  }
  const isPortfolio = isFundPortfolioId(row.id);
  const holdings = rowHoldings(row);
  const top = holdings.slice(0, COLORS.length);
  const equity = row.net_equity_usd ?? row.equity_usd;
  const start = num(row.starting_capital_usd);
  const earnedPct = pnlPct(row);
  const afterFees = num(row.return_pct);
  const facts: Array<{ label: string; value: string; cls?: string }> = [
    { label: t("Over Tier-0", "Сверх Tier-0"), value: fmtPct(row.excess_vs_tier0_pct), cls: signCls(row.excess_vs_tier0_pct) },
    { label: t("Max drawdown", "Макс. просадка"), value: fmtPct(row.max_drawdown_pct, 2, false) },
    { label: t("Sharpe", "Шарп"), value: num(row.sharpe) === null ? "—" : fx(row.sharpe, 1) },
    { label: t("7 days", "За 7 дней"), value: fmtPct(row.return_7d_pct), cls: signCls(row.return_7d_pct) },
    { label: t("Days running", "Дней в работе"), value: fmtInt(row.days_tracked) },
    { label: t("Days in profit", "Дней в плюсе"), value: fmtPct(row.positive_days_pct, 0, false) },
  ];
  return (
    <section className="card home-pillar-card home-preview" data-testid="home-portfolio-preview">
      <div key={row.id} className="home-preview-body">
        <div className="home-pillar-head">
          <h2 className="home-pillar-title home-preview-title" title={row.name}>
            {row.name}
          </h2>
          <span className={`badge ${isLeader ? "badge-ok" : "badge-cyan"}`}>
            {isLeader
              ? isPortfolio
                ? t("Best portfolio", "Лучший портфель")
                : t("Best strategy", "Лучшая стратегия")
              : isPortfolio
                ? t("Portfolio", "Портфель")
                : t("Strategy", "Стратегия")}
          </span>
        </div>

        <div>
          <div className="kpi-label">{t("Equity, demo account", "Капитал, демо-счёт")}</div>
          <div className="home-fund-equity">{fmtUsd(equity, 0)}</div>
          <div className={`home-fund-delta ${signCls(earnedPct)}`}>
            {fmtSignedUsd(row.pnl_usd)} ({fmtPct(earnedPct)})
            <span className="muted">
              {" "}
              · {t("Start", "Старт")} {fmtUsd(start, 0)}
              {earnedPct !== null && afterFees !== null && Math.abs(earnedPct - afterFees) >= 0.05 && (
                <> · {t("after fund fees", "после комиссий фонда")} {fmtPct(afterFees)}</>
              )}
            </span>
          </div>
        </div>

        <dl className="home-preview-facts">
          {facts.map((f) => (
            <div key={f.label}>
              <dt>{f.label}</dt>
              <dd className={`mono ${f.cls ?? ""}`}>{f.value}</dd>
            </div>
          ))}
        </dl>

        <EquityHistoryChart compact live={liveHistory(row.curve, rowReturnPct(row))} label={t(`${row.name}: return since launch`, `${row.name}: доходность с запуска`)} />

        <div className="home-alloc home-preview-alloc">
          <div className="kpi-label">{isPortfolio ? t("Strategies inside", "Состав: стратегии") : t("Largest positions", "Крупнейшие позиции")}</div>
          {top.length > 0 ? (
            <>
              <div className="home-alloc-bar" aria-hidden="true">
                {top.map((h, i) => (
                  <div key={h.name} className="home-alloc-seg" style={{ width: `${h.pct}%`, background: COLORS[i] }} />
                ))}
              </div>
              <div className="home-alloc-legend">
                {top.map((h, i) => (
                  <span key={h.name} className="home-alloc-chip">
                    <span className="home-alloc-swatch" style={{ background: COLORS[i] }} aria-hidden="true" />
                    {isPortfolio ? humanSleeveName(h.name, lang) : h.name} {fmtPct(h.pct, 0, false)}
                  </span>
                ))}
                {holdings.length > top.length && (
                  <span className="muted">{t(`and ${fmtInt(holdings.length - top.length)} more`, `и ещё ${fmtInt(holdings.length - top.length)}`)}</span>
                )}
              </div>
            </>
          ) : (
            <span className="muted">{t("No open positions right now.", "Сейчас открытых позиций нет.")}</span>
          )}
        </div>
      </div>

      <div className="home-pillar-footer">
        <span className="section-sub">{t("Real quotes and fees, virtual capital", "Реальные котировки и комиссии, виртуальный капитал")}</span>
        <button type="button" className="btn btn-sm home-cta" onClick={() => onOpen(row.id)}>
          {t("Details →", "Подробнее →")}
        </button>
      </div>
    </section>
  );
}
