import type { ReactNode } from "react";
import { fmtInt, fmtPct, fmtSignedUsd } from "../helpers";
import { useLang } from "../i18n";
import type { PortfolioComparePayload, PortfolioCompareRow } from "../types";

interface Props {
  rows: PortfolioCompareRow[];
  study: PortfolioComparePayload["v6_study"];
  header: ReactNode;
  renderRow: (row: PortfolioCompareRow) => ReactNode;
}

export function FundTables({ rows, study, header, renderRow }: Props) {
  const { t } = useLang();
  const v6 = rows.filter((r) => r.id.startsWith("pf_v6_"));
  const others = rows.filter((r) => !r.id.startsWith("pf_v6_"));
  const window = study?.windows?.[String(study.days)];
  const table = (items: PortfolioCompareRow[]) => (
    <div className="table-wrap">
      <table className="pf-table">
        <thead>{header}</thead>
        <tbody>{items.map(renderRow)}</tbody>
      </table>
    </div>
  );
  return (
    <>
      <section className="card" data-testid="portfolios-fund-table">
        <div className="section-header">
          <div>
            <h3 className="section-title">{t("Fund portfolios", "Портфели фонда")}</h3>
            <div className="section-sub">
              {t(
                "The live fund and virtual portfolios. Open a portfolio to see weights, limits, risk watch and rebalances.",
                "Живой фонд и виртуальные портфели. Откройте портфель, чтобы увидеть веса, лимиты, контроль риска и ребалансы.",
              )}
            </div>
          </div>
        </div>
        {others.length ? table(others) : <div className="muted">{t("No fund portfolios match the filter.", "Под фильтр не попал ни один портфель фонда.")}</div>}
      </section>
      {v6.length > 0 && (
        <section className="card" data-testid="portfolios-v6-table">
          <div className="section-header">
            <div>
              <h3 className="section-title">{t("V6 · Virtual portfolios", "V6 · Виртуальные портфели")}</h3>
              <div className="section-sub">
                {t("Target net APR", "Целевая чистая доходность за год")} {fmtPct(study?.target_net_apr_pct ?? 27, 1, false)}
                {" · "}{t("V5 risk limits", "Лимиты риска V5")}
                {" · "}{t("Matched UTC days", "Общие полные дни UTC")} {fmtInt(study?.days ?? 0)}
                {" · "}{t("APR available after", "Расчёт годовой доходности после")} {fmtInt(study?.min_days ?? 30)} {t("days", "дней")}
                {study && !study.complete && t(" · Incomplete snapshot", " · Неполный снимок")}
              </div>
              {window && v6.map((row) => {
                const stats = window[row.id.slice(3)];
                if (stats?.net_apr_pct == null) return null;
                return <div className="section-sub" key={row.id}>{row.name} · {fmtPct(stats.net_apr_pct)} · {fmtSignedUsd(stats.delta_vs_control_usd)} {t("vs A", "к A")}</div>;
              })}
            </div>
          </div>
          {table(v6)}
        </section>
      )}
    </>
  );
}
