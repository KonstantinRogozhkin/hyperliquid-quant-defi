import { useMemo } from "react";
import { fmtInt, fmtPct } from "../helpers";
import { useLang } from "../i18n";
import { buildPipelineDailyStats } from "../pipelineDailyStats";
import type { PromotedAlphaPoolModel } from "../types";

export function PipelineDailyStatsTable({
  models,
  selectedDate,
  onSelectDate,
}: {
  models: readonly PromotedAlphaPoolModel[];
  selectedDate: string | null;
  onSelectDate: (date: string | null) => void;
}) {
  const { t } = useLang();
  const stats = useMemo(() => buildPipelineDailyStats(models), [models]);

  if (stats.rows.length === 0) return null;

  const { totals } = stats;

  return (
    <section className="card pipe-daily-card" data-testid="pipeline-daily-stats">
      <div className="pipe-daily-head">
        <div>
          <h3 className="section-title">
            {t("Daily Pipeline Statistics", "Статистика конвейера по дням")}
          </h3>
          <div className="section-sub">
            {t(
              "Cohort breakdown by promotion date (UTC). Click a day to filter the model list below.",
              "Разбивка стратегий по дате добавления в конвейер (UTC). Нажмите на день, чтобы отфильтровать список моделей ниже.",
            )}
          </div>
        </div>

        <div className="pipe-daily-summary-pills mono">
          <span className="pipe-daily-pill">
            {t("Created", "Создано")}: <strong>{fmtInt(totals.created)}</strong>
          </span>
          <span className="pipe-daily-pill">
            {t("Shadow check", "На проверке")}: <strong>{fmtInt(totals.inCheckShadow)}</strong>
          </span>
          <span className="pipe-daily-pill">
            {t("Graduated", "Прошли")}: <strong>{fmtInt(totals.graduatedTotal)}</strong>
          </span>
          <span className="pipe-daily-pill pipe-daily-pill-ok">
            {t("Active", "В работе")}: <strong>{fmtInt(totals.inWorkActive)}</strong>
          </span>
          <span className="pipe-daily-pill">
            {t("Retired", "Сняты")}: <strong>{fmtInt(totals.retired)}</strong>
          </span>
          {selectedDate && (
            <button
              type="button"
              className="btn btn-sm"
              data-testid="pipeline-daily-clear-date"
              onClick={() => onSelectDate(null)}
            >
              {t(`Clear ${selectedDate} ×`, `Сбросить ${selectedDate} ×`)}
            </button>
          )}
        </div>
      </div>

      <div className="table-wrap pipe-daily-table-wrap">
        <table className="table pipe-daily-table" aria-label={t("Daily pipeline statistics", "Статистика конвейера по дням")}>
          <thead>
            <tr>
              <th>{t("Date (UTC)", "Дата (UTC)")}</th>
              <th className="num">{t("Created", "Создано")}</th>
              <th className="num">{t("Forward 1d+", "Форвард 1д+")}</th>
              <th className="num">{t("In Check (Shadow)", "На проверке (Shadow)")}</th>
              <th className="num">{t("Graduated (SB / Core)", "Прошли (SB / Core)")}</th>
              <th className="num">{t("Active in Pool", "В работе")}</th>
              <th className="num">{t("Quarantine / Queue", "Карантин / Очередь")}</th>
              <th className="num">{t("Retired", "Сняты")}</th>
              <th className="num">{t("Active %", "В работе %")}</th>
            </tr>
          </thead>
          <tbody>
            {stats.rows.map((row) => {
              const isSelected = selectedDate === row.date;
              const blocked = row.quarantined + row.waiting;
              return (
                <tr
                  key={row.date}
                  data-testid={`pipeline-daily-row-${row.date}`}
                  className={`pipe-daily-row ${isSelected ? "pipe-daily-row-active" : ""}`}
                  onClick={() => onSelectDate(isSelected ? null : row.date)}
                >
                  <td className="mono">
                    <strong>{row.date}</strong>
                  </td>
                  <td className="num mono">{fmtInt(row.created)}</td>
                  <td className="num mono">{fmtInt(row.oosPassed)}</td>
                  <td className="num mono">
                    {row.inCheckShadow > 0 ? (
                      <span className="pipe-daily-amber">{fmtInt(row.inCheckShadow)}</span>
                    ) : (
                      <span className="muted">0</span>
                    )}
                  </td>
                  <td className="num mono">
                    {row.graduatedTotal > 0 ? (
                      <span className="pos">
                        {fmtInt(row.graduatedSandbox)} / {fmtInt(row.graduatedCore)}
                      </span>
                    ) : (
                      <span className="muted">0 / 0</span>
                    )}
                  </td>
                  <td className="num mono">
                    {row.inWorkActive > 0 ? (
                      <span className="pos">
                        <strong>{fmtInt(row.inWorkActive)}</strong>
                        {row.firingSignals > 0 && row.firingSignals < row.inWorkActive && (
                          <span className="pipe-daily-sub muted">
                            {" "}({fmtInt(row.firingSignals)} {t("live", "сигн.")})
                          </span>
                        )}
                      </span>
                    ) : (
                      <span className="muted">0</span>
                    )}
                  </td>
                  <td className="num mono">
                    {blocked > 0 ? (
                      <span className="neg">{fmtInt(blocked)}</span>
                    ) : (
                      <span className="muted">0</span>
                    )}
                  </td>
                  <td className="num mono muted">{fmtInt(row.retired)}</td>
                  <td className="num mono">
                    <span className={row.retentionPct > 0 ? "pos" : "muted"}>
                      {fmtPct(row.retentionPct, 0, false)}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
          <tfoot>
            <tr className="pipe-daily-total" data-testid="pipeline-daily-row-total">
              <td>
                <strong>{t(`Total (${fmtInt(stats.rows.length)}d)`, `Итого (${fmtInt(stats.rows.length)} дн.)`)}</strong>
              </td>
              <td className="num mono"><strong>{fmtInt(totals.created)}</strong></td>
              <td className="num mono"><strong>{fmtInt(totals.oosPassed)}</strong></td>
              <td className="num mono"><strong>{fmtInt(totals.inCheckShadow)}</strong></td>
              <td className="num mono">
                <strong>{fmtInt(totals.graduatedSandbox)} / {fmtInt(totals.graduatedCore)}</strong>
              </td>
              <td className="num mono pos"><strong>{fmtInt(totals.inWorkActive)}</strong></td>
              <td className="num mono"><strong>{fmtInt(totals.quarantined + totals.waiting)}</strong></td>
              <td className="num mono muted"><strong>{fmtInt(totals.retired)}</strong></td>
              <td className="num mono"><strong>{fmtPct(totals.retentionPct, 0, false)}</strong></td>
            </tr>
          </tfoot>
        </table>
      </div>
    </section>
  );
}
