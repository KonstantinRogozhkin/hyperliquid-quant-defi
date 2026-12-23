import { fmtInt, fx } from "../helpers";
import { useLang } from "../i18n";
import type { CorrelationGrid } from "../portfolioHistory";
import { humanSleeveName } from "../strategyGuideMeta";

/** Correlations over fewer shared days than this say little: two unrelated series easily reach ±0.5. */
const RELIABLE_DAYS = 30;

/** Red for strategies that move together, blue for those that offset each other. */
function cellColor(v: number): string {
  const alpha = Math.min(0.55, Math.abs(v) * 0.6);
  return v >= 0 ? `rgba(239, 68, 68, ${alpha})` : `rgba(56, 189, 248, ${alpha})`;
}

export function CorrelationTable({ grid }: { grid: CorrelationGrid | null }) {
  const { t, lang } = useLang();
  if (!grid) {
    return (
      <div className="muted">
        {t("Fewer than two strategies with a daily history: nothing to correlate.", "Меньше двух стратегий с дневной историей: сравнивать нечего.")}
      </div>
    );
  }
  const name = (id: string) => humanSleeveName(id, lang);
  return (
    <div data-testid="correlation-table">
      <div className="table-wrap">
        <table className="corr-table">
          <thead>
            <tr>
              <th>{t("Strategy", "Стратегия")}</th>
              {grid.names.map((n, i) => (
                <th key={n} className="num" title={name(n)}>
                  {i + 1}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {grid.names.map((row, i) => (
              <tr key={row}>
                <th scope="row">
                  <span className="muted mono">{i + 1}</span> {name(row)}
                </th>
                {grid.names.map((col, j) => {
                  const v = grid.cells[i][j];
                  return (
                    <td
                      key={col}
                      className="num"
                      style={i === j || v === null ? undefined : { background: cellColor(v) }}
                      title={`${name(row)} × ${name(col)}`}
                    >
                      {i === j ? <span className="muted">1</span> : v === null ? "—" : fx(v, 2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted pf-note">
        {t(
          `1 means moving together, 0 unrelated, -1 opposite. By daily returns; the shortest pair shares ${fmtInt(grid.minDays)} days.`,
          `1 — ходят вместе, 0 — не связаны, -1 — в противофазе. По дневной доходности; у самой короткой пары ${fmtInt(grid.minDays)} общих дн.`,
        )}{" "}
        {grid.minDays < RELIABLE_DAYS && t("That is little: treat it as a rough guide.", "Это мало: считайте цифры ориентиром.")}{" "}
        {t("Reserves are left out: they have no daily result of their own.", "Резервы не показаны: у них нет собственного дневного результата.")}
      </p>
    </div>
  );
}
