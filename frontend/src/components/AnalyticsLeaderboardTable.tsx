import {
  getLeaderboardHorizons,
  LEADERBOARD_DEFAULT_DIR,
  type LeaderboardSortKey,
  type TableSortState,
} from "../analyticsTableSort";
import type { GlossaryKey } from "../glossary";
import { fmtDuration, fmtPct, fmtPriceUsd, fmtScore, fmtUsd, fx, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { LeaderboardRow } from "../types";
import { GlossarySortTh } from "./SortTh";

const COLUMNS: Array<{ key: LeaderboardSortKey; k: GlossaryKey; num?: boolean }> = [
  { key: "name", k: "colStratBench" },
  { key: "category", k: "colCategory" },
  { key: "readiness", k: "colReadiness" },
  { key: "capacity", k: "colCapacity" },
  { key: "ret_7d", k: "col7d", num: true },
  { key: "ret_30d", k: "col30d", num: true },
  { key: "ret_ytd", k: "colYtd", num: true },
  { key: "ret_all", k: "colAllTime", num: true },
  { key: "sharpe", k: "colSharpe", num: true },
  { key: "sortino", k: "colSortino", num: true },
  { key: "max_dd", k: "colMaxDd", num: true },
  { key: "dd_recov", k: "colDdRecov", num: true },
  { key: "pos_days", k: "colPosDays", num: true },
  { key: "win_loss", k: "colWinLoss", num: true },
  { key: "share_px", k: "colSharePx", num: true },
];

export function AnalyticsLeaderboardTable({
  rows,
  feeMode,
  showMode,
  sort,
  onSort,
  catLabel,
  feeLabel,
  onSelectStrategy,
  emptyText,
}: {
  rows: LeaderboardRow[];
  feeMode: "gross" | "net";
  showMode: "returns" | "apy";
  sort: TableSortState<LeaderboardSortKey>;
  onSort: (key: LeaderboardSortKey) => void;
  catLabel: (cat: string) => string;
  feeLabel: (fs: string) => string;
  onSelectStrategy: (id: string) => void;
  emptyText?: string;
}) {
  const { t } = useLang();
  const dayUnit = t("d", "д");

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {COLUMNS.map((col) => (
              <GlossarySortTh
                key={col.key}
                k={col.k}
                num={col.num}
                active={sort?.key === col.key}
                dir={sort?.key === col.key ? sort.dir : LEADERBOARD_DEFAULT_DIR[col.key]}
                onSort={() => onSort(col.key)}
              />
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const h = getLeaderboardHorizons(r, feeMode, showMode);
            const sh = feeMode === "gross" ? r.sharpe_gross : r.sharpe_net;
            const so = feeMode === "gross" ? r.sortino_gross : r.sortino_net;
            const dd = feeMode === "gross" ? r.max_dd_gross_pct : r.max_dd_net_pct;
            const ddRec =
              feeMode === "gross"
                ? r.dd_recovery_days
                : r.dd_recovery_net_days !== undefined
                  ? r.dd_recovery_net_days
                  : r.dd_recovery_days;
            const ddUnder =
              feeMode === "gross"
                ? (r.current_underwater_days ?? 0)
                : (r.current_underwater_net_days ?? r.current_underwater_days ?? 0);
            const posDays = feeMode === "net" ? (r.positive_days_net_pct ?? r.positive_days_pct) : r.positive_days_pct;
            const winStreak =
              feeMode === "net" ? (r.longest_win_streak_net ?? r.longest_win_streak) : r.longest_win_streak;
            const lossStreak =
              feeMode === "net" ? (r.longest_loss_streak_net ?? r.longest_loss_streak) : r.longest_loss_streak;
            const sp = r.is_benchmark ? r.spot_price_usd : feeMode === "gross" ? r.share_price_gross : r.share_price_net;
            return (
              <tr key={r.id}>
                <td>
                  {r.is_benchmark ? (
                    <strong>{r.name}</strong>
                  ) : (
                    <button
                      type="button"
                      className="btn"
                      style={{ padding: "2px 8px", textAlign: "left" }}
                      onClick={() => onSelectStrategy(r.id)}
                    >
                      <strong>{r.name}</strong>
                    </button>
                  )}
                  <div className="section-sub">{feeLabel(r.fee_schedule)}</div>
                </td>
                <td>
                  <span className={`badge ${r.is_benchmark ? "badge-warn" : "badge-cyan"}`}>{catLabel(r.category)}</span>
                </td>
                <td>
                  {r.is_benchmark || !r.readiness ? (
                    <span className="muted">—</span>
                  ) : (
                    <div
                      title={`Sharpe ${r.readiness.axes.sharpe} · DD ${r.readiness.axes.drawdown} · Neutral ${r.readiness.axes.neutrality} · Exec ${r.readiness.axes.execution} · Payback ${r.readiness.axes.payback} · Track ${r.readiness.axes.track_record}`}
                    >
                      <span
                        className={`badge ${
                          r.readiness.tier === "Curated Core"
                            ? "badge-ok"
                            : r.readiness.tier === "Sandbox"
                              ? "badge-warn"
                              : ""
                        }`}
                      >
                        {r.readiness.tier === "Curated Core"
                          ? t("Curated Core", "Ядро (Curated)")
                          : r.readiness.tier === "Sandbox"
                            ? t("Sandbox", "Песочница")
                            : t("Observation", "Наблюдение")}
                      </span>{" "}
                      <span className="section-sub">{fmtScore(r.readiness.score_pct, 100)}</span>
                    </div>
                  )}
                </td>
                <td>
                  {r.is_benchmark || !r.capacity ? (
                    <span className="muted">—</span>
                  ) : (
                    <div title={r.capacity.bottleneck_note}>
                      <div className={r.capacity.utilization_pct >= 80 ? "neg" : ""}>
                        {fmtUsd(r.capacity.allocated_usd, 0)} / {fmtUsd(r.capacity.capacity_cap_usd, 0)}
                      </div>
                      <div className="section-sub">{fmtPct(r.capacity.utilization_pct, 0, false)}</div>
                    </div>
                  )}
                </td>
                {(["7d", "30d", "ytd", "all_time"] as const).map((k) => {
                  const val = h[k];
                  const cls = val === null || val === undefined ? "muted" : signCls(val, 2);
                  return (
                    <td key={k} className={`num ${cls}`}>
                      {fmtPct(val, 2, true)}
                    </td>
                  );
                })}
                <td className="num">{fx(sh, 2)}</td>
                <td className="num">{fx(so, 2)}</td>
                <td className={`num ${dd > 5 ? "neg" : ""}`}>{fmtPct(dd, 2, false)}</td>
                <td className="num">
                  {fmtDuration(ddRec, dayUnit, 1)}
                  {ddUnder > 0 ? (
                    <div className="section-sub neg">
                      {t("underwater", "под водой")} {fmtDuration(ddUnder, dayUnit, 1)}
                    </div>
                  ) : null}
                </td>
                <td className="num">{fmtPct(posDays, 1, false)}</td>
                <td className="num">
                  {winStreak !== undefined &&
                  lossStreak !== undefined &&
                  Number.isFinite(winStreak) &&
                  Number.isFinite(lossStreak)
                    ? `${fmtDuration(winStreak, dayUnit, 0)} / ${fmtDuration(lossStreak, dayUnit, 0)}`
                    : "—"}
                </td>
                <td className="num">{fmtPriceUsd(sp)}</td>
              </tr>
            );
          })}
          {rows.length === 0 && emptyText && (
            <tr>
              <td colSpan={15} className="muted">
                {emptyText}
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}
