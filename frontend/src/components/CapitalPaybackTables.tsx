import { useMemo, type ReactNode } from "react";
import { fmtCostUsd, fmtDuration, fmtPct, fmtSignedUsd, signCls } from "../helpers";
import { useLang } from "../i18n";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import { shownPnl } from "./dealKinds";
import type {
  PaybackBorosLockRow,
  PaybackClosedDealRow,
  PaybackOpenPositionRow,
  PaybackStrategyRow,
} from "../types";
import { GlossarySortTh } from "./SortTh";

function safeNum(v: unknown): number {
  return typeof v === "number" && Number.isFinite(v) ? v : 0;
}

export function PaybackStrategiesTable({
  rows,
  renderRow,
}: {
  rows: readonly PaybackStrategyRow[];
  renderRow: (row: PaybackStrategyRow) => ReactNode;
}) {
  const { lang } = useLang();
  const isRu = lang === "ru";
  const spec = useMemo<Record<string, ColumnAccessor<PaybackStrategyRow>>>(
    () => ({
      name: { value: (r) => (isRu ? r.label_ru : r.label_en), defaultDir: "asc" },
      capital: (r) => r.net_equity_usd ?? r.current_equity_usd ?? null,
      fee_budget: (r) => r.total_fee_budget_usd ?? null,
      earned: (r) => r.earned_carry_usd ?? null,
      basis: (r) => r.basis_mtm_usd ?? null,
      progress: (r) => safeNum(r.fees_recovered_pct),
      velocity: (r) => r.net_carry_per_day_usd ?? null,
      status: { value: (r) => (isRu ? r.status_ru : r.status_en), defaultDir: "asc" },
    }),
    [isRu],
  );
  const sort = useColumnSort(rows, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh k="colStratBench" {...sort.thProps("name")} />
            <GlossarySortTh k="colPbCapital" {...sort.thProps("capital", true)} />
            <GlossarySortTh k="colPbFeeBudget" {...sort.thProps("fee_budget", true)} />
            <GlossarySortTh k="colPbEarnedCarry" {...sort.thProps("earned", true)} />
            <GlossarySortTh k="colBasisMtm" {...sort.thProps("basis", true)} />
            <GlossarySortTh k="colPbProgress" {...sort.thProps("progress", true)} />
            <GlossarySortTh k="colPbVelocity" {...sort.thProps("velocity", true)} />
            <GlossarySortTh k="colPbEtaStatus" {...sort.thProps("status")} />
          </tr>
        </thead>
        <tbody>{sort.sorted.map((row) => renderRow(row))}</tbody>
      </table>
    </div>
  );
}

export function PaybackOpenDealsTable({
  rows,
  renderRow,
  emptyText,
}: {
  rows: readonly PaybackOpenPositionRow[];
  renderRow: (d: PaybackOpenPositionRow, idx: number) => ReactNode;
  emptyText?: string;
}) {
  const { lang } = useLang();
  const isRu = lang === "ru";
  const spec = useMemo<Record<string, ColumnAccessor<PaybackOpenPositionRow>>>(
    () => ({
      coin: { value: (d) => d.symbol, defaultDir: "asc" },
      strategy: { value: (d) => (isRu ? d.strategy_label_ru : d.strategy_label_en), defaultDir: "asc" },
      direction: { value: (d) => d.direction, defaultDir: "asc" },
      notional: (d) => d.notional_usd ?? null,
      fee_budget: (d) => d.entry_plus_exit_cost_usd ?? null,
      earned: (d) => shownPnl(d, d.earned_carry_usd),
      basis: (d) => shownPnl(d, d.basis_mtm_usd),
      progress: (d) => safeNum(d.payback_pct),
      velocity: (d) => d.carry_per_day_usd ?? null,
      status: { value: (d) => (isRu ? d.status_ru : d.status_en), defaultDir: "asc" },
    }),
    [isRu],
  );
  const sort = useColumnSort(rows, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh k="colCoin" {...sort.thProps("coin")} />
            <GlossarySortTh k="colStratBench" {...sort.thProps("strategy")} />
            <GlossarySortTh k="colDirection" {...sort.thProps("direction")} />
            <GlossarySortTh k="colNotional" {...sort.thProps("notional", true)} />
            <GlossarySortTh k="colPbFeeBudget" {...sort.thProps("fee_budget", true)} />
            <GlossarySortTh k="colPbEarnedCarry" {...sort.thProps("earned", true)} />
            <GlossarySortTh k="colBasisMtm" {...sort.thProps("basis", true)} />
            <GlossarySortTh k="colPbProgress" {...sort.thProps("progress", true)} />
            <GlossarySortTh k="colPbVelocity" {...sort.thProps("velocity", true)} />
            <GlossarySortTh k="colPbEtaStatus" {...sort.thProps("status")} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((d, idx) => renderRow(d, idx))}
          {rows.length === 0 && emptyText && (
            <tr>
              <td colSpan={10} className="muted">{emptyText}</td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

export function PaybackClosedDealsTable({ rows }: { rows: readonly PaybackClosedDealRow[] }) {
  const { t, lang } = useLang();
  const isRu = lang === "ru";
  const spec = useMemo<Record<string, ColumnAccessor<PaybackClosedDealRow>>>(
    () => ({
      coin: { value: (cd) => cd.symbol, defaultDir: "asc" },
      portfolio: { value: (cd) => (isRu ? cd.strategy_label_ru : cd.strategy_label_en), defaultDir: "asc" },
      closed: { value: (cd) => cd.closed_at_utc, defaultDir: "desc" },
      hold: (cd) => cd.hours_held ?? null,
      fees: (cd) => cd.round_trip_cost_usd ?? null,
      pnl: (cd) => cd.net_pnl_usd ?? null,
      payback: (cd) => (cd.paid_back ? 1 : 0),
    }),
    [isRu],
  );
  const sort = useColumnSort(rows, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh label={t("Coin", "Монета")} {...sort.thProps("coin")} />
            <GlossarySortTh label={t("Portfolio", "Портфель")} {...sort.thProps("portfolio")} />
            <GlossarySortTh label={t("Closed UTC", "Закрыта (UTC)")} {...sort.thProps("closed")} />
            <GlossarySortTh label={t("Hold", "Удержание")} {...sort.thProps("hold", true)} />
            <GlossarySortTh label={t("Round-Trip Fees", "Комиссии круга")} {...sort.thProps("fees", true)} />
            <GlossarySortTh label={t("Realized Net PnL", "Чистый итог")} {...sort.thProps("pnl", true)} />
            <GlossarySortTh label={t("Payback", "Окупаемость")} {...sort.thProps("payback", true)} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((cd, idx) => (
            <tr key={`${cd.strategy_id}-${cd.symbol}-${cd.closed_at_utc}-${idx}`}>
              <td><strong>{cd.symbol}</strong></td>
              <td>{isRu ? cd.strategy_label_ru : cd.strategy_label_en}</td>
              <td className="mono muted">{cd.closed_at_utc === "Closed" ? t("Closed", "Закрыта") : cd.closed_at_utc}</td>
              <td className="num mono">{typeof cd.hours_held === "number" ? fmtDuration(cd.hours_held, ` ${t("h", "ч")}`) : "—"}</td>
              <td className="num warn">{fmtCostUsd(cd.round_trip_cost_usd)}</td>
              <td className={`num ${signCls(cd.net_pnl_usd)}`}>{cd.net_pnl_usd !== null ? fmtSignedUsd(cd.net_pnl_usd) : "—"}</td>
              <td>
                <span className={`badge ${cd.paid_back ? "badge-ok" : "badge-warn"}`}>
                  {cd.paid_back ? t("Paid back", "Окупилась") : t("Exited early", "Выход до нуля")}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function PaybackBorosLocksTable({ rows }: { rows: readonly PaybackBorosLockRow[] }) {
  const { t, lang } = useLang();
  const isRu = lang === "ru";
  const spec = useMemo<Record<string, ColumnAccessor<PaybackBorosLockRow>>>(
    () => ({
      underlying: { value: (bl) => bl.underlying, defaultDir: "asc" },
      market: { value: (bl) => bl.symbol, defaultDir: "asc" },
      maturity: (bl) => bl.days_to_maturity ?? null,
      fixed: (bl) => bl.fixed_bid_apr_pct ?? null,
      float: (bl) => bl.floating_apr_pct ?? null,
      edge: (bl) => bl.lock_edge_pct ?? null,
      note: { value: (bl) => (isRu ? bl.note_ru : bl.note_en), defaultDir: "asc" },
    }),
    [isRu],
  );
  const sort = useColumnSort(rows, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh label={t("Underlying", "Актив")} {...sort.thProps("underlying")} />
            <GlossarySortTh label={t("Boros Market", "Рынок Boros")} {...sort.thProps("market")} />
            <GlossarySortTh label={t("Maturity", "До экспирации")} {...sort.thProps("maturity", true)} />
            <GlossarySortTh label={t("Fixed Bid APR", "Фикс. Bid APR")} {...sort.thProps("fixed", true)} />
            <GlossarySortTh label={t("Floating APR", "Плавающий APR")} {...sort.thProps("float", true)} />
            <GlossarySortTh label={t("Lock Edge", "Премия фиксации")} {...sort.thProps("edge", true)} />
            <GlossarySortTh label={t("Hedge Note", "Комментарий")} {...sort.thProps("note")} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((bl) => (
            <tr key={bl.market_id}>
              <td>
                <strong>{bl.underlying}</strong>{" "}
                {bl.held_in_spot_perp && (
                  <span className="badge badge-ok" style={{ marginLeft: 4 }}>
                    {t("Held in Spot+Perp", "В портфеле Spot+Perp")}
                  </span>
                )}
              </td>
              <td className="mono">{bl.symbol}</td>
              <td className="num mono">{fmtDuration(bl.days_to_maturity, ` ${t("d", "дн.")}`)}</td>
              <td className="num pos"><strong>{fmtPct(bl.fixed_bid_apr_pct, 2)}</strong></td>
              <td className={`num ${signCls(bl.floating_apr_pct)}`}>{fmtPct(bl.floating_apr_pct, 2)}</td>
              <td className={`num ${signCls(bl.lock_edge_pct)}`}>{fmtPct(bl.lock_edge_pct, 2)}</td>
              <td className="muted">{isRu ? bl.note_ru : bl.note_en}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
