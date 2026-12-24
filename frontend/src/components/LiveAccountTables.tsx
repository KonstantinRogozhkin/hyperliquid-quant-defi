import { useMemo } from "react";
import { fmtGrouped, fmtPct, fmtPx, fmtSignedUsd, fmtUsd, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import type { LiveAccountPayload } from "../types";
import { GlossarySortTh } from "./SortTh";

type PosRow = LiveAccountPayload["positions"][number];
type OrderRow = LiveAccountPayload["open_orders"][number];
type FillRow = LiveAccountPayload["recent_fills"][number];

interface BalanceUnifiedRow {
  key: string;
  kind: "SPOT" | "VAULT" | "SUB";
  name: string;
  badgeCls?: string;
  badgeLabel: string;
  balance: number | null;
  locked: number | null;
  valueUsd: number;
}

function liqBufferPct(markPx: number | null, liqPx: number | null): number | null {
  if (!markPx || !liqPx || markPx <= 0 || liqPx <= 0) return null;
  return (Math.abs(markPx - liqPx) / markPx) * 100;
}

function shortAddr(addr: string): string {
  return addr.length > 10 ? `${addr.slice(0, 6)}…${addr.slice(-4)}` : addr;
}

export function WalletPositionsTable({ positions, proMode }: { positions: readonly PosRow[]; proMode: boolean }) {
  const { t, lang } = useLang();
  const spec = useMemo<Record<string, ColumnAccessor<PosRow>>>(
    () => ({
      asset: { value: (p) => p.coin, defaultDir: "asc" },
      side: { value: (p) => p.side, defaultDir: "asc" },
      notional: (p) => num(p.position_value_usd),
      entry: (p) => num(p.entry_px),
      liq: (p) => liqBufferPct(p.mark_px, p.liquidation_px),
      funding: (p) => num(p.funding_apr_pct),
      pnl: (p) => num(p.unrealized_pnl_usd),
    }),
    [],
  );
  const sort = useColumnSort(positions, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh label={t("Asset", "Актив")} {...sort.thProps("asset")} />
            <GlossarySortTh label={t("Direction", "Направление")} {...sort.thProps("side")} />
            <GlossarySortTh label={t("Notional", "Объём")} {...sort.thProps("notional", true)} />
            <GlossarySortTh label={t("Entry → Current", "Вход → Текущая")} {...sort.thProps("entry", true)} />
            <GlossarySortTh label={t("Liquidation Safety", "Запас до ликв.")} {...sort.thProps("liq", true)} />
            <GlossarySortTh label={t("Funding Rate", "Ставка фандинга")} {...sort.thProps("funding", true)} />
            <GlossarySortTh label={t("Profit (PnL)", "Прибыль (PnL)")} {...sort.thProps("pnl", true)} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((pos) => {
            const bufPct = liqBufferPct(pos.mark_px, pos.liquidation_px);
            return (
              <tr key={pos.coin}>
                <td className="mono">
                  <strong>{pos.coin}</strong>{" "}
                  {proMode && <span className="badge">{pos.leverage_type === "isolated" ? "ISO" : "CROSS"} {pos.leverage_value}x</span>}
                </td>
                <td><span className={`badge ${pos.side === "LONG" ? "badge-ok" : "badge-danger"}`}>{pos.side === "LONG" ? t("LONG", "ЛОНГ") : t("SHORT", "ШОРТ")}</span></td>
                <td className="num">{fmtUsd(pos.position_value_usd)}</td>
                <td className="num">{fmtPx(pos.entry_px)} → {fmtPx(pos.mark_px)}</td>
                <td className={`num ${bufPct !== null && bufPct < 15 ? "warn" : "pos"}`}>
                  {pos.liquidation_px ? `${bufPct !== null ? `${fmtPct(bufPct, 0, false)} ` : ""}(${fmtPx(pos.liquidation_px)})` : t("Safe", "Без ликв.")}
                </td>
                <td className={`num ${signCls(pos.funding_apr_pct)}`}>{fmtPct(pos.funding_apr_pct, 1)}</td>
                <td className={`num ${signCls(pos.unrealized_pnl_usd)}`}>{fmtSignedUsd(pos.unrealized_pnl_usd)}{pos.roe_pct !== null ? ` (${fmtPct(pos.roe_pct, 1)})` : ""}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function WalletLegacyPositionsTable({ positions }: { positions: readonly PosRow[] }) {
  const { t, lang } = useLang();
  const spec = useMemo<Record<string, ColumnAccessor<PosRow>>>(
    () => ({
      coin: { value: (p) => p.coin, defaultDir: "asc" },
      side: { value: (p) => p.side, defaultDir: "asc" },
      notional: (p) => num(p.position_value_usd),
      entry: (p) => num(p.entry_px),
      mark: (p) => num(p.mark_px),
      pnl: (p) => num(p.unrealized_pnl_usd),
    }),
    [],
  );
  const sort = useColumnSort(positions, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh label={t("Coin", "Монета")} {...sort.thProps("coin")} />
            <GlossarySortTh label={t("Side", "Сторона")} {...sort.thProps("side")} />
            <GlossarySortTh label={t("Notional", "Номинал")} {...sort.thProps("notional", true)} />
            <GlossarySortTh label={t("Entry Px", "Вход")} {...sort.thProps("entry", true)} />
            <GlossarySortTh label={t("Mark / Oracle", "Mark / Oracle")} {...sort.thProps("mark", true)} />
            <GlossarySortTh label={t("uPnL (ROE)", "uPnL (ROE)")} {...sort.thProps("pnl", true)} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((pos) => (
            <tr key={pos.coin}>
              <td className="mono"><strong>{pos.coin}</strong></td>
              <td><span className={`badge ${pos.side === "LONG" ? "badge-ok" : "badge-danger"}`}>{pos.side}</span></td>
              <td className="num">{fmtUsd(pos.position_value_usd)}</td>
              <td className="num">{fmtPx(pos.entry_px)}</td>
              <td className="num">{fmtPx(pos.mark_px)} / {fmtPx(pos.oracle_px)}</td>
              <td className={`num ${signCls(pos.unrealized_pnl_usd)}`}>{fmtSignedUsd(pos.unrealized_pnl_usd)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function WalletOpenOrdersTable({ orders }: { orders: readonly OrderRow[] }) {
  const { t, lang } = useLang();
  const spec = useMemo<Record<string, ColumnAccessor<OrderRow>>>(
    () => ({
      coin: { value: (o) => o.coin, defaultDir: "asc" },
      side: { value: (o) => o.side, defaultDir: "asc" },
      type: { value: (o) => o.order_type, defaultDir: "asc" },
      limit_px: (o) => num(o.limit_px),
      size: (o) => num(o.sz),
      notional: (o) => num(o.notional_usd),
      placed: { value: (o) => o.timestamp_utc ?? null, defaultDir: "desc" },
    }),
    [],
  );
  const sort = useColumnSort(orders, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh label={t("Coin", "Монета")} {...sort.thProps("coin")} />
            <GlossarySortTh label={t("Side", "Сторона")} {...sort.thProps("side")} />
            <GlossarySortTh label={t("Type", "Тип")} {...sort.thProps("type")} />
            <GlossarySortTh label={t("Limit Px", "Цена")} {...sort.thProps("limit_px", true)} />
            <GlossarySortTh label={t("Size", "Размер")} {...sort.thProps("size", true)} />
            <GlossarySortTh label={t("Notional", "Сумма")} {...sort.thProps("notional", true)} />
            <GlossarySortTh label={t("Placed UTC", "Время UTC")} {...sort.thProps("placed")} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((oo, idx) => (
            <tr key={String(oo.oid ?? idx)}>
              <td className="mono"><strong>{oo.coin}</strong></td>
              <td><span className={`badge ${oo.side === "BUY" ? "badge-ok" : "badge-danger"}`}>{oo.side}</span></td>
              <td>
                <span className="badge">{oo.order_type}</span>
                {oo.is_alo && <span className="badge badge-cyan" style={{ marginLeft: 4 }}>ALO</span>}
                {oo.reduce_only && <span className="badge badge-warn" style={{ marginLeft: 4 }}>Reduce-Only</span>}
              </td>
              <td className="num">{fmtPx(oo.limit_px)}</td>
              <td className="num">{oo.sz} <span className="muted">/ {oo.orig_sz}</span></td>
              <td className="num">{fmtUsd(oo.notional_usd)}</td>
              <td className="mono muted">{oo.timestamp_utc ?? "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function WalletBalancesTable({ account }: { account: LiveAccountPayload }) {
  const { t, lang } = useLang();
  const rows = useMemo<BalanceUnifiedRow[]>(
    () => [
      ...account.spot_balances.map((b) => ({
        key: `spot-${b.coin}`,
        kind: "SPOT" as const,
        name: b.coin,
        badgeLabel: "SPOT",
        balance: num(b.total),
        locked: num(b.hold),
        valueUsd: num(b.value_usd) ?? 0,
      })),
      ...account.vaults.map((v) => ({
        key: `vault-${v.vault_address}`,
        kind: "VAULT" as const,
        name: v.name,
        badgeCls: v.is_hlp ? "badge-ok" : "badge-cyan",
        badgeLabel: "VAULT",
        balance: null,
        locked: null,
        valueUsd: num(v.equity_usd) ?? 0,
      })),
      ...account.subaccounts.map((sa) => ({
        key: `sub-${sa.address}`,
        kind: "SUB" as const,
        name: sa.name,
        badgeLabel: `SUB (${shortAddr(sa.address)})`,
        balance: null,
        locked: null,
        valueUsd: num(sa.equity_usd) ?? 0,
      })),
    ],
    [account.spot_balances, account.vaults, account.subaccounts],
  );
  const spec = useMemo<Record<string, ColumnAccessor<BalanceUnifiedRow>>>(
    () => ({
      asset: { value: (r) => r.name, defaultDir: "asc" },
      balance: (r) => r.balance,
      locked: (r) => r.locked,
      value: (r) => r.valueUsd,
    }),
    [],
  );
  const sort = useColumnSort(rows, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh label={t("Asset / Vault", "Актив / Хранилище")} {...sort.thProps("asset")} />
            <GlossarySortTh label={t("Balance", "Баланс")} {...sort.thProps("balance", true)} />
            <GlossarySortTh label={t("Locked", "Заблокировано")} {...sort.thProps("locked", true)} />
            <GlossarySortTh label={t("Value USD", "Оценка USD")} {...sort.thProps("value", true)} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((r) => (
            <tr key={r.key}>
              <td className="mono">
                <strong>{r.name}</strong> <span className={`badge ${r.badgeCls ?? ""}`}>{r.badgeLabel}</span>
              </td>
              <td className="num">{r.balance === null ? "—" : fmtGrouped(r.balance, 4)}</td>
              <td className="num muted">{r.locked === null ? "—" : fmtGrouped(r.locked, 4)}</td>
              <td className="num">{fmtUsd(r.valueUsd)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function WalletRecentFillsTable({ fills }: { fills: readonly FillRow[] }) {
  const { t, lang } = useLang();
  const spec = useMemo<Record<string, ColumnAccessor<FillRow>>>(
    () => ({
      coin: { value: (f) => f.coin, defaultDir: "asc" },
      side: { value: (f) => f.dir || f.side, defaultDir: "asc" },
      px: (f) => num(f.px),
      notional: (f) => num(f.notional_usd),
      fee: (f) => num(f.fee_usd ?? f.fee_raw),
      pnl: (f) => num(f.closed_pnl_usd),
      utc: { value: (f) => f.time_utc ?? null, defaultDir: "desc" },
    }),
    [],
  );
  const sort = useColumnSort(fills, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh label={t("Coin", "Монета")} {...sort.thProps("coin")} />
            <GlossarySortTh label={t("Side", "Сторона")} {...sort.thProps("side")} />
            <GlossarySortTh label={t("Px", "Цена")} {...sort.thProps("px", true)} />
            <GlossarySortTh label={t("Notional", "Объём")} {...sort.thProps("notional", true)} />
            <GlossarySortTh label={t("Fee", "Комиссия")} {...sort.thProps("fee", true)} />
            <GlossarySortTh label={t("Closed PnL", "PnL")} {...sort.thProps("pnl", true)} />
            <GlossarySortTh label={t("UTC", "Время")} {...sort.thProps("utc")} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((fl, idx) => (
            <tr key={String(fl.tid ?? idx)}>
              <td className="mono">
                <strong>{fl.coin}</strong>{" "}
                <span className={`badge ${fl.is_maker ? "badge-cyan" : ""}`}>{fl.is_maker ? "Maker" : "Taker"}</span>
              </td>
              <td><span className={`badge ${fl.side === "BUY" ? "badge-ok" : "badge-danger"}`}>{fl.dir || fl.side}</span></td>
              <td className="num">{fmtPx(fl.px)}</td>
              <td className="num">{fmtUsd(fl.notional_usd)}</td>
              <td className="num muted">
                {fl.fee_usd !== null ? fmtUsd(fl.fee_usd, 3) : `${fmtGrouped(fl.fee_raw ?? 0, 4)} ${fl.fee_token}`}
              </td>
              <td className={`num ${signCls(fl.closed_pnl_usd, 3)}`}>{fmtSignedUsd(fl.closed_pnl_usd, 3)}</td>
              <td className="mono muted">{fl.time_utc?.slice(11, 19) ?? "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
