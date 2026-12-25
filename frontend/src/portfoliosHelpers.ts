import { fmtInt, fx, num } from "./helpers";
import type { PortfolioCompareRow, PortfolioLivePayload } from "./types";

export type T = (en: string, ru: string) => string;

/** Order of the strategy-book subgroups: books, the fund's own CTA sleeve, Testnet, Sandbox. */
export const BOOK_GROUPS = ["book", "fund_sleeve", "live", "sandbox"] as const;

export type PortfolioSortKey =
  | "name"
  | "days_tracked"
  | "equity_usd"
  | "pnl_usd"
  | "return_pct"
  | "excess_vs_tier0_pct"
  | "return_7d_pct"
  | "sharpe"
  | "max_drawdown_pct"
  | "promotion"
  | "fund_weight_pct"
  | "positions_count"
  | "gross_exposure_usd"
  | "open_pnl_usd";

export function groupLabel(group: string, t: T): string {
  switch (group) {
    case "fund":
      return t("Fund", "Фонд");
    case "fund_sleeve":
      return t("Fund sleeve", "Рукав фонда");
    case "live":
      return t("Testnet", "Testnet");
    case "sandbox":
      return t("Sandbox", "Песочница");
    default:
      return t("Book", "Книга");
  }
}

export function statusBadge(status: string, t: T): { cls: string; text: string } {
  switch (status) {
    case "running":
      return { cls: "badge-ok", text: t("running", "работает") };
    case "paused":
      return { cls: "badge-warn", text: t("paused", "на паузе") };
    case "stale":
      return { cls: "badge-danger", text: t("no updates", "нет обновлений") };
    default:
      return { cls: "", text: "—" };
  }
}

/** Fund portfolios: the live fund `autopilot` and its virtual copies `pf_<id>`. Everything else is a strategy book. */
export function isFundPortfolio(row: Pick<PortfolioCompareRow, "group">): boolean {
  return row.group === "fund";
}

/** Subgroup of a strategy book; unknown groups fall in with the books. */
export function bookGroup(row: PortfolioCompareRow): (typeof BOOK_GROUPS)[number] {
  return (BOOK_GROUPS as readonly string[]).includes(row.group) ? (row.group as (typeof BOOK_GROUPS)[number]) : "book";
}

export function bookGroupTitle(group: (typeof BOOK_GROUPS)[number], t: T): string {
  switch (group) {
    case "fund_sleeve":
      return t("Fund sleeves", "Рукава фонда");
    case "live":
      return t("Testnet", "Testnet");
    case "sandbox":
      return t("Sandbox: research only, outside the fund", "Песочница: только исследования, вне фонда");
    default:
      return t("Books", "Книги");
  }
}

export function promotionCell(row: PortfolioCompareRow, t: T): { cls: string; text: string; title: string } {
  const p = row.promotion;
  if (!p) {
    return row.id === "autopilot"
      ? { cls: "", text: t("baseline", "база"), title: t("The live fund: the baseline of every Promotion Gate", "Живой фонд: база для каждого Promotion Gate") }
      : { cls: "", text: "—", title: "" };
  }
  if (p.ready) return { cls: "badge-ok", text: t("ready", "готов"), title: t("Passed the Promotion Gate", "Прошёл Promotion Gate") };
  return {
    cls: "badge-warn",
    text: `${fmtInt(p.days)} / ${fmtInt(p.min_days)} ${t("d", "дн")}`,
    title: t("Days compared with the live fund / days required", "Дней в сравнении с живым фондом / нужно дней"),
  };
}

/** P&L in percent of the starting capital, the figure that belongs next to the dollars. For a strategy book both are
 *  before the fund's fee model, while `return_pct` is after it. */
export function pnlPct(row: PortfolioCompareRow): number | null {
  const pnl = num(row.pnl_usd);
  const start = num(row.starting_capital_usd);
  return pnl !== null && start !== null && start > 0 ? (pnl / start) * 100 : num(row.return_pct);
}

export function ago(ms: number | null, nowMs: number, t: T): string {
  if (!ms) return "—";
  const min = Math.max(0, Math.round((nowMs - ms) / 60_000));
  if (min < 60) return t(`${min} min ago`, `${min} мин назад`);
  const h = Math.round(min / 60);
  if (h < 48) return t(`${h} h ago`, `${h} ч назад`);
  return t(`${Math.round(h / 24)} d ago`, `${Math.round(h / 24)} дн назад`);
}

/** Put live P&L, equity and position prices from `/api/v1/portfolios/live` over the tick payload. */
export function applyLive(rows: PortfolioCompareRow[], live: PortfolioLivePayload | null): PortfolioCompareRow[] {
  if (!live || !live.portfolios || Array.isArray(live.portfolios)) return rows;
  return rows.map((row) => {
    const o = live.portfolios[row.id];
    if (!o) return row;
    const byLabel = new Map(o.positions.map((p) => [p.label, p]));
    return {
      ...row,
      pnl_basis: o.pnl_basis,
      equity_usd: o.equity_usd,
      net_equity_usd: o.net_equity_usd,
      pnl_usd: o.pnl_usd,
      open_pnl_usd: o.open_pnl_usd,
      return_pct: o.return_pct,
      positions: row.positions.map((p) => {
        const lp = byLabel.get(p.label);
        if (!lp) return p;
        return lp.live ? { ...p, mark_px: lp.mark_px, pnl_usd: lp.pnl_usd, live: true } : { ...p, live: false };
      }),
    };
  });
}

export function basisBadge(basis: string | null | undefined, t: T): { cls: string; text: string; title: string } | null {
  switch (basis) {
    case "live":
      return { cls: "badge-ok", text: t("live", "живые цены"), title: t("Open positions revalued at live prices", "Открытые позиции пересчитаны по живым ценам") };
    case "partial":
      return {
        cls: "badge-warn",
        text: t("partly live", "частично живые"),
        title: t("Some positions have no live price and keep the last tick's value", "У части позиций нет живой цены, для них значение последнего тика"),
      };
    case "estimate":
      return {
        cls: "badge-warn",
        text: t("live estimate", "оценка по живым"),
        title: t("The fund's move is estimated from its sleeves' live moves", "Движение фонда оценено по живому движению его рукавов"),
      };
    default:
      return null;
  }
}

export function liveStatus(live: PortfolioLivePayload | null, t: T): { cls: string; text: string; title: string } {
  const m = live?.marks;
  if (m?.live) {
    const age = m.snapshot_age_s === null ? "" : ` · ${fx(m.snapshot_age_s, 0, t(" s", " с"))}`;
    return {
      cls: "badge-ok",
      text: `${t("Live prices", "Живые цены")}${age}`,
      title: t("Open P&L and equity follow live prices, refreshed every 5 seconds", "PnL открытых позиций и капитал идут по живым ценам, обновление каждые 5 секунд"),
    };
  }
  const reason =
    m?.state === "stale"
      ? t("the price feed has not updated", "поток цен не обновлялся")
      : m?.state === "disconnected"
        ? t("the price feed is disconnected", "поток цен отключён")
        : t("no live price feed", "нет потока живых цен");
  return {
    cls: "badge-warn",
    text: t("Prices not live", "Цены не живые"),
    title: t(`Showing the last tick's values: ${reason}`, `Показаны значения последнего тика: ${reason}`),
  };
}

export function portfolioSortValue(row: PortfolioCompareRow, key: PortfolioSortKey): number | string | null {
  if (key === "name") return row.name.toLowerCase();
  if (key === "days_tracked") return num(row.days_tracked);
  if (key === "equity_usd") return row.net_equity_usd ?? row.equity_usd;
  if (key === "promotion") {
    if (row.promotion?.ready) return 1_000_000;
    if (row.promotion) return num(row.promotion.days);
    return row.id === "autopilot" ? -1 : null;
  }
  return num(row[key]);
}

export interface CoinExposure {
  coin: string;
  long: number;
  short: number;
  net: number;
  books: string[];
}

/** Sum of signed position notionals by asset across the books (the fund's own rows are sleeves, not assets). */
export function exposureByCoin(rows: PortfolioCompareRow[]): CoinExposure[] {
  const map = new Map<string, CoinExposure>();
  for (const row of rows) {
    if (row.group === "fund") continue;
    for (const p of row.positions) {
      let signed = num(p.signed_notional_usd);
      if (signed === null) {
        const n = num(p.notional_usd);
        if (n === null || !p.side) continue;
        const side = p.side.toLowerCase();
        if (side !== "long" && side !== "short") continue;
        signed = side === "long" ? n : -n;
      }
      const hit = map.get(p.label) ?? { coin: p.label, long: 0, short: 0, net: 0, books: [] };
      if (signed >= 0) hit.long += signed;
      else hit.short += signed;
      hit.net += signed;
      if (!hit.books.includes(row.name)) hit.books.push(row.name);
      map.set(p.label, hit);
    }
  }
  return [...map.values()].sort((a, b) => Math.abs(b.net) - Math.abs(a.net));
}

const MAX_DEFAULT_LINES = 6;
const BEST_PORTFOLIOS_SHOWN = 2;
const LINE_COLORS = [
  "#10b981",
  "#38bdf8",
  "#a855f7",
  "#f59e0b",
  "#ec4899",
  "#f97316",
  "#22d3ee",
  "#84cc16",
  "#eab308",
  "#f43f5e",
  "#6366f1",
  "#14b8a6",
];

/** Lines of the comparison chart before the user picks any: the live fund, the best virtual portfolios, the fund's largest books. */
export function defaultChartIds(rows: readonly PortfolioCompareRow[]): string[] {
  const drawn = rows.filter((r) => r.status === "running" && (r.curve?.return_pct.length ?? 0) >= 2);
  const best = drawn
    .filter((r) => isFundPortfolio(r) && r.id !== "autopilot")
    .sort((a, b) => (b.return_pct ?? -Infinity) - (a.return_pct ?? -Infinity))
    .slice(0, BEST_PORTFOLIOS_SHOWN);
  const books = drawn
    .filter((r) => !isFundPortfolio(r) && (r.fund_weight_pct ?? 0) > 0)
    .sort((a, b) => (b.fund_weight_pct ?? 0) - (a.fund_weight_pct ?? 0));
  return [...drawn.filter((r) => r.id === "autopilot"), ...best, ...books].slice(0, MAX_DEFAULT_LINES).map((r) => r.id);
}

/** A row's colour goes by its place in the list; a line on the chart takes another one while that colour is in use. */
export function chartColors(rows: readonly PortfolioCompareRow[], chosen: readonly string[]): Map<string, string> {
  const colors = new Map(rows.map((r, i) => [r.id, LINE_COLORS[i % LINE_COLORS.length]]));
  const used = new Set<string>();
  for (const id of chosen) {
    const own = colors.get(id);
    if (own === undefined) continue;
    const color = used.has(own) ? LINE_COLORS.find((c) => !used.has(c)) ?? own : own;
    colors.set(id, color);
    used.add(color);
  }
  return colors;
}
