import { useMemo } from "react";
import { fmtPct, fmtPx, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { getStrategyGuideMeta, humanSleeveName } from "../strategyGuideMeta";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import type { PortfolioPosition } from "../types";
import type { T } from "../portfoliosHelpers";
import { GlossarySortTh } from "./SortTh";

const POSITION_COLUMNS: Array<{
  key: keyof PortfolioPosition;
  en: string;
  ru: string;
  kind: "text" | "usd" | "signed" | "px" | "pct" | "h" | "w";
}> = [
  { key: "label", en: "Asset", ru: "Актив", kind: "text" },
  { key: "side", en: "Side", ru: "Сторона", kind: "text" },
  { key: "venue", en: "Venue", ru: "Площадка", kind: "text" },
  { key: "notional_usd", en: "Notional", ru: "Объём", kind: "usd" },
  { key: "weight_pct", en: "Weight", ru: "Доля", kind: "w" },
  { key: "entry_px", en: "Entry", ru: "Вход", kind: "px" },
  { key: "mark_px", en: "Mark", ru: "Цена", kind: "px" },
  { key: "pnl_usd", en: "P&L", ru: "PnL", kind: "signed" },
  { key: "apr_pct", en: "APR", ru: "APR", kind: "pct" },
  { key: "hours_held", en: "Held", ru: "В сделке", kind: "h" },
];

function sideText(side: string | null, t: T): string {
  if (!side) return "—";
  const s = side.toLowerCase();
  if (s === "long") return t("long", "лонг");
  if (s === "short") return t("short", "шорт");
  return side;
}

/** A fund portfolio's rows are its sleeves, sent by id: show the strategy's name. A book's rows are coins. */
function assetText(label: string, lang: "en" | "ru"): string {
  return getStrategyGuideMeta(label) ? humanSleeveName(label, lang) : label;
}

export function PortfolioPositionsTable({ rows, truncated }: { rows: PortfolioPosition[]; truncated?: boolean }) {
  const { t, lang } = useLang();
  const cols = useMemo(
    () => POSITION_COLUMNS.filter((c) => rows.some((r) => r[c.key] !== null && r[c.key] !== undefined)),
    [rows],
  );
  const spec = useMemo(() => {
    const out: Record<string, ColumnAccessor<PortfolioPosition>> = {};
    for (const c of POSITION_COLUMNS) {
      out[String(c.key)] =
        c.kind === "text"
          ? {
              value: (r) =>
                c.key === "side" ? sideText(r.side, t) : c.key === "label" ? assetText(r.label, lang) : (r[c.key] as string | null | undefined),
              defaultDir: "asc",
            }
          : (r) => num(r[c.key]);
    }
    return out;
  }, [t, lang]);
  const posSort = useColumnSort(rows, spec, { lang });

  if (!rows.length) {
    return <div className="muted">{t("No open positions right now.", "Сейчас открытых позиций нет.")}</div>;
  }
  return (
    <div className="table-wrap">
      <table className="pf-positions" data-testid="portfolio-positions">
        <thead>
          <tr>
            {cols.map((c) => (
              <GlossarySortTh
                key={c.key}
                label={lang === "ru" ? c.ru : c.en}
                {...posSort.thProps(String(c.key), c.kind !== "text")}
              />
            ))}
          </tr>
        </thead>
        <tbody>
          {posSort.sorted.map((r, i) => (
            <tr key={`${r.label}-${i}`}>
              {cols.map((c) => {
                const v = r[c.key];
                if (c.kind === "text") {
                  const text = c.key === "side" ? sideText(r.side, t) : c.key === "label" ? assetText(r.label, lang) : v === null || v === undefined ? "—" : String(v);
                  const cls = c.key === "side" ? (r.side === "long" ? "pos" : r.side === "short" ? "neg" : "") : "mono";
                  return (
                    <td key={c.key} className={cls}>
                      {text}
                    </td>
                  );
                }
                const n = num(v);
                const tickOnly = r.live === false && (c.key === "mark_px" || c.key === "pnl_usd");
                const text =
                  c.kind === "usd"
                    ? fmtUsd(n, 0)
                    : c.kind === "signed"
                      ? fmtSignedUsd(n)
                      : c.kind === "px"
                        ? fmtPx(n)
                        : c.kind === "pct"
                          ? fmtPct(n, 1)
                          : c.kind === "w"
                            ? fmtPct(n, 2, false)
                            : n === null
                              ? "—"
                              : fx(n, n >= 10 ? 0 : 1, t("h", "ч"));
                return (
                  <td
                    key={c.key}
                    className={`num ${c.kind === "signed" ? signCls(n) : ""} ${tickOnly ? "muted" : ""}`}
                    title={tickOnly ? t("Last tick's price, not live", "Цена последнего тика, не живая") : undefined}
                  >
                    {text}
                    {tickOnly ? "*" : ""}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {truncated && <small className="muted">{t("Largest positions shown.", "Показаны крупнейшие позиции.")}</small>}
      {rows.some((r) => r.live === false) && (
        <small className="muted" data-testid="positions-tick-note">
          {" "}
          {t("* last tick's price: no live price for this asset right now.", "* цена последнего тика: живой цены по этому активу сейчас нет.")}
        </small>
      )}
    </div>
  );
}
