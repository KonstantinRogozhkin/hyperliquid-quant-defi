import { useMemo } from "react";
import { fmtBps, fmtInt, fmtPct, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import { GlossarySortTh } from "./SortTh";

export interface ApiEndpointDoc {
  method: string;
  path: string;
  auth: string;
  params?: string;
  summaryEn: string;
  summaryRu: string;
}

export function ApiEndpointsTable({ endpoints }: { endpoints: readonly ApiEndpointDoc[] }) {
  const { t, lang } = useLang();
  const authLabel = (auth: string) =>
    auth === "bearer"
      ? "Bearer"
      : auth === "bearer_or_siwe"
        ? "Bearer / SIWE"
        : auth === "siwe_cookie"
          ? "SIWE"
          : auth === "optional_bearer"
            ? t("Public / Opt. Bearer", "Публичный / опц. Bearer")
            : t("Public", "Публичный");
  const spec = useMemo<Record<string, ColumnAccessor<ApiEndpointDoc>>>(
    () => ({
      method: { value: (e) => e.method, defaultDir: "asc" },
      path: { value: (e) => e.path, defaultDir: "asc" },
      auth: { value: (e) => authLabel(e.auth), defaultDir: "asc" },
      params: { value: (e) => e.params ?? null, defaultDir: "asc" },
      desc: { value: (e) => (lang === "ru" ? e.summaryRu : e.summaryEn), defaultDir: "asc" },
    }),
    [lang], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const sort = useColumnSort(endpoints, spec, { lang });

  return (
    <div className="table-wrap" style={{ marginTop: 14 }}>
      <table>
        <thead>
          <tr>
            <GlossarySortTh label={t("Method", "Метод")} {...sort.thProps("method")} />
            <GlossarySortTh label={t("Endpoint", "Эндпоинт")} {...sort.thProps("path")} />
            <GlossarySortTh label={t("Auth", "Доступ")} {...sort.thProps("auth")} />
            <GlossarySortTh label={t("Query Params", "Параметры")} {...sort.thProps("params")} />
            <GlossarySortTh label={t("Description", "Описание")} {...sort.thProps("desc")} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((ep) => (
            <tr key={ep.path}>
              <td><code>{ep.method}</code></td>
              <td><code>{ep.path}</code></td>
              <td>{authLabel(ep.auth)}</td>
              <td className="muted" style={{ fontSize: "0.82rem" }}>{ep.params ?? "—"}</td>
              <td>{lang === "ru" ? ep.summaryRu : ep.summaryEn}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export interface DepthClipRow {
  clip_usd: number;
  exec_basis_bps: number | null;
  l2_slip_bps: number | null;
  full_fill_ok: boolean;
  net_payback_maker_h: number | null;
  net_payback_taker_h: number | null;
}

const DEPTH_SORT_SPEC: Record<string, ColumnAccessor<DepthClipRow>> = {
  clip: (c) => c.clip_usd,
  basis: (c) => c.exec_basis_bps,
  slip: (c) => c.l2_slip_bps,
  status: (c) => (c.full_fill_ok ? 1 : 0),
  maker: (c) => c.net_payback_maker_h,
  taker: (c) => c.net_payback_taker_h,
};

export function DepthClipsTable({ clips, activeClipUsd }: { clips: readonly DepthClipRow[]; activeClipUsd: number }) {
  const { t, lang } = useLang();
  const sort = useColumnSort(clips, DEPTH_SORT_SPEC, { lang });
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh label={t("Clip Size", "Размер")} {...sort.thProps("clip", true)} />
            <GlossarySortTh label={t("Exec Basis", "Базис исп.")} {...sort.thProps("basis", true)} />
            <GlossarySortTh label={t("L2 Slippage", "Проскальзывание L2")} {...sort.thProps("slip", true)} />
            <GlossarySortTh label={t("Fill Status", "Статус")} {...sort.thProps("status", true)} />
            <GlossarySortTh label={t("Maker Payback", "Окуп. Maker")} {...sort.thProps("maker", true)} />
            <GlossarySortTh label={t("Taker Payback", "Окуп. Taker")} {...sort.thProps("taker", true)} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((c) => (
            <tr key={c.clip_usd} className={c.clip_usd === activeClipUsd ? "tr-selected" : ""}>
              <td className="num mono"><strong>${fmtInt(c.clip_usd / 1000)}k</strong></td>
              <td className={`num ${signCls(c.exec_basis_bps, 1)}`}>{fmtBps(c.exec_basis_bps, 1, true)}</td>
              <td className="num muted">{fmtBps(c.l2_slip_bps, 1, true)}</td>
              <td>
                <span className={`badge ${c.full_fill_ok ? "badge-ok" : "badge-danger"}`}>
                  {c.full_fill_ok ? t("Full Fill", "Полный филл") : t("Thin Book", "Тонкий стакан")}
                </span>
              </td>
              <td className="num">{c.net_payback_maker_h !== null ? `~${fx(c.net_payback_maker_h, 1, t("h", "ч"))}` : "—"}</td>
              <td className="num">{c.net_payback_taker_h !== null ? `~${fx(c.net_payback_taker_h, 1, t("h", "ч"))}` : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const MODAL_POSITION_COLUMNS: Array<{ keys: string[]; en: string; ru: string; kind?: "usd" | "pct" | "num" }> = [
  { keys: ["base_symbol", "coin", "pair", "symbol", "name", "sleeve"], en: "Asset", ru: "Актив" },
  { keys: ["direction", "side"], en: "Structure", ru: "Структура" },
  { keys: ["leg_notional_usd", "notional_usd", "allocation_usd", "perp_notional_usd", "notional_a_usd"], en: "Notional", ru: "Объём", kind: "usd" },
  { keys: ["live_spread_apr_pct", "live_funding_apr_pct", "apr_pct", "entry_spread_apr_pct"], en: "APR", ru: "APR", kind: "pct" },
  { keys: ["hours_held"], en: "Held, h", ru: "В сделке, ч", kind: "num" },
  { keys: ["net_pnl_usd", "unrealized_pnl_usd", "pnl_usd"], en: "Net PnL", ru: "Чистый PnL", kind: "usd" },
];

function pickRec(rec: Record<string, unknown>, keys: string[]): unknown {
  for (const k of keys) if (rec[k] !== undefined && rec[k] !== null && rec[k] !== "") return rec[k];
  return undefined;
}

export function ModalPositionsTable({ rows }: { rows: Array<Record<string, unknown>> }) {
  const { lang, t } = useLang();
  const cols = useMemo(() => MODAL_POSITION_COLUMNS.filter((c) => rows.some((r) => pickRec(r, c.keys) !== undefined)), [rows]);
  const spec = useMemo(() => {
    const out: Record<string, ColumnAccessor<Record<string, unknown>>> = {};
    for (const c of MODAL_POSITION_COLUMNS) {
      out[c.en] = c.kind
        ? (r) => num(pickRec(r, c.keys))
        : { value: (r) => { const v = pickRec(r, c.keys); return v === undefined ? null : String(v); }, defaultDir: "asc" };
    }
    return out;
  }, []);
  const sort = useColumnSort(rows, spec, { lang });

  if (rows.length === 0) return <div className="dm-note">{t("No open positions right now.", "Сейчас открытых позиций нет.")}</div>;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {cols.map((c) => (
              <GlossarySortTh key={c.en} label={lang === "ru" ? c.ru : c.en} {...sort.thProps(c.en, Boolean(c.kind))} />
            ))}
          </tr>
        </thead>
        <tbody>
          {sort.sorted.slice(0, 50).map((r, i) => (
            <tr key={i}>
              {cols.map((c) => {
                const v = pickRec(r, c.keys);
                const n = num(v);
                return (
                  <td key={c.en} className={c.kind ? `num ${c.kind !== "num" ? signCls(c.kind === "usd" && c.en !== "Notional" ? n : null) : ""}` : "mono"}>
                    {v === undefined ? "—" : c.kind === "usd" ? fmtUsd(n, c.en === "Notional" ? 0 : 2) : c.kind === "pct" ? fmtPct(n, 1) : c.kind === "num" ? fx(n, 1) : String(v)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
