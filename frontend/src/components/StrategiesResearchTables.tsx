import { useMemo } from "react";
import { fmtBps, fmtPct, fmtPriceUsd, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { useColumnSort, type ColumnAccessor } from "../tableSort";
import type {
  CoinAttributionRow,
  PaperPositionRow,
  PromotedAlphaPoolModel,
  SettlementStat,
  TestnetAuditRecord,
} from "../types";
import { GlossarySortTh } from "./SortTh";

export function TestnetPerCoinTable({ rows }: { rows: readonly CoinAttributionRow[] }) {
  const { t, lang } = useLang();
  const spec = useMemo<Record<string, ColumnAccessor<CoinAttributionRow>>>(
    () => ({
      coin: { value: (c) => c.coin, defaultDir: "asc" },
      pos: (c) => (Math.abs(c.position_sz) <= 1e-12 ? 0 : c.position_sz > 0 ? c.position_usd : -c.position_usd),
      lev: { value: (c) => c.leverage_mode, defaultDir: "asc" },
      fills: (c) => c.fills_count,
      maker: (c) => (c.fills_count === 0 ? null : c.maker_share_pct),
      pnl: (c) => c.net_pnl_usd,
      markout: (c) => c.vw_markout_bps,
      liq: (c) => c.liq_distance_pct,
      adl: (c) => c.adl_rank_score,
    }),
    [],
  );
  const sort = useColumnSort(rows, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh k="colCoin" {...sort.thProps("coin")} />
            <GlossarySortTh k="colPositionUsd" {...sort.thProps("pos", true)} />
            <GlossarySortTh k="colLeverage" {...sort.thProps("lev")} />
            <GlossarySortTh k="colFills" {...sort.thProps("fills", true)} />
            <GlossarySortTh k="colMakerPct" {...sort.thProps("maker", true)} />
            <GlossarySortTh k="colNetPnl" {...sort.thProps("pnl", true)} />
            <GlossarySortTh k="colVwMarkout" {...sort.thProps("markout", true)} />
            <GlossarySortTh k="colLiqDist" {...sort.thProps("liq", true)} />
            <GlossarySortTh k="colAdlRank" {...sort.thProps("adl", true)} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((c) => {
            const isFlat = Math.abs(c.position_sz) <= 1e-12;
            const isLong = c.position_sz > 1e-12;
            return (
              <tr key={c.coin}>
                <td><strong>{c.coin}</strong></td>
                <td className={`num ${isFlat ? "muted" : isLong ? "pos" : "neg"}`}>{isFlat ? t("Flat", "Закрыта") : `${isLong ? "L " : "S "}${fmtUsd(c.position_usd)}`}</td>
                <td className="mono">{c.leverage_mode}</td>
                <td className="num">{c.fills_count}</td>
                <td className={`num ${c.fills_count === 0 ? "muted" : ""}`}>{c.fills_count === 0 ? "—" : fmtPct(c.maker_share_pct, 0, false)}</td>
                <td className={`num ${signCls(c.net_pnl_usd)}`}>{fmtSignedUsd(c.net_pnl_usd)}</td>
                <td className="num">{fmtBps(c.vw_markout_bps, 1)}</td>
                <td className={`num ${(c.liq_distance_pct ?? 999) < 20 ? "warn" : ""}`}>{c.liq_distance_pct !== null ? fmtPct(c.liq_distance_pct, 1, false) : "—"}</td>
                <td className="num">{c.adl_rank_score !== null ? <span className={`badge ${c.adl_rank_score >= 2.0 ? "badge-warn" : "badge-ok"}`}>{fx(c.adl_rank_score, 2)}</span> : "—"}</td>
              </tr>
            );
          })}
          {rows.length === 0 && (
            <tr><td colSpan={9} className="muted">{t("No per-coin attribution snapshot yet.", "Снимка атрибуции по монетам пока нет.")}</td></tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

export function TestnetAuditTable({ rows }: { rows: readonly TestnetAuditRecord[] }) {
  const { t, lang } = useLang();
  const spec = useMemo<Record<string, ColumnAccessor<TestnetAuditRecord>>>(
    () => ({
      time: { value: (r) => r.observed_at_utc ?? null, defaultDir: "desc" },
      status: { value: (r) => r.status, defaultDir: "asc" },
      cancelled: (r) => r.cancelled_count,
      placed: (r) => r.placed_count,
      notional: (r) => r.total_notional_usd,
      hwm: (r) => r.high_water_mark_usd,
      violations: (r) => (r.violations ?? []).length,
    }),
    [],
  );
  const sort = useColumnSort(rows, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh k="colTimeUtc" {...sort.thProps("time")} />
            <GlossarySortTh k="colAuditStatus" {...sort.thProps("status")} />
            <GlossarySortTh k="colCancelled" {...sort.thProps("cancelled", true)} />
            <GlossarySortTh k="colPlacedAlo" {...sort.thProps("placed", true)} />
            <GlossarySortTh k="colNotional" {...sort.thProps("notional", true)} />
            <GlossarySortTh k="colHwm" {...sort.thProps("hwm", true)} />
            <GlossarySortTh k="colViolations" {...sort.thProps("violations")} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((rec, idx) => (
            <tr key={`${rec.observed_at_utc ?? idx}-${idx}`}>
              <td className="mono">{rec.observed_at_utc ?? "—"}</td>
              <td>
                <span className={`badge ${rec.status === "ok" ? "badge-ok" : rec.derisk_mode === "orphan_unwind_only" && (rec.violations ?? []).length > 0 && (rec.violations ?? []).every((v) => v.startsWith("missing_quote:")) ? "badge-warn" : "badge-danger"}`}>{rec.status}</span>
                {rec.derisk_mode && rec.derisk_mode !== "none" && <> <span className="badge badge-warn">{rec.derisk_mode}</span></>}
                {rec.event === "leg_reconciliation" && <> <span className="badge">{t("leg check", "сверка ног")}</span></>}
              </td>
              <td className="num">{rec.cancelled_count}</td>
              <td className="num">{rec.placed_count}</td>
              <td className="num">{fmtUsd(rec.total_notional_usd)}</td>
              <td className="num">{fmtUsd(rec.high_water_mark_usd)}</td>
              <td className="mono">
                {[
                  (rec.violations ?? []).length ? (rec.violations ?? []).join(", ") : "",
                  rec.blocked_isolated_coins?.length ? `${t("isolated blocked", "блок isolated")}: ${rec.blocked_isolated_coins.join(", ")}` : "",
                  rec.blocked_leverage_coins?.length ? `${t("leverage blocked", "блок плеча")}: ${rec.blocked_leverage_coins.join(", ")}` : "",
                  rec.cancel_failed_coins?.length ? `${t("cancel failed", "сбой отмены")}: ${rec.cancel_failed_coins.join(", ")}` : "",
                  rec.oracle_band_blocked_coins?.length ? `${t("oracle band blocked", "блок расх. оракула")}: ${rec.oracle_band_blocked_coins.join(", ")}` : "",
                  rec.thin_book_blocked_coins?.length ? `${t("thin book blocked", "блок тонкого стакана")}: ${rec.thin_book_blocked_coins.join(", ")}` : "",
                  rec.skipped_unquoted_coins?.length ? `${t("skipped (no BBO)", "пропущено (нет BBO)")}: ${rec.skipped_unquoted_coins.join(", ")}` : "",
                  rec.orphan_positions && Object.keys(rec.orphan_positions).length ? `${t("orphans", "сироты")}: ${Object.keys(rec.orphan_positions).join(", ")}` : "",
                  rec.foreign_coins?.length ? `${t("MM/foreign", "MM/чужие")}: ${rec.foreign_coins.join(", ")}` : "",
                ].filter(Boolean).join(" · ") || "—"}
              </td>
            </tr>
          ))}
          {rows.length === 0 && (
            <tr><td colSpan={7} className="muted">{t("No rebalance audit records yet.", "Записей аудита ребалансов пока нет.")}</td></tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

export function PromotedPoolMiniTable({ models }: { models: readonly PromotedAlphaPoolModel[] }) {
  const { t, lang } = useLang();
  const spec = useMemo<Record<string, ColumnAccessor<PromotedAlphaPoolModel>>>(
    () => ({
      model: { value: (m) => m.name, defaultDir: "asc" },
      direction: { value: (m) => m.direction, defaultDir: "asc" },
      tier: { value: (m) => (m.status === "retired" ? "retired" : m.effective_tier), defaultDir: "asc" },
      share: (m) => m.ensemble_share,
      t0: (m) => m.t0_lag1h_sharpe,
      oou: (m) => m.oou_stressed_sharpe,
      novelty: (m) => m.novelty_deg ?? null,
      live_h: (m) => m.live_hours,
      live_ret: (m) => (m.live_hours > 0 ? m.live_total_return_pct : null),
      live_dd: (m) => (m.live_hours > 0 ? m.live_max_dd_pct : null),
    }),
    [],
  );
  const sort = useColumnSort(models, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh label={t("Model", "Модель")} {...sort.thProps("model")} />
            <GlossarySortTh label={t("Direction", "Направление")} {...sort.thProps("direction")} />
            <GlossarySortTh label={t("Tier / Status", "Уровень / Статус")} {...sort.thProps("tier")} />
            <GlossarySortTh label={t("Share", "Доля")} {...sort.thProps("share", true)} />
            <GlossarySortTh label={t("T0 Lag+1h", "T0 Lag+1ч")} {...sort.thProps("t0", true)} />
            <GlossarySortTh label={t("OOU Sh", "OOU Sh")} {...sort.thProps("oou", true)} />
            <GlossarySortTh label={t("Novelty", "Новизна")} {...sort.thProps("novelty", true)} />
            <GlossarySortTh label={t("Live h", "Жив. ч")} {...sort.thProps("live_h", true)} />
            <GlossarySortTh label={t("Live Ret", "Жив. дох.")} {...sort.thProps("live_ret", true)} />
            <GlossarySortTh label={t("Live DD", "Жив. DD")} {...sort.thProps("live_dd", true)} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((m) => (
            <tr key={m.public_id}>
              <td>
                <div className="mono" style={{ fontSize: 12 }}><strong>{m.name}</strong></div>
                <div className="section-sub mono">{m.public_id}</div>
              </td>
              <td className="mono">{m.direction}</td>
              <td>
                {m.status === "retired" ? <span className="badge">{t("Retired", "Снята")}</span>
                  : m.capacity_excluded ? <span className="badge">{t("Waiting for a slot", "Ждёт места")}</span>
                  : m.quarantined ? <span className="badge badge-warn" title={m.quarantine_reason ?? undefined}>{t("Quarantined", "Карантин")}</span>
                  : <span className={`badge ${m.effective_tier === "core" ? "badge-ok" : m.effective_tier === "sandbox" ? "badge-cyan" : ""}`}>{m.effective_tier} · {m.stage_verified}</span>}
              </td>
              <td className="num">{m.ensemble_share > 0 ? fmtPct(m.ensemble_share * 100, 1, false) : "—"}</td>
              <td className="num">{fx(m.t0_lag1h_sharpe, 2)}</td>
              <td className="num">{fx(m.oou_stressed_sharpe, 2)}</td>
              <td className="num">{m.novelty_deg != null ? `${fx(m.novelty_deg, 1)}°` : "—"}</td>
              <td className="num">{fx(m.live_hours, 0)}</td>
              <td className={`num ${signCls(m.live_total_return_pct)}`}>{m.live_hours > 0 ? fmtPct(m.live_total_return_pct, 2) : "—"}</td>
              <td className="num">{m.live_hours > 0 ? fmtPct(m.live_max_dd_pct, 2, false) : "—"}</td>
            </tr>
          ))}
          {models.length === 0 && (
            <tr><td colSpan={10} className="muted">{t("Awaiting first daily promotion sync into config/promoted_alphas/.", "Ожидание первого ежедневного пополнения реестра config/promoted_alphas/.")}</td></tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

export function SettlementStudyTable({
  rows,
  verifiedSet,
  normalizeSplitLabel,
  displayTStat,
}: {
  rows: readonly SettlementStat[];
  verifiedSet: Set<SettlementStat>;
  normalizeSplitLabel: (split: string) => { isOos: boolean; label: string };
  displayTStat: (row: SettlementStat) => number | null | undefined;
}) {
  const { t, lang } = useLang();
  const spec = useMemo<Record<string, ColumnAccessor<SettlementStat>>>(
    () => ({
      strategy: { value: (r) => r.strategy, defaultDir: "asc" },
      bucket: { value: (r) => r.bucket, defaultDir: "asc" },
      split: { value: (r) => normalizeSplitLabel(r.split).label, defaultDir: "asc" },
      events: (r) => r.events,
      gross: (r) => r.mean_gross_bps,
      tstat: (r) => displayTStat(r) ?? null,
      net: (r) => r.net_maker_bps,
    }),
    [normalizeSplitLabel, displayTStat],
  );
  const sort = useColumnSort(rows, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh k="colSettleStrategy" {...sort.thProps("strategy")} />
            <GlossarySortTh k="colBucket" {...sort.thProps("bucket")} />
            <GlossarySortTh k="colSettleSplit" {...sort.thProps("split")} />
            <GlossarySortTh k="colEvents" {...sort.thProps("events", true)} />
            <GlossarySortTh k="colGross" {...sort.thProps("gross", true)} />
            <GlossarySortTh k="colTStat" {...sort.thProps("tstat", true)} />
            <GlossarySortTh k="colNetMaker" {...sort.thProps("net", true)} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((row, idx) => {
            const sp = normalizeSplitLabel(row.split);
            const rawNetCls = signCls(row.net_maker_bps);
            const netMakerCls = rawNetCls === "pos" && !verifiedSet.has(row) ? "" : rawNetCls;
            return (
              <tr key={`${row.strategy}-${row.bucket}-${idx}`}>
                <td>{row.strategy}</td>
                <td className="mono">{row.bucket}</td>
                <td><span className={`badge ${sp.isOos ? "badge-ok" : "badge-cyan"}`}>{sp.label}</span></td>
                <td className="num">{row.events}</td>
                <td className={`num ${signCls(row.mean_gross_bps)}`}>{fmtBps(row.mean_gross_bps, 2)}</td>
                <td className="num">{fx(displayTStat(row), 2)}</td>
                <td className={`num ${netMakerCls}`.trim()}>{fmtBps(row.net_maker_bps, 2)}</td>
              </tr>
            );
          })}
          {rows.length === 0 && (
            <tr><td colSpan={7} className="muted">{t("No settlement study rows loaded yet.", "Строки исследования расчётов пока не загружены.")}</td></tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

export function MetaPaperPositionsTable({ rows }: { rows: readonly PaperPositionRow[] }) {
  const { t, lang } = useLang();
  const spec = useMemo<Record<string, ColumnAccessor<PaperPositionRow>>>(
    () => ({
      coin: { value: (p) => p.coin, defaultDir: "asc" },
      hl_weight: (p) => p.hl_weight,
      cex_venue: { value: (p) => p.cex_venue ?? t("HL-only", "Только HL"), defaultDir: "asc" },
      cex_weight: (p) => num(p.cex_weight),
      last_px: (p) => num(p.last_hl_px),
      spread: (p) => num(p.l2_spread_bps),
      pnl: (p) => num(p.cum_pnl_usd),
    }),
    [t],
  );
  const sort = useColumnSort(rows, spec, { lang });

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <GlossarySortTh k="colCoin" {...sort.thProps("coin")} />
            <GlossarySortTh k="colHlWeight" {...sort.thProps("hl_weight", true)} />
            <GlossarySortTh k="colCexVenue" {...sort.thProps("cex_venue")} />
            <GlossarySortTh k="colCexWeight" {...sort.thProps("cex_weight", true)} />
            <GlossarySortTh k="colLastHlPx" {...sort.thProps("last_px", true)} />
            <GlossarySortTh k="colL2Spread" {...sort.thProps("spread", true)} />
            <GlossarySortTh k="colCumPnl" {...sort.thProps("pnl", true)} />
          </tr>
        </thead>
        <tbody>
          {sort.sorted.map((pos) => {
            const legEntries = pos.cex_legs ? Object.entries(pos.cex_legs) : [];
            const showCexWeight = num(pos.cex_weight) !== null && (Math.abs(pos.cex_weight) > 0 || Boolean(pos.cex_venue) || legEntries.length > 0);
            return (
              <tr key={pos.coin}>
                <td><strong>{pos.coin}</strong></td>
                <td className={`num ${signCls(pos.hl_weight * 100)}`}>{fmtPct(pos.hl_weight * 100, 2)}</td>
                <td>
                  {pos.cex_venue ? <span className="badge badge-cyan">{pos.cex_venue}</span> : <span className="muted">{t("HL-only", "Только HL")}</span>}
                  {legEntries.length > 1 && <div className="section-sub mono">{legEntries.map(([v, w]) => `${v} ${fmtPct(w * 100, 1)}`).join(" · ")}</div>}
                </td>
                <td className="num">{showCexWeight ? fmtPct(pos.cex_weight * 100, 2) : "—"}</td>
                <td className="num">{fmtPriceUsd(pos.last_hl_px)}</td>
                <td className="num">{fmtBps(pos.l2_spread_bps, 2)}</td>
                <td className={`num ${signCls(pos.cum_pnl_usd)}`}>{fmtSignedUsd(pos.cum_pnl_usd)}</td>
              </tr>
            );
          })}
          {rows.length === 0 && (
            <tr><td colSpan={7} className="muted">{t("No active metamodel positions matching filter.", "Нет активных позиций метамодели под этот фильтр.")}</td></tr>
          )}
        </tbody>
      </table>
    </div>
  );
}
