import { useEffect, useMemo, useRef, useState } from "react";
import { apiFetch } from "../apiClient";
import { fmtBps, fmtPct, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { decodeReason, splitReasons } from "../scannerReasons";
import type {
  Hip3PersistenceRow,
  PositionSpreadPayload,
  ScannerFundingPoint,
  ScannerHistoryPoint,
  ScannerPairPayload,
  SpotPerpOpportunity,
} from "../types";
import { startVisiblePolling } from "../visibilityPolling";
import {
  BpsValue,
  KpiCell,
  LegChip,
  RANGE_MS,
  SPREAD_POLL_MS,
  SpreadChart,
  buildModel,
  fmtTs,
  parseLegs,
  type RangeKey,
} from "./PositionSpreadModal";
import { InfoTip, Tip } from "./Tooltip";

const C_GOOD = "#10b981";
const C_BAD = "#ef4444";
const C_AVG = "#e2e8f0";
const C_SCANNER = "#f59e0b";
const C_GRID = "#1e293b";
const C_AXIS = "#94a3b8";

function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/** Rolling time-window mean (trailing `windowMs`). */
export function rollingMean(points: Array<{ ts_ms: number; v: number }>, windowMs: number): number[] {
  const out: number[] = [];
  let start = 0;
  let sum = 0;
  for (let i = 0; i < points.length; i++) {
    sum += points[i].v;
    while (points[start].ts_ms < points[i].ts_ms - windowMs + 1) {
      sum -= points[start].v;
      start++;
    }
    out.push(sum / (i - start + 1));
  }
  return out;
}

/** `history` is the whole loaded series: the 24h mean at the left edge needs hours before the visible range. */
export function FundingChart({ funding, history = funding, scanner }: { funding: ScannerFundingPoint[]; history?: ScannerFundingPoint[]; scanner: ScannerHistoryPoint[] }) {
  const { t } = useLang();
  const [hover, setHover] = useState<number | null>(null);
  const W = 760;
  const H = 170;
  const PL = 64;
  const PR = 14;
  const PT = 8;
  const PB = 22;

  const t0 = funding[0].ts_ms;
  const t1 = Math.max(funding[funding.length - 1].ts_ms, t0 + 1);
  const sx = (ms: number) => PL + ((W - PL - PR) * (ms - t0)) / (t1 - t0);
  const avg = rollingMean(history.map((p) => ({ ts_ms: p.ts_ms, v: p.net_apr_pct })), 24 * 3_600_000).slice(-funding.length);
  const scan = scanner.filter((p) => p.spread_apr_pct !== null && p.ts_ms >= t0 && p.ts_ms <= t1);

  // Robust y-domain: hourly funding spikes can be ±1000% APR, so clip to the 3rd–97th percentile and mark clipped bars.
  const all = [...funding.map((p) => p.net_apr_pct), ...avg, ...scan.map((p) => p.spread_apr_pct as number)].sort((a, b) => a - b);
  let lo = Math.min(0, quantile(all, 0.03));
  let hi = Math.max(0, quantile(all, 0.97));
  if (!(hi > lo)) {
    hi = lo + 1;
  }
  const pad = (hi - lo) * 0.08;
  lo -= pad;
  hi += pad;
  const sy = (v: number) => PT + (H - PT - PB) * (1 - (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo));
  const zeroY = sy(0);
  const barW = Math.max(1, (W - PL - PR) / funding.length - 1);

  const linePath = (pts: Array<[number, number]>) =>
    // numeric-policy: svg
    pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * W;
    let best = 0;
    let bestD = Infinity;
    funding.forEach((p, i) => {
      const d = Math.abs(sx(p.ts_ms) - x);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    });
    setHover(best);
  };

  const hp = hover !== null ? funding[hover] : null;
  const tipLeftPct = hp ? (sx(hp.ts_ms) / W) * 100 : 0;
  const ticks = [lo, (lo + hi) / 2, hi];

  return (
    <div className="dm-chart-wrap">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="chart-svg dm-chart"
        role="img"
        aria-label={t("Hourly net funding", "Почасовой чистый фандинг")}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
      >
        {ticks.map((v, i) => (
          <g key={i}>
            <line x1={PL} x2={W - PR} y1={sy(v)} y2={sy(v)} stroke={C_GRID} />
            <text x={PL - 6} y={sy(v) + 3} textAnchor="end" fill={C_AXIS} fontSize="10" fontFamily="monospace">
              {fmtPct(v, Math.abs(hi - lo) < 20 ? 1 : 0)}
            </text>
          </g>
        ))}
        <line x1={PL} x2={W - PR} y1={zeroY} y2={zeroY} stroke="#475569" />
        {funding.map((p, i) => {
          const y = sy(p.net_apr_pct);
          const clipped = p.net_apr_pct > hi || p.net_apr_pct < lo;
          return (
            <rect
              key={p.ts_ms}
              x={sx(p.ts_ms) - barW / 2}
              y={Math.min(y, zeroY)}
              width={barW}
              height={Math.max(1, Math.abs(zeroY - y))}
              fill={p.net_apr_pct >= 0 ? C_GOOD : C_BAD}
              opacity={hover === i ? 0.95 : clipped ? 0.85 : 0.55}
            />
          );
        })}
        {scan.length >= 2 && (
          <path
            d={linePath(scan.map((p) => [sx(p.ts_ms), sy(p.spread_apr_pct as number)]))}
            fill="none"
            stroke={C_SCANNER}
            strokeWidth={1.6}
            strokeDasharray="5 3"
          />
        )}
        <path
          d={linePath(funding.map((p, i) => [sx(p.ts_ms), sy(avg[i])]))}
          fill="none"
          stroke={C_AVG}
          strokeWidth={2.2}
          strokeLinejoin="round"
        />
        {[t0, (t0 + t1) / 2, t1].map((ms, i) => (
          <text
            key={i}
            x={sx(ms)}
            y={H - 6}
            textAnchor={i === 0 ? "start" : i === 2 ? "end" : "middle"}
            fill={C_AXIS}
            fontSize="10"
            fontFamily="monospace"
          >
            {fmtTs(ms)}
          </text>
        ))}
        {hp && <line x1={sx(hp.ts_ms)} x2={sx(hp.ts_ms)} y1={PT} y2={H - PB} stroke="#cbd5e1" opacity={0.5} pointerEvents="none" />}
      </svg>
      {hp && hover !== null && (
        <div
          className="dm-tooltip"
          style={{ left: `${tipLeftPct}%`, transform: tipLeftPct > 60 ? "translateX(calc(-100% - 12px))" : "translateX(12px)" }}
        >
          <div className="muted">{fmtTs(hp.ts_ms)} UTC</div>
          <div className={hp.net_apr_pct >= 0 ? "pos" : "neg"}>
            {t("Net", "Чистый")} {fmtPct(hp.net_apr_pct, 1)}
          </div>
          {(hp.short_apr_pct !== null || hp.long_apr_pct !== null) && (
            <div>
              {hp.short_apr_pct !== null && <>▼ Short {fmtPct(hp.short_apr_pct, 1)}</>}
              {hp.short_apr_pct !== null && hp.long_apr_pct !== null && " · "}
              {hp.long_apr_pct !== null && <>▲ Long {fmtPct(hp.long_apr_pct, 1)}</>}
            </div>
          )}
          <div className="muted">
            {t("24h avg", "Среднее 24ч")} {fmtPct(avg[hover], 1)}
          </div>
        </div>
      )}
    </div>
  );
}

function toSpreadPayload(d: ScannerPairPayload): PositionSpreadPayload {
  const last = d.points[d.points.length - 1];
  return {
    strategy_id: "scanner",
    symbol: d.base_symbol,
    kind: "same_asset",
    direction: d.direction,
    opened_ms: null,
    observed_at_ms: d.observed_at_ms,
    interval: "1h",
    legs: d.legs.map((l) => ({
      ...l,
      entry_px: null,
      last_px: last ? (l.side === "long" ? last.long_px : last.short_px) : null,
    })),
    points: d.points,
    entry_spread_bps: d.stats.basis_mean_bps,
    current_spread_bps: d.stats.basis_now_bps,
    spread_change_bps: null,
    entry_z: null,
    sources: [],
    warnings: d.warnings,
  };
}

export function ScannerPairModal({
  kind,
  base,
  persist,
  spot,
  legs: selectedLegs,
  source,
  liveApr,
  onClose,
  onPrev,
  onNext,
  position,
}: {
  kind: "hip3" | "spot_perp";
  base: string;
  persist?: Hip3PersistenceRow | null;
  spot?: SpotPerpOpportunity | null;
  /** Exact HIP-3 pair of the clicked row, so a live row never resolves to an older persistence pair. */
  legs?: { short: string; long: string } | null;
  source?: "persistence" | "live";
  /** Current spread APR of the clicked live-scan row (shown before history loads). */
  liveApr?: number | null;
  onClose: () => void;
  onPrev?: () => void;
  onNext?: () => void;
  position?: { index: number; total: number };
}) {
  const { lang, t, g } = useLang();
  const [data, setData] = useState<ScannerPairPayload | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [range, setRange] = useState<RangeKey>("7d");
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    setData(null);
    setErr(null);
    let unmounted = false;
    let seq = 0;
    let activeCtrl: AbortController | null = null;
    const qs = new URLSearchParams({ kind, base });
    if (selectedLegs) { qs.set("short", selectedLegs.short); qs.set("long", selectedLegs.long); }
    if (source) qs.set("source", source);
    const load = () => {
      activeCtrl?.abort();
      const ctrl = new AbortController();
      activeCtrl = ctrl;
      const mySeq = ++seq;
      void apiFetch(`/api/v1/scanner/pair-history?${qs.toString()}`, { signal: ctrl.signal })
        .then((r) => (r.ok ? (r.json() as Promise<ScannerPairPayload>) : Promise.reject(new Error(r.status === 404 ? "not_found" : `HTTP ${r.status}`))))
        .then((d) => { if (!unmounted && !ctrl.signal.aborted && mySeq === seq) { setData(d); setErr(null); } })
        .catch((e: unknown) => { if (!unmounted && !ctrl.signal.aborted && mySeq === seq) setErr(e instanceof Error ? e.message : String(e)); });
    };
    load();
    const stopPolling = startVisiblePolling(load, SPREAD_POLL_MS);
    return () => { unmounted = true; activeCtrl?.abort(); stopPolling(); };
  }, [kind, base, selectedLegs?.short, selectedLegs?.long, source]);

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") onClose();
      else if (ev.key === "ArrowLeft" && onPrev) onPrev();
      else if (ev.key === "ArrowRight" && onNext) onNext();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, onPrev, onNext]);

  useEffect(() => {
    closeRef.current?.focus();
  }, []);

  const spreadPayload = useMemo(() => (data && data.points.length >= 2 ? toSpreadPayload(data) : null), [data]);
  const model = useMemo(() => (spreadPayload ? buildModel(spreadPayload, RANGE_MS[range]) : null), [spreadPayload, range]);
  const fundingInRange = useMemo(() => {
    if (!data) return [];
    const cutoff = data.observed_at_ms - RANGE_MS[range];
    return data.funding.filter((p) => p.ts_ms >= cutoff);
  }, [data, range]);

  const direction =
    data?.direction ??
    (selectedLegs
      ? `Short ${selectedLegs.short} / Long ${selectedLegs.long}`
      : persist
        ? `Short ${persist.short_symbol} / Long ${persist.long_symbol}`
        : spot
          ? spot.direction === "reverse"
            ? `Short ${spot.spot_pair} / Long ${base}`
            : `Long ${spot.spot_pair} / Short ${base}`
          : "");
  const legs = parseLegs(direction);
  const stats = data?.stats;
  // The "current APR" must come from the artifact the row was opened from: a live-scan row reports
  // ``spread_apr_pct`` of its own snapshot, a persistence row its ``latest_apr_pct``.
  const scannerApr =
    kind !== "hip3"
      ? num(spot?.funding_apr_pct)
      : source === "live"
        ? num(data?.snapshot.spread_apr_pct ?? liveApr ?? null)
        : num(persist?.latest_apr_pct ?? data?.snapshot.latest_apr_pct ?? null);
  const realized7d = stats?.realized_net_apr_7d_pct ?? null;
  const posShare = stats?.funding_positive_share_pct ?? null;

  let verdict: { tone: "ok" | "warn" | "info"; text: string } | null = null;
  if (scannerApr !== null && scannerApr > 0 && realized7d !== null) {
    const ctx = t(
      `The scanner sees ${fmtPct(scannerApr, 1)} now; over 7 days the pair actually collected ${fmtPct(realized7d, 1)}${posShare !== null ? ` (in profit ${fx(posShare, 0)}% of hours)` : ""}.`,
      `Сканер сейчас видит ${fmtPct(scannerApr, 1)}; за 7 дней пара фактически собирала ${fmtPct(realized7d, 1)}${posShare !== null ? ` (в плюс ${fx(posShare, 0)}% часов)` : ""}.`,
    );
    if (realized7d < scannerApr * 0.3) {
      verdict = {
        tone: "warn",
        text: `${ctx} ${t("The current spread looks like a short-lived spike — be careful extrapolating it.", "Текущий спред похож на кратковременный всплеск — не стоит экстраполировать его на год.")}`,
      };
    } else if (realized7d >= scannerApr * 0.6 && (posShare ?? 0) >= 65) {
      verdict = {
        tone: "ok",
        text: `${ctx} ${t("The edge has been steady — the scanner number is backed by history.", "Преимущество устойчивое — цифра сканера подтверждается историей.")}`,
      };
    } else {
      verdict = {
        tone: "info",
        text: `${ctx} ${t("Part of the yield is intermittent; expect it to swing.", "Часть доходности непостоянна — ожидайте колебаний.")}`,
      };
    }
  }

  const reasons = kind === "spot_perp" && spot && !spot.eligible ? splitReasons(spot.reject_reason).map((c) => decodeReason(c, lang)) : [];
  const title = kind === "hip3" ? t("HIP-3 cross-builder", "HIP-3 между билдерами") : t("Spot + perp carry", "Спот + перп кэри");

  return (
    <div className="dm-overlay" onClick={onClose}>
      <div className="card dm-card" role="dialog" aria-modal="true" aria-label={`${base} — ${title}`} onClick={(e) => e.stopPropagation()}>
        <div className="dm-head">
          <div style={{ minWidth: 0 }}>
            <div className="dm-title">
              <h2>{base}</h2>
              <span className="badge badge-cyan">{title}</span>
              {kind === "hip3" && persist && (
                <Tip
                  text={g(persist.both_growth_mode ? "cellGrowthMode" : "cellStdMode").tip}
                  className={`badge ${persist.both_growth_mode ? "badge-cyan" : ""}`}
                  focusable={false}
                >
                  {persist.both_growth_mode ? "⚡ GM" : t("Std fees", "Станд. комиссии")}
                </Tip>
              )}
              {kind === "spot_perp" && spot && (
                <Tip
                  text={g(spot.eligible ? "cellEligible" : "cellSkip").tip}
                  className={`badge ${spot.eligible ? "badge-ok" : "badge-warn"}`}
                  focusable={false}
                >
                  {spot.eligible ? t("ELIGIBLE", "ПОДХОДИТ") : t("SKIP", "ПРОПУСК")}
                </Tip>
              )}
            </div>
            <div className="dm-legs-row">
              {legs ? legs.map((l) => <LegChip key={`${l.side}-${l.label}`} side={l.side} label={l.label} />) : null}
            </div>
          </div>
          <div className="dm-head-actions">
            {position && position.total > 1 && (
              <>
                <button type="button" className="btn btn-sm" onClick={onPrev} aria-label={t("Previous row", "Предыдущая строка")}>
                  ‹
                </button>
                <span className="muted mono" style={{ fontSize: 12 }}>
                  {position.index + 1} / {position.total}
                </span>
                <button type="button" className="btn btn-sm" onClick={onNext} aria-label={t("Next row", "Следующая строка")}>
                  ›
                </button>
              </>
            )}
            <button ref={closeRef} type="button" className="btn btn-sm" onClick={onClose} aria-label={t("Close", "Закрыть")}>
              ✕
            </button>
          </div>
        </div>

        <div className="dm-kpis">
          {kind === "hip3" ? (
            <>
              <KpiCell k="colLatestApr" cls={signCls(scannerApr, 1)} value={fmtPct(scannerApr, 1)} />
              <KpiCell k="colMedianApr" value={fmtPct(persist?.median_apr_pct ?? null, 1)} />
            </>
          ) : (
            <>
              <KpiCell k="colFundingApr" cls={signCls(spot?.funding_apr_pct, 1)} value={fmtPct(spot?.funding_apr_pct ?? null, 1)} />
              <KpiCell k="colNetDepApr" cls={signCls(spot?.net_deposit_apr_pct, 1)} value={fmtPct(spot?.net_deposit_apr_pct ?? null, 1)} />
            </>
          )}
          <KpiCell k="smRealized24h" cls={signCls(stats?.realized_net_apr_24h_pct, 1)} value={fmtPct(stats?.realized_net_apr_24h_pct ?? null, 1)} />
          <KpiCell k="smRealized7d" cls={signCls(realized7d, 1)} value={fmtPct(realized7d, 1)} />
          <KpiCell
            k="smPositiveShare"
            cls={posShare === null ? "" : posShare >= 65 ? "pos" : posShare < 50 ? "neg" : ""}
            value={posShare === null ? "—" : `${fx(posShare, 0)}%`}
            sub={stats ? `${stats.funding_hours} ${t("h", "ч")}` : undefined}
          />
          <KpiCell k="smBasisNow" value={<BpsValue v={stats?.basis_now_bps ?? null} />} />
          <KpiCell k="smBasisStd" value={stats?.basis_std_bps != null ? `±${fx(stats.basis_std_bps, 1)}` : "—"} />
          {kind === "hip3" ? (
            <>
              <KpiCell k="colCleanStreak" cls={(persist?.clean_streak ?? 0) >= 2 ? "pos" : ""} value={persist ? String(persist.clean_streak) : "—"} />
              <KpiCell k="colFlips" cls={(persist?.direction_flips ?? 0) > 0 ? "warn" : "pos"} value={persist ? String(persist.direction_flips ?? 0) : "—"} />
              <KpiCell k="colMedianOracleDiv" value={persist ? fmtBps(persist.median_oracle_div_bps) : "—"} />
            </>
          ) : (
            <>
              <KpiCell k="colMarkBasis" cls={signCls(spot?.mark_basis_bps, 1)} value={spot ? fmtBps(spot.mark_basis_bps, 1, true) : "—"} />
              <KpiCell k="colBreakeven" value={fx(spot?.payback_hours ?? null, 1, t("h", "ч"))} />
            </>
          )}
        </div>

        {verdict && <div className={`dm-verdict dm-verdict-${verdict.tone}`}>{verdict.text}</div>}

        {reasons.length > 0 && (
          <div className="dm-reasons">
            <div className="dm-section-title">
              {g("smReasons").label}
              <InfoTip text={g("smReasons").tip} />
            </div>
            <ul>
              {reasons.map((r) => (
                <li key={r.code}>
                  <span className="reason-chip">{r.label}</span>
                  <span className="muted">{r.tip}</span>
                  <code className="dm-code">{r.code}</code>
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="dm-toolbar">
          <div className="dm-legend">
            <Tip text={g("smChartPrices").tip} className="th-tip" focusable={false}>
              <strong>{g("smChartPrices").label}</strong>
            </Tip>
            <span className="dm-legend-item">
              <i style={{ background: "#10b981" }} /> {data?.legs.find((l) => l.side === "long")?.symbol ?? "Long"}
            </span>
            <span className="dm-legend-item">
              <i className="dashed" style={{ borderColor: "#f87171" }} /> {data?.legs.find((l) => l.side === "short")?.symbol ?? "Short"}
            </span>
          </div>
          <div className="dm-range" role="group" aria-label={t("Time range", "Период")}>
            {(["24h", "3d", "7d"] as RangeKey[]).map((r) => (
              <button
                key={r}
                type="button"
                className={`btn btn-sm ${range === r ? "tab-active" : ""}`}
                aria-pressed={range === r}
                onClick={() => setRange(r)}
              >
                {lang === "ru" ? r.replace("h", "ч").replace("d", "д") : r}
              </button>
            ))}
          </div>
        </div>

        {err === "not_found" && (
          <div className="dm-note">
            {t("The scanner no longer tracks this market.", "Сканер больше не отслеживает этот рынок.")}
          </div>
        )}
        {err && err !== "not_found" && <div className="error-box">{err}</div>}
        {!data && !err && <div className="dm-skeleton">{t("Loading 7-day history…", "Загружаем историю за 7 дней…")}</div>}
        {spreadPayload && model && (
          <SpreadChart data={spreadPayload} model={model} refLabel={t("avg 7d", "среднее 7д")} showFill={false} />
        )}
        {data && !model && (
          <div className="dm-note">{t("No overlapping price history for the two legs yet.", "Пока нет общей истории цен по двум ногам.")}</div>
        )}

        {data && fundingInRange.length >= 2 && (
          <>
            <div className="dm-toolbar" style={{ marginTop: 12 }}>
              <div className="dm-legend">
                <Tip text={g("smChartFunding").tip} className="th-tip" focusable={false}>
                  <strong>{g("smChartFunding").label}</strong>
                </Tip>
                <span className="dm-legend-item">
                  <i style={{ background: C_GOOD }} /> {t("earned", "получили")}
                </span>
                <span className="dm-legend-item">
                  <i style={{ background: C_BAD }} /> {t("paid", "заплатили")}
                </span>
                <span className="dm-legend-item">
                  <i style={{ background: C_AVG }} /> {t("24h avg", "среднее 24ч")}
                </span>
                {data.scanner_history.length >= 2 && (
                  <span className="dm-legend-item">
                    <i className="dashed" style={{ borderColor: C_SCANNER }} /> {t("scanner APR", "APR сканера")}
                  </span>
                )}
              </div>
            </div>
            <FundingChart funding={fundingInRange} history={data.funding} scanner={data.scanner_history} />
          </>
        )}

        {data && (
          <div className="dm-foot">
            <span>
              {g("dmSources").label}
              <InfoTip text={g("dmSources").tip} />: {t("Hyperliquid candles & funding history", "свечи и история фандинга Hyperliquid")}
              {data.scanner_history.length > 0 ? ` · ${t("scanner history", "история сканера")}` : ""}
            </span>
            {data.warnings.map((w) => (
              <span key={w} className="dm-warn">
                ⚠ {w}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
