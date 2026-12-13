import { FundHistory } from "./FundHistory";
import { FundPace } from "./FundPace";
import { FundRiskWatch } from "./FundRiskWatch";
import { useMemo } from "react";
import { fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import { getStrategyGuide } from "../strategyGuides";
import type {
  AnalyticsPayload,
  AuthSessionPayload,
  OverviewPayload,
  PaybackOpenPositionRow,
  WorkspaceId,
} from "../types";
import { LivePnlBoard } from "./LivePnlBoard";

const EXPERIMENTAL_HOME_STRATEGIES = new Set([
  "metamodel_paper",
  "metamodel",
  "testnet_alo_live",
  "mm_paper_queue",
  "listing_short_paper",
  "promoted_alpha_pool_paper",
]);
const SLEEVE_COLORS = ["#38bdf8", "#10b981", "#a855f7", "#f59e0b", "#ec4899", "#22d3ee", "#94a3b8"];

function shortWallet(addr: string | null | undefined): string {
  if (!addr) return "";
  return addr.length >= 12 ? `${addr.slice(0, 6)}...${addr.slice(-4)}` : addr;
}

function humanSleeveName(rawName: string, lang: "en" | "ru"): string {
  const guide = getStrategyGuide(rawName);
  if (guide) {
    const full = lang === "ru" ? guide.title.ru : guide.title.en;
    // Strip long parenthetical explanations so legend chips stay crisp
    return full.replace(/\s*\([^)]*\)\s*/g, "").trim();
  }
  return rawName.replace(/_paper$/, "").replace(/_/g, " ");
}

function isExpDealHome(d: PaybackOpenPositionRow, data: OverviewPayload | null): boolean {
  if (data?.autopilot?.sleeves) {
    const aliases =
      d.strategy_id === "metamodel_paper"
        ? ["metamodel_paper", "metamodel"]
        : d.strategy_id === "mm_paper_queue"
          ? ["mm_paper_queue", "mm_as_sleeve"]
          : [d.strategy_id];
    if (
      data.autopilot.sleeves.some(
        (sl) =>
          aliases.includes(sl.name) &&
          ((sl.allocation_usd ?? 0) > 1 || (sl.actual_weight_pct ?? 0) > 0.01 || (sl.target_weight_pct ?? 0) > 0.01),
      )
    ) {
      return false;
    }
  }
  if (typeof d.is_experimental === "boolean") return d.is_experimental;
  return EXPERIMENTAL_HOME_STRATEGIES.has(d.strategy_id);
}

function FundEquitySparkline({ values }: { values: number[] }) {
  const { t } = useLang();
  if (values.length < 2) return null;
  const w = 360;
  const h = 56;
  const padX = 2;
  const padY = 5;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 1e-6);
  const up = values[values.length - 1] >= values[0] - 1e-9;
  const stroke = up ? "#10b981" : "#ef4444";
  const coords = values.map((v, i) => {
    const x = padX + ((w - padX * 2) * i) / (values.length - 1);
    const y = h - padY - ((h - padY * 2) * (v - min)) / span;
    return [x, y] as const;
  });
  const line = coords.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const area = `${line} L${coords[coords.length - 1][0].toFixed(1)},${(h - 1).toFixed(1)} L${coords[0][0].toFixed(1)},${(h - 1).toFixed(1)} Z`;
  const lastPt = coords[coords.length - 1];

  return (
    <div className="home-spark-wrap">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="home-spark-svg"
        role="img"
        aria-label={t("Autopilot fund equity trend", "Динамика капитала Автопилот-фонда")}
      >
        <path d={area} fill={stroke} fillOpacity={0.13} />
        <path d={line} fill="none" stroke={stroke} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        <circle cx={lastPt[0]} cy={lastPt[1]} r="3" fill={stroke} />
      </svg>
    </div>
  );
}

export function HomeWorkspace({
  data,
  analytics,
  proMode,
  walletSession,
  onNavigate,
  onOpenStrategy,
}: {
  data: OverviewPayload | null;
  analytics?: AnalyticsPayload | null;
  proMode: boolean;
  walletSession: AuthSessionPayload | null;
  onNavigate: (ws: WorkspaceId, sub?: string) => void;
  onOpenStrategy?: (strategyId: string) => void;
}) {
  const { lang, t } = useLang();

  const primaryPayback = useMemo(() => {
    const pb = data?.payback;
    if (!pb?.strategies?.length) return null;
    return pb.strategies.find((s) => s.strategy_id === pb.primary_strategy_id) ?? pb.strategies[0];
  }, [data]);

  const openDealsCount = useMemo(() => {
    const all = data?.payback?.open_positions ?? [];
    return all.filter((d) => !isExpDealHome(d, data)).length;
  }, [data]);

  const demoEquity = data ? (primaryPayback?.current_equity_usd ?? data.autopilot?.net_equity_usd ?? 250_000) : null;
  const demoStart = data ? (primaryPayback?.starting_capital_usd ?? data.autopilot?.starting_capital_usd ?? 250_000) : null;
  const demoDelta = demoEquity !== null && demoStart !== null ? demoEquity - demoStart : null;
  const demoDeltaPct =
    demoDelta !== null && demoStart !== null && demoStart > 0 ? (demoDelta / demoStart) * 100 : null;
  const feesRecoveredPct = Math.min(100, Math.max(0, num(primaryPayback?.fees_recovered_pct) ?? 0));

  const sparkValues = useMemo(() => {
    const hist = (primaryPayback?.history ?? [])
      .map((pt) => pt.equity_usd)
      .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
    if (hist.length >= 2) return hist.slice(-40);
    const apCurve = analytics?.curves?.autopilot?.net_shares ?? [];
    const clean = apCurve.filter((v): v is number => typeof v === "number" && Number.isFinite(v) && v > 0);
    return clean.length >= 2 ? clean.slice(-40) : [];
  }, [primaryPayback, analytics]);

  const allocatedSleeves = useMemo(() => {
    const sleeves = data?.autopilot?.sleeves ?? [];
    return sleeves
      .filter((sl) => (num(sl.actual_weight_pct) ?? 0) >= 0.5)
      .sort((a, b) => (num(b.actual_weight_pct) ?? 0) - (num(a.actual_weight_pct) ?? 0))
      .slice(0, 6);
  }, [data]);

  const activeEngines = useMemo(() => {
    const pbMap = new Map((data?.payback?.strategies ?? []).map((s) => [s.strategy_id, s]));
    const lbMap = new Map((analytics?.leaderboard ?? []).map((r) => [r.id, r]));
    return allocatedSleeves.slice(0, 4).map((sl, idx) => {
      const guide = getStrategyGuide(sl.name);
      const canonicalId = guide?.id ?? sl.name;
      const aliases = [sl.name, canonicalId, ...(guide?.aliases ?? [])];
      const pb = aliases.map((k) => pbMap.get(k)).find(Boolean);
      const lb = aliases.map((k) => lbMap.get(k)).find(Boolean);
      const allocationUsd = num(sl.allocation_usd);
      const standaloneEquity = num(pb?.current_equity_usd) ?? num(pb?.starting_capital_usd);
      const standaloneDaily = num(pb?.net_carry_per_day_usd);
      const scaledDailyUsd =
        standaloneDaily !== null && allocationUsd !== null && standaloneEquity !== null && standaloneEquity > 0
          ? standaloneDaily * (allocationUsd / standaloneEquity)
          : standaloneDaily;
      return {
        id: canonicalId,
        name: humanSleeveName(sl.name, lang),
        color: SLEEVE_COLORS[idx % SLEEVE_COLORS.length],
        weightPct: num(sl.actual_weight_pct) ?? 0,
        allocationUsd,
        aprPct: pb?.current_net_apr_pct ?? lb?.net_apy?.all_time ?? null,
        dailyUsd: scaledDailyUsd,
        positions: pb?.open_positions_count ?? null,
        hasDetail: Boolean(guide?.hasDetailModal),
      };
    });
  }, [allocatedSleeves, data, analytics, lang]);

  const topCrossDex = useMemo(() => {
    const rows = data?.cross_dex_all ?? [];
    if (rows.length === 0) return null;
    return [...rows].sort(
      (a, b) =>
        Number(Boolean(b.depth_50k_ok)) - Number(Boolean(a.depth_50k_ok)) ||
        (num(b.spread_apr_pct) ?? -Infinity) - (num(a.spread_apr_pct) ?? -Infinity),
    )[0];
  }, [data]);

  const topHip3 = useMemo(() => {
    const rows = (data?.frontier_history?.hip3_persistence ?? []).filter(
      (r) => r.active_in_latest_tick !== false && r.clean_streak >= 1,
    );
    if (rows.length === 0) return null;
    return [...rows].sort((a, b) => (num(b.latest_apr_pct) ?? -Infinity) - (num(a.latest_apr_pct) ?? -Infinity))[0];
  }, [data]);

  const topBoros = useMemo(() => {
    const rows = data?.boros?.markets ?? [];
    if (rows.length === 0) return null;
    const actionable = rows.filter((m) => m.is_actionable !== false);
    const pool = actionable.length > 0 ? actionable : rows;
    return [...pool].sort((a, b) => (num(b.best_bid_apr_pct) ?? -Infinity) - (num(a.best_bid_apr_pct) ?? -Infinity))[0];
  }, [data]);

  const anyAlert = Boolean(data?.onchain_events?.any_alert);
  const cbTripped = Boolean(data?.circuit_breaker?.tripped);
  const activeAlertsCount = (data?.onchain_events?.active_alert_keys ?? []).length;

  const history = !proMode && (
    <FundHistory history={data?.payback?.strategies?.find((s) => s.strategy_id === "autopilot")?.history ?? []}
      onAnalyze={() => onNavigate("portfolio", "pnl")} />
  );

  return (
    <div className="stack" data-testid="home-workspace">
      {/* Compact 1-line Market & Risk Pulse */}
      {(proMode || cbTripped) && <section className="home-pulse-bar">
        <div className="home-pulse-items">
          <span className={`home-pulse-dot ${anyAlert ? "is-warn" : "is-ok"}`} aria-hidden="true" />
          <span className={anyAlert ? "warn" : "pos"} style={{ fontWeight: 600 }}>
            {anyAlert
              ? t(`On-Chain Alerts (${activeAlertsCount || 1})`, `Активны on-chain алерты (${activeAlertsCount || 1})`)
              : t("Market Regime: Calm", "Рынок: Спокойный режим")}
          </span>
          <span className="muted">·</span>
          <span className="muted">
            {t("Circuit Breaker:", "Стоп-кран:")}{" "}
            <strong className={cbTripped ? "warn" : "pos"}>
              {cbTripped ? t("Protective Pause", "Защитная пауза") : t("Clear", "Чисто")}
            </strong>
          </span>
          <span className="muted">·</span>
          <span className="muted">
            HLP Vault:{" "}
            <strong className="mono" style={{ color: "var(--text)" }}>
              {fmtPct(data?.frontier_history?.hlp_apr_pct, 1)}
            </strong>
          </span>
          {proMode && data?.frontier_history?.ny_session && (
            <>
              <span className="muted">·</span>
              <span className="muted mono">NY: {data.frontier_history.ny_session}</span>
            </>
          )}
        </div>
        <button type="button" className="btn btn-sm" onClick={() => onNavigate("radar", "signals")}>
          {t("Market Signals & Whales →", "Сигналы рынка и киты →")}
        </button>
      </section>}

      {data?.autopilot ? (
        <FundRiskWatch
          history={history}
          fund={data.autopilot}
          watch={data.autopilot_watch}
          sleeveName={(name) => humanSleeveName(name, lang)}
        />
      ) : history}

      {/* Two Clear Money Pillars: Demo Autopilot Fund vs Personal Wallet */}
      {proMode && <div className="home-pillars">
        {/* Pillar 1: Autopilot Fund ($250k Demo) */}
        <section className="card home-pillar-card" data-testid="home-fund-card">
          <div className="home-pillar-head">
            <span className="badge badge-cyan">
              {t("🧪 Autopilot Fund · Demo $250k", "🧪 Автопилот-фонд · Демо $250k")}
            </span>
            {primaryPayback && (
              <span className={`badge ${primaryPayback.status_code === "in_profit" ? "badge-ok" : "badge-cyan"}`}>
                {primaryPayback.status_code === "in_profit"
                  ? t("Fees Recovered ✓", "Комиссии окуплены ✓")
                  : `${t("Payback", "Окупаемость")} ${fx(primaryPayback.fees_recovered_pct, 0, "%")}`}
              </span>
            )}
          </div>

          <div className="home-pillar-metrics">
            <div>
              <div className="kpi-label">
                {t("Fund Equity", "Капитал фонда")}
                {data?.autopilot?.observed_at_utc && ` · ${data.autopilot.observed_at_utc}`}
              </div>
              <div className="kpi-value" style={{ fontSize: 28 }}>
                {fmtUsd(demoEquity)}
              </div>
              <div className={`kpi-sub ${signCls(demoDelta)}`}>
                {demoStart !== null && demoDelta !== null
                  ? `${demoDelta >= 0 ? "+" : ""}${fmtUsd(demoDelta)} (${fmtPct(demoDeltaPct, 2)}) · ${t("Start", "Старт")} ${fmtUsd(demoStart, 0)}`
                  : t("Awaiting live snapshot", "Ожидание данных сервера")}
              </div>
            </div>
            <div style={{ textAlign: "right" }}>
              <FundPace row={primaryPayback} />
              <div className="kpi-sub">{openDealsCount} {t("active deals", "акт. сделок")}</div>
            </div>
          </div>

          {sparkValues.length >= 2 && <FundEquitySparkline values={sparkValues} />}

          <div className="progress-track" aria-hidden="true" style={{ marginTop: 4 }}>
            <div className="progress-fill" style={{ width: `${feesRecoveredPct}%` }} />
          </div>

          {allocatedSleeves.length > 0 && (
            <div className="home-alloc">
              <div className="home-alloc-bar" aria-label={t("Capital allocation", "Распределение капитала")}>
                {allocatedSleeves.map((sl, idx) => (
                  <div
                    key={sl.name}
                    className="home-alloc-seg"
                    style={{
                      width: `${Math.max(2, num(sl.actual_weight_pct) ?? 0)}%`,
                      background: SLEEVE_COLORS[idx % SLEEVE_COLORS.length],
                    }}
                    title={`${humanSleeveName(sl.name, lang)}: ${fx(sl.actual_weight_pct, 1, "%")}`}
                  />
                ))}
              </div>
              <div className="home-alloc-legend">
                {allocatedSleeves.map((sl, idx) => (
                  <span key={sl.name} className="home-alloc-chip">
                    <span
                      className="home-alloc-swatch"
                      style={{ background: SLEEVE_COLORS[idx % SLEEVE_COLORS.length] }}
                      aria-hidden="true"
                    />
                    {humanSleeveName(sl.name, lang)} {fx(sl.actual_weight_pct, 0, "%")}
                  </span>
                ))}
              </div>
            </div>
          )}

          <div className="home-pillar-footer">
            <span className="section-sub">
              {t(
                "Real market quotes & fees, virtual capital · Sandbox & Testnet kept strictly separate",
                "Реальные котировки и комиссии, виртуальный капитал · Песочница и Testnet строго отделены",
              )}
            </span>
            <div className="controls">
              <button type="button" className="btn btn-sm" onClick={() => onNavigate("portfolio", "payback")}>
                {t("Payback 30/90d", "Окупаемость")}
              </button>
              <button
                type="button"
                className="btn btn-sm tab-active"
                onClick={() => onNavigate("portfolio", "summary")}
              >
                {t("Open Fund →", "Открыть фонд →")}
              </button>
            </div>
          </div>
        </section>

        {/* Pillar 2: Personal Wallet (Hyperliquid Real · MetaMask SIWE) */}
        <section className="card home-pillar-card" data-testid="home-wallet-card">
          <div className="home-pillar-head">
            <span className="badge badge-ok">
              {t("🦊 Personal Wallet · Hyperliquid", "🦊 Мой кошелёк · Hyperliquid")}
            </span>
            <span className="section-sub">{t("Read-only · Zero gas", "Только чтение · 0 газа")}</span>
          </div>

          {walletSession?.authenticated && walletSession.address ? (
            <div className="home-wallet-body">
              <div className="kpi-label">{t("Connected SIWE Session", "Активная сессия SIWE")}</div>
              <div className="kpi-value mono" style={{ fontSize: 22 }}>
                {shortWallet(walletSession.address)}
              </div>
              <p className="section-sub" style={{ margin: "8px 0 0", lineHeight: 1.5 }}>
                {t(
                  "Your personal Hyperliquid Mainnet / Testnet positions, open orders, spot balances, and liquidation buffers are ready in your private wallet view.",
                  "Ваши личные позиции на Hyperliquid Mainnet / Testnet, открытые ордера, спот-балансы и запас до ликвидации доступны в разделе «Мой кошелёк».",
                )}
              </p>
            </div>
          ) : (
            <div className="home-wallet-body">
              <div style={{ fontSize: 16, fontWeight: 700, marginBottom: 6 }}>
                {t("Monitor your personal Hyperliquid account", "Отслеживайте свой личный счёт Hyperliquid")}
              </div>
              <p className="section-sub" style={{ margin: 0, lineHeight: 1.55 }}>
                {t(
                  "Sign a free EIP-191 SIWE message with MetaMask to inspect your live positions, margin health, open orders, and vaults. Read-only: never requests private keys or trading signatures.",
                  "Подпишите бесплатное сообщение SIWE в MetaMask, чтобы видеть свои живые позиции, запас маржи, ордера и волты. Только чтение: сайт никогда не просит приватный ключ и не может торговать.",
                )}
              </p>
              <div className="home-trust-pills">
                <span className="home-trust-pill">✓ EIP-191 SIWE</span>
                <span className="home-trust-pill">✓ {t("Zero Gas", "0 газа")}</span>
                <span className="home-trust-pill">✓ {t("No Order Signing", "Без торговых подписей")}</span>
              </div>
            </div>
          )}

          <div className="home-pillar-footer">
            <span className="section-sub">
              {t("Completely separate from the $250k demo fund", "Не смешивается с демо-фондом $250k")}
            </span>
            <button type="button" className="btn btn-sm tab-active" onClick={() => onNavigate("wallet")}>
              {walletSession?.authenticated
                ? t("Open My Wallet →", "Открыть мой кошелёк →")
                : t("🦊 Connect MetaMask →", "🦊 Подключить кошелёк →")}
            </button>
          </div>
        </section>
      </div>}

      {/* Live PnL & Autopilot Status Board (24h / 7d / Deploy / ITD) */}
      {proMode && <LivePnlBoard
        data={data}
        analytics={analytics}
        proMode={proMode}
        compact
        onOpenStrategy={onOpenStrategy}
        onNavigateFundPnl={() => onNavigate("portfolio", "pnl")}
      />}

      {/* Active Strategy Engines (Allocated in Autopilot) */}
      {activeEngines.length > 0 && (
        <section className="card" data-testid="home-active-engines">
          <div className="section-header">
            <div>
              <h2 className="section-title">
                {t("Active Fund Engines", "Активные двигатели фонда")}
              </h2>
              <div className="section-sub">
                {t(
                  "Top capital-allocated sleeves working inside Autopilot right now",
                  "Ключевые стратегии с живой аллокацией капитала в Автопилоте прямо сейчас",
                )}
              </div>
            </div>
            <button type="button" className="btn btn-sm" onClick={() => onNavigate("strategies", "showcase")}>
              {t("🤖 All Strategies Table →", "🤖 Таблица всех стратегий →")}
            </button>
          </div>

          <div className="home-engines-grid">
            {activeEngines.map((eng) => (
              <button
                key={eng.id}
                type="button"
                className="home-engine-card"
                onClick={() => {
                  if (eng.hasDetail && onOpenStrategy) {
                    onOpenStrategy(eng.id);
                  } else {
                    onNavigate("strategies", "showcase");
                  }
                }}
              >
                <div className="home-opp-top">
                  <span className="home-engine-name">
                    <span className="home-alloc-swatch" style={{ background: eng.color }} aria-hidden="true" />
                    <strong>{eng.name}</strong>
                  </span>
                  <span className="badge badge-cyan mono">{fx(eng.weightPct, 1, "%")}</span>
                </div>
                <div className="home-engine-metrics mono">
                  <span className={signCls(eng.aprPct, 1)}>
                    {eng.aprPct !== null ? `${fmtPct(eng.aprPct, 1)} APR` : "—"}
                  </span>
                  <span className="muted">
                    {eng.allocationUsd !== null ? fmtUsd(eng.allocationUsd, 0) : "—"}
                  </span>
                </div>
                <div className="section-sub mono">
                  {eng.dailyUsd !== null
                    ? `${fmtSignedUsd(eng.dailyUsd, 0)}/${t("d", "д")}`
                    : t("Passive reserve / steady yield", "Пассивный резерв / базовая доходность")}
                  {eng.positions !== null ? ` · ${eng.positions} ${t("pos", "поз.")}` : ""}
                </div>
              </button>
            ))}
          </div>
        </section>
      )}

      {proMode && <>
      {/* Top Live Market Opportunities Right Now */}
      <section className="card">
        <div className="section-header">
          <div>
            <h2 className="section-title">
              {t("Live Market Opportunities Right Now", "Лучшие возможности рынка прямо сейчас")}
            </h2>
            <div className="section-sub">
              {t(
                "Click any card to jump straight to the matching live scanner",
                "Нажмите на карточку, чтобы сразу перейти в нужный живой сканер",
              )}
            </div>
          </div>
          <button type="button" className="btn btn-sm" onClick={() => onNavigate("radar", "spreads")}>
            {t("⚡ Full Market Scanner →", "⚡ Весь сканер рынка →")}
          </button>
        </div>

        <div className="home-opp-grid">
          <button type="button" className="home-opp-card" onClick={() => onNavigate("radar", "spreads")}>
            <div className="home-opp-top">
              <span className="section-sub">{t("Cross-Exchange Funding", "Межбиржевой фандинг")}</span>
              <span className={`mono ${signCls(topCrossDex?.spread_apr_pct, 1)}`} style={{ fontWeight: 700 }}>
                {topCrossDex ? `${fmtPct(topCrossDex.spread_apr_pct, 1)} APR` : t("8 Venues Live", "8 бирж Live")}
              </span>
            </div>
            <div className="home-opp-main mono">
              {topCrossDex
                ? `${topCrossDex.coin} · HL / ${topCrossDex.other_dex}`
                : t("Hyperliquid vs CEX & DEX", "Hyperliquid против CEX и DEX")}
            </div>
            <div className="section-sub">
              {topCrossDex
                ? `${t("Breakeven", "Окупаемость")}: ${fx(topCrossDex.depth_be_10k_h ?? topCrossDex.breakeven_hours, 1, t("h", "ч"))}`
                : t("Real-time spreads with L2 book depth check", "Живые спреды с проверкой глубины стакана L2")}
            </div>
          </button>

          <button type="button" className="home-opp-card" onClick={() => onNavigate("radar", "yield")}>
            <div className="home-opp-top">
              <span className="section-sub">{t("HIP-3 Equities (Zero Bridge)", "HIP-3 Акции (без моста)")}</span>
              <span className={`mono ${signCls(topHip3?.latest_apr_pct, 1)}`} style={{ fontWeight: 700 }}>
                {topHip3 ? `${fmtPct(topHip3.latest_apr_pct, 1)} APR` : "—"}
              </span>
            </div>
            <div className="home-opp-main mono">
              {topHip3
                ? `${topHip3.base_symbol} · ${topHip3.short_symbol} / ${topHip3.long_symbol}`
                : t("Same-chain equity funding", "Фандинг акций внутри Hyperliquid")}
            </div>
            <div className="section-sub">
              {topHip3
                ? `${t("Clean streak", "Чистая серия")} ${topHip3.clean_streak} · ${t("Flips", "Развороты")} ${topHip3.direction_flips ?? 0}`
                : t("Awaiting persistence snapshot", "Ожидание снимка устойчивости")}
            </div>
          </button>

          <button type="button" className="home-opp-card" onClick={() => onNavigate("radar", "yield")}>
            <div className="home-opp-top">
              <span className="section-sub">{t("Fixed Yield (Pendle Boros)", "Фикс. ставка (Pendle Boros)")}</span>
              <span className="mono" style={{ fontWeight: 700, color: "var(--cyan)" }}>
                {topBoros ? `${fmtPct(topBoros.best_bid_apr_pct, 1)} Fix` : fmtPct(data?.frontier_history?.hlp_apr_pct, 1)}
              </span>
            </div>
            <div className="home-opp-main mono">
              {topBoros ? topBoros.name || topBoros.symbol : "HLP Vault Benchmark"}
            </div>
            <div className="section-sub">
              {topBoros
                ? `${fx(topBoros.days_to_maturity, 0, t("d to maturity", "д до погашения"))} · ${t("Edge", "Премия")} ${fmtPct(topBoros.fixed_minus_float_bid_pct, 1)}`
                : `TVL ${fmtUsd(data?.onchain_events?.hlp_tvl_usd)}`}
            </div>
          </button>
        </div>
      </section>

      {/* Quick Exploration Cards: How the Desk Works */}
      <div className="home-guide-grid">
        <button type="button" className="card home-guide-card" onClick={() => onNavigate("strategies", "showcase")}>
          <div className="home-guide-title">🤖 {t("Strategy Catalog & Guide", "Каталог стратегий и гайд")}</div>
          <div className="section-sub">
            {t(
              "Interactive strategy table, live Autopilot weights, plain-language mechanics & trade examples.",
              "Интерактивная таблица стратегий, веса Автопилота, понятное описание механики и примеры сделок.",
            )}
          </div>
        </button>

        <button type="button" className="card home-guide-card" onClick={() => onNavigate("analytics")}>
          <div className="home-guide-title">📊 {t("Performance & Risk Analytics", "Доходность и риски")}</div>
          <div className="section-sub">
            {t(
              "Net/Gross leaderboard, normalized NAV curves, monthly returns, correlation matrix & BTC beta.",
              "Лидерборд Net/Gross, графики NAV, помесячная доходность, матрица корреляций и бета к BTC.",
            )}
          </div>
        </button>

        <button type="button" className="card home-guide-card" onClick={() => onNavigate("lab", "execution")}>
          <div className="home-guide-title">🧪 {t("Testnet & R&D Sandbox (0% weight)", "Полигон Testnet и R&D (0% вес)")}</div>
          <div className="section-sub">
            {t(
              "Live Testnet ALO market-making execution logs and isolated research models kept out of main capital.",
              "Боевой полигон исполнения ордеров на Testnet (ALO/MM) и изолированные R&D модели вне основного капитала.",
            )}
          </div>
        </button>
      </div>
      </>}
    </div>
  );
}
