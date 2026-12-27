import { lazy, Suspense, useMemo } from "react";
import { fundHalted, onlyTestnetHalted } from "../fundBreaker";
import { fmtPct, fmtUsd, fx, num, nySessionLabel, signCls } from "../helpers";
import { useLang } from "../i18n";
import { marketSignal } from "../marketSignal";
import type { AnalyticsPayload, AuthSessionPayload, OverviewPayload, PaybackOpenPositionRow, WorkspaceId } from "../types";
import { isReserveDeal } from "./dealKinds";
import { HomeActiveEngines } from "./HomeActiveEngines";
import { HomeTopPortfolios } from "./HomeTopPortfolios";
import { SimpleHome } from "./SimpleHome";

// PRO-only board (~40 KB with its helpers): loaded on demand so the default Simple Home stays light.
const LivePnlBoard = lazy(() => import("./LivePnlBoard").then((m) => ({ default: m.LivePnlBoard })));

const EXPERIMENTAL_HOME_STRATEGIES = new Set([
  "metamodel_paper",
  "metamodel",
  "testnet_alo_live",
  "mm_paper_queue",
  "listing_short_paper",
  "promoted_alpha_pool_paper",
]);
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

export function HomeWorkspace({
  data,
  analytics,
  proMode,
  walletSession,
  onNavigate,
  onOpenStrategy,
  onOpenPortfolio,
}: {
  data: OverviewPayload | null;
  analytics?: AnalyticsPayload | null;
  proMode: boolean;
  walletSession: AuthSessionPayload | null;
  onNavigate: (ws: WorkspaceId, sub?: string) => void;
  onOpenStrategy?: (strategyId: string) => void;
  onOpenPortfolio?: (portfolioId: string) => void;
}) {
  const { t, lang } = useLang();

  const primaryPayback = useMemo(() => {
    const pb = data?.payback;
    if (!pb?.strategies?.length) return null;
    return pb.strategies.find((s) => s.strategy_id === pb.primary_strategy_id) ?? pb.strategies[0];
  }, [data]);

  // The fund's own count covers the basket books and leaves reserves out; the rows are only a fallback.
  const openDealsCount = useMemo(() => {
    const fundCount = num(primaryPayback?.open_positions_count);
    if (fundCount !== null) return fundCount;
    const all = data?.payback?.open_positions ?? [];
    return all.filter((d) => !isReserveDeal(d) && !isExpDealHome(d, data)).length;
  }, [data, primaryPayback]);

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

  const market = marketSignal(data);
  const anyAlert = market === "alert";
  const cbTripped = fundHalted(data);
  const activeAlertsCount = (data?.onchain_events?.active_alert_keys ?? []).length;

  return (
    <div className="stack" data-testid="home-workspace">
      {/* Simple mode: client-portal overview */}
      {!proMode && (
        <SimpleHome
          data={data}
          primaryPayback={primaryPayback}
          openDealsCount={openDealsCount}
          walletSession={walletSession}
          onNavigate={onNavigate}
        />
      )}

      {/* PRO: compact 1-line Market & Risk Pulse */}
      {proMode && <section className={`home-pulse-bar${anyAlert || cbTripped ? " is-alert" : ""}`}>
        <div className="home-pulse-items">
          <span className={`home-pulse-dot ${anyAlert ? "is-warn" : market === "calm" ? "is-ok" : ""}`} aria-hidden="true" />
          <span className={anyAlert ? "warn" : market === "calm" ? "pos" : "muted"} style={{ fontWeight: 600 }}>
            {anyAlert
              ? t(`On-Chain Alerts (${activeAlertsCount || 1})`, `Активны on-chain алерты (${activeAlertsCount || 1})`)
              : market === "calm" ? t("Market Regime: Calm", "Рынок: Спокойный режим") : t("Market: no data", "Рынок: нет данных")}
          </span>
          <span className="home-pulse-sep" aria-hidden="true" />
          <span>
            {t("Circuit Breaker:", "Стоп-кран:")}{" "}
            <strong className={cbTripped ? "warn" : data ? "pos" : "muted"}>
              {cbTripped ? t("Protective Pause", "Защитная пауза") : onlyTestnetHalted(data) ? t("Testnet only", "Только Testnet") : data ? t("Clear", "Чисто") : "—"}
            </strong>
          </span>
          <span className="home-pulse-sep" aria-hidden="true" />
          <span>
            HLP Vault:{" "}
            <strong className={signCls(data?.frontier_history?.hlp_apr_pct, 1)}>
              {fmtPct(data?.frontier_history?.hlp_apr_pct, 1)}
            </strong>
          </span>
          {proMode && data?.frontier_history?.ny_session && (
            <>
              <span className="home-pulse-sep" aria-hidden="true" />
              <span>{t("US stocks", "Биржа США")}: {nySessionLabel(data.frontier_history.ny_session, data.frontier_history.observed_at_utc, lang)}</span>
            </>
          )}
        </div>
        <button type="button" className="home-pulse-link" onClick={() => onNavigate("radar", "signals")}>
          {t("Market Signals & Whales →", "Сигналы рынка и киты →")}
        </button>
      </section>}

      {proMode && <HomeTopPortfolios onNavigate={onNavigate} onOpenPortfolio={onOpenPortfolio} />}

      {/* Live PnL & Autopilot Status Board (24h / 7d / Deploy / ITD) */}
      {proMode && (
        <Suspense fallback={<div className="card muted">{t("Loading section...", "Загрузка раздела...")}</div>}>
          <LivePnlBoard
            data={data}
            analytics={analytics}
            proMode={proMode}
            compact
            onOpenStrategy={onOpenStrategy}
            onNavigateFundPnl={() => onNavigate("portfolio", "pnl")}
          />
        </Suspense>
      )}

      <HomeActiveEngines data={data} analytics={analytics} onNavigate={onNavigate} onOpenStrategy={onOpenStrategy} />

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
                {topCrossDex ? `${fmtPct(topCrossDex.spread_apr_pct, 1)} APR` : t("Live", "Live")}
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
