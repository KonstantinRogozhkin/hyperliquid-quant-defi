import { useMemo } from "react";
import { fmtPct, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { AuthSessionPayload, OverviewPayload, PaybackOpenPositionRow, WorkspaceId } from "../types";

const EXPERIMENTAL_HOME_STRATEGIES = new Set(["metamodel_paper", "testnet_alo_live", "mm_paper_queue"]);
const SLEEVE_COLORS = ["#38bdf8", "#10b981", "#a855f7", "#f59e0b", "#ec4899", "#22d3ee", "#94a3b8"];

function shortWallet(addr: string | null | undefined): string {
  if (!addr) return "";
  return addr.length >= 12 ? `${addr.slice(0, 6)}...${addr.slice(-4)}` : addr;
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

export function HomeWorkspace({
  data,
  proMode,
  walletSession,
  onNavigate,
}: {
  data: OverviewPayload | null;
  proMode: boolean;
  walletSession: AuthSessionPayload | null;
  onNavigate: (ws: WorkspaceId, sub?: string) => void;
}) {
  const { t } = useLang();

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

  const allocatedSleeves = useMemo(() => {
    const sleeves = data?.autopilot?.sleeves ?? [];
    return sleeves
      .filter((sl) => (num(sl.actual_weight_pct) ?? 0) >= 0.5)
      .sort((a, b) => (num(b.actual_weight_pct) ?? 0) - (num(a.actual_weight_pct) ?? 0))
      .slice(0, 6);
  }, [data]);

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

  return (
    <div className="stack" data-testid="home-workspace">
      {/* Compact 1-line Market & Risk Pulse */}
      <section className="home-pulse-bar">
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
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => onNavigate("radar", "signals")}
        >
          {t("Market Signals & Whales →", "Сигналы рынка и киты →")}
        </button>
      </section>

      {/* Two Clear Money Pillars: Demo Autopilot Fund vs Personal Wallet */}
      <div className="home-pillars">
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
              <div className="kpi-label">{t("Fund Equity", "Капитал фонда")}</div>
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
              <div className="kpi-label">{t("Daily Yield Pace", "Темп дохода")}</div>
              <div className={`kpi-value ${signCls(primaryPayback?.net_carry_per_day_usd)}`} style={{ fontSize: 20 }}>
                {primaryPayback
                  ? `${(num(primaryPayback.net_carry_per_day_usd) ?? 0) >= 0 ? "+" : ""}${fmtUsd(primaryPayback.net_carry_per_day_usd)}/${t("d", "д")}`
                  : "—"}
              </div>
              <div className="kpi-sub">
                {primaryPayback
                  ? `${fmtPct(primaryPayback.current_net_apr_pct, 1)} APR · ${openDealsCount} ${t("active deals", "акт. сделок")}`
                  : `${openDealsCount} ${t("active deals", "акт. сделок")}`}
              </div>
            </div>
          </div>

          <div className="progress-track" aria-hidden="true" style={{ marginTop: 10 }}>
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
                    title={`${sl.name}: ${fx(sl.actual_weight_pct, 1, "%")}`}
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
                    {sl.name.replace(/_paper$/, "").replace(/_/g, " ")} {fx(sl.actual_weight_pct, 0, "%")}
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
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => onNavigate("portfolio", "payback")}
              >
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
            </div>
          )}

          <div className="home-pillar-footer">
            <span className="section-sub">
              {t(
                "Completely separate from the $250k demo fund",
                "Не смешивается с демо-фондом $250k",
              )}
            </span>
            <button
              type="button"
              className="btn btn-sm tab-active"
              onClick={() => onNavigate("wallet")}
            >
              {walletSession?.authenticated
                ? t("Open My Wallet →", "Открыть мой кошелёк →")
                : t("🦊 Connect MetaMask →", "🦊 Подключить кошелёк →")}
            </button>
          </div>
        </section>
      </div>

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
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => onNavigate("radar", "spreads")}
          >
            {t("⚡ Full Market Scanner →", "⚡ Весь сканер рынка →")}
          </button>
        </div>

        <div className="home-opp-grid">
          <button
            type="button"
            className="home-opp-card"
            onClick={() => onNavigate("radar", "spreads")}
          >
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

          <button
            type="button"
            className="home-opp-card"
            onClick={() => onNavigate("radar", "yield")}
          >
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

          <button
            type="button"
            className="home-opp-card"
            onClick={() => onNavigate("radar", "yield")}
          >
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
              "Plain-language explanations of every engine: how it earns, trade examples, and risk guards.",
              "Понятное описание каждой стратегии: на чём зарабатывает, живой пример сделки и защита от просадок.",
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
    </div>
  );
}
