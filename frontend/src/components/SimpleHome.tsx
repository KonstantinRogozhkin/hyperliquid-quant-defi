import { CheckIcon } from "@phosphor-icons/react/dist/csr/Check";
import { CopyIcon } from "@phosphor-icons/react/dist/csr/Copy";
import { WalletIcon } from "@phosphor-icons/react/dist/csr/Wallet";
import { useEffect, useMemo, useState } from "react";
import { fundHalted } from "../fundBreaker";
import { fmtPct, fmtSignedUsd, fmtUsd, fx, num, signCls } from "../helpers";
import { useLang } from "../i18n";
import type { AuthSessionPayload, OverviewPayload, PaybackStrategyRow, WorkspaceId } from "../types";
import { isRiskWatchUsable, lossBudgetLeft, NEAR_LIMIT_SHARE, riskWatchExpiryMs } from "./FundRiskWatch";
import { FundEquityChart } from "./HomeVisuals";
import { minLiqBufferPct, ruPlural, shortWallet, useHomeAccount } from "../homeAccount";

type Navigate = (ws: WorkspaceId, sub?: string) => void;
type Tone = "ok" | "warn" | "idle";

/** Plain-language capital buckets for the Simple view (sleeve ids → client-facing groups). */
const ALLOC_GROUPS = [
  { key: "yield", en: "HyperEVM yield strategies", ru: "Доходные стратегии HyperEVM", color: "#2dd4bf" },
  { key: "reserve", en: "Liquid reserve", ru: "Ликвидный резерв", color: "#22c55e" },
  { key: "arb", en: "Arbitrage & carry", ru: "Арбитраж и кэрри", color: "#f59e0b" },
  { key: "defensive", en: "Defensive assets", ru: "Защитные активы", color: "#6175d8" },
] as const;

function allocGroup(sleeve: string): (typeof ALLOC_GROUPS)[number]["key"] {
  if (sleeve === "hyperevm_yield_stack") return "yield";
  if (sleeve === "tier0_lending_reserve" || sleeve === "hlp_savings_reserve") return "reserve";
  if (sleeve === "crisis_cta") return "defensive";
  return "arb";
}

function useCopied(): [boolean, (text: string) => void] {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1500);
    return () => window.clearTimeout(timer);
  }, [copied]);
  const copy = (text: string) => {
    navigator.clipboard?.writeText(text).then(() => setCopied(true), () => undefined);
  };
  return [copied, copy];
}

export function SimpleHome({
  data,
  primaryPayback,
  openDealsCount,
  walletSession,
  onNavigate,
}: {
  data: OverviewPayload | null;
  primaryPayback: PaybackStrategyRow | null;
  openDealsCount: number;
  walletSession: AuthSessionPayload | null;
  onNavigate: Navigate;
}) {
  const { t, lang } = useLang();
  const fund = data?.autopilot ?? null;
  const watch = data?.autopilot_watch ?? null;
  const live = watch && fund && isRiskWatchUsable(watch, fund, Date.now()) ? watch : null;
  const quotesComplete = live
    ? num(live.quotes_required) !== null && live.quotes_received === live.quotes_required && !live.missing_books?.length
    : false;
  // Re-render when the estimate expires (TTL or UTC midnight) even if no new overview arrives.
  const [, refresh] = useState(0);
  useEffect(() => {
    if (!live) return;
    const timer = window.setTimeout(() => refresh((n) => n + 1), Math.max(0, riskWatchExpiryMs(live) - Date.now()));
    return () => window.clearTimeout(timer);
  }, [live]);
  const cbTripped = fundHalted(data);
  const anyAlert = Boolean(data?.onchain_events?.any_alert);

  const mode = live?.budget.mode;
  const status: { tone: Tone; line: string; badge: string; risk: string } = cbTripped
    ? {
        tone: "warn",
        line: t("Protective pause", "Защитная пауза"),
        badge: t("Protective pause", "Защитная пауза"),
        risk: t("Paused", "Пауза"),
      }
    : !live
      ? {
          tone: "idle",
          line: t("Waiting for a fresh risk check", "Ждём свежую оценку риска"),
          badge: t("Updating", "Обновляется"),
          risk: "—",
        }
      : mode === "defensive"
        ? {
            tone: "warn",
            line: t("Defensive mode", "Защитный режим"),
            badge: t("Defensive mode", "Защитный режим"),
            risk: t("Defensive mode", "Защитный режим"),
          }
        : mode === "freeze"
          ? {
              tone: "warn",
              line: t("Risk increases paused", "Наращивание риска остановлено"),
              badge: t("Risk paused", "Риск ограничен"),
              risk: t("Risk increases paused", "Рост риска остановлен"),
            }
          : live.urgent
            ? {
                tone: "warn",
                line: t("Risk recalculation requested", "Запрошен пересчёт риска"),
                badge: t("Recalculating risk", "Пересчёт риска"),
                risk: t("Reduction pending", "Ожидает сокращения"),
              }
          : live.reserve_guard?.blocked
            ? {
                tone: "warn",
                line: t("Reserve deposits paused", "Вложения в резервы приостановлены"),
                badge: t("Reserves paused", "Резервы на паузе"),
                risk: t("Reserves paused", "Резервы на паузе"),
              }
          : quotesComplete && (lossBudgetLeft(live) ?? 1) < NEAR_LIMIT_SHARE
            ? {
                tone: "warn",
                line: t("Close to the daily loss limit", "Близко к дневному лимиту убытка"),
                badge: t("Near the limit", "Близко к лимиту"),
                risk: t("Near the limit", "Близко к лимиту"),
              }
          : {
              tone: quotesComplete ? "ok" : "warn",
              line: quotesComplete ? t("Running normally", "Работает в штатном режиме") : t("Partial estimate", "Неполная оценка"),
              badge: quotesComplete ? t("Running smoothly", "Работает стабильно") : t("Partial estimate", "Неполная оценка"),
              risk: quotesComplete ? t("Protected", "Защищено") : t("Checking", "Проверяется"),
            };

  const start = num(primaryPayback?.starting_capital_usd) ?? num(fund?.starting_capital_usd);
  const fundEquity = num(primaryPayback?.current_equity_usd) ?? num(fund?.net_equity_usd);
  const balance = live ? num(live.estimated_net_usd) : fundEquity;
  const totalGain = balance !== null && start !== null ? balance - start : null;
  const totalGainPct = totalGain !== null && start ? (totalGain / start) * 100 : null;
  const todayPnl = live ? num(live.budget.daily_pnl_usd) : null;
  const opening = live ? num(live.budget.opening_net_usd) : null;
  const todayPct = todayPnl !== null && opening ? (todayPnl / opening) * 100 : null;
  const pace = num(primaryPayback?.observed_net_pnl_per_day_usd);
  const apr = num(primaryPayback?.current_net_apr_pct);
  const day = t("day", "день");
  const startDate = primaryPayback?.history?.[0]?.date ?? null;
  const updatedUtc = live ? new Date(live.ts_ms).toISOString().slice(11, 16) + " UTC" : null;

  const groups = useMemo(() => {
    const totals = new Map<string, number>();
    for (const sl of data?.autopilot?.sleeves ?? []) {
      const w = num(sl.actual_weight_pct) ?? 0;
      if (w <= 0) continue;
      const key = allocGroup(sl.name);
      totals.set(key, (totals.get(key) ?? 0) + w);
    }
    return ALLOC_GROUPS.map((g) => ({ ...g, weight: totals.get(g.key) ?? 0 })).filter((g) => g.weight >= 0.5);
  }, [data]);

  const todayLabel =
    todayPnl === null ? "—" : `${fmtSignedUsd(todayPnl)}${todayPct !== null ? ` (${fmtPct(todayPct, 2)})` : ""}`;
  const feesLabel = !primaryPayback
    ? "—"
    : primaryPayback.status_code === "in_profit"
      ? t("Recovered", "Окуплены")
      : `${fx(primaryPayback.fees_recovered_pct, 0, "%")} ${t("covered by interest and funding", "покрыто процентами и фандингом")}`;
  const feesOk = primaryPayback?.status_code === "in_profit";

  const fundRows: Array<{ key: string; label: string; value: string; cls?: string; dot?: Tone }> = [
    { key: "today", label: t("Today's return", "Доходность за сегодня"), value: todayLabel, cls: signCls(todayPnl), dot: live ? "ok" : "idle" },
    { key: "apr", label: t("Expected return, price moves excluded", "Прогноз доходности без учёта цен"), value: apr === null ? "—" : `${fmtPct(apr, 1, false)} ${t("a year", "годовых")}` },
    {
      key: "tier0",
      label: t("Current reserve rate", "Текущая ставка резерва"),
      value: primaryPayback?.reference_tier0_apr_pct != null ? `${fmtPct(primaryPayback.reference_tier0_apr_pct)} APR` : "—",
      dot: "ok",
    },
    {
      key: "deals",
      label: t("Active trades", "Активные сделки в работе"),
      value: lang === "ru" ? `${openDealsCount} ${ruPlural(openDealsCount, "сделка", "сделки", "сделок")}` : `${openDealsCount}`,
    },
    { key: "fees", label: t("Fund fees", "Комиссии фонда"), value: feesLabel, dot: feesOk ? "ok" : "idle" },
    { key: "risk", label: t("Risk limit", "Ограничение риска"), value: status.risk },
  ];

  return (
    <div className="simple-home" data-testid="simple-home">
      <section className={`simple-status is-${status.tone}${anyAlert ? " has-alert" : ""}`} aria-label={t("Fund status", "Статус фонда")}>
        <span>
          <i aria-hidden="true" />
          {t("Fund status:", "Статус фонда:")} <strong>{status.line}</strong>
        </span>
        <span>
          HLP Vault:{" "}
          <strong className={signCls(data?.frontier_history?.hlp_apr_pct, 1)}>
            {fmtPct(data?.frontier_history?.hlp_apr_pct, 1)}
          </strong>{" "}
          {t("a year", "годовых")}
        </span>
        <button type="button" onClick={() => onNavigate("radar", "signals")}>
          {t("Market:", "Рынок:")}{" "}
          <strong className={anyAlert ? "warn" : ""}>
            {anyAlert ? t("on-chain alerts", "on-chain алерты") : t("Stable", "Стабилен")}
          </strong>
        </button>
      </section>

      {live && !quotesComplete && (
        <div className="simple-alert" role="status">
          {t("Incomplete data. Estimates may use previous prices or balances.",
            "Данные неполные. В оценке могут использоваться прежние цены или остатки.")}
        </div>
      )}
      {live?.reserve_guard?.blocked && (
        <div className="simple-alert" role="status">
          {t("New reserve deposits and yield accrual paused.", "Новые вложения в резервы и начисление процентов приостановлены.")}
        </div>
      )}

      <div className="simple-heading">
        <h2>{t("My portfolio", "Мой портфель")}</h2>
        <span className={`simple-chip is-${status.tone}`}>{status.tone === "ok" ? t("Active", "Активен") : status.badge}</span>
        <span className="simple-demo-chip">{t("Demo capital", "Демо-капитал")}</span>
        {updatedUtc && <span className="simple-time">{updatedUtc}</span>}
      </div>

      <div className="simple-kpis">
        <div className="simple-kpi">
          <span>{t("Current balance", "Текущий баланс")}</span>
          <b>{fmtUsd(balance)}</b>
          <small className={signCls(todayPnl ?? totalGain)}>
            {todayPnl !== null
              ? `${todayLabel} ${t("today", "сегодня")}`
              : totalGain !== null
                ? `${fmtSignedUsd(totalGain)} (${fmtPct(totalGainPct, 2)}) ${t("since start", "с запуска")}`
                : "—"}
          </small>
        </div>
        <div className="simple-kpi">
          <span>{t("Total invested", "Всего инвестировано")}</span>
          <b>{fmtUsd(start)}</b>
          <small>{t("Starting demo capital", "Стартовый демо-капитал")}</small>
        </div>
        <div className="simple-kpi">
          <span>{t("Total income", "Общий доход")}</span>
          <b className={signCls(totalGain)}>{fmtSignedUsd(totalGain)}</b>
          <small className={signCls(pace)}>
            {pace === null ? "—" : `${fmtSignedUsd(pace)} ${t(`a ${day} on average`, `в ${day} в среднем`)}`}
          </small>
        </div>
        <div className="simple-kpi">
          <span>{t("Expected return", "Прогноз доходности")}</span>
          <b>{apr === null ? "—" : `~${fmtPct(apr, 1, false)} APR`}</b>
          <small>
            {status.tone === "ok"
              ? t("Stable risk level", "Стабильный уровень риска")
              : t("Risk under review", "Риск под наблюдением")}
          </small>
        </div>
      </div>

      <div className="simple-grid">
        <section className="simple-card simple-fund" data-testid="simple-fund-card">
          <div className="simple-card-head">
            <h3>{t("Investment fund — Autopilot $250k", "Инвестиционный фонд — Автопилот $250k")}</h3>
            <span className={`simple-chip is-${status.tone}`}>{status.badge}</span>
          </div>
          <div>
            <div className="simple-fund-equity">
              {t("Capital estimate:", "Оценка капитала:")} <b>{fmtUsd(fundEquity)}</b>
            </div>
            <div className="simple-fund-sub">
              {totalGain !== null && fundEquity !== null && start !== null && (
                <span className={signCls(fundEquity - start)}>
                  {fmtSignedUsd(fundEquity - start)} {t("all time", "за всё время")}
                </span>
              )}
              {startDate && <span> · {t("Started:", "Начало:")} {startDate}</span>}
            </div>
          </div>
          <div className={`simple-banner ${signCls(pace) || "flat"}`}>
            {t("Average income:", "Средний доход:")}{" "}
            <b className={signCls(pace)}>{pace === null ? "—" : `${fmtSignedUsd(pace)} ${t(`a ${day}`, `в ${day}`)}`}</b>
          </div>
          <dl className="simple-rows">
            {fundRows.map((row) => (
              <div key={row.key}>
                <dt>
                  <i className={`is-${row.dot ?? "idle"}`} aria-hidden="true" />
                  {row.label}
                </dt>
                <dd className={row.cls}>{row.value}</dd>
              </div>
            ))}
          </dl>
          <FundEquityChart
            ticks={data?.autopilot_equity_curve}
            history={primaryPayback?.history}
            paceUsd={pace}
            equityUsd={fundEquity}
          />
          {groups.length > 0 && (
            <div className="simple-alloc">
              <div className="simple-alloc-bar" role="img" aria-label={t("Capital allocation", "Распределение капитала")}>
                {groups.map((g) => (
                  <span key={g.key} style={{ width: `${g.weight}%`, background: g.color }} />
                ))}
              </div>
              <div className="simple-alloc-legend">
                {groups.map((g) => (
                  <span key={g.key}>
                    <i style={{ background: g.color }} aria-hidden="true" />
                    {lang === "ru" ? g.ru : g.en} <b>{fx(g.weight, 0, "%")}</b>
                  </span>
                ))}
              </div>
            </div>
          )}
          <div className="simple-actions">
            <button type="button" className="simple-btn is-primary" onClick={() => onNavigate("portfolio", "summary")}>
              {t("Open fund", "Открыть фонд")}
            </button>
            <button type="button" className="simple-btn" onClick={() => onNavigate("portfolio", "pnl")}>
              {t("Trade history", "История операций")}
            </button>
            <button type="button" className="simple-link" onClick={() => onNavigate("strategies", "showcase")}>
              {t("About the fund", "Подробнее о фонде")}
            </button>
          </div>
        </section>

        <SimpleWalletCard session={walletSession} onNavigate={onNavigate} />
      </div>
    </div>
  );
}

function SimpleWalletCard({ session, onNavigate }: { session: AuthSessionPayload | null; onNavigate: Navigate }) {
  const { t } = useLang();
  const address = session?.authenticated && session.address ? session.address : null;
  const state = useHomeAccount(address);
  const [copied, copy] = useCopied();
  const account = state?.status === "ok" ? state.account : null;
  const waiting = state?.status === "loading" ? t("Loading…", "Загрузка…") : t("No data yet", "Нет данных");
  const positions = account ? num(account.summary.open_positions_count) ?? account.positions?.length ?? 0 : null;
  const liq = account ? minLiqBufferPct(account) : null;
  // Total net worth is null when an equity-critical section is missing; never substitute a partial figure.
  const netWorth = account ? num(account.summary.total_net_worth_usd) : null;

  return (
    <section className="simple-card simple-wallet" data-testid="simple-wallet-card">
      <div className="simple-card-head">
        <h3>{t("Personal wallet — Hyperliquid", "Личный кошелёк — Hyperliquid")}</h3>
        <span className={`simple-chip ${address ? "is-ok" : "is-idle"}`}>
          {address ? t("Connected", "Подключён") : t("Not connected", "Не подключён")}
        </span>
      </div>

      {address ? (
        <>
          <div className="kpi-label">{t("Active wallet session", "Активная сессия кошелька")}</div>
          <div className="simple-wallet-id">
            <span className="simple-wallet-icon" aria-hidden="true">
              <WalletIcon size={22} />
            </span>
            <div>
              <strong>
                {shortWallet(address)}
                <button
                  type="button"
                  className="simple-copy"
                  onClick={() => copy(address)}
                  aria-label={t("Copy wallet address", "Скопировать адрес кошелька")}
                  title={copied ? t("Copied", "Скопировано") : t("Copy address", "Скопировать адрес")}
                >
                  {copied ? <CheckIcon size={15} /> : <CopyIcon size={15} />}
                </button>
              </strong>
              <span className="pos">{t("Connected · Mainnet", "Подключён · Mainnet")}</span>
            </div>
          </div>
          <dl className="simple-wallet-rows">
            <div>
              <dt>
                {t("Account balance", "Баланс счёта")}
                <small>{t("Spot, perps and vaults", "Спот, перпы и волты")}</small>
              </dt>
              <dd>{account ? (netWorth === null ? t("Unavailable", "Недоступен") : fmtUsd(netWorth)) : waiting}</dd>
            </div>
            <div>
              <dt>{t("Open positions", "Открытые позиции")}</dt>
              <dd>
                {positions === null
                  ? waiting
                  : positions === 0
                    ? t("None", "Нет")
                    : t(`Active (${positions})`, `Активны (${positions})`)}
              </dd>
            </div>
            <div>
              <dt>{t("Safety status", "Статус безопасности")}</dt>
              <dd className={liq === null ? "" : liq >= 20 ? "pos" : liq >= 10 ? "warn" : "neg"}>
                {!account
                  ? waiting
                  : liq === null
                    ? t("Safe", "Безопасно")
                    : liq >= 20
                      ? t("Safe", "Безопасно")
                      : liq >= 10
                        ? t("Watch", "Под наблюдением")
                        : t("Close to liquidation", "Близко к ликвидации")}
              </dd>
            </div>
          </dl>
          <p className="simple-note">
            {t(
              "Your personal Hyperliquid wallet, shown read-only: the site never asks for keys and cannot move funds.",
              "Ваш личный кошелёк на Hyperliquid в режиме только чтения: сайт не просит ключи и не может перемещать средства.",
            )}
          </p>
        </>
      ) : (
        <p className="simple-note">
          {t(
            "Connect MetaMask with a free SIWE signature to see your own balance, positions and liquidation safety here. Read-only: no keys, no trading signatures.",
            "Подключите MetaMask бесплатной подписью SIWE, чтобы видеть здесь свой баланс, позиции и запас до ликвидации. Только чтение: без ключей и торговых подписей.",
          )}
        </p>
      )}

      <div className="simple-actions simple-wallet-actions">
        <button type="button" className="simple-btn is-primary" onClick={() => onNavigate("wallet")}>
          {address ? t("Open wallet", "Открыть кошелёк") : t("Connect wallet", "Подключить кошелёк")}
        </button>
        <span>{t("Wallet funds are kept separate from the investment fund", "Средства кошелька хранятся отдельно от инвестиционного фонда")}</span>
      </div>
    </section>
  );
}
