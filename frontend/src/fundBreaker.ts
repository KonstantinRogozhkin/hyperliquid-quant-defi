/**
 * What the circuit breaker stops. The backend rule lives in `src/hl_quant/execution/fund_halt.py`: trouble on
 * the Testnet account stops Testnet only, every other reason stops the live fund and the strategy books too.
 */
import type { CircuitBreakerReason, CircuitBreakerState, FundBreakerState, OverviewPayload } from "./types";

type Bi = { en: string; ru: string };
type WithBreaker = Pick<OverviewPayload, "circuit_breaker"> | null | undefined;

const REASONS: Record<string, Bi> = {
  h6_critical_stress: { en: "Short-term order-book / oracle stress (H6)", ru: "Кратковременный стресс стакана / оракула (H6)" },
  h6_feed_stale: { en: "Market stress scan is out of date (H6)", ru: "Скан рыночного стресса устарел (H6)" },
  mark_oracle_divergence: { en: "Mark vs Oracle price divergence", ru: "Расхождение Mark и Oracle цены" },
  nav_guard_triggered: { en: "Autopilot NAV Guard triggered", ru: "Сработал NAV Guard автопилота" },
  reconciliation_drift: { en: "Exchange vs ledger reconciliation drift", ru: "Расхождение локального учёта с биржей" },
  cooldown_active: { en: "Post-stress protective cooldown", ru: "Защитный cooldown после стресса" },
  drawdown_kill_switch: { en: "Drawdown kill-switch breached", ru: "Превышен лимит просадки (kill-switch)" },
  corrupt_drawdown_pct: { en: "Testnet drawdown cannot be read", ru: "Просадка Testnet не читается" },
  capital_floor_breach: { en: "Capital floor breached", ru: "Нарушен минимальный порог капитала" },
  corrupt_circuit_breaker_state: { en: "Breaker file cannot be read", ru: "Файл стоп-крана не читается" },
  stale_circuit_breaker_evaluation: { en: "Breaker checks are out of date", ru: "Проверка стоп-крана устарела" },
};

export function breakerReasonLabel(code: string | undefined): Bi {
  return REASONS[code ?? ""] ?? { en: code || "Risk protection trigger", ru: code || "Защитный триггер риска" };
}

/** The breaker as the fund and the books see it; a backend without the split reports one state for all. */
export function fundBreaker(cb: CircuitBreakerState | null | undefined): FundBreakerState | null {
  if (!cb) return null;
  return cb.fund ?? { tripped: cb.tripped, reasons: cb.reasons, cooldown_until_ms: cb.cooldown_until_ms };
}

export function fundHalted(data: WithBreaker): boolean {
  return Boolean(fundBreaker(data?.circuit_breaker)?.tripped);
}

/** Tripped by the Testnet account alone: the fund and the books work as usual. */
export function onlyTestnetHalted(data: WithBreaker): boolean {
  return Boolean(data?.circuit_breaker?.tripped) && !fundHalted(data);
}

/** Who is stopped by a tripped breaker, in one plain sentence or two. */
export function breakerScope(cb: CircuitBreakerState): Bi {
  if (!fundBreaker(cb)?.tripped) {
    return {
      en: "Only the Testnet account is stopped. The fund and the strategy books work as usual.",
      ru: "Остановлен только тестовый счёт Testnet. Фонд и книги стратегий работают как обычно.",
    };
  }
  return {
    en: "The fund, the strategy books and Testnet open nothing new and add nothing to open positions. Exits, stops and accounting keep working.",
    ru: "Фонд, книги стратегий и Testnet не открывают новых позиций и не увеличивают старые. Выходы, стопы и учёт работают.",
  };
}

function reasonText(codes: string[]): Bi {
  const labels = codes.map(breakerReasonLabel);
  return { en: labels.map((l) => l.en).join("; "), ru: labels.map((l) => l.ru).join("; ") };
}

/** Books whose page id is not the key their state has in `/overview`. */
const OVERVIEW_KEY: Record<string, string> = { spot_perp: "spot_perp_paper", cross_dex: "cross_dex_paper", metamodel: "paper", metamodel_paper: "paper" };

/** Why the books open nothing now, or null. `strategyId`: what that book itself recorded on its last tick. */
export function entryHaltReason(data: OverviewPayload | null, strategyId?: string): Bi | null {
  if (strategyId === undefined) {
    const fund = fundBreaker(data?.circuit_breaker);
    return fund?.tripped ? reasonText((fund.reasons ?? []).map((r: CircuitBreakerReason) => r.code ?? "")) : null;
  }
  const book = (data as Record<string, unknown> | null)?.[OVERVIEW_KEY[strategyId] ?? strategyId] as { entry_halt?: { reason?: unknown } } | null | undefined;
  const reason = book?.entry_halt?.reason;
  return typeof reason === "string" && reason ? reasonText(reason.split(",")) : null;
}
