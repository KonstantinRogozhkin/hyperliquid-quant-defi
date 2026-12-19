import type { WorkspaceId } from "./types";

export interface BiText {
  en: string;
  ru: string;
}

export type BlueprintLaneId = "policy" | "pipeline" | "realtime" | "evolution";

export interface BlueprintLane {
  id: BlueprintLaneId;
  y: number;
  h: number;
  color: string;
  label: BiText;
  cadence: BiText;
}

export interface BlueprintRule {
  label: BiText;
  value: BiText;
}

export interface BlueprintDeepLink {
  workspace: WorkspaceId;
  sub?: string;
  label: BiText;
}

export interface BlueprintNode {
  id: string;
  lane: BlueprintLaneId;
  x: number;
  y: number;
  w: number;
  h: number;
  badge: BiText;
  title: BiText;
  subtitle: BiText;
  summary: BiText;
  rules: BlueprintRule[];
  fallback: BiText;
  deepLink: BlueprintDeepLink;
}

export type EdgeKind = "capital" | "decision" | "guard" | "evolution";

export interface BlueprintEdge {
  from: string;
  to: string;
  kind: EdgeKind;
  label: BiText;
}

export const BLUEPRINT_VIEWBOX = { w: 1120, h: 640 };

export const BLUEPRINT_LANES: BlueprintLane[] = [
  {
    id: "policy",
    y: 16,
    h: 132,
    color: "#10b981",
    label: { en: "1 · Capital Policy & Books", ru: "1 · Политика капитала и книги" },
    cadence: { en: "Git-pinned · Fail-closed", ru: "Закреплено в Git · Fail-closed" },
  },
  {
    id: "pipeline",
    y: 168,
    h: 140,
    color: "#38bdf8",
    label: { en: "2 · Decision Tick Pipeline", ru: "2 · Конвейер тика решений" },
    cadence: { en: "Every 4h (or 1h) · Urgent wake", ru: "Раз в 4ч (или 1ч) · Срочный тик" },
  },
  {
    id: "realtime",
    y: 328,
    h: 140,
    color: "#f59e0b",
    label: { en: "3 · Real-Time Protection Loop", ru: "3 · Защита в реальном времени" },
    cadence: { en: "15s stops · 1m risk & peg", ru: "15с стопы · 1м риск и пег" },
  },
  {
    id: "evolution",
    y: 488,
    h: 136,
    color: "#a78bfa",
    label: { en: "4 · Shadow Lab, AI Arena & Promotion Gate", ru: "4 · Теневая лаборатория, AI Арена и отбор" },
    cadence: { en: "Zero live risk · 30d Gate", ru: "Нулевой риск · Отбор 30 дней" },
  },
];

export const BLUEPRINT_NODES: BlueprintNode[] = [
  // Lane 1: Policy
  {
    id: "v3_policy",
    lane: "policy",
    x: 42,
    y: 52,
    w: 310,
    h: 78,
    badge: { en: "PRIMARY FUND", ru: "ОСНОВНОЙ ФОНД" },
    title: { en: "Autopilot · V3", ru: "Автопилот · V3" },
    subtitle: { en: "fixed_v3 · 5 sleeves + 15% Overlay", ru: "fixed_v3 · 5 рукавов + 15% оверлей" },
    summary: {
      en: "The live paper fund follows a declarative fixed_v3 policy. It holds virtual shares in shared child strategy books and never places live orders.",
      ru: "Живой бумажный фонд работает по декларативной политике fixed_v3. Он держит виртуальные доли в общих книгах стратегий и не отправляет реальные ордера.",
    },
    rules: [
      { label: { en: "Yield Stack", ru: "Yield Stack" }, value: { en: "40% (incl. PT 2× loops)", ru: "40% (вкл. PT 2× циклы)" } },
      { label: { en: "Promoted Pool", ru: "Пул альф" }, value: { en: "35% (market-neutral)", ru: "35% (рыночно-нейтральный)" } },
      { label: { en: "CEX×DEX / Micro / Tier-0", ru: "CEX×DEX / Micro / Tier-0" }, value: { en: "15% / 5% / 5%", ru: "15% / 5% / 5%" } },
    ],
    fallback: {
      en: "Any inactive or drawdown-stopped sleeve automatically parks its share in the Tier-0 reserve.",
      ru: "Любой неактивный или остановленный по просадке рукав автоматически паркует долю в резерв Tier-0.",
    },
    deepLink: { workspace: "portfolio", sub: "summary", label: { en: "Open Autopilot Fund", ru: "Открыть фонд" } },
  },
  {
    id: "child_books",
    lane: "policy",
    x: 404,
    y: 52,
    w: 320,
    h: 78,
    badge: { en: "EXECUTION BOOKS", ru: "КНИГИ СТРАТЕГИЙ" },
    title: { en: "Paper Strategy Books", ru: "Дочерние книги стратегий" },
    subtitle: { en: "Promoted Pool · CEX×DEX · Micro · Yield", ru: "Пул альф · CEX×DEX · Micro · Yield" },
    summary: {
      en: "Each child book computes its own coin-level signals, entries, funding, and stops on its own schedule. The fund aggregates their net equity and coin legs.",
      ru: "Каждая дочерняя книга сама считает сигналы по монетам, входы, фандинг и стопы по своему расписанию. Фонд агрегирует их капитал и чистые позиции.",
    },
    rules: [
      { label: { en: "Promoted Pool", ru: "Пул альф" }, value: { en: "AST & SHA256 sandbox", ru: "Изолированная песочница" } },
      { label: { en: "CEX × DEX", ru: "CEX × DEX" }, value: { en: "≤ 25% per CEX venue", ru: "≤ 25% на одну CEX-площадку" } },
      { label: { en: "Micro-Alpha", ru: "Micro-Alpha" }, value: { en: ":56:30 → :01/:05/:15 windows", ru: "Окна :56:30 → :01/:05/:15" } },
    ],
    fallback: {
      en: "Testnet order execution is disabled by default and hard-pinned to Hyperliquid Testnet.",
      ru: "Реальное исполнение ордеров выключено по умолчанию и жёстко привязано к Testnet.",
    },
    deepLink: { workspace: "strategies", sub: "showcase", label: { en: "Open Strategy Catalog", ru: "Открыть каталог" } },
  },
  {
    id: "safety_ceilings",
    lane: "policy",
    x: 776,
    y: 52,
    w: 302,
    h: 78,
    badge: { en: "HARD INVARIANTS", ru: "ЖЁСТКИЕ ИНВАРИАНТЫ" },
    title: { en: "Code Safety Ceilings", ru: "Потолки безопасности в коде" },
    subtitle: { en: "Max active ≤ 40% · Quarantine = 0%", ru: "Рукав ≤ 40% · Карантин = 0%" },
    summary: {
      en: "Hard-coded limits in Python protect every portfolio file. If any config asks for a limit above a ceiling or allocates to a quarantined sleeve, the fund refuses to tick.",
      ru: "Жёсткие потолки в коде проверяют конфиг каждого портфеля. Если лимит выше порога или дан вес карантинному рукаву, тик отклоняется целиком.",
    },
    rules: [
      { label: { en: "Active sleeve max", ru: "Макс. на 1 рукав" }, value: { en: "≤ 40% NAV", ru: "≤ 40% NAV" } },
      { label: { en: "Net delta cap", ru: "Лимит нетто-дельты" }, value: { en: "Required (> 0) for primary", ru: "Обязателен (> 0) для фонда" } },
      { label: { en: "On breach", ru: "При нарушении" }, value: { en: "Fail-closed (never clipped)", ru: "Отказ запуска (не обрезается)" } },
    ],
    fallback: {
      en: "Raising any ceiling requires a reviewed code PR — config edits alone can never bypass them.",
      ru: "Повышение любого потолка возможно только через ревью кода в PR, а не правкой настроек.",
    },
    deepLink: { workspace: "analytics", label: { en: "Open Performance & Risk", ru: "Открыть риски" } },
  },

  // Lane 2: Tick Pipeline
  {
    id: "precheck",
    lane: "pipeline",
    x: 42,
    y: 208,
    w: 184,
    h: 82,
    badge: { en: "STEP 1", ru: "ШАГ 1" },
    title: { en: "Pre-Check Guards", ru: "Входные проверки" },
    subtitle: { en: "Breaker · Reserve · Clock", ru: "Стоп-кран · Резерв · Тик" },
    summary: {
      en: "Before calculating any weights, the tick skips duplicate timestamps and reads global circuit breaker and reserve health flags.",
      ru: "До расчёта весов тик проверяет идемпотентность времени и считывает статус глобального стоп-крана и здоровья резерва.",
    },
    rules: [
      { label: { en: "Idempotency", ru: "Идемпотентность" }, value: { en: "Skips duplicate intervals", ru: "Пропуск дублирующих тиков" } },
      { label: { en: "NAV Guard", ru: "Защита NAV" }, value: { en: "2-stage quote confirmation", ru: "Двухэтапная проверка цен" } },
    ],
    fallback: {
      en: "On a NAV Guard anomaly, all rebalances pause until a confirming tick validates the quote.",
      ru: "При аномалии NAV Guard ребалансировка ставится на паузу до подтверждения котировки.",
    },
    deepLink: { workspace: "system", label: { en: "Open System Health", ru: "Открыть систему" } },
  },
  {
    id: "targets",
    lane: "pipeline",
    x: 248,
    y: 208,
    w: 184,
    h: 82,
    badge: { en: "STEP 2", ru: "ШАГ 2" },
    title: { en: "Targets & DD Brake", ru: "Цели и тормоз DD" },
    subtitle: { en: "5% warn → ½ · 10% → 0%", ru: "5% DD → ½ · 10% DD → 0%" },
    summary: {
      en: "Loads V3 target weights directly (EWMA smoothing off so policy changes apply cleanly) and applies the per-sleeve drawdown brake.",
      ru: "Берёт целевые веса V3 напрямую (сглаживание EWMA отключено) и применяет порукавный тормоз по просадке.",
    },
    rules: [
      { label: { en: "DD Warn (×2.5)", ru: "Предупреждение DD" }, value: { en: "5% DD cuts sleeve ×0.5", ru: "5% DD режет вес вдвое" } },
      { label: { en: "DD Stop (×2.5)", ru: "Стоп-лосс рукава" }, value: { en: "10% DD sets sleeve to 0%", ru: "10% DD обнуляет рукав" } },
    ],
    fallback: {
      en: "Freed weight from halted or inactive sleeves routes back to Tier-0 (or cash if blocked).",
      ru: "Высвобождённая доля уходит в Tier-0 (или в свободный кэш при блокировке резерва).",
    },
    deepLink: { workspace: "portfolio", sub: "summary", label: { en: "View Fund Weights", ru: "Смотреть веса" } },
  },
  {
    id: "risk_budget",
    lane: "pipeline",
    x: 454,
    y: 208,
    w: 196,
    h: 82,
    badge: { en: "STEP 3", ru: "ШАГ 3" },
    title: { en: "Risk & Loss Budget", ru: "Лимиты и Loss Budget" },
    subtitle: { en: "Normal · Freeze · Defensive", ru: "Normal · Freeze · Defensive" },
    summary: {
      en: "Checks intraday loss and drawdown from peak (latched until UTC midnight) plus real coin-level net delta across all child books.",
      ru: "Проверяет внутридневной убыток и просадку от пика (защёлка до UTC-полуночи), а также монетную нетто-дельту по всем книгам.",
    },
    rules: [
      { label: { en: "Freeze / Defensive", ru: "Freeze / Defensive" }, value: { en: "-0.3% / -0.6% day · -2% DD", ru: "-0.3% / -0.6% день · -2% DD" } },
      { label: { en: "XS / Coin / Net Delta", ru: "XS / Монета / Нетто" }, value: { en: "45% / 3.5% / 3% NAV", ru: "45% / 3.5% / 3% NAV" } },
    ],
    fallback: {
      en: "Always scales whole baskets proportionally — never breaks a single leg of a hedged pair.",
      ru: "Всегда урезает целые корзины пропорционально — не разрывает отдельные ноги хеджа.",
    },
    deepLink: { workspace: "analytics", label: { en: "Inspect Risk Caps", ru: "Открыть лимиты" } },
  },
  {
    id: "rebalance_gate",
    lane: "pipeline",
    x: 672,
    y: 208,
    w: 190,
    h: 82,
    badge: { en: "STEP 4", ru: "ШАГ 4" },
    title: { en: "Rebalance Gate", ru: "Гейт ребалансировки" },
    subtitle: { en: "Deadband · Anti-ping-pong", ru: "Коридор · Анти-пинг-понг" },
    summary: {
      en: "Filters noisy drift and offsets opposing coin orders across sleeves (flow netting) before booking any virtual transfer.",
      ru: "Отсекает шум, учитывает кулдауны и взаимно зачитывает встречные ордера между рукавами (flow netting) до записи перевода.",
    },
    rules: [
      { label: { en: "Deadband / Step", ru: "Коридор / Шаг" }, value: { en: "5% sleeve (10% L1) · ≤ 20%", ru: "5% рукав (10% L1) · ≤ 20%" } },
      { label: { en: "Cooldown / Reverse", ru: "Кулдаун / Разворот" }, value: { en: "2h · 6h (24h Yield Stack)", ru: "2ч · 6ч (24ч Yield Stack)" } },
    ],
    fallback: {
      en: "Emergency budget cuts run as trim-only and never finance unrelated buys.",
      ru: "Аварийные урезания выполняются в режиме trim-only и не финансируют покупки других рукавов.",
    },
    deepLink: { workspace: "portfolio", sub: "payback", label: { en: "Open Capital & Payback", ru: "Открыть окупаемость" } },
  },
  {
    id: "portable_alpha",
    lane: "pipeline",
    x: 884,
    y: 208,
    w: 194,
    h: 82,
    badge: { en: "STEP 5", ru: "ШАГ 5" },
    title: { en: "Portable Alpha (+15%)", ru: "Portable Alpha (+15%)" },
    subtitle: { en: "4 dynamic safety governors", ru: "4 динамических регулятора" },
    summary: {
      en: "Layers up to 15% extra exposure onto healthy HyperCore sleeves on top of yield-bearing collateral, throttled by 4 real-time governors.",
      ru: "Добавляет до 15% дополнительной экспозиции на здоровые HyperCore-рукава поверх доходного залога под контролем 4 регуляторов.",
    },
    rules: [
      { label: { en: "DD Brake / Vol Cap", ru: "Тормоз DD / Волат." }, value: { en: "2%→3.5% · ≤ 7.5% ann.", ru: "2%→3.5% · ≤ 7.5% год." } },
      { label: { en: "Margin / Stressed MMR", ru: "Маржа / MMR стресс" }, value: { en: "≤ 45% (5% T+0) · ≥ 8×", ru: "≤ 45% (5% T+0) · ≥ 8×" } },
    ],
    fallback: {
      en: "Immediately throttles to 0% in Freeze, Defensive, or Circuit Breaker states.",
      ru: "Мгновенно сбрасывается в 0% в режимах Freeze, Defensive или при срабатывании стоп-крана.",
    },
    deepLink: { workspace: "portfolio", sub: "summary", label: { en: "See Overlay Status", ru: "Статус оверлея" } },
  },

  // Lane 3: Real-Time Protection
  {
    id: "paper_risk_watch",
    lane: "realtime",
    x: 42,
    y: 368,
    w: 242,
    h: 82,
    badge: { en: "EVERY 1 MIN", ru: "КАЖДУЮ МИНУТУ" },
    title: { en: "Paper Risk Watch", ru: "Минутный риск-вотчер" },
    subtitle: { en: "Live mids → urgent tick", ru: "Живые цены → срочный тик" },
    summary: {
      en: "Re-marks all open child positions against live mid prices every minute (or immediately after a child book updates). Wakes an urgent fund tick on breach.",
      ru: "Каждую минуту (или сразу после обновления книги) переоценивает открытые позиции по живым mid-ценам. При пробое будит внеочередной тик фонда.",
    },
    rules: [
      { label: { en: "Triggers", ru: "Триггеры" }, value: { en: "Mode flip or cap breach", ru: "Смена режима или пробой капа" } },
      { label: { en: "Isolation", ru: "Изоляция" }, value: { en: "Virtual portfolios separate", ru: "Вирт. портфели не будят фонд" } },
    ],
    fallback: {
      en: "Read-only estimate: only the serialized fund tick writes official NAV and holdings.",
      ru: "Оценка только для чтения: официальный NAV и позиции записывает только тик аллокатора.",
    },
    deepLink: { workspace: "activity", label: { en: "Open Activity Log", ru: "Открыть лог работы" } },
  },
  {
    id: "reserve_peg_watch",
    lane: "realtime",
    x: 306,
    y: 368,
    w: 242,
    h: 82,
    badge: { en: "EVERY 1 MIN", ru: "КАЖДУЮ МИНУТУ" },
    title: { en: "Reserve Peg Watch", ru: "Контроль пега резерва" },
    subtitle: { en: "USDT0/USDC ±50 bps · EVM", ru: "USDT0/USDC ±50 bps · EVM" },
    summary: {
      en: "Monitors stablecoin peg deviation and HyperEVM protocol health independently from slow RPC retries.",
      ru: "Отслеживает отклонение курса стейблкоина и здоровье HyperEVM-протоколов независимо от медленных RPC-повторов.",
    },
    rules: [
      { label: { en: "Peg limit", ru: "Лимит отклонения" }, value: { en: "±50 bps USDT0/USDC", ru: "±50 bps USDT0/USDC" } },
      { label: { en: "Snapshot TTL", ru: "Свежесть данных" }, value: { en: "5m peg · 5h protocol", ru: "5м пег · 5ч протоколы" } },
    ],
    fallback: {
      en: "When blocked, defensive proceeds park in uninvested_cash instead of an impaired reserve.",
      ru: "При блокировке защитные продажи паркуются в свободный кэш, а не в проблемный резерв.",
    },
    deepLink: { workspace: "radar", sub: "yield", label: { en: "Open Yield Scanner", ru: "Открыть доходность" } },
  },
  {
    id: "live_stop_watch",
    lane: "realtime",
    x: 570,
    y: 368,
    w: 242,
    h: 82,
    badge: { en: "EVERY 15 SEC", ru: "КАЖДЫЕ 15 СЕК" },
    title: { en: "Live Stop Watch", ru: "Контроль стопов (15с)" },
    subtitle: { en: "XS books → --exit-only", ru: "XS-книги → только выход" },
    summary: {
      en: "Checks per-coin hard stops and soft trims between hourly ticks using live prices so crashing coins do not wait until :00.",
      ru: "Проверяет жёсткие стопы и мягкие подрезки по монетам между часовыми тиками, чтобы падающие позиции не ждали конца часа.",
    },
    rules: [
      { label: { en: "Scope", ru: "Область действия" }, value: { en: "Stops & trims only", ru: "Только стопы и подрезки" } },
      { label: { en: "Cooldown", ru: "Защита от спама" }, value: { en: "15m per book / slot margin", ru: "15м кулдаун на книгу" } },
    ],
    fallback: {
      en: "Never opens new entries and never alters strategy signals or regular hourly cadence.",
      ru: "Не открывает новые позиции и не меняет сигналы или штатное часовое расписание.",
    },
    deepLink: { workspace: "activity", label: { en: "View Stop Events", ru: "События стопов" } },
  },
  {
    id: "circuit_breaker",
    lane: "realtime",
    x: 834,
    y: 368,
    w: 244,
    h: 82,
    badge: { en: "GLOBAL LATCH", ru: "ГЛОБАЛЬНЫЙ СТОП-КРАН" },
    title: { en: "Circuit Breaker", ru: "Аварийный стоп-кран" },
    subtitle: { en: "OK · Degraded · Halted", ru: "OK · Degraded · Halted" },
    summary: {
      en: "Desk-wide atomic latch checked by every worker before increasing risk. Latches hard halts until explicit operator acknowledgment.",
      ru: "Атомарная защёлка уровня всей платформы, проверяемая перед любым увеличением риска. Критическая остановка снимается только вручную.",
    },
    rules: [
      { label: { en: "Triggers", ru: "Триггеры" }, value: { en: "DD · Oracle > 5% · H6 · Drift", ru: "DD · Оракул > 5% · H6 · Дрифт" } },
      { label: { en: "Degraded CD", ru: "Кулдаун degraded" }, value: { en: "60m clean recovery", ru: "60м после восстановления" } },
    ],
    fallback: {
      en: "Corrupt or unreadable breaker state fails closed (treated as halted).",
      ru: "Повреждённый файл стоп-крана воспринимается как остановка (fail-closed).",
    },
    deepLink: { workspace: "system", label: { en: "Inspect Breaker State", ru: "Статус стоп-крана" } },
  },

  // Lane 4: Evolution & Shadow Lab
  {
    id: "shadow_arena",
    lane: "evolution",
    x: 42,
    y: 528,
    w: 496,
    h: 78,
    badge: { en: "PARALLEL BENCHMARKS", ru: "ПАРАЛЛЕЛЬНЫЕ БЕНЧМАРКИ" },
    title: { en: "Virtual Portfolios, AI Arena & Astra V3 Tilt", ru: "Виртуальные портфели, AI Арена и Astra V3 Tilt" },
    subtitle: { en: "Forward Trial · Max Sharpe · Evidence · Solo/Council LLMs · ±10% Tilt", ru: "Forward Trial · Max Sharpe · Evidence · LLM-совет · ±10% наклон" },
    summary: {
      en: "Runs competing allocators side-by-side on the exact same frozen child-book snapshot after every fund tick — with zero impact on primary fund NAV.",
      ru: "Запускает альтернативные аллокаторы параллельно на том же замороженном снапшоте книг после каждого тика фонда — без риска для основного NAV.",
    },
    rules: [
      { label: { en: "AI Arena", ru: "AI Арена" }, value: { en: "Solo, Median, 3-Stage, Champion", ru: "Соло, Медиана, 3-этапный, Чемпион" } },
      { label: { en: "V3 Challenger", ru: "Челленджер V3" }, value: { en: "GPT-6.3 Astra ±10% tilt", ru: "GPT-6.3 Astra ±10% от V3" } },
      { label: { en: "Safety", ru: "Безопасность" }, value: { en: "Primary opt-in OFF by default", ru: "Доступ к фонду выключен" } },
    ],
    fallback: {
      en: "Any LLM timeout, invalid JSON, or limit breach fails safely back to HOLD with last good weights.",
      ru: "Любой таймаут, битый JSON или нарушение лимита безопасно откатывает решение к HOLD.",
    },
    deepLink: { workspace: "ai_arena", label: { en: "Open AI Arena", ru: "Открыть AI Арену" } },
  },
  {
    id: "promotion_gate",
    lane: "evolution",
    x: 582,
    y: 528,
    w: 496,
    h: 78,
    badge: { en: "READ-ONLY VERDICT", ru: "ВЕРДИКТ БЕЗ АВТОПЕРЕКЛЮЧЕНИЯ" },
    title: { en: "Promotion Gate → Manual PR", ru: "Promotion Gate → Ручной PR" },
    subtitle: { en: "30d live · 95% CI > 0 · Ex-best day · DD ≤ 0.5% · 2× cost", ru: "30 дн. · 95% CI > 0 · Без лучшего дня · DD ≤ 0.5% · 2× издержки" },
    summary: {
      en: "Scores every challenger against the live fund on aligned completed UTC days. Even when ready=true, switching requires a human-reviewed PR.",
      ru: "Сравнивает каждого кандидата с основным фондом на совпавших полных UTC-днях. Даже при статусе ready переключение делает владелец через PR.",
    },
    rules: [
      { label: { en: "Min track", ru: "Мин. история" }, value: { en: "≥ 30 aligned UTC days", ru: "≥ 30 полных UTC-дней" } },
      { label: { en: "Robustness", ru: "Устойчивость" }, value: { en: "Beats fund at 2× fees", ru: "В плюсе при 2× комиссиях" } },
      { label: { en: "Drawdown", ru: "Просадка" }, value: { en: "Candidate MaxDD ≤ 0.5%", ru: "Макс. просадка ≤ 0.5%" } },
    ],
    fallback: {
      en: "No automatic promotion: the fund policy only changes via a Git-tracked PR in autopilot.yaml.",
      ru: "Автоматического переключения нет: политика меняется только через PR с ревью в Git.",
    },
    deepLink: { workspace: "portfolios", label: { en: "Compare Portfolios", ru: "Сравнить портфели" } },
  },
];

export const BLUEPRINT_EDGES: BlueprintEdge[] = [
  // Policy connections
  { from: "v3_policy", to: "child_books", kind: "capital", label: { en: "virtual shares", ru: "виртуальные доли" } },
  { from: "safety_ceilings", to: "v3_policy", kind: "guard", label: { en: "validates YAML", ru: "проверяет конфиг" } },
  { from: "v3_policy", to: "targets", kind: "capital", label: { en: "V3 anchor weights", ru: "базовые веса V3" } },
  { from: "child_books", to: "risk_budget", kind: "decision", label: { en: "coin legs & equity", ru: "монетные ноги и капитал" } },

  // Tick pipeline chain
  { from: "precheck", to: "targets", kind: "decision", label: { en: "guards ok", ru: "допуск ок" } },
  { from: "targets", to: "risk_budget", kind: "decision", label: { en: "target weights", ru: "целевые веса" } },
  { from: "risk_budget", to: "rebalance_gate", kind: "decision", label: { en: "capped weights", ru: "ограниченные веса" } },
  { from: "rebalance_gate", to: "portable_alpha", kind: "decision", label: { en: "booked book", ru: "записанный портфель" } },

  // Real-time guards
  { from: "paper_risk_watch", to: "risk_budget", kind: "guard", label: { en: "urgent wake", ru: "срочный тик" } },
  { from: "reserve_peg_watch", to: "precheck", kind: "guard", label: { en: "peg status", ru: "статус пега" } },
  { from: "live_stop_watch", to: "child_books", kind: "guard", label: { en: "exit-only tick", ru: "тик только выход" } },
  { from: "circuit_breaker", to: "precheck", kind: "guard", label: { en: "entry halt", ru: "стоп входов" } },
  { from: "circuit_breaker", to: "portable_alpha", kind: "guard", label: { en: "overlay → 0%", ru: "оверлей → 0%" } },

  // Shadow Lab & Promotion Gate
  { from: "child_books", to: "shadow_arena", kind: "evolution", label: { en: "frozen snapshot", ru: "общий снапшот" } },
  { from: "shadow_arena", to: "promotion_gate", kind: "evolution", label: { en: "daily excess", ru: "дневной перевес" } },
  { from: "promotion_gate", to: "v3_policy", kind: "evolution", label: { en: "manual PR", ru: "ручной PR" } },
];

export type RiskScenarioId = "normal" | "freeze" | "defensive" | "circuit_breaker" | "reserve_blocked";

export type SleeveStatusTone = "active" | "hold" | "cut" | "cash";

export interface RiskScenarioSleeveRow {
  sleeve: BiText;
  target: string;
  statusTone: SleeveStatusTone;
  status: BiText;
}

export interface RiskScenario {
  id: RiskScenarioId;
  tone: "ok" | "warn" | "danger" | "info";
  title: BiText;
  trigger: BiText;
  overlayState: BiText;
  overlayTone: SleeveStatusTone;
  cashDestination: BiText;
  recovery: BiText;
  summary: BiText;
  sleeves: RiskScenarioSleeveRow[];
}

export const RISK_SCENARIOS: RiskScenario[] = [
  {
    id: "normal",
    tone: "ok",
    title: { en: "Normal", ru: "Нормальный режим" },
    trigger: { en: "Daily loss < 0.3% and peak DD < 2%", ru: "Дневной убыток < 0.3% и DD < 2%" },
    overlayState: { en: "Up to +15% NAV (4 governors)", ru: "До +15% NAV (4 регулятора)" },
    overlayTone: "active",
    cashDestination: { en: "Tier-0 Reserve + Yield Stack", ru: "Резерв Tier-0 + Yield Stack" },
    recovery: { en: "Baseline steady-state operation", ru: "Штатный режим работы фонда" },
    summary: {
      en: "All V3 sleeves run at target weights under per-coin (3.5%), net-delta (3%), and XS cluster (45%) limits.",
      ru: "Все рукава V3 работают на целевых весах в рамках лимитов на монету (3.5%), нетто-дельту (3%) и XS-кластер (45%).",
    },
    sleeves: [
      { sleeve: { en: "HyperEVM Yield Stack", ru: "HyperEVM Yield Stack" }, target: "40%", statusTone: "active", status: { en: "Active · PT 2× loops", ru: "Активен · PT 2× циклы" } },
      { sleeve: { en: "Promoted Alpha Pool", ru: "Пул промо-альф" }, target: "35%", statusTone: "active", status: { en: "Active · DD brake on", ru: "Активен · тормоз DD" } },
      { sleeve: { en: "CEX × DEX Carry", ru: "CEX × DEX арбитраж" }, target: "15%", statusTone: "active", status: { en: "Active · ≤ 25%/CEX", ru: "Активен · ≤ 25%/CEX" } },
      { sleeve: { en: "Micro-Alpha", ru: "Micro-Alpha" }, target: "5%", statusTone: "active", status: { en: "Active · settlement", ru: "Активен · settlement" } },
      { sleeve: { en: "Tier-0 Reserve", ru: "Резерв Tier-0" }, target: "5%", statusTone: "active", status: { en: "Liquid T+0 buffer", ru: "Ликвидный буфер T+0" } },
    ],
  },
  {
    id: "freeze",
    tone: "warn",
    title: { en: "Freeze (-0.3%)", ru: "Заморозка (-0.3%)" },
    trigger: { en: "Intraday loss ≥ 0.3% (latched to UTC midnight)", ru: "Убыток за день ≥ 0.3% (до 00:00 UTC)" },
    overlayState: { en: "0% (throttled off)", ru: "0% (принудительно выкл.)" },
    overlayTone: "cut",
    cashDestination: { en: "Tier-0 Reserve", ru: "Резерв Tier-0" },
    recovery: { en: "Unlocks at next UTC day if loss resets", ru: "Снимается в новые UTC-сутки" },
    summary: {
      en: "Prevents averaging down during a bad day: no sleeve may grow above its held weight; reductions and exits remain allowed.",
      ru: "Запрещает «добирать» риск в убыточный день: ни один рукав не может вырасти выше текущей доли, доступны только сокращения.",
    },
    sleeves: [
      { sleeve: { en: "HyperEVM Yield Stack", ru: "HyperEVM Yield Stack" }, target: "40%", statusTone: "hold", status: { en: "Hold max · no buys", ru: "Не выше текущей · без покупок" } },
      { sleeve: { en: "Promoted Alpha Pool", ru: "Пул промо-альф" }, target: "35%", statusTone: "hold", status: { en: "Hold max · trims allowed", ru: "Без наращивания · можно резать" } },
      { sleeve: { en: "CEX × DEX Carry", ru: "CEX × DEX арбитраж" }, target: "15%", statusTone: "hold", status: { en: "Hold max · no buys", ru: "Без наращивания" } },
      { sleeve: { en: "Micro-Alpha", ru: "Micro-Alpha" }, target: "5%", statusTone: "hold", status: { en: "Hold max · no buys", ru: "Без наращивания" } },
      { sleeve: { en: "Tier-0 Reserve", ru: "Резерв Tier-0" }, target: "5%+", statusTone: "active", status: { en: "Absorbs any reductions", ru: "Принимает высвобожденный кэш" } },
    ],
  },
  {
    id: "defensive",
    tone: "danger",
    title: { en: "Defensive (-0.6% / -2% DD)", ru: "Защита (-0.6% / -2% DD)" },
    trigger: { en: "Daily loss ≥ 0.6% OR peak DD ≥ 2%", ru: "Убыток ≥ 0.6% ИЛИ просадка от пика ≥ 2%" },
    overlayState: { en: "0% (hard off)", ru: "0% (жёстко выкл.)" },
    overlayTone: "cut",
    cashDestination: { en: "Tier-0 Reserve", ru: "Резерв Tier-0" },
    recovery: { en: "Latched through UTC midnight; review DD", ru: "Защёлка до UTC-полуночи; разбор просадки" },
    summary: {
      en: "All RISK_ON sleeves (including Promoted Alpha Pool) are zeroed and moved to Tier-0; non-risk-on sleeves cannot increase.",
      ru: "Все RISK_ON-рукава (включая пул промо-альф) обнуляются с выводом в Tier-0; остальные рукава нельзя наращивать.",
    },
    sleeves: [
      { sleeve: { en: "HyperEVM Yield Stack", ru: "HyperEVM Yield Stack" }, target: "40%", statusTone: "hold", status: { en: "Hold max · no new inflow", ru: "Без новых притоков" } },
      { sleeve: { en: "Promoted Alpha Pool", ru: "Пул промо-альф" }, target: "35%", statusTone: "cut", status: { en: "Cut to 0% (RISK_ON)", ru: "Срез до 0% (RISK_ON)" } },
      { sleeve: { en: "CEX × DEX Carry", ru: "CEX × DEX арбитраж" }, target: "15%", statusTone: "hold", status: { en: "Hold max · no new buys", ru: "Без новых входов" } },
      { sleeve: { en: "Micro-Alpha", ru: "Micro-Alpha" }, target: "5%", statusTone: "hold", status: { en: "Hold max · no new buys", ru: "Без новых входов" } },
      { sleeve: { en: "Tier-0 Reserve", ru: "Резерв Tier-0" }, target: "40%+", statusTone: "active", status: { en: "Receives de-risked capital", ru: "Принимает выведенный капитал" } },
    ],
  },
  {
    id: "circuit_breaker",
    tone: "danger",
    title: { en: "Circuit Breaker", ru: "Стоп-кран" },
    trigger: { en: "DD kill-switch · Oracle > 5% · H6 stress · Drift", ru: "DD kill-switch · Оракул > 5% · H6 · Дрифт" },
    overlayState: { en: "0% (blocked)", ru: "0% (заблокирован)" },
    overlayTone: "cut",
    cashDestination: { en: "Tier-0 Reserve (reduce-only)", ru: "Резерв Tier-0 (только выход)" },
    recovery: { en: "60m cooldown (degraded) or manual ack (halted)", ru: "60м кулдаун (degraded) или ручной сброс" },
    summary: {
      en: "Global atomic latch stops new risk-increasing entries across the entire desk while keeping reduce-only exits operational.",
      ru: "Глобальная защёлка блокирует любые новые рисковые входы по всей платформе, сохраняя рабочими выходы reduce-only.",
    },
    sleeves: [
      { sleeve: { en: "HyperEVM Yield Stack", ru: "HyperEVM Yield Stack" }, target: "40%", statusTone: "hold", status: { en: "No new deposits", ru: "Без новых депозитов" } },
      { sleeve: { en: "Promoted Alpha Pool", ru: "Пул промо-альф" }, target: "35%", statusTone: "hold", status: { en: "Entries halted · exits on", ru: "Входы стоп · выходы работают" } },
      { sleeve: { en: "CEX × DEX Carry", ru: "CEX × DEX арбитраж" }, target: "15%", statusTone: "hold", status: { en: "Entries halted · exits on", ru: "Входы стоп · выходы работают" } },
      { sleeve: { en: "Micro-Alpha", ru: "Micro-Alpha" }, target: "5%", statusTone: "hold", status: { en: "Entries halted · exits on", ru: "Входы стоп · выходы работают" } },
      { sleeve: { en: "Tier-0 Reserve", ru: "Резерв Tier-0" }, target: "5%+", statusTone: "active", status: { en: "Holds freed capital", ru: "Хранит свободный капитал" } },
    ],
  },
  {
    id: "reserve_blocked",
    tone: "info",
    title: { en: "Reserve Blocked", ru: "Блокировка резерва" },
    trigger: { en: "USDT0/USDC > ±50 bps or stale/unhealthy EVM", ru: "USDT0/USDC > ±50 bps или сбой HyperEVM" },
    overlayState: { en: "Active only if healthy", ru: "Только если нет других стопов" },
    overlayTone: "hold",
    cashDestination: { en: "uninvested_cash (not Tier-0)", ru: "Свободный кэш (не Tier-0)" },
    recovery: { en: "Fresh quote inside ±50 bps + recovery confirm", ru: "Свежий курс в ±50 bps + подтверждение" },
    summary: {
      en: "Prevents defensive sales or freed capital from flowing into a de-pegged or stale lending/yield protocol — parks funds in cash instead.",
      ru: "Не пускает высвобождённые средства в проблемный протокол или при отвязке стейблкоина — паркует деньги в чистом кэше.",
    },
    sleeves: [
      { sleeve: { en: "HyperEVM Yield Stack", ru: "HyperEVM Yield Stack" }, target: "40%", statusTone: "hold", status: { en: "No new inflow allowed", ru: "Новые притоки заблокированы" } },
      { sleeve: { en: "Promoted Alpha Pool", ru: "Пул промо-альф" }, target: "35%", statusTone: "active", status: { en: "Unaffected if within caps", ru: "Работает в рамках лимитов" } },
      { sleeve: { en: "CEX × DEX Carry", ru: "CEX × DEX арбитраж" }, target: "15%", statusTone: "active", status: { en: "Unaffected if within caps", ru: "Работает в рамках лимитов" } },
      { sleeve: { en: "Micro-Alpha", ru: "Micro-Alpha" }, target: "5%", statusTone: "active", status: { en: "Unaffected if within caps", ru: "Работает в рамках лимитов" } },
      { sleeve: { en: "uninvested_cash", ru: "Свободный кэш" }, target: "Buffer", statusTone: "cash", status: { en: "Safe parking destination", ru: "Безопасная парковка средств" } },
    ],
  },
];

export interface AllocationSegment {
  id: string;
  label: BiText;
  pct: number;
  color: string;
  detail: BiText;
}

export const V3_ALLOCATION_SEGMENTS: AllocationSegment[] = [
  {
    id: "yield",
    label: { en: "Yield Stack", ru: "Yield Stack" },
    pct: 40,
    color: "#10b981",
    detail: { en: "HyperEVM + Pendle PT 2× loops (vetted allowlist)", ru: "HyperEVM + циклы Pendle PT 2× (белый список)" },
  },
  {
    id: "promoted",
    label: { en: "Promoted Pool", ru: "Пул альф" },
    pct: 35,
    color: "#38bdf8",
    detail: { en: "Blended market-neutral models from sandboxed registry", ru: "Ансамбль рыночно-нейтральных моделей из песочницы" },
  },
  {
    id: "cexdex",
    label: { en: "CEX × DEX", ru: "CEX × DEX" },
    pct: 15,
    color: "#818cf8",
    detail: { en: "Cross-venue funding carry (≤ 25% per CEX)", ru: "Межбиржевой фандинг (≤ 25% на одну CEX)" },
  },
  {
    id: "micro",
    label: { en: "Micro-Alpha", ru: "Micro-Alpha" },
    pct: 5,
    color: "#f59e0b",
    detail: { en: "Pre-settlement & H2 liquidation-wall mean reversion", ru: "Окна фандинга и отскоки от стен ликвидаций H2" },
  },
  {
    id: "tier0",
    label: { en: "Tier-0 Reserve", ru: "Резерв Tier-0" },
    pct: 5,
    color: "#64748b",
    detail: { en: "Liquid T+0 buffer & fallback parking", ru: "Ликвидный буфер T+0 и резервная парковка" },
  },
];

export interface OverlayGovernor {
  code: string;
  title: BiText;
  threshold: string;
  note: BiText;
}

export const OVERLAY_GOVERNORS: OverlayGovernor[] = [
  {
    code: "G1",
    title: { en: "Portfolio DD Brake", ru: "Тормоз по DD портфеля" },
    threshold: "2% → 3.5%",
    note: { en: "Linearly cuts overlay from 100% down to 0%.", ru: "Линейно режет оверлей со 100% до 0%." },
  },
  {
    code: "G2",
    title: { en: "Volatility Cap", ru: "Лимит волатильности" },
    threshold: "≤ 7.5% ann.",
    note: { en: "Scales down if realized or ex-ante vol exceeds target.", ru: "Снижает размер при превышении целевой волатильности." },
  },
  {
    code: "G3",
    title: { en: "Zero-Net Margin Cap", ru: "Лимит маржи (0% неттинг)" },
    threshold: "≤ 45% + 5% T+0",
    note: { en: "Reserves at least 5% liquid T+0 cash without netting.", ru: "Сохраняет ≥ 5% ликвидного T+0 даже без неттинга." },
  },
  {
    code: "G4",
    title: { en: "Stressed MMR Floor", ru: "Стресс-покрытие MMR" },
    threshold: "≥ 8× coverage",
    note: { en: "Binary-searches safe scale to protect margin buffer.", ru: "Подбирает безопасный масштаб для запаса маржи." },
  },
];

export interface PromotionCheckItem {
  metric: string;
  title: BiText;
  detail: BiText;
}

export const PROMOTION_CHECKS: PromotionCheckItem[] = [
  {
    metric: "≥ 30d",
    title: { en: "Aligned UTC Track", ru: "Полная история" },
    detail: { en: "30 completed UTC days with no > 6h tick gap.", ru: "30 завершённых UTC-дней без пропусков > 6ч." },
  },
  {
    metric: "CI > 0",
    title: { en: "Bootstrap 95% CI", ru: "95% доверит. интервал" },
    detail: { en: "Lower bound of daily excess over fund stays above zero.", ru: "Нижняя граница перевеса над фондом строго > 0." },
  },
  {
    metric: "Ex-Best",
    title: { en: "No Lucky Day", ru: "Без одного удачного дня" },
    detail: { en: "Cumulative outperformance stays positive without best day.", ru: "Суммарный перевес > 0 даже без лучшего дня." },
  },
  {
    metric: "≤ 0.5%",
    title: { en: "Drawdown Ceiling", ru: "Контроль просадки" },
    detail: { en: "Candidate peak-to-trough drawdown over window ≤ 0.5%.", ru: "Максимальная просадка кандидата ≤ 0.5%." },
  },
  {
    metric: "2× Cost",
    title: { en: "Double Fee Stress", ru: "Двойные комиссии" },
    detail: { en: "Must still beat primary fund when fund costs are charged 2×.", ru: "Плюс сохраняется даже при двойной оплате издержек." },
  },
];

export interface CadenceStep {
  interval: string;
  color: string;
  title: BiText;
  detail: BiText;
  link?: BlueprintDeepLink;
}

export const CADENCE_TIMELINE: CadenceStep[] = [
  {
    interval: "15s",
    color: "#ef4444",
    title: { en: "Live Stop Watch", ru: "Контроль стопов" },
    detail: { en: "Scans per-coin XS stops and triggers --exit-only ticks.", ru: "Проверяет стопы XS-книг и запускает выходы." },
  },
  {
    interval: "1m",
    color: "#f59e0b",
    title: { en: "Risk & Peg Watch", ru: "Риск и пег" },
    detail: { en: "Re-marks open legs + USDT0/USDC peg; wakes urgent ticks.", ru: "Переоценивает позиции и пег; будит срочный тик." },
  },
  {
    interval: "1h",
    color: "#38bdf8",
    title: { en: "Child Books", ru: "Дочерние книги" },
    detail: { en: "Updates signals, funding, entries, and pre-settlement trades.", ru: "Обновляет сигналы, фандинг и окна settlement." },
    link: { workspace: "pipeline", label: { en: "Pipeline", ru: "Конвейер" } },
  },
  {
    interval: "4h",
    color: "#10b981",
    title: { en: "Autopilot Tick", ru: "Тик автопилота" },
    detail: { en: "Runs the 5-step pipeline and updates shadow portfolios.", ru: "Выполняет 5 шагов и обновляет теневые портфели." },
    link: { workspace: "portfolio", sub: "summary", label: { en: "Fund", ru: "Фонд" } },
  },
  {
    interval: "6h",
    color: "#a78bfa",
    title: { en: "AI Council Tick", ru: "Тик AI-совета" },
    detail: { en: "Evaluates AI Arena & Astra V3 Tilt offline (no live risk).", ru: "Считает решения AI Арены и Astra без риска." },
    link: { workspace: "ai_arena", label: { en: "AI Arena", ru: "AI Арена" } },
  },
  {
    interval: "30d",
    color: "#818cf8",
    title: { en: "Promotion Gate", ru: "Promotion Gate" },
    detail: { en: "Scores challengers vs V3 for a human-reviewed PR.", ru: "Оценивает кандидатов против V3 для ручного PR." },
    link: { workspace: "portfolios", label: { en: "Compare", ru: "Сравнение" } },
  },
];
