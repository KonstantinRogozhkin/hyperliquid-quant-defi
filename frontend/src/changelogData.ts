import { LATEST_CHANGELOG_ID } from "./changelogMeta";

export const REPO_BASE_URL = "https://github.com/KonstantinRogozhkin/hyperliquid-quant-defi";

export type ChangelogCategory = "yield" | "architecture" | "ui" | "safety";

export type ChangelogEraId =
  | "alpha-pool-live"
  | "v2-waves"
  | "v2-engine"
  | "alpha-expansion"
  | "scale-diagnostics"
  | "live-desk"
  | "genesis";

export type ChangelogTone = "ok" | "info" | "warn" | "violet";

export interface BilingualText {
  en: string;
  ru: string;
}

export interface ChangelogPrRef {
  number: number;
  title: string;
  date: string;
}

export interface ChangelogCommitRef {
  sha: string;
  label: string;
}

export interface ChangelogImpactChip {
  label: BilingualText;
  value: string;
  tone?: ChangelogTone;
}

export interface ChangelogFlowStep {
  label: BilingualText;
  value?: string | BilingualText;
  detail?: BilingualText;
  tone?: ChangelogTone;
}

export interface ChangelogComparisonRow {
  label: BilingualText;
  beforeLabel: string;
  afterLabel: string;
  beforePct: number;
  afterPct: number;
  deltaLabel: BilingualText;
  tone?: ChangelogTone;
}

export interface ChangelogBreakdownSegment {
  category: ChangelogCategory;
  count: number;
  detail?: BilingualText;
}

export type ChangelogVisual =
  | {
      kind: "flow";
      title: BilingualText;
      subtitle?: BilingualText;
      steps: ChangelogFlowStep[];
    }
  | {
      kind: "comparison";
      title: BilingualText;
      subtitle?: BilingualText;
      rows: ChangelogComparisonRow[];
    }
  | {
      kind: "breakdown";
      title: BilingualText;
      subtitle?: BilingualText;
      totalLabel?: BilingualText;
      diffSummary?: string;
      segments: ChangelogBreakdownSegment[];
    };

export interface ChangelogBullet {
  en: string;
  ru: string;
  category?: ChangelogCategory;
}

export interface ChangelogEntry {
  id: string;
  era: ChangelogEraId;
  date: string;
  versionTag: string;
  categories: ChangelogCategory[];
  isFeatured?: boolean;
  title: BilingualText;
  summary: BilingualText;
  highlights: ChangelogBullet[];
  impacts: ChangelogImpactChip[];
  visuals?: ChangelogVisual[];
  prs: ChangelogPrRef[];
  commits?: ChangelogCommitRef[];
}

export interface ChangelogHeroMetrics {
  activeSleeves: number;
  venues: number;
  invariants: number;
  automatedTests: number;
}

export const CHANGELOG_HERO_METRICS: ChangelogHeroMetrics = {
  activeSleeves: 14,
  venues: 17,
  invariants: 12,
  automatedTests: 2827,
};

export interface ChangelogEraMeta {
  id: ChangelogEraId;
  range: BilingualText;
  label: BilingualText;
  subtitle: BilingualText;
  accent: "cyan" | "green" | "violet" | "amber";
}

export interface DailyVelocityPoint {
  date: string;
  shortLabel: string;
  prs: number;
  devWaves: number;
  era: ChangelogEraId;
  note: BilingualText;
}

export const CHANGELOG_CATEGORIES: Array<{
  id: "all" | ChangelogCategory;
  en: string;
  ru: string;
  icon: string;
}> = [
  { id: "all", en: "All updates", ru: "Все изменения", icon: "✦" },
  { id: "yield", en: "Alpha & Yield", ru: "Альфа и доходность", icon: "📈" },
  { id: "architecture", en: "Engine & Speed", ru: "Архитектура и скорость", icon: "⚡" },
  { id: "ui", en: "Interface & UX", ru: "Интерфейс и UX", icon: "🎨" },
  { id: "safety", en: "Risk, Audits & Ops", ru: "Риски, аудиты и защита", icon: "🛡️" },
];

export const CHANGELOG_ERAS: ChangelogEraMeta[] = [
  {
    id: "alpha-pool-live",
    range: { en: "Dec 09, 2026", ru: "9 дек 2026" },
    label: {
      en: "New Strategies, Faster Platform & Clearer Reporting",
      ru: "Новые стратегии, скорость работы и удобство отчётности",
    },
    subtitle: {
      en: "Daily onboarding of 10 new strategies, staged capital controls, instant dashboard loading & clear profit reporting",
      ru: "Ежедневный отбор 10 новых стратегий, поэтапный допуск капитала, мгновенная загрузка и наглядная сводка прибыли",
    },
    accent: "green",
  },
  {
    id: "v2-waves",
    range: { en: "Dec 08, 2026", ru: "8 дек 2026" },
    label: { en: "Waves 1–3 & Live Desk UX", ru: "Волны 1–3 и новый Live Desk" },
    subtitle: {
      en: "80x faster /metrics, soft-trim XSec stops, 17-venue L2 depth & full UI upgrade",
      ru: "Ускорение /metrics в 80×, мягкие стопы XSec, L2-стакан 17 бирж и редизайн UX",
    },
    accent: "cyan",
  },
  {
    id: "v2-engine",
    range: { en: "Dec 06–07, 2026", ru: "6–7 дек 2026" },
    label: { en: "Architecture v2.1 / v2.2", ru: "Архитектура v2.1 / v2.2" },
    subtitle: {
      en: "3-plane Docker runtime, shared WS bus, SQLite OrderLedger & UnifiedPortfolio",
      ru: "3-контурный Docker, общая WS-шина, SQLite OrderLedger и UnifiedPortfolio",
    },
    accent: "green",
  },
  {
    id: "alpha-expansion",
    range: { en: "Dec 05–06, 2026", ru: "5–6 дек 2026" },
    label: { en: "13-Sleeve Alpha Expansion", ru: "Расширение до 13 стратегий" },
    subtitle: {
      en: "5 XSec alpha sleeves, Listing Short, 17 venues, Activity Log & Strategy Guide",
      ru: "5 рукавов XSec-альфы, шорт листингов, 17 бирж, «Лог работы» и гайд по стратегиям",
    },
    accent: "violet",
  },
  {
    id: "scale-diagnostics",
    range: { en: "Dec 01–04, 2026", ru: "1–4 дек 2026" },
    label: { en: "20% APY Scale & 12 Invariants", ru: "Разгон к 20% APY и 12 инвариантов" },
    subtitle: {
      en: "Doctor invariants, trade timelines, counterfactual gates & SIWE API tokens",
      ru: "Инварианты Doctor, почасовые графики сделок, контрфактика и API-токены SIWE",
    },
    accent: "amber",
  },
  {
    id: "live-desk",
    range: { en: "Nov 29–30, 2026", ru: "29–30 ноя 2026" },
    label: { en: "Human-Centric Live Desk & Payback", ru: "Live Desk, MetaMask и Payback" },
    subtitle: {
      en: "4-workspace redesign, MetaMask SIWE wallet, CEX×DEX, Boros, Stat-Arb & T-KAN MM",
      ru: "4 рабочих пространства, вход через MetaMask, CEX×DEX, Boros, Stat-Arb и T-KAN MM",
    },
    accent: "cyan",
  },
  {
    id: "genesis",
    range: { en: "Nov 26–28, 2026", ru: "26–28 ноя 2026" },
    label: { en: "Genesis & Hardening", ru: "Запуск платформы и аудит" },
    subtitle: {
      en: "FastAPI + React SPA, Autopilot, HIP-3, Spot+Perp, Grafana & 100+ safety fixes",
      ru: "FastAPI + React SPA, Автопилот, HIP-3, Spot+Perp, Grafana и 100+ фиксов безопасности",
    },
    accent: "amber",
  },
];

export const DAILY_VELOCITY: DailyVelocityPoint[] = [
  {
    date: "2026-11-26",
    shortLabel: "26 Nov",
    prs: 3,
    devWaves: 0,
    era: "genesis",
    note: { en: "Initial FastAPI + React SPA + Dokploy CI/CD", ru: "Запуск FastAPI + React SPA + Dokploy CI/CD" },
  },
  {
    date: "2026-11-27",
    shortLabel: "27 Nov",
    prs: 25,
    devWaves: 0,
    era: "genesis",
    note: { en: "Autopilot, Spot+Perp, HIP-3, Grafana & RU/EN UI", ru: "Автопилот, Spot+Perp, HIP-3, Grafana и RU/EN" },
  },
  {
    date: "2026-11-28",
    shortLabel: "28 Nov",
    prs: 17,
    devWaves: 0,
    era: "genesis",
    note: { en: "Capital & Payback tab + 100+ audit safety fixes", ru: "Вкладка Payback и 100+ фиксов аудита" },
  },
  {
    date: "2026-11-29",
    shortLabel: "29 Nov",
    prs: 22,
    devWaves: 0,
    era: "live-desk",
    note: { en: "CEX×DEX, Stat-Arb, Tier-0 reserve & Go-Live Gate", ru: "CEX×DEX, Stat-Arb, резерв Tier-0 и Go-Live Gate" },
  },
  {
    date: "2026-11-30",
    shortLabel: "30 Nov",
    prs: 13,
    devWaves: 0,
    era: "live-desk",
    note: { en: "4-workspace UX, MetaMask SIWE & T-KAN MM", ru: "Редизайн 4 разделов, MetaMask SIWE и T-KAN MM" },
  },
  {
    date: "2026-12-01",
    shortLabel: "01 Dec",
    prs: 12,
    devWaves: 0,
    era: "scale-diagnostics",
    note: { en: "Read-only API tokens, Boros/MicroAlpha & Security model", ru: "Read-only API-токены, Boros/MicroAlpha и SECURITY.md" },
  },
  {
    date: "2026-12-02",
    shortLabel: "02 Dec",
    prs: 8,
    devWaves: 0,
    era: "scale-diagnostics",
    note: { en: "Diagnostic Doctor API, Bridge & Yield Sprints 2–3", ru: "Диагностика Doctor API, Bridge и спринты доходности" },
  },
  {
    date: "2026-12-03",
    shortLabel: "03 Dec",
    prs: 10,
    devWaves: 0,
    era: "scale-diagnostics",
    note: { en: "12 Quant Invariants, hourly trade timelines & Counterfactuals", ru: "12 квантовых инвариантов, таймлайны сделок и контрфактика" },
  },
  {
    date: "2026-12-04",
    shortLabel: "04 Dec",
    prs: 12,
    devWaves: 0,
    era: "scale-diagnostics",
    note: { en: "Yield Waves 1–3, 4x CEX×DEX capacity & ALO state machine", ru: "Волны доходности 1–3, 4× ёмкость CEX×DEX и ALO-автомат" },
  },
  {
    date: "2026-12-05",
    shortLabel: "05 Dec",
    prs: 22,
    devWaves: 0,
    era: "alpha-expansion",
    note: { en: "XSec Alpha, Listing Short, Activity Log & Strategy Guide", ru: "XSec-альфа, шорт листингов, «Лог работы» и гайд" },
  },
  {
    date: "2026-12-06",
    shortLabel: "06 Dec",
    prs: 14,
    devWaves: 9,
    era: "v2-engine",
    note: { en: "Waves 6–13 + v2.1/v2.2 3-Plane Architecture & Sandbox", ru: "Волны 6–13 + 3-контурная архитектура v2.1/v2.2" },
  },
  {
    date: "2026-12-07",
    shortLabel: "07 Dec",
    prs: 1,
    devWaves: 11,
    era: "v2-engine",
    note: { en: "RL Alpha Ensemble, Smart Autopilot & 50x API speedup", ru: "RL-ансамбль, Smart Autopilot и ускорение API в 50×" },
  },
  {
    date: "2026-12-08",
    shortLabel: "08 Dec",
    prs: 3,
    devWaves: 6,
    era: "v2-waves",
    note: { en: "PR #164–166, 17-venue modal & Waves 1–3 release", ru: "PR #164–166, модалка 17 бирж и релиз Волн 1–3" },
  },
  {
    date: "2026-12-09",
    shortLabel: "09 Dec",
    prs: 10,
    devWaves: 0,
    era: "alpha-pool-live",
    note: {
      en: "10 updates: 10 new strategies with staged capital controls, Live Profit Board, 257× faster radar & cleaner numbers",
      ru: "10 обновлений: 10 новых стратегий с поэтапным допуском капитала, панель прибыли, ускорение радара в 257× и чистые цифры",
    },
  },
];

export const CHANGELOG_ENTRIES: ChangelogEntry[] = [
  {
    id: "daily-2026-12-09",
    era: "alpha-pool-live",
    date: "2026-12-09",
    versionTag: "2026-12-09 · 10 PRs",
    categories: ["yield", "architecture", "ui", "safety"],
    isFeatured: true,
    title: {
      en: "New Strategies with Staged Capital Controls, Live Profit Board & Instant Platform Speed",
      ru: "Новые стратегии с защищённым допуском к капиталу, панель прибыли в реальном времени и мгновенная загрузка",
    },
    summary: {
      en: "Delivered 10 updates across profitability, risk protection, speed, and reporting: launched daily onboarding of new market-neutral strategies (first 10 vetted models already active) behind a 3-step capital approval ladder, made the main dashboard and 17-exchange scanner load dramatically faster, added an executive Live Profit & Autopilot Status Board, and cleaned up financial numbers across every screen.",
      ru: "За день внедрили 10 обновлений по всем ключевым направлениям: запустили ежедневный отбор новых рыночно-нейтральных стратегий (первые 10 проверенных моделей уже работают) с защищённым поэтапным допуском к капиталу фонда, ускорили открытие основных экранов и радара бирж в десятки раз, добавили наглядную сводку прибыли и статуса Автопилота на главную страницу, а также очистили все финансовые цифры от лишнего визуального шума.",
    },
    highlights: [
      {
        en: "Daily onboarding of new strategies with 3-step capital protection (PR #170, #172, #174, #176): launched automated daily vetting of new market-neutral strategies — the first 10 verified models are already live. Fund money is guarded by a strict ladder: new models start with 0% capital, unlock up to 6% after 2 days of steady profit, and up to 15% only after a full week of proven stability, automatically scaling back on any drawdown.",
        ru: "Ежедневный отбор новых стратегий и 3-ступенчатая защита капитала (PR #170, #172, #174, #176): запущена система регулярного отбора новых рыночно-нейтральных стратегий — первые 10 проверенных моделей уже в работе. Деньги фонда защищены поэтапным допуском: сначала модель работает без капитала (0%), после 2 суток стабильной прибыли получает до 6% фонда и только после недели безупречной работы — до 15%, с автоматическим снижением лимита при просадке.",
        category: "yield",
      },
      {
        en: "Portfolio tuning toward stable 20%+ annual return (PR #167): cleared false monitoring alerts spotted in the first 11 hours after our major release and improved how Autopilot allocates capital. Stronger strategies receive priority, idle capital drag was reduced, and projected portfolio return moved comfortably above the 20% annual target with full risk buffers intact.",
        ru: "Настройка портфеля к стабильной цели 20%+ годовых (PR #167): по итогам первых 11 часов работы после крупного релиза устранены ложные тревоги контроля и улучшено распределение капитала Автопилотом. Сильные стратегии получают приоритет, снижены простои свободных средств, а расчётная доходность портфеля вышла уверенно выше целевых 20% годовых при полном запасе прочности.",
        category: "yield",
      },
      {
        en: "Stricter approval controls before strategies manage capital (PR #173): whenever telemetry is incomplete or metrics look uncertain, automated promotion now pauses instead of taking blind risk. Visual interface updates no longer reset accumulated strategy track records, and statistical validation of risk and return became significantly more reliable.",
        ru: "Усиленный контроль перед допуском стратегий к реальному капиталу (PR #173): при нехватке данных или сомнительных показателях система теперь автоматически ставит повышение на паузу вместо рискованного запуска. Обновления интерфейса больше не обнуляют накопленную историю результатов стратегий, а статистическая проверка доходности и рисков стала заметно надёжнее.",
        category: "safety",
      },
      {
        en: "Instant dashboard loading & 257× faster 17-exchange scanner (PR #169): market data now refreshes smoothly in the background, and a slowdown on one external exchange can no longer stall the entire screen. The cross-exchange radar responds 257× faster, health checks run 79× faster, and home page data size dropped by two-thirds.",
        ru: "Мгновенная загрузка платформы и ускорение радара 17 бирж в 257 раз (PR #169): данные обновляются в фоновом режиме, а задержка одной внешней биржи больше не тормозит всю таблицу. Радар 17 бирж отвечает в 257 раз быстрее, проверка состояния системы — в 79 раз быстрее, а объём передаваемых данных при открытии главной страницы уменьшился на две трети.",
        category: "architecture",
      },
      {
        en: "Executive Live Profit & Autopilot Status Board (PR #168): added a clear management overview right on the Home screen and Autopilot Fund tab — showing 24h, 7d, and all-time profit, expected annual return, open positions, strategy-by-strategy contribution, and the top 3 winning and losing trades with clear exit reasons.",
        ru: "Управленческая панель прибыли и статуса Автопилота на Главной (PR #168): добавлена единая сводка для быстрого контроля фонда — прибыль за день, неделю и всё время, ожидаемая доходность, открытые сделки, вклад каждой стратегии в результат и топ-3 лучших и худших сделок с понятными причинами закрытия.",
        category: "ui",
      },
      {
        en: "Clean, noise-free financial numbers across every screen (PR #171, #175): unified how money and percentages are displayed — amounts from $1 show whole dollars without cluttering cents or trailing zeros, negligible micro-fluctuations are hidden, and thousands use compact spacing so large figures read effortlessly at a glance.",
        ru: "Чистые и легко читаемые цифры во всём интерфейсе (PR #171, #175): введён единый стандарт отображения финансовых показателей — суммы от $1 показываются в целых долларах без лишних центов и нулей, микроскопический шум скрывается, а разряды тысяч разделяются аккуратным компактным пробелом, чтобы отчёты читались с первого взгляда.",
        category: "ui",
      },
    ],
    impacts: [
      { label: { en: "Updates shipped", ru: "Обновлений за день" }, value: "10", tone: "violet" },
      { label: { en: "New strategies in pool", ru: "Новых стратегий в пуле" }, value: "+10", tone: "ok" },
      { label: { en: "Exchange radar speed", ru: "Скорость радара бирж" }, value: "257×", tone: "info" },
      { label: { en: "Home page traffic", ru: "Трафик Главной" }, value: "-67%", tone: "ok" },
    ],
    visuals: [
      {
        kind: "breakdown",
        title: {
          en: "Where Effort Went on Dec 9",
          ru: "Куда направили усилия 9 декабря",
        },
        subtitle: {
          en: "10 delivered improvements balanced across profitability, UX, speed, and risk protection",
          ru: "10 внедрённых обновлений по 4 ключевым направлениям развития платформы",
        },
        totalLabel: { en: "10 updates", ru: "10 обновлений" },
        diffSummary: "127 files",
        segments: [
          {
            category: "yield",
            count: 4,
            detail: {
              en: "10 new strategies, staged capital controls & 20%+ return tuning",
              ru: "10 новых стратегий, поэтапный допуск капитала и цель 20%+ годовых",
            },
          },
          {
            category: "ui",
            count: 4,
            detail: {
              en: "Executive profit board, clean noise-free numbers & readable sums",
              ru: "Панель прибыли на Главной, чистые цифры без шума и аккуратные суммы",
            },
          },
          {
            category: "architecture",
            count: 1,
            detail: {
              en: "Instant dashboard loading, 257× faster radar & lighter app",
              ru: "Мгновенное открытие Главной, ускорение радара в 257× и лёгкий интерфейс",
            },
          },
          {
            category: "safety",
            count: 1,
            detail: {
              en: "Pause-on-uncertainty risk gates & stricter strategy validation",
              ru: "Автопауза при неполных данных и усиленная проверка рисков",
            },
          },
        ],
      },
      {
        kind: "flow",
        title: {
          en: "How New Strategies Earn Fund Capital",
          ru: "Как новые стратегии получают доступ к капиталу фонда",
        },
        subtitle: {
          en: "Protected 5-stage pipeline from daily onboarding to full Autopilot allocation",
          ru: "Защищённый пошаговый путь от ежедневного отбора до полноценной работы в Автопилоте",
        },
        steps: [
          {
            label: { en: "Daily Vetting", ru: "Ежедневный отбор" },
            value: { en: "Auto-check", ru: "Автопроверка" },
            detail: { en: "Stability & market neutrality", ru: "Стабильность и нейтральность" },
            tone: "info",
          },
          {
            label: { en: "Strategy Pool", ru: "Пул стратегий" },
            value: { en: "10 models", ru: "10 моделей" },
            detail: { en: "Live tracking & daily additions", ru: "Живой учёт и пополнение" },
            tone: "violet",
          },
          {
            label: { en: "1. Observation", ru: "1. Наблюдение" },
            value: { en: "0% capital", ru: "0% капитала" },
            detail: { en: "Safe probation, zero fund risk", ru: "Безопасный старт без риска" },
            tone: "warn",
          },
          {
            label: { en: "2. Trial Cap", ru: "2. Тест-лимит" },
            value: { en: "Up to 6%", ru: "До 6% фонда" },
            detail: { en: "After 2 days of steady profit", ru: "После 2 суток стабильной прибыли" },
            tone: "info",
          },
          {
            label: { en: "3. Core Pool", ru: "3. Основной пул" },
            value: { en: "Up to 15%", ru: "До 15% фонда" },
            detail: { en: "After 7 days of proven results", ru: "После 7 суток доказанной работы" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "comparison",
        title: {
          en: "Speed & Usability Gains (Before → After)",
          ru: "Что стало быстрее и удобнее (До → После)",
        },
        subtitle: {
          en: "Measured improvements in page loading speed, data weight, and number readability",
          ru: "Подтверждённые замеры скорости загрузки, лёгкости экранов и читаемости цифр",
        },
        rows: [
          {
            label: { en: "17-Exchange Radar load time", ru: "Открытие радара 17 бирж" },
            beforeLabel: "3.37 s",
            afterLabel: "0.01 s",
            beforePct: 100,
            afterPct: 3,
            deltaLabel: { en: "257× faster", ru: "в 257× быстрее" },
            tone: "ok",
          },
          {
            label: { en: "System health check time", ru: "Проверка здоровья системы" },
            beforeLabel: "0.44 s",
            afterLabel: "0.005 s",
            beforePct: 100,
            afterPct: 3,
            deltaLabel: { en: "79× faster", ru: "в 79× быстрее" },
            tone: "ok",
          },
          {
            label: { en: "Home page data transfer", ru: "Объём данных Главной" },
            beforeLabel: "395 KB",
            afterLabel: "132 KB",
            beforePct: 100,
            afterPct: 33,
            deltaLabel: { en: "67% lighter", ru: "на 67% легче" },
            tone: "info",
          },
          {
            label: { en: "Initial web app size", ru: "Размер веб-приложения" },
            beforeLabel: "246 KB",
            afterLabel: "114 KB",
            beforePct: 100,
            afterPct: 46,
            deltaLabel: { en: "54% smaller", ru: "на 54% компактнее" },
            tone: "violet",
          },
          {
            label: { en: "Spacing inside large sums", ru: "Пробелы в крупных суммах" },
            beforeLabel: "16.9 px",
            afterLabel: "5.6 px",
            beforePct: 100,
            afterPct: 33,
            deltaLabel: { en: "3× cleaner", ru: "в 3× аккуратнее" },
            tone: "info",
          },
        ],
      },
    ],
    prs: [
      {
        number: 176,
        title: "feat(autopilot,alpha-pool): fail-closed Autopilot graduation for Promoted Alpha Pool (Shadow 0% → Sandbox 48h+ → Core 168h+)",
        date: "2026-12-09",
      },
      {
        number: 175,
        title: "fix(ui): narrow 0.20em NNBSP (U+202F) thousands spacing via bundled HLThinSep micro-font",
        date: "2026-12-09",
      },
      {
        number: 173,
        title: "fix(gates,shadow,mm): fail-closed промоушн-гейты, изоляция когорт, HAC/block-bootstrap и цель 20% APY",
        date: "2026-12-09",
      },
      {
        number: 174,
        title: "fix(promoted-pool,ui): live registry sync over stale pool summary & space thousands grouping",
        date: "2026-12-09",
      },
      {
        number: 172,
        title: "chore(alphas): ежедневное пополнение пула моделей (2026-12-09: +10/↑0/-0)",
        date: "2026-12-09",
      },
      {
        number: 171,
        title: "feat(ui,alpha-pool): политика отображения цифр без шума (Zero-Noise) и 30д окно CI-гейта пула",
        date: "2026-12-09",
      },
      {
        number: 170,
        title: "feat(alpha-pool): 8-признаковая песочница без pickle и ежедневно пополняемый пул нейтральных альф",
        date: "2026-12-09",
      },
      {
        number: 169,
        title: "perf(live-desk): моментальная загрузка /overview, SWR-кэш, фикс 4.5с залипания /arb-spreads и оптимизация JS-бандла",
        date: "2026-12-09",
      },
      {
        number: 168,
        title: "feat(frontend): Live PnL & Autopilot Status Board (Home + Autopilot Fund)",
        date: "2026-12-09",
      },
      {
        number: 167,
        title: "fix(quant,ops): 11h post-release audit fixes & stable >=20% Net APY upgrades",
        date: "2026-12-09",
      },
    ],
  },
  {
    id: "v2-waves-1-3-5be48e7",
    era: "v2-waves",
    date: "2026-12-08",
    versionTag: "v2.2 · Waves 1–3",
    categories: ["yield", "architecture", "safety", "ui"],
    title: {
      en: "Post-Deploy Waves 1–3: Alpha Unlock, Soft-Trim Stops & 80x Faster Metrics",
      ru: "Волны 1–3: разгон альфы, мягкие стопы XSec и ускорение /metrics в 80×",
    },
    summary: {
      en: "Closed 27 live post-deploy audit findings and shipped all 10 high-impact yield & observability upgrades — from vol-scaled soft stops in XSec to split-cache /metrics and cross-venue L2 depth.",
      ru: "Закрыли 27 находок живого аудита и внедрили 10 апгрейдов доходности и скорости: от мягких стопов XSec и разблокировки Micro-Alpha до раздельного кэша /metrics и симулятора стакана для кросс-биржевых пар.",
    },
    highlights: [
      {
        en: "XSec soft-trim stop-loss: replaced rigid full-close stops with vol-scaled 50% trim at -3.0σ and full exit at -4.5σ (with opposite-leg neutrality trim) + 2h rebalance for xsec_alpha.",
        ru: "Мягкие стопы XSec: заменили жёсткое закрытие на сокращение 50% при -3.0σ и полный выход на -4.5σ с парным тримом обратной ноги (INV-08), а ребаланс xsec_alpha ускорили с 6ч до 2ч.",
        category: "yield",
      },
      {
        en: "Unblocked Micro-Alpha & Carry utilization: real L1 BBO spread from the market-data bus/l2Book replaces 50k impactPxs; cron jitter tolerance (0.85h/1.35h), 36h payback for confirmed streaks, underwater rotation & 5% Boros sandbox.",
        ru: "Разблокировали Micro-Alpha и carry: вместо грубого impactPxs используется реальный L1 BBO; добавлен jitter-допуск для серий фандинга, окупаемость до 36ч при streak ≥ 2, ротация просевших слотов и песочница до 5% для Boros.",
        category: "yield",
      },
      {
        en: "Split-cache /metrics & 1.2ms optimizer: separated slow analytics from fast realtime v2 gauges (~485ms → 6ms), accelerated UnifiedPortfolioOptimizer.solve to 1.2ms, and added v1:v2 cross-venue depth (okx:aster, binance:lighter).",
        ru: "Раздельный кэш /metrics (~485ms → 6ms), ускорение солвера UnifiedPortfolio до 1.2ms и поддержка пар вида «биржа A ↔ биржа B» (okx:aster, binance:lighter) в симуляторе стакана.",
        category: "architecture",
      },
      {
        en: "Zero ledger spam & honest telemetry: Schmitt-trigger hysteresis stopped xyz:META OrderLedger chatter (+6,626 → ~400 ev/h), blocked uncalibrated MM fallbacks (INV-09), fixed per-coupon arb-history cadence, and reconciled +$111 XSec partial trims.",
        ru: "Остановили дребезг OrderLedger (+6,626 → ~400 соб./ч), запретили котировать некалиброванные монеты в ММ (INV-09), исправили по-купонный APR в истории спредов и закрыли дрифт +$111 в XSec.",
        category: "safety",
      },
    ],
    impacts: [
      { label: { en: "/metrics p95", ru: "/metrics p95" }, value: "485ms → 6ms", tone: "info" },
      { label: { en: "Optimizer solve", ru: "Солвер портфеля" }, value: "4.3ms → 1.2ms", tone: "ok" },
      { label: { en: "OrderLedger", ru: "Шум OrderLedger" }, value: "-94% events/h", tone: "ok" },
      { label: { en: "Test suite", ru: "Автотесты" }, value: "2\u202F628 + 121", tone: "violet" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: { en: "Platform Speed & Efficiency Gains", ru: "Ускорение и разгрузка системы" },
        rows: [
          {
            label: { en: "Monitoring refresh time", ru: "Скорость обновления мониторинга" },
            beforeLabel: "0.49 s",
            afterLabel: "0.006 s",
            beforePct: 100,
            afterPct: 3,
            deltaLabel: { en: "80× faster", ru: "в 80× быстрее" },
            tone: "ok",
          },
          {
            label: { en: "Portfolio optimization time", ru: "Скорость расчёта портфеля" },
            beforeLabel: "4.3 ms",
            afterLabel: "1.2 ms",
            beforePct: 100,
            afterPct: 28,
            deltaLabel: { en: "3.6× faster", ru: "в 3.6× быстрее" },
            tone: "info",
          },
          {
            label: { en: "Redundant order log noise", ru: "Лишние записи журнала ордеров" },
            beforeLabel: "6\u202F626/h",
            afterLabel: "400/h",
            beforePct: 100,
            afterPct: 6,
            deltaLabel: { en: "94% less noise", ru: "на 94% меньше шума" },
            tone: "ok",
          },
        ],
      },
    ],
    prs: [
      {
        number: 166,
        title: "feat(release): Architecture v2.1/v2.2, Smart Autopilot, Waves 1–3 & Live Desk UX",
        date: "2026-12-08",
      },
    ],
    commits: [
      { sha: "5be48e7", label: "Waves 1–3: Alpha Unlock, Split /metrics & Hotfixes" },
      { sha: "e9b3877", label: "Comprehensive 34-Endpoint Live API Audit Remediation" },
    ],
  },
  {
    id: "live-desk-ux-and-spread-modal",
    era: "v2-waves",
    date: "2026-12-08",
    versionTag: "PR #164–#165",
    categories: ["ui", "yield"],
    title: {
      en: "Live Desk UX Stages 2–3, ⌘K Command Palette & 17-Venue Spread Modal",
      ru: "Редизайн Live Desk (⌘K, живая Главная), модалка спредов 17 бирж и P0–P2 доходности",
    },
    summary: {
      en: "Transformed daily navigation with instant ⌘K search, collapsible sidebar, hover chart readouts, a deep 7-day spread + L2 depth modal for cross-exchange radar rows, and Autopilot yield waves P0–P2.",
      ru: "Сделали платформу быстрой и удобной для ежедневной работы: добавили поиск ⌘K, сворачиваемый сайдбар, интерактивные графики, подробную модалку с 7-дневным спредом и L2-стаканом по любой паре 17 бирж, а также волны P0–P2 по доходности.",
    },
    highlights: [
      {
        en: "⌘K Command Palette searches sections, open fund deals, strategies, and quick actions from any screen.",
        ru: "Быстрый поиск ⌘K мгновенно находит разделы, открытые сделки фонда, стратегии и быстрые действия с любого экрана.",
        category: "ui",
      },
      {
        en: "Live Arb Spread Modal: click any row in the 17-venue funding scanner to inspect 7-day realized APR, basis chart, and live L2 clip slippage.",
        ru: "Модальное окно межбиржевого спреда: клик по любой строке радара открывает 7-дневный график спреда, базис и симуляцию проскальзывания по L2-стакану.",
        category: "ui",
      },
      {
        en: "Yield Waves P0–P2: aligned carry_risk_monitor with scheduler flags, upgraded UnifiedPortfolio mode, unlocked Autopilot reallocation & boosted carry utilization.",
        ru: "Волны P0–P2 по доходности: выровняли риск-монитор со всеми флагами планировщика, улучшили режим UnifiedPortfolio и сняли блокировки реаллокации Автопилота.",
        category: "yield",
      },
    ],
    impacts: [
      { label: { en: "Venues", ru: "Бирж в радаре" }, value: "17 CEX/DEX", tone: "info" },
      { label: { en: "Quick nav", ru: "Навигация" }, value: "⌘K + Presets", tone: "violet" },
      { label: { en: "Sidebar", ru: "Сайдбар" }, value: "Collapsible", tone: "ok" },
    ],
    prs: [
      {
        number: 165,
        title: "feat(quant): повышение доходности деска (волны P0–P2) — паритет risk-monitor, режим UnifiedPortfolio, реаллокация Автопилота и утилизация carry",
        date: "2026-12-08",
      },
      {
        number: 164,
        title: "feat(frontend): Этапы 2–3 улучшения Live Desk (⌘K, живая Главная, сделки фонда, графики, пресеты и сайдбар)",
        date: "2026-12-08",
      },
    ],
    commits: [{ sha: "06aa091", label: "Live Arb Spread Modal (7d chart + L2 simulator)" }],
  },
  {
    id: "smart-autopilot-rl-ensemble-dev",
    era: "v2-engine",
    date: "2026-12-07",
    versionTag: "v2.2 · Smart Core",
    categories: ["yield", "architecture", "ui"],
    title: {
      en: "Smart Autopilot, 4-Component Neutral Alpha Ensemble & Interactive Strategy Catalog",
      ru: "Ядро Smart Autopilot, 4-компонентный альфа-ансамбль и таблица стратегий",
    },
    summary: {
      en: "Introduced Bayesian/CUSUM drawdown brakes, counterfactual calibrator, dynamic idle-floor release, 4-component neutral alpha ensemble, and a full interactive Strategy Catalog table.",
      ru: "Внедрили умное ядро Автопилота (рыночные режимы, Bayes/CUSUM-тормоз, динамический выпуск резерва), проверенный 4-компонентный нейтральный альфа-ансамбль, vol-адаптивные стопы в Stat-Arb и интерактивный каталог стратегий.",
    },
    highlights: [
      {
        en: "Smart Autopilot core: regime detection, live CUSUM brake from ticks.parquet, RoSM sizing, counterfactual calibration & dynamic idle-floor release.",
        ru: "Ядро Smart Autopilot: детектор режимов рынка, живой CUSUM-тормоз, RoSM-сайзинг, калибровка гейтов и динамическое освобождение неиспользуемого пола.",
        category: "yield",
      },
      {
        en: "4-component neutral alpha ensemble validated with deep OOS, LOCO (Leave-One-Coin-Out) & 10bp stress gates in the strategy sandbox.",
        ru: "Интеграция 4-компонентного нейтрального альфа-ансамбля с глубокой проверкой устойчивости (H1/H2, 10 б.п., LOCO без BTC-ноги).",
        category: "yield",
      },
      {
        en: "Complete information-architecture redesign of the Live Desk sidebar and interactive /strategies catalog table with weights, APR & sparklines.",
        ru: "Переработана информационная архитектура навигации и каталог /strategies превращён в полноценную интерактивную витрину с весами, APR и спарклайнами.",
        category: "ui",
      },
    ],
    impacts: [
      { label: { en: "API speed", ru: "Скорость API" }, value: "50×–100×", tone: "info" },
      { label: { en: "Alpha guards", ru: "Гейты песочницы" }, value: "H1/H2 + LOCO", tone: "ok" },
      { label: { en: "Stat-Arb", ru: "Стоп Stat-Arb" }, value: "Vol-adaptive", tone: "warn" },
    ],
    prs: [
      {
        number: 163,
        title: "fix(scheduler): неверный флаг --enable-oi-scaled-clip-gate в micro_alpha_paper",
        date: "2026-12-07",
      },
    ],
    commits: [
      { sha: "5f6adbb", label: "Interactive Strategy Catalog /strategies" },
      { sha: "9d7fc2d", label: "Vol-adaptive stop-loss & cap_trim hysteresis in Stat-Arb" },
      { sha: "307f9a4", label: "Live Desk Information Architecture Redesign" },
      { sha: "823562e", label: "P0–P3 System Improvements & RL Ensemble Scaling" },
      { sha: "055ea0c", label: "4-Component Neutral Alpha Ensemble Integration" },
      { sha: "e1ed5ea", label: "Smart Autopilot Core (Regimes, Bayes/CUSUM, RoSM)" },
    ],
  },
  {
    id: "architecture-v2-1-v2-2",
    era: "v2-engine",
    date: "2026-12-06",
    versionTag: "v2.1 → v2.2",
    categories: ["architecture", "safety"],
    title: {
      en: "Architecture v2.1 / v2.2: 3-Plane Runtime, Shared WS Bus & SQLite OrderLedger",
      ru: "Архитектура v2.1 / v2.2: 3-контурный рантайм, общая WS-шина и SQLite OrderLedger",
    },
    summary: {
      en: "Rebuilt the core infrastructure into clean domain packages with an append-only SQLite WAL OrderLedger, shared async WebSocket MarketDataBus, UnifiedPortfolioOptimizer, ShadowRunner, and isolated 3-plane Docker Compose.",
      ru: "Перевели платформу на модульную архитектуру v2.1/v2.2: разделили процессы на 3 контура (market-data, execution, batch), внедрили общую async WS-шину, append-only SQLite WAL OrderLedger, UnifiedPortfolioOptimizer и ShadowRunner.",
    },
    highlights: [
      {
        en: "v2.1 Core: unified InstrumentRegistry, FactorStore, append-only SQLite WAL OrderLedger, and ExecutionCore with VenueAdapter.",
        ru: "Ядро v2.1: единый реестр инструментов InstrumentRegistry, FactorStore, отказоустойчивый SQLite WAL OrderLedger и ExecutionCore.",
        category: "architecture",
      },
      {
        en: "v2.2 3-Plane Runtime: shared async WS MarketDataBus, low-latency MM runner, in-process fast jobs, CentralTreasuryEngine, and declarative YAML config tree with AST boundary guards.",
        ru: "Рантайм v2.2: общая async WS-шина, low-latency раннер, CentralTreasuryEngine, декларативные YAML-конфиги и AST-страж границ пакетов.",
        category: "architecture",
      },
      {
        en: "Tracks A–C: OpenAPI/TS contract parity, promotion gate for shadow testing, SLO alerts & 50×–100× API telemetry caching.",
        ru: "Треки A–C: жёсткий OpenAPI↔TS контракт, promotion-gate для теневого тестирования, SLO-алерты и ускорение API в 50–100×.",
        category: "safety",
      },
    ],
    impacts: [
      { label: { en: "Process planes", ru: "Контуров стека" }, value: "6 containers", tone: "info" },
      { label: { en: "Order ledger", ru: "Журнал ордеров" }, value: "SQLite WAL", tone: "ok" },
      { label: { en: "Market data", ru: "Данные стакана" }, value: "Shared WS Bus", tone: "violet" },
    ],
    prs: [],
    commits: [
      { sha: "4cf19ca", label: "50x–100x API Speedup & Live Netting" },
      { sha: "19a94e0", label: "Tracks A, B & C (YAML, Promotion Gate, Bus, OpenAPI)" },
      { sha: "2546103", label: "Isolated Local v2.2 Docker Stack (8082/8002)" },
      { sha: "58d8863", label: "v2.1/v2.2 Runtime Cutover & CLI Runners" },
      { sha: "1380006", label: "Architecture v2.2 (MarketDataBus, Optimizer, ShadowRunner)" },
      { sha: "68b31c9", label: "Architecture v2.1 (Registry, OrderLedger, ExecutionCore)" },
    ],
  },
  {
    id: "waves-6-13-quant-overhaul",
    era: "alpha-expansion",
    date: "2026-12-06",
    versionTag: "Waves 6–13",
    categories: ["yield", "safety", "architecture"],
    title: {
      en: "Waves 6–13: 7-Direction Quant Audit, Market-Neutral Sandbox & Funding Survival EV",
      ru: "Волны 6–13: квантовый аудит по 7 направлениям, песочница без утечек и выживаемость фандинга",
    },
    summary: {
      en: "Shipped 14 major PRs in one intensive stabilization & research cycle: Funding Survival EV, counterfactual gate ablation, Conditional MM EV, Wick Ladder sandbox, deploy-epoch comparisons, and 30× faster CI/tests.",
      ru: "За один мощный цикл закрыли 14 PR: модель выживаемости фандинга, несмещённую OOS-абляцию гейтов, условный EV-оптимизатор MM, анти-утечную песочницу стратегий с 7-дневным форвард-судьёй, сравнение эпох деплоя и ускорение CI/тестов.",
    },
    highlights: [
      {
        en: "Anti-leakage market-neutral sandbox & 7-day forward judge (PR #156), plus Funding Survival EV & Conditional MM EV (PR #151).",
        ru: "Рыночно-нейтральная песочница без lookahead-утечек и 7-дневный форвард-судья (PR #156), модель выживаемости фандинга и условный EV-оптимизатор ММ (PR #151).",
        category: "yield",
      },
      {
        en: "Pair execution controller, deploy-epoch before/after comparison, Listing Short intraday stops & delisting state machine (PR #150).",
        ru: "Контроллер парного исполнения, сравнение эпох до/после деплоя, внутричасовые стопы и стейт-машина делистинга для Listing Short (PR #150).",
        category: "safety",
      },
      {
        en: "Progressive Live Desk telemetry loading + gzip (PR #152), XS INV-08 neutrality & Ledoit-Wolf covariance (PR #146), and Waves 8–13 Doctor/INV-09/MM/Autopilot hardening (PR #153–#160).",
        ru: "Прогрессивная загрузка Live Desk + gzip (PR #152), нейтральность XS INV-08 и ковариация Ledoit-Wolf (PR #146), а также глубокая чистка волн 8–13 (PR #153–#160).",
        category: "architecture",
      },
    ],
    impacts: [
      { label: { en: "PRs shipped", ru: "Слито PR" }, value: "14 PRs", tone: "info" },
      { label: { en: "Audit tracks", ru: "Направлений" }, value: "7 quant tracks", tone: "ok" },
      { label: { en: "Sandbox", ru: "Песочница" }, value: "Zero leakage", tone: "violet" },
    ],
    prs: [
      { number: 160, title: "feat(wave13): unified 7-direction quant audit overhaul + Wave 12 INV-09/gates fixes", date: "2026-12-06" },
      { number: 158, title: "fix(wave11): Doctor/MM/Payback diagnostics & Autopilot/XSec risk fixes", date: "2026-12-06" },
      { number: 157, title: "docs(wave10): stabilize CI latency test, update README & full GitHub Wiki", date: "2026-12-06" },
      { number: 156, title: "feat(sandbox): market-neutral strategy contract, anti-leakage sandbox & 7-day forward judge", date: "2026-12-06" },
      { number: 155, title: "fix(wave10): lower HLP weight defaults, fix INV-09/INV-12, MM viability/toxicity, readiness & gates", date: "2026-12-06" },
      { number: 154, title: "fix(wave9): MM empty-universe crash, calibration wipe, windowed diagnostics & Autopilot APY drag", date: "2026-12-06" },
      { number: 153, title: "fix(wave8): 20% APY Autopilot architecture, INV-04..08, Testnet ALO, MM & API security", date: "2026-12-06" },
      { number: 152, title: "perf(live-desk): ускорение загрузки телеметрии Live Desk (кэширование, gzip, progressive load)", date: "2026-12-06" },
      { number: 151, title: "feat(wave7): P1/P2 Funding Survival EV, Counterfactual Gate Ablation, Conditional MM EV, Wick Ladder Sandbox & Live Borrow Gate", date: "2026-12-06" },
      { number: 150, title: "feat(wave7): P0/P1 Listing Short stops/delisting, Autopilot cluster/payback, Pair Controller & deploy epochs", date: "2026-12-06" },
      { number: 149, title: "chore(ci): ускорение apt-get update (ubuntu.sources) и устранение CPU-конкуренции фронтенда", date: "2026-12-06" },
      { number: 148, title: "fix(wave6): carry gates, Stat-Arb tuning, MM/T-KAN sync & Testnet cancel/oracle guards", date: "2026-12-06" },
      { number: 147, title: "chore(ci,test): ускорение GitHub Actions CI/Release, Docker-сборок и тестов", date: "2026-12-06" },
      { number: 146, title: "fix(wave6): XS INV-08 neutrality, Autopilot anti-churn, HLP 96h lockup & Ledoit-Wolf covariance", date: "2026-12-06" },
    ],
  },
  {
    id: "wave-4-5-sleeves-and-venues",
    era: "alpha-expansion",
    date: "2026-12-05",
    versionTag: "Waves 4–5",
    categories: ["yield", "ui", "architecture"],
    title: {
      en: "XSec Alpha Family (5 Sleeves), Listing Short, 17 Venues & Plain-Language Guide",
      ru: "Семейство XSec-альфы (5 рукавов), шорт листингов, новые биржи и гайд по стратегиям",
    },
    summary: {
      en: "Expanded the desk to 13 live paper strategies and 17 exchanges, launched Portable Alpha overlay, Activity Log, interactive deal & scanner modals, and sped up local tests from ~4 min to 6.8 seconds.",
      ru: "Расширили деск до 13 стратегий и 17 бирж, добавили Portable Alpha overlay, вкладку «Лог работы», модалки сделок с графиками двух ног, подробный справочник стратегий простыми словами и ускорили тесты с ~4 минут до 6.8 секунд.",
    },
    highlights: [
      {
        en: "5 new market-neutral alpha sleeves: xsec_alpha (24h BTC-residual reversal), xs_funding_shock, xs_session_vol, xs_clv_pressure, xs_funding_vr, plus Listing Short.",
        ru: "Запустили 6 новых альфа-рукавов: xsec_alpha, xs_funding_shock, xs_session_vol, xs_clv_pressure, xs_funding_vr и шорт новых листингов (listing_short).",
        category: "yield",
      },
      {
        en: "Expanded multi-venue reach: added Aster DEX, Gate.io, Bitget, MEXC, Kraken Futures, Deribit USDC, Phemex, Variational Omni & GRVT.",
        ru: "Подключили 9 новых площадок: Aster DEX, Gate.io, Bitget, MEXC, Kraken Futures, Deribit USDC, Phemex, Variational Omni и GRVT.",
        category: "yield",
      },
      {
        en: "Rich Live Desk UX: Activity Log (/ops/activity), 2-leg deal spread modal, HIP-3/Spot+Perp scanner modal, persistent MetaMask SIWE sessions & plain-language Strategy Guide.",
        ru: "Большой апгрейд интерфейса: вкладка «Лог работы», модалка сделки с графиком двух ног, модалка сканера, сохранение сессии MetaMask и раздел «Описание стратегий» простыми словами.",
        category: "ui",
      },
      {
        en: "Capital efficiency & engineering velocity: yield-bearing margin collateral, master order netting, portfolio stress audit, and pytest speedup (4 min → 6.8s).",
        ru: "Доходное маржинальное обеспечение, мастер-неттинг ордеров, стресс-аудит портфеля и ускорение make lint / pytest с 3–5 минут до ~6.8 с.",
        category: "architecture",
      },
    ],
    impacts: [
      { label: { en: "Strategies", ru: "Стратегий" }, value: "13 sleeves", tone: "ok" },
      { label: { en: "New venues", ru: "Новых бирж" }, value: "+9 CEX/DEX", tone: "info" },
      { label: { en: "Test speed", ru: "Скорость тестов" }, value: "4m → 6.8s", tone: "violet" },
    ],
    prs: [
      { number: 145, title: "feat(wave4): PR 4 — MM v4, T-KAN v4, Boros P0/P1 fixes, Micro-Alpha v2 & Testnet ALO", date: "2026-12-05" },
      { number: 144, title: "chore(test,lint): ускорение make lint и uv run pytest (~3-5 мин -> ~6.8с)", date: "2026-12-05" },
      { number: 143, title: "feat(wave4): PR 3 — Deribit USDC, Phemex, Variational Omni, GRVT & carry utilization fixes", date: "2026-12-05" },
      { number: 142, title: "feat(wave5): paper-рукав шорта новых листингов и три фикса учёта", date: "2026-12-05" },
      { number: 141, title: "feat(wave4): PR 2 — XS CLV-14 & Funding-VR sleeves, DVOL guard, Portable Alpha overlay & P0/P1 audit fixes", date: "2026-12-05" },
      { number: 140, title: "feat(wave4): Autopilot lockup/tier0 fixes, Yield Stack v2, Crisis-CTA v4, Stat-Arb v4, and Payback/Doctor repairs", date: "2026-12-05" },
      { number: 139, title: "feat(frontend): подробный раздел «Описание стратегий» простыми словами и вкладка в окне стратегии", date: "2026-12-05" },
      { number: 138, title: "fix(wave3): unwind HIP-3 lighter:* zombies, unstarve MM with BTC DVOL guard, and repair Pendle Boros Sandbox", date: "2026-12-05" },
      { number: 137, title: "feat(wave3): add XS Session-Vol sleeve, MEXC/Kraken Futures CEX×DEX, and fix Cross-DEX throughput", date: "2026-12-05" },
      { number: 136, title: "fix(wave3): unstarve Autopilot XS & Yield Stack, fix Doctor/Telemetry/Spot+Perp/Stat-Arb", date: "2026-12-05" },
      { number: 135, title: "fix(wave2): MM profitability fixes (funding accrual, growth-mode metadata, WS queue-touch) & HIP-3 carry bugfixes", date: "2026-12-05" },
      { number: 134, title: "feat(wave2): xs_funding_shock_paper sleeve, Aster DEX & Gate.io/Bitget with settlement-clock guards", date: "2026-12-05" },
      { number: 133, title: "feat(wave2): Crisis-CTA v3 (10% cap + GrowthMacro9), Stat-Arb v3 & honest HyperEVM lendBorrow", date: "2026-12-05" },
      { number: 132, title: "feat(radar-strategy-modals): модалка строки сканера HIP-3/спот+перп, расшифровка причин пропуска и новое окно стратегии", date: "2026-12-05" },
      { number: 131, title: "feat(capital-efficiency): доходное маржинальное обеспечение, мастер-неттинг ордеров и стресс-аудит портфеля", date: "2026-12-05" },
      { number: 130, title: "fix(carry-alpha): фиксы Boros, Spot+Perp, Stat-Arb v2, Micro-Alpha и Paradex/dYdX в Cross-DEX", date: "2026-12-05" },
      { number: 129, title: "feat(activity-log): вкладка «Лог работы» с фасетами, инспектором и единым /api/v1/activity", date: "2026-12-05" },
      { number: 128, title: "feat(portfolio-deal-modal): модалка сделки с графиком двух ног и спреда + тултипы", date: "2026-12-05" },
      { number: 127, title: "feat(auth): сохранение SIWE-сессии MetaMask и повторный просмотр API-токена", date: "2026-12-05" },
      { number: 126, title: "feat(cta-autopilot): апгрейд Crisis-CTA v2 и фикс багов аллокации, HLP TVL и комиссий Autopilot", date: "2026-12-05" },
      { number: 125, title: "feat(xsec-alpha): новый рукав кросс-секционного 24h BTC-residual reversal + dislocation на HyperCore", date: "2026-12-05" },
      { number: 124, title: "feat(micro-alpha-mm-crossdex): гигиена Micro-Alpha, честный +60s маркаут MM/T-KAN и ёмкость Cross-DEX", date: "2026-12-05" },
    ],
  },
  {
    id: "yield-waves-and-alo-executor",
    era: "scale-diagnostics",
    date: "2026-12-04",
    versionTag: "Yield Waves 1–3",
    categories: ["yield", "safety"],
    title: {
      en: "Scaling Toward 20%+ APY: 4× CEX×DEX Capacity, 9 Yield Levers & Two-Leg ALO State Machine",
      ru: "Масштабирование к 20%+ APY: 4× ёмкость CEX×DEX, 9 рычагов доходности и ALO-автомат",
    },
    summary: {
      en: "Eliminated yield leaks across Autopilot, Carry, Stat-Arb, HIP-3, Boros, and MM while introducing a sequential two-leg ALO execution state machine with orphan watchdog on Testnet.",
      ru: "Закрыли 9 системных утечек доходности, увеличили ёмкость CEX×DEX в 4 раза, ввели когортный учёт since_deploy, честную контрфактику и последовательный двухногий ALO-автомат с watchdog «сирот» на Testnet.",
    },
    highlights: [
      {
        en: "Sequential two-leg ALO Testnet executor with IOC verification and automatic orphan-position watchdog (PR #123).",
        ru: "Последовательный двухногий ALO-автомат исполнения на Testnet с проверкой IOC и watchdog-контролем висячих ног (PR #123).",
        category: "safety",
      },
      {
        en: "Unlocked 4× CEX×DEX capacity, concave child-slicing on HIP-3, Binance real OI & Tier-0 hurdle scaling for Stat-Arb (PR #114–#122).",
        ru: "Разблокировали 4× ёмкость CEX×DEX, вогнутую нарезку ордеров в HIP-3, реальный OI Binance и масштабирование Stat-Arb (PR #114–#122).",
        category: "yield",
      },
      {
        en: "Trade-journal integrity, since_deploy cohorts, honest counterfactual engine & Tier-0 benchmark accounting (PR #120).",
        ru: "Целостность журнала сделок, когорты since_deploy, честная оценка пропущенных сделок и бенчмарк Tier-0 (PR #120).",
        category: "safety",
      },
    ],
    impacts: [
      { label: { en: "CEX×DEX cap", ru: "Ёмкость CEX×DEX" }, value: "4× unlocked", tone: "ok" },
      { label: { en: "Yield audit", ru: "Рычаги доходности" }, value: "9 levers", tone: "info" },
      { label: { en: "Testnet ALO", ru: "Исполнитель ALO" }, value: "2-leg FSM", tone: "warn" },
    ],
    prs: [
      { number: 123, title: "feat(testnet-executor): последовательный двухногий ALO автомат, проверка IOC и watchdog сирот", date: "2026-12-04" },
      { number: 122, title: "feat(cexdex-hip3): разблокировка 4x ёмкости CEXxDEX, фикс Lever 5 squeeze, дискретный фандинг и симметрия HIP-3", date: "2026-12-04" },
      { number: 121, title: "feat(autopilot-statarb): разблокировка капитала Autopilot, Tier-0 hurdle и масштабирование Stat-Arb", date: "2026-12-04" },
      { number: 120, title: "fix(accounting-cohorts): целостность журнала сделок, когорты since_deploy, честный Counterfactual и Tier-0 бенчмарк", date: "2026-12-04" },
      { number: 119, title: "fix(audit-00514e1): устранение оставшихся утечек доходности, багов PnL Bridge и пробелов исполнения после PR #118", date: "2026-12-04" },
      { number: 118, title: "feat(audit-9-levers): устранение утечек доходности и оптимизация Autopilot/Carry/Stat-Arb/MM/Testnet", date: "2026-12-04" },
      { number: 117, title: "feat(yield-wave3): финальное масштабирование Autopilot к 20%+ годовых и fallback EWMA APR", date: "2026-12-04" },
      { number: 116, title: "feat(yield-wave2): масштабирование доходности к 20% годовых, look-through альфа, Stat-Arb/CEX-DEX и MM toxicity guard", date: "2026-12-04" },
      { number: 115, title: "feat(yield-wave1): Autopilot EWMA/zero-cost/lookthrough-fee, Stat-Arb z-hook, HIP-3 OI/ROE, MM v3 wide-spread recovery & Boros guards", date: "2026-12-04" },
      { number: 114, title: "feat(yield-p1): Stat-Arb OOS pair expansion, Binance real OI, CEXxDEX adaptive gates/ROE exit, and HIP-3 half-life/concave slicing/telemetry", date: "2026-12-04" },
      { number: 113, title: "feat(yield-p0): Micro-Alpha live hourly scan & Tier-2 OI, MM v3 calibrated floor/cooldown/US Open, and Boros TTM fee & underwater exit", date: "2026-12-04" },
      { number: 112, title: "feat(yield-p0): fix Autopilot allocation leaks, Crisis-CTA EWMA/HIP-3, MM readiness, and Spot+Perp negative-ROE exit", date: "2026-12-04" },
    ],
  },
  {
    id: "12-invariants-doctor-and-timelines",
    era: "scale-diagnostics",
    date: "2026-12-03",
    versionTag: "Doctor & 12 INV",
    categories: ["safety", "ui", "architecture"],
    title: {
      en: "12 Quant Invariants, Hourly Trade Timelines & Notification Center",
      ru: "12 квантовых инвариантов Doctor, почасовые таймлайны сделок и центр уведомлений",
    },
    summary: {
      en: "Built an automated mathematical health engine (INV-01..INV-12) that audits PnL attribution, funding signs, neutrality, and calibration continuously — plus hourly timelines for every deal and a top-right notification center.",
      ru: "Построили автоматический аудит здоровья системы по 12 квантовым инвариантам (INV-01..INV-12), добавили почасовую историю каждой сделки от входа до выхода и вынесли уведомления и статус стоп-крана в удобную панель справа вверху.",
    },
    highlights: [
      {
        en: "12 Quant Invariants (INV-01..INV-12): continuous verification of attribution, carry excess ROE, churn, neutrality, MM calibration & Testnet bridge.",
        ru: "12 квантовых инвариантов (INV-01..INV-12): постоянная проверка атрибуции PnL, избыточного ROE, churn, нейтральности, калибровки ММ и моста Testnet.",
        category: "safety",
      },
      {
        en: "Hourly trade timelines (/api/v1/trades/{id}/timeline) tracking APR, accrued funding, fees & net PnL from entry to exit.",
        ru: "Почасовой таймлайн каждой сделки (/api/v1/trades/{id}/timeline): динамика APR, накопленного фандинга, комиссий и чистого PnL.",
        category: "architecture",
      },
      {
        en: "Top-right Notification Center & circuit-breaker banner (PR #107), plus full Markdown API docs sync (PR #111).",
        ru: "Центр уведомлений и индикатор стоп-крана в шапке справа (PR #107) + синхронизация документации API и экспорта в Markdown (PR #111).",
        category: "ui",
      },
    ],
    impacts: [
      { label: { en: "Invariants", ru: "Инвариантов" }, value: "INV-01..12", tone: "warn" },
      { label: { en: "Timelines", ru: "История сделки" }, value: "1h granularity", tone: "info" },
      { label: { en: "Alpha leaks", ru: "Закрыто утечек" }, value: "8+ P0–P2", tone: "ok" },
    ],
    prs: [
      { number: 111, title: "fix: sync API Docs & Markdown export with all /api/v1/* routes + honest legacy INV-01 reconciliation", date: "2026-12-03" },
      { number: 110, title: "feat: alpha tuning for stat_arb_paper (z-hook, breakout, drift) & micro_alpha_paper (residual-vol sizing, SNR gate)", date: "2026-12-03" },
      { number: 109, title: "fix: P0/P1 invariants — rebal jitter, INV-01 attribution, crisis_cta, INV-09 MM calibration & INV-12 Testnet diagnostics", date: "2026-12-03" },
      { number: 108, title: "feat(telemetry,doctor,api): 12 квантовых инвариантов, почасовой timeline сделок и аудит утечек P&L", date: "2026-12-03" },
      { number: 107, title: "feat(frontend): вынести уведомления и DEGRADED стоп-кран в панель справа вверху", date: "2026-12-03" },
      { number: 106, title: "fix(mm,scheduler): устранить таймаут mm_paper_queue (дедупликация HIP-3 и бюджет 180с)", date: "2026-12-03" },
      { number: 105, title: "fix(boros,carry,hip3,mm): закрытие 5 P2-замечаний код-ревью Codex по PR #104", date: "2026-12-03" },
      { number: 104, title: "feat(autopilot,boros,carry,hip3,mm,doctor): закрытие точек потери доходности после аудита 6c42786", date: "2026-12-03" },
      { number: 103, title: "feat(yield,autopilot,carry,mm,exec): полное устранение 8 точек потери альфы по аудиту 0ded5a8 (P0–P2)", date: "2026-12-03" },
      { number: 102, title: "feat(api,telemetry,grafana): закрытие 6 замечаний PR #100, сквозные эпохи, контрфактический движок, Pydantic и алерты", date: "2026-12-03" },
    ],
  },
  {
    id: "diagnostic-api-and-sprints-2-3",
    era: "scale-diagnostics",
    date: "2026-12-02",
    versionTag: "Sprints 2–3",
    categories: ["yield", "architecture", "safety"],
    title: {
      en: "Diagnostic API Suite (Doctor, Bridge, MM) & Yield Sprints 2–3",
      ru: "Диагностическое API (Doctor, Bridge, MM) и Спринты доходности 2–3",
    },
    summary: {
      en: "Launched the unified Doctor, Reconciliation Bridge, and MM Diagnostics APIs with 10 new Prometheus metrics, Growth Mode ALO carry, HyperEVM RPC pool, and Stat-Arb volatility parity.",
      ru: "Запустили диагностические эндпоинты Doctor, Reconciliation Bridge и MM Diagnostics с 10 метриками Prometheus, ALO-исполнение в Growth Mode, пул HyperEVM RPC и паритет волатильности в Stat-Arb.",
    },
    highlights: [
      {
        en: "Diagnostic API & 10 new Prometheus metrics covering Doctor, Paper↔Testnet Reconciliation Bridge, and MM micro-execution (PR #100).",
        ru: "Новое диагностическое API и 10 метрик Prometheus: Doctor, мост сверки Paper↔Testnet и диагностика ММ (PR #100).",
        category: "architecture",
      },
      {
        en: "Sprint 2–3 Yield Upgrades: HIP-3 Growth Mode ALO, T-KAN burst, HyperEVM USDT0 peg-sweep, Stat-Arb vol-parity & CEX×DEX dynamic payback (PR #93–#99).",
        ru: "Спринты 2–3: Growth Mode ALO, T-KAN burst, HyperEVM USDT0 peg-sweep, vol-parity в Stat-Arb и динамическая окупаемость CEX×DEX (PR #93–#99).",
        category: "yield",
      },
    ],
    impacts: [
      { label: { en: "Prometheus", ru: "Метрики" }, value: "+10 gauges", tone: "info" },
      { label: { en: "HyperEVM", ru: "HyperEVM" }, value: "RPC pool + peg", tone: "ok" },
    ],
    prs: [
      { number: 101, title: "fix(exec,risk,carry,stat-arb,docs): устранение 6 замечаний ревью PR #99 и обязательный review-гейт", date: "2026-12-02" },
      { number: 100, title: "feat(api,metrics): модернизация диагностического API, Doctor, Bridge, MM и 10 метрик Prometheus", date: "2026-12-02" },
      { number: 99, title: "fix(yield,boros,stat-arb,carry,mm,exec): устранение 8 точек потери альфы по комплексному аудиту", date: "2026-12-02" },
      { number: 98, title: "fix(carry,autopilot,micro-alpha,telemetry): address all PR #95/#96/#97 review comments", date: "2026-12-02" },
      { number: 97, title: "feat(stat-arb,cex-dex,testnet): Sprint 3 — Stat-Arb vol-parity & scaling, CEXxDEX dynamic payback, Testnet ALO crowd-squeeze guard", date: "2026-12-02" },
      { number: 96, title: "feat(mm,carry,hyperevm): Sprint 2 — Growth Mode ALO, A-S MM unpause & T-KAN burst, HyperEVM RPC pool & USDT0 peg-sweep", date: "2026-12-02" },
      { number: 94, title: "fix(yield,autopilot,exec): P0-P2 portfolio yield optimization & Go-Live remediation", date: "2026-12-02" },
      { number: 93, title: "feat(yield): implement P0, P1, and P2 yield, carry, stat-arb, testnet, and MM-TKAN improvements", date: "2026-12-02" },
    ],
  },
  {
    id: "readonly-api-boros-security",
    era: "scale-diagnostics",
    date: "2026-12-01",
    versionTag: "API & Boros",
    categories: ["ui", "yield", "safety"],
    title: {
      en: "Read-Only API Tokens, Pendle Boros & Micro-Alpha Sleeves, Security Threat Model",
      ru: "Read-Only API-токены, рукава Pendle Boros и Micro-Alpha, модель угроз SECURITY.md",
    },
    summary: {
      en: "Opened the Read-Only API workspace (stats:read Bearer tokens minted via gasless MetaMask SIWE), integrated Pendle Boros fixed-funding and Micro-Alpha sleeves, upgraded Market Radar, and codified SECURITY.md.",
      ru: "Запустили раздел Read-Only API с выпуском токенов через MetaMask SIWE без газа, подключили рукава Pendle Boros и Micro-Alpha, полностью обновили Market Radar и закрепили политику безопасности SECURITY.md.",
    },
    highlights: [
      {
        en: "Read-Only API & Markdown Docs Workspace (/ops/api): mint scoped hlro_... tokens for Python/curl integrations with zero trading permissions (PR #91).",
        ru: "Раздел «API и токены» (/ops/api): выпуск read-only токенов hlro_... со скоупом stats:read и готовыми примерами на Python/curl (PR #91).",
        category: "ui",
      },
      {
        en: "Added Pendle Boros fixed-rate lock & Micro-Alpha sleeves, full Market Radar P0–P3 upgrade, and ROE carry filter (PR #84–#89).",
        ru: "Интеграция стратегий Pendle Boros и Micro-Alpha, большой апгрейд сканера рынка (P0–P3) и ROE-фильтр carry (PR #84–#89).",
        category: "yield",
      },
      {
        en: "Published SECURITY.md + threat model, added blind-spot observability & RU Grafana widgets (PR #83, #90).",
        ru: "Опубликовали SECURITY.md и модель угроз, добавили метрики слепых зон и русскоязычные виджеты Grafana (PR #83, #90).",
        category: "safety",
      },
    ],
    impacts: [
      { label: { en: "API Access", ru: "Доступ API" }, value: "Bearer stats:read", tone: "violet" },
      { label: { en: "New sleeves", ru: "Новые рукава" }, value: "Boros + Micro", tone: "ok" },
      { label: { en: "Security", ru: "Безопасность" }, value: "SECURITY.md", tone: "warn" },
    ],
    prs: [
      { number: 92, title: "fix(telemetry): resolve 5 attribution, markout, NaN reason, capacity, and netting bugs", date: "2026-12-01" },
      { number: 91, title: "feat(api,frontend): add MetaMask SIWE read-only API token & Markdown docs workspace", date: "2026-12-01" },
      { number: 90, title: "feat(observability): add blind-spot metrics, 4 diagnostic endpoints & RU Grafana widgets", date: "2026-12-01" },
      { number: 89, title: "feat(yield): ROE carry filter, adaptive CEXxDEX sizing, EWMA Autopilot, MM depth-tox fix & Boros/MicroAlpha integration", date: "2026-12-01" },
      { number: 88, title: "fix(audit): remediate Carry, Autopilot, MM v3, Testnet ALO, Scheduler & add Boros/MicroAlpha sleeves", date: "2026-12-01" },
      { number: 87, title: "fix(audit): full P0/P1/P2 remediation across Testnet, Carry, MM, Stat-Arb, Autopilot & Analytics", date: "2026-12-01" },
      { number: 86, title: "fix(carry,autopilot,payback): unlock full-cap HLP overflow, collateral yield accounting & idle cash sweep", date: "2026-12-01" },
      { number: 85, title: "fix(quant,exec,analytics): fix live telemetry Sharpe, stranded Testnet delta, markout cache & MM/carry guards", date: "2026-12-01" },
      { number: 84, title: "feat(scanner): full market radar upgrade (P0-P3)", date: "2026-12-01" },
      { number: 83, title: "docs(security): add SECURITY.md, threat model, and code review guidelines", date: "2026-12-01" },
      { number: 82, title: "fix(reconciliation): parse live SDK nested order.coin and auto-heal CB on clean recon", date: "2026-12-01" },
      { number: 81, title: "fix(audit): comprehensive quant, microstructure, API security, and UI hardening", date: "2026-12-01" },
    ],
  },
  {
    id: "four-workspaces-siwe-tkan",
    era: "live-desk",
    date: "2026-11-30",
    versionTag: "Live Desk v2",
    categories: ["ui", "yield", "architecture"],
    title: {
      en: "4 Human-Centric Workspaces, MetaMask SIWE Live Account & Pure-NumPy T-KAN MM",
      ru: "4 рабочих пространства, живой аккаунт MetaMask SIWE и T-KAN маркет-мейкинг",
    },
    summary: {
      en: "Redesigned the dashboard around 4 human-centric workspaces with Simple/PRO mode, added gasless MetaMask SIWE wallet connection, isolated experimental sleeves into Sandbox, and introduced pure-NumPy T-KAN microprice modeling.",
      ru: "Перестроили интерфейс в 4 понятных рабочих пространства с режимом Простой/PRO, добавили вход по MetaMask SIWE для просмотра живого счёта Hyperliquid, вынесли экспериментальные стратегии в Песочницу и запустили T-KAN микропрайсинг на чистом NumPy.",
    },
    highlights: [
      {
        en: "4-workspace redesign (Portfolio, Market Radar, Strategies, System) + MetaMask SIWE live Mainnet/Testnet account viewer & 8-venue Arb Spreads (PR #74–#76).",
        ru: "Редизайн на 4 пространства, подключение личного кошелька MetaMask SIWE (Mainnet/Testnet) и 8-биржевые арбитражные спреды (PR #74–#76).",
        category: "ui",
      },
      {
        en: "Microstructure breakthrough: pure-NumPy T-KAN microprice, logit outcome MM, Boros TTM hurdle, asymmetric toxicity & BTC-deconfounded markout (PR #77–#79).",
        ru: "Прорыв в микроструктуре: T-KAN на чистом NumPy, логит-MM, барьер Boros TTM, асимметричная токсичность и очищенный от BTC маркаут (PR #77–#79).",
        category: "yield",
      },
      {
        en: "Expanded 11-page GitHub Wiki, hero README redesign, 4 domain skills & pre-payback fee-churn elimination (PR #73, #80).",
        ru: "11-страничная Wiki, обновлённый README, 4 проектных скилла и защита от досрочного churn до окупаемости комиссий (PR #73, #80).",
        category: "architecture",
      },
    ],
    impacts: [
      { label: { en: "Auth", ru: "Авторизация" }, value: "MetaMask SIWE", tone: "violet" },
      { label: { en: "Microprice", ru: "Микропрайс" }, value: "Pure-NumPy T-KAN", tone: "info" },
      { label: { en: "UX modes", ru: "Режимы UI" }, value: "Simple / PRO", tone: "ok" },
    ],
    prs: [
      { number: 80, title: "docs(readme,wiki,skills): refresh README & hero SVG, expand 11-page Wiki, and add 4 workspace skills", date: "2026-11-30" },
      { number: 79, title: "feat(mm,boros,attr): add Boros TTM hurdle, logit outcome MM, T-KAN microprice & de-confounded markout", date: "2026-11-30" },
      { number: 78, title: "feat(risk,exec): add CTA squeeze guard, subslot LVR stress, cross-sleeve STP & surveillance audit", date: "2026-11-30" },
      { number: 77, title: "feat(mm,exec): separate adverse/non-adverse fills, asymmetric toxicity & concave impact", date: "2026-11-30" },
      { number: 76, title: "feat(desk): isolate experimental sleeves into Sandbox & prune legacy metamodel dust", date: "2026-11-30" },
      { number: 75, title: "feat(frontend): redesign dashboard into 4 human-centric workspaces (Portfolio, Market Radar, Strategies, System)", date: "2026-11-30" },
      { number: 74, title: "feat(live): MetaMask SIWE auth, Live Hyperliquid Account tab & 8-venue Arb Spreads", date: "2026-11-30" },
      { number: 73, title: "fix(carry,autopilot,payback): eliminate pre-payback fee churn, add KRX/OU guards & rolling Go-Live window", date: "2026-11-30" },
      { number: 72, title: "fix: 4-coin MM calibration in Dokploy, 4h SLAs, MM dt scaling, HIP-3 off-hours guard & attribution paper_dir", date: "2026-11-30" },
      { number: 71, title: "fix: tighten testnet H6/thin-book guards, MM markout realism, readiness payback & stat-arb status", date: "2026-11-30" },
      { number: 70, title: "feat: stat-arb max_entry_z guard, cex-dex exit confirmation, 4-coin MM calibration & payback metadata", date: "2026-11-30" },
      { number: 69, title: "feat: improve carry exit hysteresis, testnet stat-arb routing, MM markout realism, autopilot sweep & telemetry", date: "2026-11-30" },
      { number: 68, title: "feat(autopilot,testnet): raise idle-cash sweep ceiling to 65% and default testnet executor to stat_arb", date: "2026-11-30" },
    ],
  },
  {
    id: "cexdex-statarb-payback-safety",
    era: "live-desk",
    date: "2026-11-29",
    versionTag: "Sleeves & Safety",
    categories: ["yield", "safety", "ui"],
    title: {
      en: "CEX×DEX, Zero-Beta Stat-Arb, 6-Axis Readiness, Circuit Breaker & Plain-Russian Telegram AI",
      ru: "CEX×DEX, Stat-Arb с нулевой бетой, 6-осевой скоринг готовности, стоп-кран и Telegram AI",
    },
    summary: {
      en: "A massive 22-PR product sprint that introduced multi-venue CEX×DEX, zero-beta Stat-Arb, MM paper queue, two-tier Tier-0+HLP liquidity reserve, Mainnet Go-Live Gate, Global Circuit Breaker, and AI-explained Telegram reports.",
      ru: "Масштабный 22-PR спринт: добавили CEX×DEX, парный Stat-Arb, очередь бумажного ММ, двухуровневый резерв Tier-0 + HLP, Mainnet Go-Live Gate, глобальный стоп-кран, 6-осевую матрицу готовности и понятные отчёты в Telegram.",
    },
    highlights: [
      {
        en: "New alpha engines: CEX×DEX (OKX/Bybit/Binance), zero-beta Stat-Arb, Avellaneda-Stoikov MM paper queue & US 23×5 equity schedule for HIP-3 (PR #51, #57, #61).",
        ru: "Новые стратегии: CEX×DEX (OKX/Bybit/Binance), парный Stat-Arb, бумажный ММ и расписание US 23×5 для акций HIP-3 (PR #51, #57, #61).",
        category: "yield",
      },
      {
        en: "Institutional risk & treasury: two-tier Tier-0 + HLP liquidity reserve, portfolio netting, Global Circuit Breaker, Mainnet Go-Live Gate & 6-axis Readiness Score (PR #50, #54, #55, #58, #64).",
        ru: "Институциональный риск-контур: двухуровневый резерв Tier-0 + HLP, неттинг, глобальный стоп-кран, Go-Live Gate и 6-осевая готовность стратегий (PR #50–#64).",
        category: "safety",
      },
      {
        en: "Neutral-style strategy detail cards, updates feed, CSV export & plain-Russian AI explainer for all Telegram reports (PR #46, #63).",
        ru: "Карточки деталей стратегий с лентой обновлений и экспортом CSV (PR #63), а также ИИ-переводчик всех отчётов Telegram на простой русский язык (PR #46).",
        category: "ui",
      },
    ],
    impacts: [
      { label: { en: "PRs shipped", ru: "Слито PR" }, value: "22 PRs", tone: "info" },
      { label: { en: "Readiness", ru: "Оценка стратегий" }, value: "6-axis score", tone: "ok" },
      { label: { en: "Safety", ru: "Защита" }, value: "Circuit Breaker", tone: "warn" },
    ],
    prs: [
      { number: 67, title: "fix(audit): dampen stat-arb payback, wire netting/risk/metrics/mm, guard HLP hedges and carry churn", date: "2026-11-29" },
      { number: 66, title: "feat(payback): wire cex_dex_paper and stat_arb_paper sleeves into Capital & Payback", date: "2026-11-29" },
      { number: 65, title: "feat(ops): reduce carry churn, aggregate HLP child vaults, and schedule MM paper queue", date: "2026-11-29" },
      { number: 64, title: "feat(vault): add sub-account isolation, live reconciliation monitor, and yield-bearing collateral", date: "2026-11-29" },
      { number: 63, title: "feat(ui): add Neutral-style strategy detail cards, updates feed, and CSV export", date: "2026-11-29" },
      { number: 62, title: "fix(circuit-breaker,ui): scope global H6 halt to systemic/contagion alerts & show coin detail", date: "2026-11-29" },
      { number: 61, title: "feat(alpha): add zero-beta stat-arb sleeve, HLP delta-hedge analyzer, and MM paper queue", date: "2026-11-29" },
      { number: 60, title: "feat(autopilot): add liquidity ladder, sleeve drawdown brake, and CEXxDEX L2 capacity", date: "2026-11-29" },
      { number: 59, title: "fix: resolve 19 post-merge Codex audit findings (PRs #54-#58)", date: "2026-11-29" },
      { number: 58, title: "feat(safety): portfolio netting, global circuit breaker, and agent wallet guard", date: "2026-11-29" },
      { number: 57, title: "feat(cex-dex): multi-venue HL x OKX/Bybit/Binance paper sleeve (<=25% venue cap)", date: "2026-11-29" },
      { number: 56, title: "feat(sleeves): tier-based perp leverage, active Boros fixed lock, MM sleeve, and HIP-3 equity CTA", date: "2026-11-29" },
      { number: 55, title: "feat(analytics,ui): 6-axis Strategy Readiness Score and L2 Capacity Cap", date: "2026-11-29" },
      { number: 54, title: "feat(autopilot): two-tier liquidity reserve (Tier-0 Lending >=10% + HLP <=10%)", date: "2026-11-29" },
      { number: 53, title: "fix(payback,api,ui): emit days_observed, HLP carry_payback_pct, CTA hours_held & hyperevm.observed_at_utc", date: "2026-11-29" },
      { number: 52, title: "fix(autopilot,payback,cross-dex): zero-fee idle HLP rebalance, dynamic HLP %, 7d HL filter & carry payback %", date: "2026-11-29" },
      { number: 51, title: "feat(hip3): add US 23x5 equity session schedule (Dec 6, 2026) and US_MAINTENANCE window", date: "2026-11-29" },
      { number: 50, title: "feat(payback,backtest,grafana,ops): Mainnet Go-Live Gate, 60-90d backtest, Grafana Payback row & backup rotation", date: "2026-11-29" },
      { number: 49, title: "feat(payback,carry,ui): idle HLP auto-sweep, 7d funding filter, closed-deals payback & on-chain UI polish", date: "2026-11-29" },
      { number: 48, title: "fix(payback,exec,ui): include Autopilot HLP/CTA sleeves, dynamic $50k labels, 8h soft-exit guard, and SPA/Grafana polish", date: "2026-11-29" },
      { number: 47, title: "fix(payback,paper): fix tick_hour_ms velocity math, damp cold-start fan, and freeze inter-boundary XS churn", date: "2026-11-29" },
      { number: 46, title: "feat(telegram): add AI & plain-Russian explainer for all Telegram reports", date: "2026-11-29" },
    ],
  },
  {
    id: "payback-and-deep-audit",
    era: "genesis",
    date: "2026-11-28",
    versionTag: "Audit Waves 1–5",
    categories: ["safety", "ui"],
    title: {
      en: "Capital & Payback Tab, Hard Capital-Floor Kill-Switch & 100+ Audit Fixes",
      ru: "Вкладка «Окупаемость капитала», жёсткий стоп по капиталу и 100+ фиксов аудита",
    },
    summary: {
      en: "Hardened every layer of execution, accounting, privacy, and monitoring across 17 rapid remediation PRs — adding the Capital & Payback tab, never-re-anchored capital-floor kill-switch, and public address masking.",
      ru: "Провели глубокое укрепление исполнения, учёта, безопасности и алертов за 17 PR: добавили вкладку «Капитал и окупаемость», непереякориваемый kill-switch по полу капитала и маскирование EVM-адресов в публичном API.",
    },
    highlights: [
      {
        en: "Launched the Capital & Payback workspace tab with fee-recovery tracking and Testnet thin-book guards (PR #45).",
        ru: "Запустили вкладку «Капитал и окупаемость» для контроля окупаемости комиссий и защиты от тонких стаканов на Testnet (PR #45).",
        category: "ui",
      },
      {
        en: "Never-re-anchored Testnet capital-floor kill-switch, true all-time max drawdown, public 42-char address masking & cancel verification (PR #34, #39, #40).",
        ru: "Непереякориваемый kill-switch по полу капитала, честная просадка all-time, маскирование 42-символьных адресов в публичном API и проверка отмен (PR #34, #39, #40).",
        category: "safety",
      },
      {
        en: "Remediated 100+ audit findings across MM, DeFi scanners, Boros normalization, causal alpha, HWM accounting, and alert hygiene (PR #29–#44).",
        ru: "Устранили более 100 ошибок аудита в ММ, DeFi-сканерах, нормализации Boros, каузальной альфе, учёте HWM и гигиене алертов (PR #29–#44).",
        category: "safety",
      },
    ],
    impacts: [
      { label: { en: "Audit fixes", ru: "Исправлено багов" }, value: "100+ items", tone: "warn" },
      { label: { en: "Privacy", ru: "Приватность API" }, value: "Address masking", tone: "ok" },
    ],
    prs: [
      { number: 45, title: "feat(desk): Capital & Payback tab, 4 Testnet thin-book guards & Wave 5 audit fixes", date: "2026-11-28" },
      { number: 44, title: "fix(all): wave 4 deep remediation across autopilot, analytics, execution, api, grafana, ops & spa", date: "2026-11-28" },
      { number: 43, title: "fix(analytics,api,scheduler,spa,ops): Wave 3 analytics, security, scheduler, SPA & infra fixes", date: "2026-11-28" },
      { number: 42, title: "fix(mm,defi,paper,autopilot): Wave 2 MM, DeFi scanners, paper ledgers & Autopilot fixes", date: "2026-11-28" },
      { number: 41, title: "fix(exec,alpha,collectors): Wave 1 critical execution, HWM, collector & causal alpha fixes", date: "2026-11-28" },
      { number: 40, title: "fix(testnet): never-re-anchored capital-floor kill-switch and true all-time max drawdown", date: "2026-11-28" },
      { number: 39, title: "fix(api): mask 42-char EVM account_address in public /api/v1 responses", date: "2026-11-28" },
      { number: 38, title: "fix: resolve 16 pass-2 second-order audit bugs across MM, risk, quant, paper ledgers & UI", date: "2026-11-28" },
      { number: 37, title: "fix(audit): remediate 58 live, execution, MM, quant, paper, infra, alert & SPA bugs", date: "2026-11-28" },
      { number: 36, title: "fix(audit): low-severity fixes, net-of-flows HWM, survivorship-free universe, live borrow floor, settlement FDR, realized-settlement funding", date: "2026-11-28" },
      { number: 35, title: "fix(boros,scheduler,paper,exec,ui): USD-normalize coin-margined Boros OI/vol & fix post-PR34 edge cases", date: "2026-11-28" },
      { number: 34, title: "fix(audit): medium/low batch — cancel verification, oracle band, MM stale-feed DMS, scheduler restart safety, per-position funding, alerts, Boros, analytics", date: "2026-11-28" },
      { number: 33, title: "fix(ops,cli,docs): harden CLI --help, zsh realpaths, atomic writes, and Wiki counts", date: "2026-11-28" },
      { number: 32, title: "fix: clear missing-quote false kill-switch alert, sync /autopilot, and refresh mm_calibration", date: "2026-11-28" },
      { number: 31, title: "fix: align venue look-through, audit-window attribution, leverage sync, and UI telemetry", date: "2026-11-28" },
      { number: 30, title: "fix: eliminate root causes of false production alerts", date: "2026-11-28" },
      { number: 29, title: "fix: comprehensive 58-item audit remediation across execution, quant, API, telemetry & SPA", date: "2026-11-28" },
    ],
  },
  {
    id: "genesis-core-platform",
    era: "genesis",
    date: "2026-11-27",
    versionTag: "Genesis v1.0",
    categories: ["architecture", "yield", "ui"],
    title: {
      en: "Platform Birth: Full-Stack Live Desk, Autopilot, Spot+Perp, HIP-3, Analytics, Grafana & RU/EN UI",
      ru: "Рождение платформы: Live Desk, Автопилот, Spot+Perp, HIP-3, Аналитика, Grafana и RU/EN",
    },
    summary: {
      en: "From zero to a complete standalone Hyperliquid quant platform in 48 hours (PR #1–#28): FastAPI + React SPA, Docker/Dokploy CI/CD, Autopilot allocator, Spot+Perp & HIP-3 sleeves, 64-panel Grafana dashboard, and bilingual RU/EN UI with plain-language tooltips.",
      ru: "За 48 часов (PR #1–#28) с нуля собрали автономную квантовую платформу: FastAPI + React SPA, деплой Docker/Dokploy, Автопилот, стратегии Spot+Perp и HIP-3, институциональный движок аналитики и рисков, дашборд Grafana на 64 панели и двуязычный интерфейс RU/EN с подсказками.",
    },
    highlights: [
      {
        en: "Full-stack foundation: FastAPI read-only backend, React + Vite SPA, Vitest suite, Docker/Dokploy CI/CD & 12 staggered UTC worker jobs (PR #1–#14).",
        ru: "Фундамент платформы: FastAPI backend, React + Vite SPA, тесты Vitest, Docker/Dokploy CI/CD и планировщик с 12 разнесёнными задачами UTC (PR #1–#14).",
        category: "architecture",
      },
      {
        en: "Core quant engines: multi-strategy Autopilot + Crisis-CTA, native HyperCore Spot+Perp arb + HLP reserve, and split-margin HIP-3 cross-builder tracker (PR #12, #16, #17).",
        ru: "Первые квантовые движки: Автопилот + Crisis-CTA, нативный Spot+Perp на HyperCore с резервом HLP и кросс-билдер HIP-3 (PR #12, #16, #17).",
        category: "yield",
      },
      {
        en: "Institutional Analytics & Risk tab, Prometheus /api/v1/metrics, 64-panel Grafana v2 dashboard, 15m live Testnet risk probe & RU/EN language toggle with plain-language tooltips (PR #15, #18, #19, #25, #27).",
        ru: "Вкладка «Аналитика и риски», эндпоинт /api/v1/metrics, 64-панельный дашборд Grafana v2, 15-минутный риск-монитор Testnet и переключатель RU/EN с подсказками (PR #15–#27).",
        category: "ui",
      },
    ],
    impacts: [
      { label: { en: "Launch velocity", ru: "Старт за 48ч" }, value: "28 PRs", tone: "info" },
      { label: { en: "Grafana", ru: "Графана" }, value: "64 panels", tone: "ok" },
      { label: { en: "Languages", ru: "Языки UI" }, value: "RU / EN", tone: "violet" },
    ],
    prs: [
      { number: 28, title: "fix(audit): 11 high-severity fixes — testnet kill-switch & orphans, MM safety, funding window, NAV guard, H2, cutover", date: "2026-11-27" },
      { number: 27, title: "feat(frontend): RU/EN language toggle and plain-language tooltips", date: "2026-11-27" },
      { number: 26, title: "fix(audit): stage 2 — live CEX marks, deadband, settled funding, gap guards, Testnet capital & HyperEVM fees", date: "2026-11-27" },
      { number: 25, title: "fix(testnet,metrics,alerts): 15m live risk probe — drawdown vs HWM, orphans, mark-vs-oracle", date: "2026-11-27" },
      { number: 24, title: "fix(audit): third 2026-11-27 pass — combo persistence, Prometheus families, analytics semantics, scanner enums", date: "2026-11-27" },
      { number: 23, title: "fix(paper,mm,attribution,alpha): fixed-qty MTM, live MM safeguards, funding pagination & ML target alignment", date: "2026-11-27" },
      { number: 22, title: "fix(analytics,paper,testnet): comprehensive 2026-11-27 audit fixes", date: "2026-11-27" },
      { number: 21, title: "fix(grafana,metrics): emit worker_job label for 15-row Grafana worker table", date: "2026-11-27" },
      { number: 20, title: "fix(grafana): use valid PromQL comparison bool modifiers in alert rules", date: "2026-11-27" },
      { number: 19, title: "feat(grafana,metrics): unified all-strategies leaderboard, 64-panel Grafana v2 dashboard, and critical alerts", date: "2026-11-27" },
      { number: 18, title: "feat(analytics,ui): institutional Analytics & Risk engine + React Live Desk tab", date: "2026-11-27" },
      { number: 17, title: "feat(autopilot): multi-strategy Autopilot allocator + deadband rebalance + <=5% crisis-CTA", date: "2026-11-27" },
      { number: 16, title: "feat(spot-perp): native HyperCore Spot+Perp funding arb + 10% HLP reserve", date: "2026-11-27" },
      { number: 15, title: "feat(metrics): add Prometheus /api/v1/metrics endpoint and Grafana dashboard JSON", date: "2026-11-27" },
      { number: 14, title: "feat(ops): add Telegram failure/recovery watchdog alerts to worker scheduler and sync docs/wiki", date: "2026-11-27" },
      { number: 13, title: "fix(release): update worker smoke test assertion for 13th job (hip3_paper)", date: "2026-11-27" },
      { number: 12, title: "feat(hip3): add split-margin HIP-3 cross-builder paper tracker, scheduler job, API, and desk UI", date: "2026-11-27" },
      { number: 11, title: "fix(worker,strategies): resolve settlement 429 drops, H1 cross-DEX exit/fee leaks, restart state reset, and on-chain retries", date: "2026-11-27" },
      { number: 10, title: "fix(testnet): skip thinly-quoted Testnet coins with fail-closed outage guard", date: "2026-11-27" },
      { number: 9, title: "Stagger worker schedules to prevent API rate-limit collisions + 1x read-only retry & last_error telemetry", date: "2026-11-27" },
      { number: 8, title: "Add remaining 3 dashboard scanners to worker (12 UTC jobs), non-blocking bootstrap, and macOS-safe crontab install", date: "2026-11-27" },
      { number: 7, title: "Unify Telegram env vars (with thread_id) and seed missing read-only tabs on worker start", date: "2026-11-27" },
      { number: 6, title: "Align cron cutover pre-flight with live scheduler heartbeat format & job name", date: "2026-11-27" },
      { number: 5, title: "Frontend Vitest suite, Dokploy cron cutover utility, and Node 24 GitHub Actions", date: "2026-11-27" },
      { number: 4, title: "feat(desk): live positions, per-coin ADL & audit tables + 10-page Wiki sync", date: "2026-11-27" },
      { number: 3, title: "fix(audit): resolve critical execution, backtest, paper, scheduler, API & medium bugs", date: "2026-11-26" },
      { number: 2, title: "feat(deploy): full-stack FastAPI + React SPA + Docker/Dokploy CI/CD", date: "2026-11-26" },
      { number: 1, title: "chore(ci): PR-safe CI path gate, PR template, and AGENTS workflow", date: "2026-11-26" },
    ],
  },
];

export { LATEST_CHANGELOG_ID };

export const TOTAL_TRACKED_PRS = CHANGELOG_ENTRIES.reduce((acc, e) => acc + e.prs.length, 0);
