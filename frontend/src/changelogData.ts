import { LATEST_CHANGELOG_ID } from "./changelogMeta";

export const REPO_BASE_URL = "https://github.com/KonstantinRogozhkin/hyperliquid-quant-defi";

export type ChangelogCategory = "yield" | "architecture" | "ui" | "safety";

export type ChangelogEraId =
  | "counter-nmr"
  | "ai-arena-v3"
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
  value: string | BilingualText;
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
  beforeLabel: string | BilingualText;
  afterLabel: string | BilingualText;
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
      diffSummary?: string | BilingualText;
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
  activeSleeves: 21,
  venues: 17,
  invariants: 12,
  automatedTests: 8668, // 8,159 backend in CI + 509 frontend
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
  { id: "yield", en: "Profit & Strategies", ru: "Доходность и стратегии", icon: "📈" },
  { id: "architecture", en: "Speed & Stability", ru: "Скорость и надёжность", icon: "⚡" },
  { id: "ui", en: "Dashboard & Reports", ru: "Интерфейс и отчёты", icon: "🎨" },
  { id: "safety", en: "Capital Protection", ru: "Защита капитала", icon: "🛡️" },
];

export const CHANGELOG_ERAS: ChangelogEraMeta[] = [
  {
    id: "counter-nmr",
    range: { en: "Jan 1, 2027", ru: "1 янв 2027" },
    label: {
      en: "Testing protection against a fall in NMR",
      ru: "Проверка защиты от падения NMR",
    },
    subtitle: {
      en: "Three demo portfolios and a 30-day check on how often the hedge was active",
      ru: "Три демопортфеля и 30 дней наблюдений",
    },
    accent: "cyan",
  },
  {
    id: "ai-arena-v3",
    range: { en: "Dec 18–31, 2026", ru: "18–31 дек 2026" },
    label: {
      en: "V5 demo fund and V6 virtual portfolios",
      ru: "Демофонд V5 и виртуальные портфели V6",
    },
    subtitle: {
      en: "Strategy comparisons, reserve earnings and price checks",
      ru: "Сравнение стратегий, доход резервов и проверка цен",
    },
    accent: "violet",
  },
  {
    id: "alpha-pool-live",
    range: { en: "Dec 09–17, 2026", ru: "9–17 дек 2026" },
    label: {
      en: "New Strategies, Smarter Risk Caps & Clearer Reporting",
      ru: "Новые стратегии, умная защита капитала и ясная отчётность",
    },
    subtitle: {
      en: "Demo fund returns, risk limits and strategy comparisons",
      ru: "Доходность демофонда, лимиты риска и сравнение стратегий",
    },
    accent: "green",
  },
  {
    id: "v2-waves",
    range: { en: "Dec 08, 2026", ru: "8 дек 2026" },
    label: {
      en: "Smarter Protection, Speed Boost & Navigation Upgrade",
      ru: "Мягкая защита сделок, ускорение и удобная навигация",
    },
    subtitle: {
      en: "80× faster monitoring, gradual stop-loss protection, instant search & 17-exchange spread calculator",
      ru: "Ускорение мониторинга в 80 раз, плавное сокращение убыточных сделок, быстрый поиск и калькулятор 17 бирж",
    },
    accent: "cyan",
  },
  {
    id: "v2-engine",
    range: { en: "Dec 06–07, 2026", ru: "6–7 дек 2026" },
    label: {
      en: "Reliable Platform Core & Smarter Autopilot",
      ru: "Надёжная основа платформы и умный Автопилот",
    },
    subtitle: {
      en: "3 independent service layers, tamper-resistant order ledger, market-aware Autopilot & strategy showcase",
      ru: "3 независимых контура надёжности, единый журнал сделок, адаптивный Автопилот и витрина стратегий",
    },
    accent: "green",
  },
  {
    id: "alpha-expansion",
    range: { en: "Dec 05–06, 2026", ru: "5–6 дек 2026" },
    label: {
      en: "Expansion to 13 Strategies & 17 Exchanges",
      ru: "Расширение до 13 стратегий и 17 бирж",
    },
    subtitle: {
      en: "6 new trading strategies, 9 new global exchanges, Activity Log, Strategy Guide & 7-day strategy testing",
      ru: "6 новых стратегий, 9 новых мировых бирж, журнал операций, справочник простыми словами и 7-дневная проверка",
    },
    accent: "violet",
  },
  {
    id: "scale-diagnostics",
    range: { en: "Dec 01–04, 2026", ru: "1–4 дек 2026" },
    label: {
      en: "Scaling Toward 20% Annual Return & 12 Control Rules",
      ru: "Выход на 20% годовых и 12 правил контроля",
    },
    subtitle: {
      en: "24/7 health rules, hour-by-hour deal tracking, 4× cross-exchange capacity & read-only access keys",
      ru: "Круглосуточный контроль по 12 правилам, почасовая история сделок, рост ёмкости в 4× и ключи только для чтения",
    },
    accent: "amber",
  },
  {
    id: "live-desk",
    range: { en: "Nov 29–30, 2026", ru: "29–30 ноя 2026" },
    label: {
      en: "Executive Dashboard, Safety Reserve & Telegram Reports",
      ru: "Удобный кабинет, резерв безопасности и отчёты в Telegram",
    },
    subtitle: {
      en: "4 clear sections, safe wallet viewing, Global Emergency Stop, 6-factor launch scoring & plain-language reports",
      ru: "4 понятных раздела, безопасный просмотр кошелька, общий стоп-кран, оценка готовности и понятные сводки в Telegram",
    },
    accent: "cyan",
  },
  {
    id: "genesis",
    range: { en: "Nov 26–28, 2026", ru: "26–28 ноя 2026" },
    label: {
      en: "Platform Launch & First Full Safety Audit",
      ru: "Запуск платформы и первый аудит безопасности",
    },
    subtitle: {
      en: "Built from scratch in 48 hours: Autopilot, first strategies, 64 monitoring panels & 100+ safety improvements",
      ru: "Сборка с нуля за 48 часов: Автопилот, первые стратегии, 64 панели контроля и более 100 улучшений надёжности",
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
    note: {
      en: "Platform foundation & automated deployment setup",
      ru: "Запуск базовой платформы и автоматической выкладки",
    },
  },
  {
    date: "2026-11-27",
    shortLabel: "27 Nov",
    prs: 25,
    devWaves: 0,
    era: "genesis",
    note: {
      en: "Autopilot, first income strategies, 64 monitoring panels & RU/EN interface",
      ru: "Автопилот, первые стратегии дохода, 64 панели мониторинга и RU/EN интерфейс",
    },
  },
  {
    date: "2026-11-28",
    shortLabel: "28 Nov",
    prs: 17,
    devWaves: 0,
    era: "genesis",
    note: {
      en: "Capital Payback screen, hard capital floor & 100+ safety fixes",
      ru: "Экран окупаемости капитала, жёсткий лимит потерь и 100+ улучшений безопасности",
    },
  },
  {
    date: "2026-11-29",
    shortLabel: "29 Nov",
    prs: 22,
    devWaves: 0,
    era: "live-desk",
    note: {
      en: "New cross-exchange strategies, liquidity reserve, Global Stop & Telegram reports",
      ru: "Межбиржевые стратегии, резерв ликвидности, общий стоп-кран и понятные отчёты в Telegram",
    },
  },
  {
    date: "2026-11-30",
    shortLabel: "30 Nov",
    prs: 13,
    devWaves: 0,
    era: "live-desk",
    note: {
      en: "4 clear sections, Simple/PRO mode, safe wallet viewer & smarter pricing",
      ru: "4 понятных раздела, режим Простой/PRO, просмотр личного кошелька и улучшенное ценообразование",
    },
  },
  {
    date: "2026-12-01",
    shortLabel: "01 Dec",
    prs: 12,
    devWaves: 0,
    era: "scale-diagnostics",
    note: {
      en: "Read-only reporting keys, fixed-rate income strategies & Security Policy",
      ru: "Ключи доступа только на чтение, стратегии фиксированной доходности и политика безопасности",
    },
  },
  {
    date: "2026-12-02",
    shortLabel: "02 Dec",
    prs: 8,
    devWaves: 0,
    era: "scale-diagnostics",
    note: {
      en: "Automated health diagnostics, reconciliation bridge & profitability tuning",
      ru: "Автоматическая диагностика здоровья системы, сверка результатов и рост доходности",
    },
  },
  {
    date: "2026-12-03",
    shortLabel: "03 Dec",
    prs: 10,
    devWaves: 0,
    era: "scale-diagnostics",
    note: {
      en: "12 automatic control rules, hourly deal histories & alert center",
      ru: "12 автоматических правил контроля, почасовая история каждой сделки и центр уведомлений",
    },
  },
  {
    date: "2026-12-04",
    shortLabel: "04 Dec",
    prs: 12,
    devWaves: 0,
    era: "scale-diagnostics",
    note: {
      en: "4× cross-exchange capacity, 9 revenue-leak fixes & protected trade execution",
      ru: "Рост ёмкости в 4×, устранение 9 потерь доходности и защищённое исполнение сделок",
    },
  },
  {
    date: "2026-12-05",
    shortLabel: "05 Dec",
    prs: 22,
    devWaves: 0,
    era: "alpha-expansion",
    note: {
      en: "6 new strategies, 9 new exchanges, Activity Log & plain-language Strategy Guide",
      ru: "6 новых стратегий, 9 новых бирж, журнал работы и понятный справочник стратегий",
    },
  },
  {
    date: "2026-12-06",
    shortLabel: "06 Dec",
    prs: 14,
    devWaves: 9,
    era: "v2-engine",
    note: {
      en: "3-layer reliability architecture, honest strategy sandbox & 7-direction audit",
      ru: "3-контурная архитектура надёжности, честный полигон стратегий и аудит по 7 направлениям",
    },
  },
  {
    date: "2026-12-07",
    shortLabel: "07 Dec",
    prs: 1,
    devWaves: 11,
    era: "v2-engine",
    note: {
      en: "Adaptive Smart Autopilot, verified 4-model bundle & 50× faster data loading",
      ru: "Адаптивный Автопилот, проверенная связка из 4 стратегий и ускорение данных в 50 раз",
    },
  },
  {
    date: "2026-12-08",
    shortLabel: "08 Dec",
    prs: 3,
    devWaves: 6,
    era: "v2-waves",
    note: {
      en: "80× faster monitoring, gradual stop protection, ⌘K search & 17-exchange calculator",
      ru: "Ускорение мониторинга в 80 раз, мягкая защита сделок, поиск ⌘K и калькулятор 17 бирж",
    },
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
  {
    date: "2026-12-10",
    shortLabel: "10 Dec",
    prs: 13,
    devWaves: 0,
    era: "alpha-pool-live",
    note: {
      en: "13 updates: drawdown brake, 14 yield & execution upgrades, 25-model pool, Strategy Pipeline & cleaner UI",
      ru: "13 обновлений: тормоз при просадке, 14 улучшений доходности, пул из 25 моделей, Конвейер стратегий и чистый интерфейс",
    },
  },
  {
    date: "2026-12-11",
    shortLabel: "11 Dec",
    prs: 25,
    devWaves: 0,
    era: "alpha-pool-live",
    note: { en: "One strong day carries less weight", ru: "Один удачный день меньше влияет на прогноз" }
  },
  {
    date: "2026-12-12",
    shortLabel: "12 Dec",
    prs: 17,
    devWaves: 0,
    era: "alpha-pool-live",
    note: { en: "How close is the demo fund to its limit?", ru: "Какой запас остался до лимита риска?" }
  },
  {
    date: "2026-12-13",
    shortLabel: "13 Dec",
    prs: 14,
    devWaves: 0,
    era: "alpha-pool-live",
    note: { en: "What would the demo fund earn after exit costs?", ru: "Сколько останется после закрытия сделок?" }
  },
  {
    date: "2026-12-14",
    shortLabel: "14 Dec",
    prs: 10,
    devWaves: 0,
    era: "alpha-pool-live",
    note: { en: "How does Autopilot check a high funding rate?", ru: "Как Автопилот проверяет высокую ставку?" }
  },
  {
    date: "2026-12-15",
    shortLabel: "15 Dec",
    prs: 6,
    devWaves: 0,
    era: "alpha-pool-live",
    note: { en: "One calculation for dollars and percentages", ru: "Один расчёт для долларов и процентов" }
  },
  {
    date: "2026-12-16",
    shortLabel: "16 Dec",
    prs: 29,
    devWaves: 0,
    era: "alpha-pool-live",
    note: {
      en: "Doubled demo risk budget, redesigned cabinet and isolated Testnet market making",
      ru: "Удвоенный риск-бюджет демофонда, новый интерфейс и отдельный кошелёк маркетмейкера",
    },
  },
  {
    date: "2026-12-17",
    shortLabel: "17 Dec",
    prs: 38,
    devWaves: 0,
    era: "alpha-pool-live",
    note: {
      en: "Market-neutral V1 fund, unified multi-portfolio engine and 15-second stop checks",
      ru: "Нейтральный фонд V1, единый мультипортфель и защита сделок за 15 секунд",
    },
  },
  {
    date: "2026-12-18",
    shortLabel: "18 Dec",
    prs: 34,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "Portfolio V2 live, 95-model strategy pool, 5 new income lines & 3-lab AI Arena",
      ru: "Портфель V2 в работе, 95 стратегий в пуле, 5 новых линий дохода и AI Арена",
    },
  },
  {
    date: "2026-12-19",
    shortLabel: "19 Dec",
    prs: 16,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "Shadow V5 (30% target), 67 clean models (45.1% APR), stopped $100\u202Fk churn & /wiki guide",
      ru: "Теневой V5 (цель 30%), 67 чистых моделей (45,1% годовых), стоп суете на $100\u202Fk и гид /wiki",
    },
  },
  {
    date: "2026-12-20",
    shortLabel: "20 Dec",
    prs: 4,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "9 isolated V3 test portfolios, 40-leader pool (+6.51% net), cost hurdle & fair AI Arena",
      ru: "9 тестовых портфелей V3, расширение пула до 40 лидеров (+6,51% чистыми), фильтр сделок и честная Арена",
    },
  },
  {
    date: "2026-12-21",
    shortLabel: "21 Dec",
    prs: 16,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "V5 Graduated live, -58% rebalance cost, 2.4× capital to top strategies, earnings exit shields & -33% lighter dashboard",
      ru: "Боевой фонд V5, -58% цены перекладок, в 2,4× больше капитала лидерам, щиты на отчётность и -33% веса сводки",
    },
  },
  {
    date: "2026-12-22",
    shortLabel: "22 Dec",
    prs: 13,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "20% directional cap (-47% daily swing), honest fee & reserve math, Top-20 Home leaderboard & live V5 wiki",
      ru: "Лимит 20% на корзины (-47% колебаний), честный учёт комиссий и резерва, Топ-20 на главной и живой гид V5",
    },
  },
  {
    date: "2026-12-23",
    shortLabel: "23 Dec",
    prs: 13,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "123 zero-risk strategies, 5-slot macro ranking (+10.8%), 18d risk window, 0-drop prices & hover previews",
      ru: "123 стратегии без риска, макро-рейтинг (+10,8%), риск за 18 дней, цены без обрывов и превью по наведению",
    },
  },
  {
    date: "2026-12-24",
    shortLabel: "24 Dec",
    prs: 42,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "Stablecoin $0.97 exit guard, isolated Testnet stops, 127-strategy lab, +11.2% ranking, verified backups & full-desk sorting",
      ru: "Защита резерва по $0.97, изоляция сбоев Testnet, 127 стратегий, прогноз +11,2%, копии данных и сортировка всех таблиц",
    },
  },
  {
    date: "2026-12-25",
    shortLabel: "25 Dec",
    prs: 4,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "Open positions, risk by coin and forecast delivery",
      ru: "Открытые позиции, риск по монетам и отправка прогнозов",
    },
  },
  {
    date: "2026-12-26",
    shortLabel: "26 Dec",
    prs: 1,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "CrowdCent can finish forecasts locally if Google Colab fails",
      ru: "Резервный расчёт прогнозов CrowdCent при сбое Google Colab",
    },
  },
  {
    date: "2026-12-27",
    shortLabel: "27 Dec",
    prs: 7,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "Separate pages for the model pool and strategy trials",
      ru: "Отдельные страницы для пула моделей и проверки стратегий",
    },
  },
  {
    date: "2026-12-28",
    shortLabel: "28 Dec",
    prs: 6,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "Strategy returns over the actual test period and corrected cycle counts",
      ru: "Доходность за срок проверки и точный счётчик циклов",
    },
  },
  {
    date: "2026-12-29",
    shortLabel: "29 Dec",
    prs: 7,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "Five V6 virtual portfolios and volatility forecasts for four assets",
      ru: "Пять виртуальных портфелей V6 и прогнозы колебаний цен четырёх активов",
    },
  },
  {
    date: "2026-12-30",
    shortLabel: "30 Dec",
    prs: 23,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "Results for individual reserves, Counter-NMR in the catalog and Allora delivery status",
      ru: "Результат по каждой позиции Yield Stack, Counter-NMR в каталоге и статус отправки прогнозов Allora",
    },
  },
  {
    date: "2026-12-31",
    shortLabel: "31 Dec",
    prs: 4,
    devWaves: 0,
    era: "ai-arena-v3",
    note: {
      en: "Smaller page updates and a second look at unusual prices in the demo fund",
      ru: "Меньше трафика при обновлении страниц и перепроверка цен в демофонде",
    },
  },
  {
    date: "2027-01-01",
    shortLabel: "1 Jan",
    prs: 4,
    devWaves: 0,
    era: "counter-nmr",
    note: {
      en: "Two more Counter-NMR variants and stricter checks on hedge activity",
      ru: "Два новых варианта Counter-NMR и проверка активности защиты",
    },
  },
];

export const CHANGELOG_ENTRIES: ChangelogEntry[] = [
  {
    id: "daily-2027-01-01",
    era: "counter-nmr",
    date: "2027-01-01",
    versionTag: "2027-01-01 · 4 PRs",
    categories: ["yield", "safety", "architecture"],
    isFeatured: true,
    title: {
      en: "Compare three ways to hedge NMR in the strategy catalog",
      ru: "В каталоге можно сравнить три варианта защиты NMR",
    },
    summary: {
      en: "Counter-NMR V3 and V3 Grid join the original Counter-NMR Hedge. All three simulate protection for the same NMR holdings. Compare their results side by side. Adding them together would count the same tokens three times.",
      ru: "В «Каталоге стратегий» рядом с базовым хеджем Counter-NMR появились V3 и V3 Grid. Все три демопортфеля моделируют защиту одних и тех же токенов. Сравнивайте результаты по отдельности, чтобы не посчитать один баланс трижды.",
    },
    highlights: [
      {
        category: "yield",
        en: "V3 sizes the short position using only the Bybit balance above $450. When NMR rises sharply, it can reduce that position to keep the hedge running. A smaller position also offsets less of a later decline.",
        ru: "V3 рассчитывает размер короткой позиции по остатку средств на Bybit сверх $450. При резком росте NMR позиция сокращается, чтобы дольше сохранять защиту. При последующем падении цены она покроет меньшую часть потерь.",
      },
      {
        category: "yield",
        en: "V3 Grid reduces the hedge in steps as prices fall. One set of price levels follows NMR and another follows BTC, ETH and SOL together. If the decline continues, the remaining hedge may be too small to offset it.",
        ru: "V3 Grid сокращает защитные позиции по мере падения цен. Одна сетка ценовых уровней привязана к NMR, вторая — к индексу BTC, ETH и SOL. Если падение продолжится, защита может оказаться слабее, чем у V3.",
      },
      {
        category: "safety",
        en: "The 30-day check now requires evidence that the hedge was active. An interval with no record counts towards the total but earns no credit. Passing this check alone says nothing about how much money the hedge saved.",
        ru: "Теперь для прохождения 30-дневной проверки нужно подтвердить, что защита работала. Интервал без записи не засчитывается как защищённый. Доля времени с активной защитой не показывает, сколько денег удалось сохранить.",
      },
      {
        category: "architecture",
        en: "CrowdCent tests now save forecasts in temporary folders so they cannot overwrite the working forecast history. The leverage test uses a rolling 30-day window.",
        ru: "При проверке CrowdCent тестовые прогнозы теперь сохраняются во временных папках. Они не перезаписывают рабочую историю. Тест кредитного плеча использует последние 30 дней.",
      },
    ],
    impacts: [
      { label: { en: "Demo portfolios", ru: "Демопортфелей" }, value: "3", tone: "info" },
      { label: { en: "Fund allocation to V3 and V3 Grid", ru: "Доля V3 и V3 Grid в фонде" }, value: "0%", tone: "violet" },
      { label: { en: "Trial period", ru: "Срок проверки" }, value: { en: "30 days", ru: "30 дней" }, tone: "info" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: { en: "V3 Grid after three steps down", ru: "V3 Grid после трёх шагов вниз" },
        subtitle: {
          en: "Each grid has six levels. The bars show how much of the original short position limit remains at level three. Other limits can reduce the position further.",
          ru: "В каждой сетке шесть уровней. Полосы показывают, сколько от исходного лимита короткой позиции остаётся на третьем уровне. Другие ограничения могут снизить размер позиции ещё сильнее.",
        },
        rows: [
          {
            label: { en: "NMR", ru: "NMR" },
            beforeLabel: "100%",
            afterLabel: "75%",
            beforePct: 100,
            afterPct: 75,
            deltaLabel: { en: "−25%", ru: "−25%" },
            tone: "info",
          },
          {
            label: { en: "BTC, ETH, SOL", ru: "BTC, ETH, SOL" },
            beforeLabel: "100%",
            afterLabel: "50%",
            beforePct: 100,
            afterPct: 50,
            deltaLabel: { en: "−50%", ru: "−50%" },
            tone: "violet",
          },
        ],
      },
      {
        kind: "flow",
        title: { en: "What counts as an active hedge?", ru: "Как проверяют активность защиты" },
        subtitle: {
          en: "An example with 180 four-hour intervals over 30 days. Each demo portfolio has its own record.",
          ru: "Пример для 180 четырёхчасовых интервалов за 30 дней. У каждого демопортфеля свой журнал.",
        },
        steps: [
          {
            label: { en: "Observation", ru: "Наблюдение" },
            value: { en: "Every 4 hours", ru: "Каждые 4 часа" },
            detail: { en: "Check whether the demo account held a hedge on Bybit at the end of the interval.", ru: "В конце интервала проверяем, была ли на демосчёте Bybit защитная позиция." },
            tone: "info",
          },
          {
            label: { en: "Minimum activity", ru: "Минимум 80%" },
            value: { en: "144 of 180", ru: "144 из 180" },
            detail: { en: "At least 80% of all expected intervals must show an active position.", ru: "В расчёт входят все интервалы, даже если часть записей пропущена." },
            tone: "violet",
          },
          {
            label: { en: "Risk check", ru: "Проверка риска" },
            value: { en: "No liquidations", ru: "Без ликвидаций" },
            detail: { en: "Forced position cuts or hitting the Bybit equity floor also fail the check.", ru: "Принудительное сокращение позиции или падение баланса Bybit до порога тоже не дают пройти проверку." },
            tone: "warn",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "Four updates by topic", ru: "Четыре обновления по направлениям" },
        diffSummary: { en: "46 files changed", ru: "Изменено 46 файлов" },
        segments: [
          { category: "yield", count: 2 },
          { category: "safety", count: 1 },
          { category: "architecture", count: 1 },
        ],
      },
    ],
    prs: [
      { number: 571, title: "feat(nmr-hedge): V3 с двумя ценовыми сетками как третий бумажный портфель", date: "2027-01-01" },
      { number: 570, title: "feat(nmr-hedge): V3 с резервом маржи как отдельный бумажный портфель рядом с H5", date: "2027-01-01" },
      { number: 567, title: "fix(nmr-hedge): проверять фактическую защиту за 30 дней и добавить опциональный резерв", date: "2027-01-01" },
      { number: 569, title: "fix(tests): тесты CrowdCent не пишут в data/, проверка плеча не зависит от даты", date: "2027-01-01" },
    ],
  },
  {
    id: "daily-2026-12-31",
    era: "ai-arena-v3",
    date: "2026-12-31",
    versionTag: "2026-12-31 · 4 PRs",
    categories: ["ui", "safety", "yield", "architecture"],
    title: {
      en: "Three pages now use less data on refresh",
      ru: "Три раздела теперь загружают меньше данных",
    },
    summary: {
      en: "“Activity Log”, “Read-Only API” and “My Wallet” now fetch only the overview data needed for the header and notifications. Each page still loads its own details separately.",
      ru: "Разделы «Лог работы», «API и токены» и «Мой кошелёк» теперь запрашивают из обзора только данные для шапки и уведомлений. Содержимое каждого раздела по-прежнему загружается отдельно.",
    },
    highlights: [
      {
        category: "ui",
        en: "In the test, the overview used 73% less data per refresh. Page load time also depends on the connection and other requests.",
        ru: "В тесте на обновление обзора ушло на 73% меньше трафика. Время загрузки страницы зависит ещё и от скорости соединения и других запросов.",
      },
      {
        category: "safety",
        en: "The demo fund now uses scheduled valuations to update its peak. A brief spike in the minute estimate cannot raise that peak, but a fall can still trigger protection immediately.",
        ru: "Максимум капитала демофонда теперь меняется только при плановой оценке. Минутный всплеск его не завышает, а при падении защита по-прежнему может сработать сразу.",
      },
      {
        category: "yield",
        en: "Micro-Alpha no longer counts unfilled orders as open positions. Monitoring now records when a data source fails even if the calculation finishes.",
        ru: "В Micro-Alpha неисполненная заявка больше не считается открытой позицией. Если источник данных дал сбой, система отмечает это, даже когда расчёт удалось завершить.",
      },
      {
        category: "architecture",
        en: "Backups now share one copy of unchanged history. Each backup still contains its own fund records. A full restore requires the shared history as well as the backup.",
        ru: "Неизменившаяся история теперь хранится в одном экземпляре для всех резервных копий. Записи о состоянии фонда остаются в каждой копии. Для полного восстановления нужны и архив, и общая история.",
      },
    ],
    impacts: [
      { label: { en: "Pages updated", ru: "Обновлено разделов" }, value: "3", tone: "info" },
      { label: { en: "Saved per refresh in the test", ru: "Экономия за обновление в тесте" }, value: { en: "107 KB", ru: "107 КБ" }, tone: "ok" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: { en: "Data per refresh", ru: "Сколько данных приходит за обновление" },
        subtitle: {
          en: "The test measured one compressed overview response. Its size varies as the data changes.",
          ru: "Замер для одного обновления обзора после сжатия. Размер зависит от состава данных.",
        },
        rows: [
          {
            label: { en: "Overview", ru: "Обзор" },
            beforeLabel: { en: "147 KB", ru: "147 КБ" },
            afterLabel: { en: "40 KB", ru: "40 КБ" },
            beforePct: 100,
            afterPct: 27,
            deltaLabel: { en: "73% less", ru: "на 73% меньше" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "flow",
        title: { en: "How the demo fund checks a price jump", ru: "Как демофонд проверяет скачок цены" },
        subtitle: {
          en: "For Pendle PT positions in Yield Stack, a second quote helps filter out a bad price. A real loss can appear in the fund value with a delay.",
          ru: "Для позиций Pendle PT в Yield Stack повторная котировка помогает отсеять ошибочную цену. Из-за проверки реальный убыток может отразиться в стоимости фонда с задержкой.",
        },
        steps: [
          {
            label: { en: "First quote", ru: "Первая котировка" },
            value: { en: "Unusual price", ru: "Резкий скачок" },
            detail: { en: "The fund flags an unusual price move of more than 2% for review.", ru: "Фонд перепроверяет нетипичное изменение цены больше чем на 2%." },
            tone: "info",
          },
          {
            label: { en: "Price check", ru: "Проверка цены" },
            value: { en: "Wait for a quote", ru: "Ждём котировку" },
            detail: { en: "If a new quote arrives, the fund counts the part of the move both quotes confirm.", ru: "Если придёт новая цена, фонд учтёт ту часть скачка, которую подтвердили обе котировки." },
            tone: "violet",
          },
          {
            label: { en: "No new quote", ru: "Нет новой цены" },
            value: { en: "After 2 h 30 min", ru: "Через 2 ч 30 мин" },
            detail: { en: "The next valuation uses the original quote. If the fund sells sooner, it records any loss immediately.", ru: "При следующем расчёте фонд применит первую цену. При продаже до этого момента убыток учтут сразу." },
            tone: "warn",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "Four updates by topic", ru: "Четыре обновления по направлениям" },
        diffSummary: { en: "281 files changed", ru: "Изменён 281 файл" },
        segments: [
          { category: "ui", count: 1 },
          { category: "safety", count: 1 },
          { category: "yield", count: 1 },
          { category: "architecture", count: 1 },
        ],
      },
    ],
    prs: [
      { number: 564, title: "fix(backup): история сжимается и хранится в копиях один раз", date: "2026-12-31" },
      { number: 562, title: "fix: молчаливые сбои видны, поля между модулями совпадают", date: "2026-12-31" },
      { number: 561, title: "refactor: удалить мёртвый код, удешевить новую стратегию, ускорить задачи и сайт", date: "2026-12-31" },
      { number: 566, title: "fix(фонд): испорченные входы не распродают книги и не прячут убыток", date: "2026-12-31" },
    ],
  },
  {
    id: "daily-2026-12-30",
    era: "ai-arena-v3",
    date: "2026-12-30",
    versionTag: "2026-12-30 · 23 PRs",
    categories: ["ui", "yield", "safety", "architecture"],
    title: {
      en: "See what each Yield Stack position earned in the demo fund",
      ru: "В демофонде виден результат каждой позиции Yield Stack",
    },
    summary: {
      en: "Open “Autopilot Fund” and select “Reserves” above the open positions. The “Net PnL” column now shows the gain or loss on each Yield Stack position. Closed positions are excluded from this table.",
      ru: "Откройте «Автопилот-фонд» и выберите «Резервы» над списком открытых сделок. В столбце «Чистый PnL» теперь видна прибыль или убыток по каждой позиции Yield Stack. Закрытые сделки в эту таблицу не входят.",
    },
    highlights: [
      {
        category: "ui",
        en: "In “System”, the Allora Forge card shows how many forecast submissions the test network confirmed over the last 12 hours. “Partial” means the scan reached its limit and the actual count may be higher.",
        ru: "В разделе «Система» карточка Allora Forge показывает, сколько отправок прогнозов подтвердила тестовая сеть за последние 12 часов. Пометка «Частично» означает, что проверка достигла лимита и подтверждений может быть больше.",
      },
      {
        category: "yield",
        en: "Open “Counter-NMR Hedge” in the strategy catalog. Its chart combines changes in the value of NMR with gains and losses on the hedge. The 30-day trial uses simulated trades and has a 0% allocation from Autopilot.",
        ru: "В каталоге стратегий откройте «Хедж Counter-NMR». На графике видно, как меняется общий результат с учётом цены NMR и защитных позиций. Сделки в 30-дневном испытании виртуальные. Доля стратегии в Автопилоте — 0%.",
      },
      {
        category: "safety",
        en: "Four virtual accounts compare V5 with variants that leave out Funding Shock. The fund keeps its existing rules. A separate check matches simulated targets with orders and fills on the test network.",
        ru: "На четырёх виртуальных счетах сравниваем V5 с вариантами без Funding Shock. Правила фонда сохранились. Отдельная проверка сопоставляет расчётные позиции с заявками и их исполнением в тестовой сети.",
      },
      {
        category: "architecture",
        en: "The daily Telegram digest brings together Counter-NMR, Allora, CrowdCent and Numerai. It adds market indicators when FinzData is available. The optional filter for stocks with heavy short selling is off by default.",
        ru: "В ежедневной сводке Telegram собраны Counter-NMR, Allora, CrowdCent и Numerai. При наличии данных FinzData в ней появляются рыночные показатели. Дополнительный фильтр акций с высокой долей коротких позиций по умолчанию выключен.",
      },
    ],
    impacts: [
      { label: { en: "Yield Stack positions on Dec 30", ru: "Позиций Yield Stack на 30 декабря" }, value: "5", tone: "info" },
      { label: { en: "Counter-NMR trial", ru: "Испытание Counter-NMR" }, value: { en: "30 days", ru: "30 дней" }, tone: "violet" },
      { label: { en: "V5 demo accounts", ru: "Демосчетов V5 в сравнении" }, value: "4", tone: "info" },
    ],
    visuals: [
      {
        kind: "flow",
        title: { en: "How a reserve position enters the total", ru: "Как результат позиции попадает в итог" },
        subtitle: {
          en: "A dash means the result is unknown. The fund checks the history before including a past gain or loss.",
          ru: "Прочерк означает, что результат неизвестен. Прежде чем включить в итог прибыль или убыток за прошлые дни, фонд проверяет историю позиции.",
        },
        steps: [
          {
            label: { en: "Starting point", ru: "Начало расчёта" },
            value: { en: "Purchase date", ru: "Дата покупки" },
            detail: { en: "For a Pendle PT that stopped using leverage, counting starts when leverage was removed.", ru: "Если у позиции Pendle PT убрали плечо, отсчёт идёт с этого дня." },
            tone: "info",
          },
          {
            label: { en: "History check", ru: "Проверка истории" },
            value: { en: "Hourly records", ru: "Архив по часам" },
            detail: { en: "The reconstructed results must add up to the amount recorded for Yield Stack.", ru: "Сумма восстановленных результатов должна совпасть с итогом Yield Stack в учёте фонда." },
            tone: "violet",
          },
          {
            label: { en: "Total", ru: "Строка «Итого»" },
            value: { en: "Known amounts", ru: "Учтённые суммы" },
            detail: { en: "If the total excludes reserves, a note shows how many were left out.", ru: "Если в итог не вошли резервы, рядом указано их количество." },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "23 updates by topic", ru: "23 обновления по направлениям" },
        subtitle: {
          en: "Updates include clearer fund reports, checks on test orders and backup connections for delivering forecasts.",
          ru: "В числе изменений — отчёты демофонда, сверка тестовых заявок и резервные каналы для отправки прогнозов.",
        },
        diffSummary: { en: "932 files changed", ru: "Изменено 932 файла" },
        segments: [
          { category: "ui", count: 5 },
          { category: "yield", count: 6 },
          { category: "safety", count: 4 },
          { category: "architecture", count: 8 },
        ],
      },
    ],
    prs: [
      { number: 560, title: "feat(finzdata): HIP-3 squeeze guard, блок в Telegram-дайджесте, Doctor check и MET", date: "2026-12-30" },
      { number: 559, title: "fix(payback): P&L резервных лотов восстанавливается на живом фонде", date: "2026-12-30" },
      { number: 558, title: "fix(finzdata): живые схемы REST/MCP (ts, settlement_date, prob_stressed), fallback и pacing", date: "2026-12-30" },
      { number: 557, title: "feat(finzdata): интеграция FinzData (данные, макро-фильтр, fallback и Creator/Verified CLI)", date: "2026-12-30" },
      { number: 556, title: "feat(ui,analytics): integrate Counter-NMR Hedge into unified strategy catalog", date: "2026-12-30" },
      { number: 555, title: "feat(payback): P&L резервных лотов Yield Stack на странице фонда", date: "2026-12-30" },
      { number: 554, title: "fix(allora): clamp tx wait timeout >= 65s, REST failover & duplicate telemetry", date: "2026-12-30" },
      { number: 553, title: "feat(digest): unified daily 4-system Telegram digest in Dokploy worker", date: "2026-12-30" },
      { number: 552, title: "feat(allora): Live Desk status card and read-only API (/api/v1/allora/status)", date: "2026-12-30" },
      { number: 551, title: "fix: алерт о сломанной проверке Doctor и другие замечания ревью #548", date: "2026-12-30" },
      { number: 550, title: "feat(allora): доставка прогнозов с gRPC-фейловером и признаками V4", date: "2026-12-30" },
      { number: 549, title: "fix(numerai,crowdcent): prevent silent degradation on cache refresh, NaN masks, and partial Colab failures", date: "2026-12-30" },
      { number: 548, title: "fix: старые ошибки, найденные при рефакторинге (исполнитель, книги, фонд, диагностика)", date: "2026-12-30" },
      { number: 547, title: "fix(tests): замер задержки на остановленных часах не переживает эталонный тест", date: "2026-12-30" },
      { number: 546, title: "feat(nmr-hedge): подключить бумажный хедж Counter-NMR к воркеру, API и Live Desk", date: "2026-12-30" },
      { number: 545, title: "refactor: разрезать монолиты, разорвать цикл импортов, версия формата состояния", date: "2026-12-30" },
      { number: 544, title: "Сопоставить составной сигнал Paper и исполнения Testnet по заявкам", date: "2026-12-30" },
      { number: 543, title: "Проверить V5 без Funding Shock на текущих лимитах фонда", date: "2026-12-30" },
      { number: 541, title: "fix(allora): eliminate closed-window retry storms, EMA/ASM false errors, and UTC log drift", date: "2026-12-30" },
      { number: 540, title: "feat(nmr-hedge): funding-gated NMR proxy, Bear CTA 3 ATR, actual HL funding & alerts", date: "2026-12-30" },
      { number: 542, title: "feat(allora): strictly-causal inner-OOF cal_ratio calibration (v3 schema)", date: "2026-12-30" },
      { number: 539, title: "feat(nmr-hedge): audited multi-cycle Counter-NMR hedge system and 30d paper ledger", date: "2026-12-30" },
      { number: 538, title: "fix(allora): retry transient submit errors and add on-chain status verification", date: "2026-12-30" },
    ],
  },
  {
    id: "daily-2026-12-29",
    era: "ai-arena-v3",
    date: "2026-12-29",
    versionTag: "2026-12-29 · 7 PRs",
    categories: ["ui", "safety", "yield", "architecture"],
    title: {
      en: "Compare five V6 virtual portfolios side by side",
      ru: "Пять виртуальных портфелей V6 теперь в одной таблице",
    },
    summary: {
      en: "In “Compare portfolios”, find the V6 table. Portfolio A follows the V5 rules in place at launch. Compare the returns and drawdowns of B through E with A to see how each approach behaves under the same risk limits.",
      ru: "В «Сравнении портфелей» появилась таблица V6. Портфель A повторяет правила V5 на момент запуска. Сравните с ним доходность и просадку портфелей B–E, чтобы увидеть, как ведут себя разные стратегии при одинаковых лимитах риска.",
    },
    highlights: [
      {
        category: "ui",
        en: "Select a portfolio name to see its holdings and limits. For example, open B · Defensive to see how much it keeps in reserve. The 27% net annual return shown above the table is a research target.",
        ru: "Нажмите на название портфеля, чтобы увидеть его состав и лимиты. Например, откройте B · Defensive и посмотрите, сколько средств осталось в резерве. Указанные над таблицей 27% чистой годовой доходности — цель исследования.",
      },
      {
        category: "safety",
        en: "Each portfolio starts with its own virtual $250\u202F000. The balances stay separate from the fund. Even if a strategy beats A, it cannot move into the fund automatically.",
        ru: "У каждого портфеля на старте свои виртуальные $250\u202F000. Эти суммы не входят в капитал фонда. Даже если стратегия обгонит A, она не перейдёт в фонд автоматически.",
      },
      {
        category: "yield",
        en: "The model for Allora estimates how much BTC, ETH, XRP and SOL prices may fluctuate over the next 15 minutes. The model also uses Bitcoin movements for ETH and XRP. The forecast does not predict whether prices will rise or fall.",
        ru: "Модель для Allora оценивает, насколько сильно могут колебаться цены BTC, ETH, XRP и SOL в ближайшие 15 минут. Для ETH и XRP модель также учитывает колебания цены биткоина. По этому прогнозу нельзя определить направление цены.",
      },
      {
        category: "architecture",
        en: "Each asset has a separate wallet on the Allora test network. A temporary connection failure for one asset need not interrupt the other three. In CrowdCent, the main forecast now gives the HyperCore model a 30% weight when its predictions are available.",
        ru: "В тестовой сети Allora у каждого актива свой кошелёк. При временном сбое связи по одному активу остальные три могут продолжать работу. Когда доступен прогноз модели на данных HyperCore, его вес в основном прогнозе CrowdCent составляет 30%.",
      },
    ],
    impacts: [
      { label: { en: "Virtual portfolios", ru: "Виртуальных портфелей" }, value: "5", tone: "info" },
      { label: { en: "Starting balance per portfolio", ru: "На старте у каждого" }, value: "$250\u202F000", tone: "violet" },
      { label: { en: "Net annual return target", ru: "Цель за год после расходов" }, value: "27%", tone: "info" },
    ],
    visuals: [
      {
        kind: "flow",
        title: { en: "When will the annualized return appear?", ru: "Когда появится годовая доходность?" },
        subtitle: {
          en: "A portfolio can already show a gain or loss while the V6 comparison still has zero complete days.",
          ru: "У портфеля уже может быть прибыль или убыток, даже если в сравнении V6 пока нет ни одного полного дня.",
        },
        steps: [
          {
            label: { en: "Days live", ru: "Дней в работе" },
            value: { en: "One account", ru: "Один счёт" },
            detail: { en: "Each portfolio has its own start date.", ru: "У каждого портфеля своя дата старта." },
            tone: "info",
          },
          {
            label: { en: "Matched UTC days", ru: "Общие полные дни UTC" },
            value: { en: "All five", ru: "Все пять" },
            detail: { en: "Only consecutive full days with matching data for all five count.", ru: "Считаем полные дни подряд, когда все пять счетов оценивали в одно и то же время." },
            tone: "violet",
          },
          {
            label: { en: "Annualized return", ru: "Пересчёт на год" },
            value: { en: "30 matched days", ru: "30 общих дней" },
            detail: { en: "The table shows the net annualized return and the dollar difference versus A once this threshold is met.", ru: "Тогда появятся чистая доходность в пересчёте на год и разница с A в долларах." },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "Seven updates by topic", ru: "Семь обновлений по направлениям" },
        subtitle: {
          en: "Five updates cover Allora, one covers the V6 comparison and one covers the main CrowdCent forecast.",
          ru: "Пять обновлений касаются Allora, одно — сравнения портфелей V6 и ещё одно — основного прогноза CrowdCent.",
        },
        diffSummary: { en: "44 files updated", ru: "Изменено 44 файла" },
        segments: [
          { category: "ui", count: 1 },
          { category: "safety", count: 1 },
          { category: "yield", count: 3 },
          { category: "architecture", count: 2 },
        ],
      },
    ],
    prs: [
      { number: 536, title: "feat(allora): модель V2 LightGBM Gamma 365d + BTC spillover", date: "2026-12-29" },
      { number: 535, title: "feat(allora): отдельные кошельки на топик, поллинг 15s и txhash", date: "2026-12-29" },
      { number: 534, title: "fix(allora): изоляция ретраев по топикам и FeeTier.PRIORITY для Testnet", date: "2026-12-29" },
      { number: 533, title: "fix(allora): безопасный headless-кошелёк и телеметрия сабмишенов", date: "2026-12-29" },
      { number: 532, title: "feat(allora): изолированный пакет 15m Volatility воркеров (BTC #79, ETH #80, XRP #81, SOL #82)", date: "2026-12-29" },
      { number: 531, title: "feat(crowdcent): включить нейтрализацию 0.30 и 30% фич HyperCore в основной Slot 1", date: "2026-12-29" },
      { number: 530, title: "Запустить пять изолированных виртуальных портфелей V6 с лимитами V5", date: "2026-12-29" },
    ],
  },
  {
    id: "daily-2026-12-28",
    era: "ai-arena-v3",
    date: "2026-12-28",
    versionTag: "2026-12-28 · 6 PRs",
    categories: ["ui", "safety", "yield", "architecture"],
    title: {
      en: "Why some strategies show a return for the test period",
      ru: "Почему у некоторых стратегий доходность указана за период",
    },
    summary: {
      en: "When a result could still be down to chance, the strategy page shows “Not proven” and the return over the days observed. This keeps a short winning streak from looking like a full year of gains.",
      ru: "Если результат пока нельзя отличить от случайного, на странице стратегии появится пометка «Не доказано». Рядом указана доходность за дни наблюдения без пересчёта на год.",
    },
    highlights: [
      {
        category: "ui",
        en: "“Early data” means the result has passed the statistical check but the strategy has less than 90 days of history. These labels leave Autopilot’s allocation limits unchanged.",
        ru: "Пометка «Ранние данные» означает, что результат прошёл статистическую проверку, но у стратегии пока меньше 90 дней истории. От этих оценок лимиты Автопилота не меняются.",
      },
      {
        category: "safety",
        en: "The OOS tracker now shows how many cycles counted towards the target. Each must include a trade or an open position. If a quote goes missing, the demo account no longer closes the position at an outdated price.",
        ru: "Счётчик в OOS-трекере теперь показывает только зачтённые циклы. В каждом была сделка или открытая позиция. Если котировка пропала, демосчёт больше не закрывает позицию по устаревшей цене.",
      },
      {
        category: "yield",
        en: "The tracker has four new trials with no fund capital. One tests selling weak altcoins short. Another tests a hedge against a drop in NMR. Two use CrowdCent forecasts, including one that waits for fresh data from the combined model.",
        ru: "В трекер добавили четыре стратегии для демосчёта. Одна рассчитана на падение слабых альткоинов, другая проверяет способ снизить потери при падении NMR. Ещё две используют прогнозы CrowdCent. Одна из них ждёт свежих данных сводной модели.",
      },
      {
        category: "architecture",
        en: "Three models can now submit daily forecasts to Numerai Crypto without staking NMR. CrowdCent now prioritizes the main forecast when several forecasts are ready to submit.",
        ru: "Для Numerai Crypto теперь можно ежедневно отправлять прогнозы трёх моделей без ставки в NMR. Если одновременно готовы несколько прогнозов CrowdCent, при отправке приоритет у основного.",
      },
    ],
    impacts: [
      { label: { en: "New demo strategies", ru: "Новых стратегий на демосчёте" }, value: "4", tone: "info" },
      { label: { en: "Fund capital in these trials", ru: "Доля фонда в этих стратегиях" }, value: "0%", tone: "ok" },
      { label: { en: "Numerai Crypto models", ru: "Моделей Numerai Crypto" }, value: "3", tone: "violet" },
    ],
    visuals: [
      {
        kind: "flow",
        title: { en: "Why the counter fell from 35 to 6", ru: "Почему из 35 циклов зачли 6" },
        subtitle: {
          en: "An example from the December 28 audit. The table and strategy details now show the same progress that the evaluation uses.",
          ru: "Пример из проверки 28 декабря. Теперь таблица и карточка стратегии показывают ровно столько циклов, сколько засчитывается при оценке.",
        },
        steps: [
          {
            label: { en: "All cycles", ru: "Всего циклов" },
            value: "35",
            detail: { en: "The old counter included every portfolio review.", ru: "Раньше считали каждый пересмотр портфеля." },
            tone: "info",
          },
          {
            label: { en: "Excluded", ru: "Не засчитаны" },
            value: "29",
            detail: { en: "No trades or open positions in these cycles.", ru: "В этих циклах не было ни сделок, ни открытых позиций." },
            tone: "violet",
          },
          {
            label: { en: "Progress", ru: "Прогресс" },
            value: { en: "6 of 90", ru: "6 из 90" },
            detail: { en: "This strategy needs 84 more qualifying cycles.", ru: "Этой стратегии нужно ещё 84 цикла со сделкой или позицией." },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "Six updates by topic", ru: "Шесть обновлений по направлениям" },
        diffSummary: { en: "103 files updated", ru: "Изменено 103 файла" },
        segments: [
          { category: "ui", count: 1, detail: { en: "Return labels and a separate test of funding income", ru: "Оценка доходности и отдельный тест выплат за открытые позиции" } },
          { category: "safety", count: 1, detail: { en: "Cycle counts, quote checks and backup safeguards", ru: "Учёт циклов, проверка цен и восстановление из копий" } },
          { category: "yield", count: 3, detail: { en: "Four demo trials and daily Numerai Crypto forecasts", ru: "Четыре испытания на демосчёте и прогнозы для Numerai Crypto" } },
          { category: "architecture", count: 1, detail: { en: "Faster market data updates and forecast submission order", ru: "Ускоренная загрузка данных рынка и порядок отправки прогнозов" } },
        ],
      },
    ],
    prs: [
      { number: 527, title: "fix(audit): счётчик циклов, порог доли, копии, баланс MM, кэши XS и цена закрытия", date: "2026-12-28" },
      { number: 526, title: "feat(forward-paper,crowdcent): добавить два 0%-капитал трека crowdcent_v1 для Slot 5 и живой метамодели", date: "2026-12-28" },
      { number: 524, title: "feat(xs,analytics): теневая книга NFRC и честная оценка стратегий", date: "2026-12-28" },
      { number: 525, title: "feat(crowdcent,numerai): tail-only HyperCore, 3rd Numerai model, Slot 5 upgrade, primary-first submit", date: "2026-12-28" },
      { number: 522, title: "feat(forward-paper,bybit): add short-only weak-alts and hybrid Bybit+HL Numerai NMR hedge", date: "2026-12-28" },
      { number: 523, title: "feat(numerai-crypto): 0-NMR daily pipeline for tournament=12", date: "2026-12-28" },
    ],
  },
  {
    id: "daily-2026-12-27",
    era: "ai-arena-v3",
    date: "2026-12-27",
    versionTag: "2026-12-27 · 7 PRs",
    categories: ["ui", "safety", "yield", "architecture"],
    title: {
      en: "The model pool and strategy trials now have separate pages",
      ru: "Пул моделей и проверка стратегий теперь на разных страницах",
    },
    summary: {
      en: "In Strategy Pipeline, open “Model pool” to check a model’s status or “OOS tracker” to follow strategies being tested outside the pool. Each table starts with the highest paper returns. A dash means there is no result yet.",
      ru: "В «Конвейере стратегий» откройте «Пул моделей», чтобы узнать статус модели, или «OOS-трекер», чтобы следить за испытаниями стратегий вне пула. Вверху обеих таблиц показаны лучшие результаты на демосчёте. Прочерк означает, что результата пока нет.",
    },
    highlights: [
      {
        category: "ui",
        en: "Select a row or press Enter to open its details. Esc returns you to the same row. Check the status next to the model name. A model in quarantine can still rank first.",
        ru: "Нажмите на строку или клавишу Enter, чтобы открыть карточку. Esc вернёт вас к той же строке. Рядом с названием модели виден её статус. Даже у лидера по доходности может стоять отметка «Карантин».",
      },
      {
        category: "safety",
        en: "The V5 demo fund caps Micro-Alpha at 3% of capital until it has closed at least 100 trades and passed a risk-adjusted performance check. The cap falls to 1.5% when the drawdown brake halves the allocation.",
        ru: "Демофонд V5 выделяет Micro-Alpha не более 3% капитала, пока стратегия не закроет хотя бы 100 сделок и не пройдёт проверку доходности с учётом риска. Когда защита от просадки сокращает долю вдвое, лимит снижается до 1,5%.",
      },
      {
        category: "yield",
        en: "Research rules now require recording every strategy variant, including those that were discarded. Counting all attempts helps estimate how often a strong result could occur by chance.",
        ru: "Теперь в журнал исследований нужно заносить все проверенные варианты стратегии, включая отброшенные. Общее число попыток помогает оценить, мог ли высокий результат получиться случайно.",
      },
      {
        category: "architecture",
        en: "On December 27, two timeouts in Google Colab cost 50 minutes and CrowdCent missed the submission deadline. If no suitable graphics processor is available, those forecasts can now move to a local computer sooner. Submission by 18:00 UTC is still not guaranteed.",
        ru: "27 декабря из-за двух задержек в Google Colab потеряли 50 минут и не успели отправить прогнозы CrowdCent. Теперь при нехватке графических процессоров расчёт быстрее переходит на локальный компьютер. Успеть к 18:00 UTC удастся не всегда.",
      },
    ],
    impacts: [
      { label: { en: "Tables per page", ru: "Таблиц на странице" }, value: "3 → 1", tone: "info" },
      { label: { en: "Audit findings fixed", ru: "Исправлений по итогам аудита" }, value: "27", tone: "ok" },
      { label: { en: "Micro-Alpha cap during evaluation", ru: "Лимит Micro-Alpha на проверке" }, value: "3%", tone: "violet" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: { en: "Less scrolling in Strategy Pipeline", ru: "Меньше прокрутки в конвейере" },
        subtitle: {
          en: "Approximate page heights at a browser size of 1\u202F440 × 900. Each new page is compared with the previous combined page.",
          ru: "Сравнили высоту прежней общей страницы и каждой новой при размере окна 1\u202F440 × 900. Значения округлены.",
        },
        rows: [
          {
            label: { en: "Model pool page height", ru: "Высота «Пула моделей»" },
            beforeLabel: "6\u202F500 px",
            afterLabel: "1\u202F500 px",
            beforePct: 100,
            afterPct: 23,
            deltaLabel: { en: "77% shorter", ru: "на 77% короче" },
            tone: "info",
          },
          {
            label: { en: "OOS tracker page height", ru: "Высота «OOS-трекера»" },
            beforeLabel: "6\u202F500 px",
            afterLabel: "1\u202F190 px",
            beforePct: 100,
            afterPct: 18,
            deltaLabel: { en: "82% shorter", ru: "на 82% короче" },
            tone: "violet",
          },
        ],
      },
      {
        kind: "flow",
        title: { en: "Why every trial counts", ru: "Зачем учитывать все испытания" },
        subtitle: {
          en: "Trying more variants increases the chance of finding a strong result by luck. The journal helps the team account for that in its review.",
          ru: "Чем больше вариантов проверили, тем выше шанс случайно найти удачный. Журнал помогает учесть это при оценке стратегии.",
        },
        steps: [
          {
            label: { en: "Trial journal", ru: "Журнал попыток" },
            value: { en: "All variants", ru: "Все варианты" },
            detail: { en: "Keep rejected ideas in the count.", ru: "Считаем и те варианты, которые отклонили." },
            tone: "info",
          },
          {
            label: { en: "Daily returns", ru: "Доходность по дням" },
            value: { en: "After costs", ru: "После расходов" },
            detail: { en: "Use the daily results of each trial.", ru: "Для каждого испытания берём результат за вычетом затрат." },
            tone: "violet",
          },
          {
            label: { en: "Review", ru: "Оценка" },
            value: { en: "Role of chance", ru: "Роль случая" },
            detail: { en: "Account for how many variants were tested.", ru: "Учитываем общее число проверенных вариантов." },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "Seven updates by topic", ru: "Семь обновлений по направлениям" },
        diffSummary: { en: "121 files updated", ru: "121 файл обновлён" },
        segments: [
          { category: "ui", count: 1, detail: { en: "Two-page pipeline, modal cards & return sorting", ru: "Две страницы конвейера, карточки и сортировка по доходности" } },
          { category: "safety", count: 2, detail: { en: "Micro-Alpha cap and reserve safeguards", ru: "Лимит Micro-Alpha и защита резерва" } },
          { category: "yield", count: 2, detail: { en: "Shared trial ledger & fast CrowdCent forecast fallback", ru: "Общий журнал испытаний и быстрый резерв прогнозов" } },
          { category: "architecture", count: 2, detail: { en: "Mandatory trial logging & reliable analytics refresh checks", ru: "Обязательная запись попыток и стабильные проверки карточек" } },
        ],
      },
    ],
    prs: [
      { number: 519, title: "feat(pipeline): две страницы, окно стратегии и сортировка по доходности", date: "2026-12-27" },
      { number: 512, title: "fix(autopilot,diagnostics): потолок 3% для непроверенной Micro-Alpha в V5 и фильтр защитных срезов в INV-02", date: "2026-12-27" },
      { number: 518, title: "fix(crowdcent): drop CPU from gpu_fallbacks so GPU batches fail fast to local", date: "2026-12-27" },
      { number: 517, title: "test(analytics): дождаться фонового пересчёта перед проверкой карточки", date: "2026-12-27" },
      { number: 516, title: "docs(research): каждая попытка записывается в журнал", date: "2026-12-27" },
      { number: 515, title: "fix(аудит 27 декабря): 27 дефектов с регрессионными тестами", date: "2026-12-27" },
      { number: 513, title: "feat(research): журнал попыток и общий модуль DSR/FDR", date: "2026-12-27" },
    ],
  },
  {
    id: "daily-2026-12-26",
    era: "ai-arena-v3",
    date: "2026-12-26",
    versionTag: "2026-12-26 · 1 PR",
    categories: ["architecture"],
    title: {
      en: "CrowdCent forecasts can continue without Google Colab",
      ru: "Прогнозы CrowdCent можно рассчитать и при сбое Google Colab",
    },
    summary: {
      en: "If Google Colab is unavailable, the daily forecast run automatically switches to the local computer. If only part of the run fails, the computer picks up just the missing forecasts. Completed forecasts stay intact and are sent only once.",
      ru: "Если Google Colab недоступен, ежедневный расчёт прогнозов автоматически продолжается на локальном компьютере. При частичном сбое он берёт на себя только недостающие прогнозы. Готовые результаты сохраняются, повторно отправлять их не нужно.",
    },
    highlights: [
      {
        category: "architecture",
        en: "Computing a forecast and submitting it are separate steps. If a forecast fails validation or CrowdCent rejects it, the report still shows the error even when the local calculation succeeds.",
        ru: "Расчёт и отправка прогноза проверяются отдельно. Если прогноз не прошёл проверку или CrowdCent его не принял, ошибка останется в отчёте даже после успешного расчёта на компьютере.",
      },
    ],
    impacts: [
      { label: { en: "New automated checks", ru: "Новых автопроверок" }, value: "5", tone: "info" },
      { label: { en: "Duplicate submissions in the test", ru: "Повторных отправок в тесте" }, value: "0", tone: "ok" },
    ],
    visuals: [
      {
        kind: "flow",
        title: { en: "A partial outage in a test run", ru: "Как прошёл тест с частичным сбоем" },
        subtitle: {
          en: "We simulated an outage during a run of five forecasts. The test measured recovery. It did not assess forecast accuracy.",
          ru: "Во время расчёта пяти прогнозов мы смоделировали сбой. Тест проверял восстановление расчёта. Точность прогнозов в нём не оценивали.",
        },
        steps: [
          {
            label: { en: "Google Colab", ru: "Google Colab" },
            value: { en: "2 ready", ru: "Готово 2 из 5" },
            detail: { en: "Both completed forecasts were kept.", ru: "Два результата сохранились." },
            tone: "info",
          },
          {
            label: { en: "Local computer", ru: "Локальный компьютер" },
            value: { en: "3 remaining", ru: "Ещё 3" },
            detail: { en: "Only the unfinished work moved here.", ru: "Досчитали только недостающие прогнозы." },
            tone: "violet",
          },
          {
            label: { en: "Combined result", ru: "Итог теста" },
            value: { en: "5 of 5", ru: "5 из 5" },
            detail: { en: "Each forecast appeared once.", ru: "Каждый прогноз учтён один раз." },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "What changed today", ru: "Что изменилось за день" },
        segments: [
          { category: "architecture", count: 1, detail: { en: "Daily forecasts can recover from cloud outages", ru: "Резервный расчёт ежедневных прогнозов" } },
        ],
      },
    ],
    prs: [
      { number: 511, title: "Продолжать расчёт прогнозов CrowdCent локально, если Google Colab недоступен", date: "2026-12-26" },
    ],
  },
  {
    id: "daily-2026-12-25",
    era: "ai-arena-v3",
    date: "2026-12-25",
    versionTag: "2026-12-25 · 4 PRs",
    categories: ["ui", "safety", "architecture"],
    title: {
      en: "How much did the demo fund earn on its open positions?",
      ru: "Сколько демофонд заработал на открытых позициях?",
    },
    summary: {
      en: "In the portfolio table, “Open P&L” now reflects the fund’s share of each position over time. If a strategy opened a trade before the fund invested, earlier gains and losses stay out of the fund’s result. A dash means there isn’t enough history to calculate the amount.",
      ru: "В таблице портфелей столбец «PnL открытых» теперь учитывает, как менялась доля фонда в каждой позиции. Если стратегия открыла сделку до того, как фонд в неё вложился, прежняя прибыль или убыток в расчёт фонда не попадут. Прочерк означает, что для расчёта не хватает истории.",
    },
    highlights: [
      {
        category: "ui",
        en: "The profit and loss dashboard separates gains and losses already locked in by partial sales from changes in the value of the remaining position. Quick search now lists the fund’s positions separately from individual strategies.",
        ru: "На доске PnL результат частичной продажи теперь показан отдельно от изменения стоимости оставшейся позиции. В быстром поиске позиции фонда и сделки отдельных стратегий теперь собраны в разные группы.",
      },
      {
        category: "safety",
        en: "When a coin becomes too volatile, the fund’s basket strategies can limit that coin first. In a 175-day simulation, the fund cut its overall exposure because of a single coin once instead of 30 times. The test did not establish higher returns.",
        ru: "Если цена монеты резко меняется, стратегия может ограничить её долю в корзине до общей проверки риска. В симуляции за 175 дней фонд из-за одной монеты сократил вложения сразу во все три корзины лишь один раз вместо 30. Рост доходности эта проверка не подтвердила.",
      },
      {
        category: "architecture",
        en: "If one CrowdCent calculation stalls, completed forecasts from the other batch can still be checked and submitted. A partial submission does not mean all forecasts are ready.",
        ru: "Если один из расчётов для CrowdCent зависнет, готовые прогнозы из другой группы всё равно можно проверить и отправить. Часть прогнозов при этом может остаться недоступной.",
      },
    ],
    impacts: [
      { label: { en: "Simulation period", ru: "Период симуляции" }, value: { en: "175 days", ru: "175 дней" }, tone: "info" },
      { label: { en: "Basket cuts in simulation", ru: "Сокращения корзин в симуляции" }, value: "30 → 1", tone: "violet" },
    ],
    visuals: [
      {
        kind: "flow",
        title: { en: "How the fund’s result is calculated", ru: "Как считается результат фонда" },
        subtitle: {
          en: "A strategy can hold the same position while the fund changes its stake. Each period counts at the share the fund held then.",
          ru: "Пока сделка открыта, фонд может менять свою долю в стратегии. Для каждого периода берём ту долю, которая действовала в это время.",
        },
        steps: [
          {
            label: { en: "Before the fund invests", ru: "До вложения" },
            value: { en: "Strategy only", ru: "Только стратегия" },
            detail: { en: "Earlier gains and losses stay with the strategy.", ru: "Доход и убыток за это время остаются у стратегии." },
            tone: "info",
          },
          {
            label: { en: "While invested", ru: "Пока фонд участвует" },
            value: { en: "Actual stake", ru: "Фактическая доля" },
            detail: { en: "Add up the fund’s share of each period’s result.", ru: "Складываем прибыль и убытки с учётом доли фонда." },
            tone: "violet",
          },
          {
            label: { en: "After a full exit", ru: "После полного выхода" },
            value: { en: "Fresh start", ru: "Новый отсчёт" },
            detail: { en: "If the fund returns, the calculation starts over.", ru: "При повторном входе считаем результат заново." },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "Four updates by topic", ru: "Четыре обновления по направлениям" },
        segments: [
          { category: "ui", count: 1, detail: { en: "Fund reports and position search", ru: "Отчёты фонда и поиск позиций" } },
          { category: "safety", count: 1, detail: { en: "Risk limits for individual coins", ru: "Лимиты риска по отдельным монетам" } },
          { category: "architecture", count: 2, detail: { en: "Forecast delivery and chart date checks", ru: "Отправка прогнозов и проверка дат на графике" } },
        ],
      },
    ],
    prs: [
      { number: 510, title: "Устранить зависимость проверки графиков за сутки и неделю от времени запуска теста", date: "2026-12-25" },
      { number: 508, title: "Объединить 15 веток аудита с исправлениями отчётов фонда, контроля риска, защиты резерва и поиска позиций", date: "2026-12-25" },
      { number: 492, title: "Ограничить ожидание расчётов CrowdCent и отправлять готовые прогнозы при частичном сбое", date: "2026-12-25" },
      { number: 490, title: "Ограничивать риск отдельной монеты внутри корзины до общей проверки фонда", date: "2026-12-25" },
    ],
  },
  {
    id: "daily-2026-12-24",
    era: "ai-arena-v3",
    date: "2026-12-24",
    versionTag: "2026-12-24 · 42 PRs",
    categories: ["yield", "safety", "ui", "architecture"],
    title: {
      en: "Yield Reserve stablecoin guard, Testnet isolation, 127-strategy zero-risk lab & honest full-desk reporting",
      ru: "Защита резерва от просадки стейблкоинов, изоляция Testnet, полигон 127 стратегий и честные отчёты во всех таблицах",
    },
    summary: {
      en: "A sweeping 42-PR reliability, protection, and transparency day fortified every layer of the fund. Fixed-term Yield Reserve assets (~36% of fund capital) now check live stablecoin market prices every 10 minutes across two independent sources—halting buys below $0.99 and automatically exiting after two checks below $0.97—while real 8-hour exit quotes replace flat assumptions. Live paper fund rebalancing is now cleanly isolated from Testnet account glitches, all 67 automated strategy models run inside operating-system restrictions with zero disk or network access, and a daily verified server backup keeps 7 daily and 4 weekly secret-free snapshots. Meanwhile, the zero-risk lab grew to 127 strategies, cloud-trained 6th-generation coin rankings beat the v2 baseline by +11.2%, cross-exchange strategies adopted real exchange liquidation buffers and fees, a zero-order live-book reality check began tracking Hyperliquid + Bybit maker execution, and every Live Desk table gained honest fund-level totals and interactive column sorting.",
      ru: "Крупный день укрепления защиты, точности и прозрачности (42 обновления). Доходный резерв (~36% капитала) получил контроль рыночной цены стейблкоинов каждые 10 минут по двум независимым источникам: ниже $0.99 покупки блокируются, а при двух замерах ниже $0.97 срабатывает автоматический выход с недельным карантином; одновременно стоимость выхода считается по реальным рыночным котировкам. Боевой бумажный фонд отделён от сбоев тестового счёта Testnet, все 67 автостратегий заперты на уровне операционной системы без доступа к ключам, файлам и сети, а ежедневное резервное копирование сохраняет проверенные архивы в отдельном томе. Параллельно полигон без риска расширен до 127 стратегий, облачное обучение 6-го поколения прогнозов прибавило +11,2% к базовой модели, межбиржевые и опционные книги перешли на реальные тарифы и лимиты риска (потолок риска опционов снижен с 50% до 8%), запущена холостая проверка исполнения на живых стаканах Hyperliquid + Bybit, а главная сводка и все таблицы кабинета получили честный учёт итогов и единую сортировку.",
    },
    highlights: [
      {
        category: "safety",
        en: "Added 10-minute Yield Reserve stablecoin price protection and real market exit costing: dual-source monitoring stops new buys below $0.99, triggers an automatic exit after two consecutive readings below $0.97 (followed by a 7-day cooldown), flags off-peg issuers directly on the fund screen with monitoring alerts, blocks purchases of discounted distressed notes, and uses real 8-hour buy/sell quotes instead of flat placeholders (~$236 true stack exit cost vs. $149).",
        ru: "Запущен 10-минутный контроль цены стейблкоинов в доходном резерве и честный расчёт стоимости выхода: проверка по двум источникам блокирует покупки ниже $0.99, автоматически продаёт лот при двух замерах ниже $0.97 с 7-дневным запретом возврата, выводит предупреждение и тревоги в мониторинг, запрещает докупку просевших бумаг и измеряет реальные котировки каждые 8 часов (~$236 фактической цены выхода стека вместо $149).",
      },
      {
        category: "safety",
        en: "Isolated the live paper fund from Testnet glitches while tightening universal protections: Testnet drawdown, capital-cap, price-drift, and sync alerts no longer pause live paper fund rebalancing, while global emergency stops halt new entries across every paper book (keeping protective exits active). Transient data gaps no longer force panic selling (retaining held legs up to 12 hours instead of cutting positions like $5\u202F606 → $1\u202F489), emergency exits retry in 1 minute instead of 15–29 minutes, and all 67 hourly models execute inside OS-level file, network, and process locks.",
        ru: "Ребалансировка живого бумажного фонда отделена от сбоев тестового счёта Testnet: проблемы самого Testnet больше не тормозят фонд, но общий стоп-кран теперь обязателен для всех бумажных книг (разрешая только защитные выходы). Пропажа котировок больше не вызывает паническую распродажу (позиции удерживаются до 12 часов вместо сбросов уровня $5\u202F606 → $1\u202F489), аварийные выходы повторяются через 1 минуту вместо 15–29, а все 67 ежечасных моделей изолированы системными запретами на чтение файлов, ключей и выход в сеть.",
      },
      {
        category: "yield",
        en: "Upgraded real-world execution realism across cross-exchange, options, and AI Arena strategies: cross-exchange trades now read daily exchange maintenance margins across 7 venues and automatically step leverage down from 3x to 2x near liquidation thresholds (retaining 62% of historical profits—$542 of $867—while preventing all 6 historical liquidation hits), switch from placeholder fees to real venue schedules (2.0 bps maker, 5.5 bps Bybit taker), require steady ~5-hour spread persistence, and cut options condor max risk from 50% to 8% rounded to whole contracts. Launched a strictly read-only live-orderbook simulation ($150 per leg, zero order-signing access) on Hyperliquid + Bybit with a new strategy-page execution scorecard, plus a fair AI Arena baseline resetting Dec 25 at 06:00 UTC.",
        ru: "Усилен реализм расчётов в межбиржевых и опционных стратегиях и на AI Арене: кросс-биржевые сделки теперь сверяют реальные пороги ликвидации 7 площадок и снижают плечо с 3x до 2x вблизи границы риска (сохраняя 62% исторической прибыли — $542 из $867 — при нуле ликвидаций вместо 6), перешли на базовые тарифы бирж и 5-часовую проверку устойчивости спреда, а предел потерь опционных кондоров снижен с 50% до 8% с округлением до целых контрактов. Также запущен холостой прогон на живых стаканах Hyperliquid + Bybit ($150 на ногу без права отправки ордеров) со сводкой на странице стратегии, а AI Арена получила равные правила перед новым отсчётом с 25 декабря.",
      },
      {
        category: "yield",
        en: "Expanded zero-risk alpha testing to 127 strategies and promoted 6th-generation cloud coin rankings: added 4 uncorrelated strategies (near-zero link to the live V5 fund), liquid-staked token support with peg caps, a daily market tail-risk filter (+2.02 percentage points annual return and -3.10 percentage points drawdown in 812-day study), corrected volatility-weighted sizing on 43 restarted Goal-100 tracks ($25\u202F000 baseline), and an evidence-weighted $250\u202F000 shadow fund twin. Daily 5-slot ranking training now runs on parallel cloud machines with zero Mac load, and the 6th-generation ensemble beat the prior v5 champion on 4 of 4 folds (+11.2% above v2).",
        ru: "Полигон стратегий без риска вырос со 123 до 127 треков, а прогнозы перешли на 6-е поколение в облаке: добавлены 4 независимые стратегии с околонулевой связью с живым фондом, учёт ликвидного стейкинга с лимитами отклонения, ежедневный фильтр рыночного риска (+2,02 п.п. к годовой доходности и -3,10 п.п. к просадке на тесте 812 дней), точный размер по волатильности для 43 перезапущенных парных треков (старт с $25\u202F000) и теневая копия фонда на $250\u202F000 с весом по статистической доказательности. Обучение 5 слотов перенесено на параллельные облачные машины без нагрузки на локальный компьютер, а ансамбль 6-го поколения обошёл прежнего чемпиона v5 на всех 4 проверках (+11,2% к базе v2).",
      },
      {
        category: "architecture",
        en: "Launched daily verified server backups and tightened core reliability: a scheduled daily backup now copies fund history to a separate server volume (7 daily and 4 weekly archives up to 10 GB), excludes all secrets, validates archive readability before replacing prior backups, and refuses to overwrite good history if data is missing. Live wallet valuation now matches all 346 spot pairs by exact name (up from 71 of 346), exchange API load dropped by ~51% (1\u202F015 → 440–550 requests/min), and core market-making logic was cleanly modularized across 5\u202F432 byte-identical verification runs.",
        ru: "Запущено ежедневное проверенное резервное копирование и укреплена стабильность ядра: новая задача каждый день сохраняет историю фонда в отдельный том сервера (7 дневных и 4 недельных копии до 10 ГБ) без секретов, с обязательной проверкой распаковки и защитой от перезаписи при потере данных. Оценка живого кошелька теперь точно сопоставляет все 346 спотовых пар (ранее верно определялась только 71 из 346), нагрузка на API биржи снижена вдвое (1\u202F015 → 440–550 запросов в минуту), а ядро маркет-мейкинга разбито на чистые модули с подтверждением на 5\u202F432 идентичных прогонах.",
      },
      {
        category: "ui",
        en: "Delivered honest fund totals and universal column sorting across the Live Desk: the Home profit summary 'Total' now matches actual fund P&L (-$1\u202F049 instead of +$963 from visible rows alone, with a separate line for hidden sleeves and fees), 24h/7d attribution reflects historical capital held at each rebalance (-$1\u202F987 vs. -$519), the Payback screen lists actual fund-held positions ($166 vs. $17 Yield Reserve exit cost), interactive sorting works across all Analytics, AI Arena, Portfolio Compare (with 'Days live'), and Strategy tables, mobile Strategy Catalog cards shrank from 334 px to 117–135 px with zero column overlaps, and automated checks grew from 5\u202F480 to 6\u202F492.",
        ru: "Главная сводка и таблицы кабинета приведены к полной честности и удобству: строка «ИТОГО» теперь точно равна результату фонда (-$1\u202F049 вместо +$963 только по видимым строкам, с пояснением скрытых стратегий и комиссий), прибыль за 24ч и 7д считается по фактическому капиталу на каждом шаге (-$1\u202F987 вместо -$519), экран окупаемости показывает реальные позиции фонда ($166 цены выхода резерва вместо $17), во всех таблицах аналитики, AI Арены, сравнения портфелей (с колонкой «Дней в работе») и стратегий заработала сортировка по колонкам, карточки каталога на узких экранах стали компактнее (334 → 117–135 px с нулём наложений), а число автопроверок выросло до 6\u202F492.",
      },
    ],
    impacts: [
      { label: { en: "Stablecoin exit stop", ru: "Стоп стейблкоинов" }, value: { en: "$0.99 block · $0.97 exit", ru: "$0.99 пауза · $0.97 выход" }, tone: "warn" },
      { label: { en: "Options condor risk", ru: "Риск опционов" }, value: "50% → 8%", tone: "ok" },
      { label: { en: "Spot pair pricing", ru: "Оценка спот-пар" }, value: "71/346 → 346/346", tone: "ok" },
      { label: { en: "Zero-risk test pool", ru: "Пул без риска" }, value: "123 → 127", tone: "violet" },
      { label: { en: "Automated checks", ru: "Автопроверки" }, value: "5\u202F480 → 6\u202F492", tone: "info" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: {
          en: "Harder safety caps, exact live pricing & broader automated verification",
          ru: "Жёстче лимиты риска, точная оценка счёта и больше автоматических проверок",
        },
        subtitle: {
          en: "Verified operational improvements across options sizing, live wallet pricing, zero-risk strategy testing, exchange API efficiency, and test coverage.",
          ru: "Подтверждённые изменения в ограничении риска опционов, точности живого кошелька, полигоне стратегий, нагрузке на биржу и автотестах.",
        },
        rows: [
          {
            label: { en: "Max risk cap per options condor strategy", ru: "Лимит риска в опционной стратегии (кондоры)" },
            beforeLabel: "50%",
            afterLabel: "8%",
            beforePct: 100,
            afterPct: 16,
            deltaLabel: { en: "-84% max loss cap", ru: "-84% потолок риска" },
            tone: "ok",
          },
          {
            label: { en: "Live wallet spot pairs priced by exact ticker", ru: "Точно оценённые спот-пары живого счёта" },
            beforeLabel: "71 / 346",
            afterLabel: "346 / 346",
            beforePct: 21,
            afterPct: 100,
            deltaLabel: { en: "100% exact match", ru: "100% совпадение" },
            tone: "ok",
          },
          {
            label: { en: "Zero-risk forward-tested strategies (0% capital)", ru: "Стратегии на проверке без риска (0% капитала)" },
            beforeLabel: "123",
            afterLabel: "127",
            beforePct: 97,
            afterPct: 100,
            deltaLabel: { en: "+4 uncorrelated tracks", ru: "+4 независимых трека" },
            tone: "violet",
          },
          {
            label: { en: "Exchange API request load per minute", ru: "Нагрузка запросов к бирже в минуту" },
            beforeLabel: { en: "1\u202F015/min", ru: "1\u202F015/мин" },
            afterLabel: { en: "440–550/min", ru: "440–550/мин" },
            beforePct: 100,
            afterPct: 50,
            deltaLabel: { en: "-46% to -57% load", ru: "-46%…-57% нагрузки" },
            tone: "info",
          },
          {
            label: { en: "Automated verification coverage", ru: "Автоматические проверки надёжности" },
            beforeLabel: "5\u202F480",
            afterLabel: "6\u202F492",
            beforePct: 84,
            afterPct: 100,
            deltaLabel: { en: "+1\u202F012 checks", ru: "+1\u202F012 проверок" },
            tone: "warn",
          },
        ],
      },
      {
        kind: "flow",
        title: {
          en: "Four-layer safety shield: from stablecoin de-peg watch to verified daily backups",
          ru: "Четыре рубежа защиты: от контроля стейблкоинов до проверенных копий данных",
        },
        subtitle: {
          en: "Every layer works automatically to guard Yield Reserve capital, isolate Testnet issues, lock down strategy models, and preserve fund history.",
          ru: "Каждый контур автоматически защищает капитал резерва, изолирует сбои Testnet, запирает автостратегии и бережёт историю фонда.",
        },
        steps: [
          {
            label: { en: "Stablecoin price watch", ru: "Контроль стейблкоинов" },
            value: { en: "Every 10 min · $0.97 stop", ru: "Раз в 10 мин · стоп $0.97" },
            detail: { en: "Dual-source check blocks buys below $0.99 and exits after two readings below $0.97", ru: "Два источника: запрет покупок ниже $0.99 и автовыход при двух замерах ниже $0.97" },
            tone: "warn",
          },
          {
            label: { en: "OS model lockbox", ru: "Изоляция моделей в ОС" },
            value: { en: "67 models · No disk/net", ru: "67 моделей · Без сети и ключей" },
            detail: { en: "System-level restrictions block reading fund files, secret keys, or network sockets", ru: "Ограничения ОС закрывают моделям доступ к файлам фонда, ключам и сети" },
            tone: "violet",
          },
          {
            label: { en: "Isolated stop boundaries", ru: "Разделение стоп-контуров" },
            value: { en: "All paper books obey stop", ru: "Стоп-кран на все книги" },
            detail: { en: "Testnet glitches never halt the fund, while global stops freeze all new paper entries", ru: "Сбои Testnet не тормозят фонд, а общий стоп-кран останавливает все новые входы" },
            tone: "info",
          },
          {
            label: { en: "Daily verified backups", ru: "Ежедневные копии данных" },
            value: { en: "7 daily + 4 weekly", ru: "7 дневных + 4 недельных" },
            detail: { en: "Secret-free snapshots checked by unpacking before replacing older backups", ru: "Архивы без секретов проверяются распаковкой и не затирают историю при сбое" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "42 updates by business focus", ru: "42 обновления по направлениям" },
        totalLabel: { en: "42 PRs merged", ru: "42 PR влито" },
        diffSummary: { en: "810 files updated", ru: "810 файлов обновлено" },
        segments: [
          {
            category: "yield",
            count: 29,
            detail: {
              en: "127-strategy lab, 6th-gen ranking (+11.2% vs v2), real CEX margins/fees, 8% options cap & live-book dry-run",
              ru: "Полигон на 127 стратегий, прогноз 6-го поколения (+11,2% к v2), реальные тарифы CEX, риск опционов 8% и проверка стаканов",
            },
          },
          {
            category: "ui",
            count: 7,
            detail: {
              en: "Honest Total & Payback tables, universal column sorting, compact mobile cards & live-book scorecard",
              ru: "Честная строка ИТОГО и окупаемость фонда, сортировка во всех таблицах, компактные карточки и сводка стаканов",
            },
          },
          {
            category: "safety",
            count: 4,
            detail: {
              en: "Stablecoin $0.99/$0.97 guard, Testnet/fund stop isolation, 2027 exchange holidays & live price alerts",
              ru: "Сторож стейблкоинов $0.99/$0.97, изоляция сбоев Testnet, календарь праздников 2027 и алерты цен",
            },
          },
          {
            category: "architecture",
            count: 2,
            detail: {
              en: "Daily verified backup vault, exact 346-pair wallet pricing & -51% exchange API request load",
              ru: "Ежедневные проверенные копии в отдельном томе, точная оценка 346 пар и снижение нагрузки на биржу вдвое",
            },
          },
        ],
      },
    ],
    prs: [
      { number: 489, title: "feat(carry,forward-paper): LST WBETH/BNSOL в Spot+Perp, 4 трека alpha_hunt_v1 и автообновление Cboe SKEW", date: "2026-12-24" },
      { number: 488, title: "feat(alpha): фильтр Cboe SKEW, 4 ортогональные альфы и per-date инференс v6", date: "2026-12-24" },
      { number: 486, title: "fix(goal100): пары торгуют изученный размер, 43 трека начаты заново", date: "2026-12-24" },
      { number: 487, title: "fix(options-vrp): кондор рискует 8% капитала вместо 50%", date: "2026-12-24" },
      { number: 478, title: "fix(calendar,risk,monitoring): праздники KRX 2027, честные тексты риска, алерты на цены эмитентов", date: "2026-12-24" },
      { number: 480, title: "feat(risk): книги слушаются стоп-крана, Testnet не останавливает фонд", date: "2026-12-24" },
      { number: 483, title: "fix(research): комиссия Deribit за экспирацию, честная подпись HL-среза, мёртвый признак режимов", date: "2026-12-24" },
      { number: 482, title: "fix(sandbox): ядро Linux запрещает моделям файлы, сеть и процессы", date: "2026-12-24" },
      { number: 481, title: "fix(yield-stack): измеренные издержки PT, замена погашенного лота, запрет докупки упавшего PT", date: "2026-12-24" },
      { number: 479, title: "feat(cex-dex): настоящие уровни ликвидации CEX и плечо 2x рядом с ликвидацией", date: "2026-12-24" },
      { number: 477, title: "feat(ops): ежедневная проверенная копия данных фонда в отдельный том", date: "2026-12-24" },
      { number: 484, title: "feat(frontend): сортировка по колонкам во всех таблицах и «Дней в работе» на /portfolio/compare", date: "2026-12-24" },
      { number: 476, title: "feat(analytics): интерактивная сортировка по колонкам в таблицах /analytics", date: "2026-12-24" },
      { number: 475, title: "fix(frontend): график и подпись APR в таблице каталога не заходят на соседний столбец", date: "2026-12-24" },
      { number: 474, title: "feat(crowdcent): promote v6_grandmaster (4/4 folds > v5, +11.2% vs v2) with Crypto Regime + Set-Transformer + TabM", date: "2026-12-24" },
      { number: 473, title: "feat(yield-stack): честная оценка PT и стоп при обесценивании стейблкоина", date: "2026-12-24" },
      { number: 472, title: "feat(frontend): компактные карточки каталога стратегий на узких экранах", date: "2026-12-24" },
      { number: 471, title: "feat(crowdcent): promote v5_champion + CUDA XGBRanker and smart GPU+CPU Colab allocation", date: "2026-12-24" },
      { number: 470, title: "feat(frontend,api): сводка холостого прогона CEX×DEX на странице стратегии", date: "2026-12-24" },
      { number: 469, title: "fix(mm): простой маркет-мейкера не возвращает в расчёт выбывшие монеты", date: "2026-12-24" },
      { number: 466, title: "feat(cex-dex): холостой прогон на Hyperliquid + Bybit в размере реального счёта", date: "2026-12-24" },
      { number: 468, title: "fix(audit): хвосты аудита 24 декабря на стыке областей", date: "2026-12-24" },
      { number: 467, title: "feat(crowdcent): offload daily 5-slot training to parallel Google Colab VMs", date: "2026-12-24" },
      { number: 465, title: "fix(autopilot,yield-stack): сбой Pendle не распродаёт PT, депег виден в NAV, шаг ребалансировки не трогает резерв (аудит 24 декабря)", date: "2026-12-24" },
      { number: 464, title: "fix(xsec): сбой свечей не режет позиции, мягкий трим держится, стоп повторяется сразу (аудит 24 декабря)", date: "2026-12-24" },
      { number: 463, title: "fix(testnet,mm): удержание ног, журнал ордеров, markout и штатная остановка (аудит 24 декабря)", date: "2026-12-24" },
      { number: 462, title: "fix(options,hip3): бумажные сделки исполняются по рыночным правилам", date: "2026-12-24" },
      { number: 456, title: "fix(cex-dex): комиссии CEX по базовому тарифу каждой площадки", date: "2026-12-24" },
      { number: 461, title: "fix(arena): комиссия на границе квартала, смена чемпиона из-за таймаута, обрезанные ответы Claude", date: "2026-12-24" },
      { number: 460, title: "fix(engines,forward-paper,sandbox): опционы, отдельные движки и бумажные испытания (аудит 24 декабря)", date: "2026-12-24" },
      { number: 458, title: "fix(payback,analytics,frontend): страница фонда, окупаемость и честные цифры на экранах (аудит 24 декабря)", date: "2026-12-24" },
      { number: 459, title: "fix(telemetry,diagnostics): обрыв живых цен, NAV-guard, doctor и SLA видят сбои (аудит 24 декабря)", date: "2026-12-24" },
      { number: 453, title: "fix(api,ops): живой счёт, лимиты запросов, устойчивость воркера и инфраструктура (аудит 24 декабря)", date: "2026-12-24" },
      { number: 455, title: "fix(carry): знаковая история спреда, гейты HIP-3, интервалы фандинга и ликвидация (аудит 24 декабря)", date: "2026-12-24" },
      { number: 457, title: "feat(autopilot): вес по доказательствам (evidence_full_t) и теневая копия живого фонда", date: "2026-12-24" },
      { number: 454, title: "fix(crowdcent): overwrite auto-queued rollover submissions on daily run", date: "2026-12-24" },
      { number: 452, title: "fix(arena,crowdcent,hip3): срочные исправления аудита 24 декабря", date: "2026-12-24" },
      { number: 451, title: "refactor(mm): разбить run_mm_paper_queue_tick на фазы в apps/mm_as/queue", date: "2026-12-24" },
      { number: 450, title: "refactor(mm): вынести самостоятельные функции hl_mm_avellaneda_stoikov в apps/mm_as", date: "2026-12-24" },
      { number: 449, title: "fix(arena): новый отсчёт сравнения с 25 декабря, 06:00 UTC", date: "2026-12-24" },
      { number: 448, title: "fix(arena,portfolios): честные входы и сравнение в AI Арене и исследованиях", date: "2026-12-24" },
      { number: 445, title: "fix(frontend,carry,telemetry,testnet): вторая часть исправлений аудита 23 декабря", date: "2026-12-24" },
    ],
  },
  {
    id: "daily-2026-12-23",
    era: "ai-arena-v3",
    date: "2026-12-23",
    versionTag: "2026-12-23 · 13 PRs",
    categories: ["yield", "safety", "ui", "architecture"],
    title: {
      en: "123-strategy zero-risk testing pool, 5-slot macro ranking, urgent live risk shields & executive previews",
      ru: "Полигон на 123 стратегии без риска, 5-слотовый макро-прогноз, щиты боевого капитала и наглядные превью",
    },
    summary: {
      en: "Launched an isolated zero-risk proving ground of 123 live forward-testing strategies (100 uncorrelated Goal-100 models, 14 Super-Alpha 2.0 leaders, and 9 research champions at 0% live capital) alongside a 5-slot daily ranking engine that blends equity and crypto volatility gauges for a +10.8% accuracy lift across 178 coins. Four urgent live-fund fixes stopped unnecessary full Yield Reserve rebuilds ($89 swap cost → $0 by holding maturing fixed-term lots to redemption), restored the allocator's 18-day risk horizon (up from 4 days), cut live price-feed drops from 5 to 0, and enforced 100% hard stop-loss exits—paired with deep accounting/security hardening, hover-to-preview Top-20 cards, historical-to-live curves, and a streamlined Strategy Pipeline workspace.",
      ru: "Запущен изолированный полигон из 123 стратегий на проверке в реальном времени без риска для денег фонда (100 некоррелированных моделей Goal-100, 14 лидеров Super-Alpha 2.0 и 9 базовых чемпионов при 0% боевого капитала), а ежедневный 5-слотовый рейтинг по 178 монетам с учётом индексов рыночной волатильности прибавил +10,8% точности. Срочный пакет исправлений защитил боевой фонд: созревающие лоты доходного резерва теперь держатся до погашения вместо полной пересборки ($0 вместо лишних $89), горизонт оценки риска восстановлен с 4 до 18 полных дней, поток живых цен очищен от обрывов (5 → 0), а жёсткие стопы закрывают позицию на 100%. Одновременно усилены точность учёта и контуры безопасности, на главной заработало превью портфелей по наведению, а экран конвейера стратегий стал проще и прозрачнее.",
    },
    highlights: [
      {
        category: "yield",
        en: "Expanded the zero-risk forward-testing lab from 9 to 123 strategies at 0% live capital: added 100 low-correlation Goal-100 strategies (average correlation 0.036 across four market phases) plus 14 Super-Alpha 2.0 flagship models selected from 4\u202F206 tested hypotheses (27.3%–34.3% conservative historical net APR with 5.8%–8.4% median drawdown), powered by parallel multi-venue data collection in 87 seconds.",
        ru: "Полигон реальной проверки без вложения живых денег (0% капитала) расширен с 9 до 123 стратегий: добавлены 100 слабосвязанных стратегий Goal-100 (средняя связь 0,036 по четырём фазам рынка) и 14 флагманов Super-Alpha 2.0 из 4\u202F206 проверенных гипотез (консервативно 27,3%–34,3% годовых чистыми при медианной просадке 5,8%–8,4%), а сбор данных с мировых бирж укладывается в 87 секунд.",
      },
      {
        category: "yield",
        en: "Launched a 5-slot daily coin-ranking pipeline covering 178 coins with automatic daily updates from traditional and crypto volatility gauges: combined multi-model consensus lifted out-of-sample composite score by +19.4% with real-time exchange signals and +10.8% from macro-regime awareness (+21% uniqueness on 10-day horizons), with 5 of 5 automated slots submitting on schedule.",
        ru: "Запущен ежедневный 5-слотовый контур прогноза по 178 монетам с автообновлением индикаторов рыночной волатильности: добавление 13 биржевых сигналов дало +19,4% к качеству рейтинга, а учёт макро-режима и независимых моделей усилил точность ещё на +10,8% (+21% уникальности на 10-дневном горизонте), при этом все 5 из 5 боевых и контрольных слотов работают по расписанию.",
      },
      {
        category: "safety",
        en: "Shipped four urgent live-fund protections and a broad execution/security audit: maturing base fixed-term reserve lots (< 14 days) now hold cleanly to par redemption instead of rebuilding the entire Yield Reserve ($89 unnecessary cost → $0), live risk sizing uses 18 full days instead of 4, live price-feed disconnects dropped from 5 in 40 seconds to 0, hard stop-losses close 100% of breached coins instead of leaving partial exposure ($1\u202F757 residual → $0), and market-making execution stops automatically on unpriced drift or global emergency-stop triggers.",
        ru: "Выпущены четыре срочных щита для живого фонда и комплексный аудит безопасности: базовые бумаги доходного резерва у погашения (< 14 дней) больше не вызывают пересборку всего стека ($0 вместо $89 потерь), оценка риска вернулась к 18 полным дням вместо 4, поток цен работает без обрывов (5 → 0 за 40 секунд), жёсткие стопы закрываются на 100% без остатка ($1\u202F757 → $0), а маркетмейкер автоматически останавливается при несогласованных остатках и срабатывании общего стоп-крана.",
      },
      {
        category: "architecture",
        en: "Resolved a platform-wide quantitative math, payback, and market-data audit: prevented look-ahead bias across five test signals, extended funding history from 7 to 60 days, fixed double-counted collateral and overlay costs in fund payback and portfolio totals, added priority data routing and accurate lending-market identifiers across DeFi venues, and grew automated verification to 5\u202F480 checks.",
        ru: "Закрыт аудит расчётной математики, окупаемости и рыночных данных: исключены утечки будущего в пяти тестовых сигналах, история ставок расширена с 7 до 60 дней, убран двойной учёт залоговой доходности и комиссий в сводке окупаемости, настроен приоритетный канал данных по DeFi-рынкам с точными идентификаторами площадок, а число автопроверок выросло до 5\u202F480.",
      },
      {
        category: "ui",
        en: "Upgraded executive dashboards for instant clarity: hovering over any Top-20 leaderboard row previews that portfolio or strategy immediately, detail windows add asset weights, strategy correlations, daily profit/loss bars, and continuous backtest-to-live capital curves, the Strategy Pipeline workspace adds top quick-tabs, 1-click presets, complete names (fixing 54 truncated English titles), and plain-language quarantine reasons, while live boards retain prior values with a clear 'Stale' indicator during brief refresh hiccups.",
        ru: "Обновлён управленческий интерфейс: наведение на любую строку Топ-20 сразу показывает превью портфеля или стратегии, в окнах деталей появились веса активов, таблица корреляций, дневная прибыль и кривая от бэктеста до живого теста, на экране конвейера — быстрые вкладки, 1-клик фильтры, полные названия (исправлены 54 обрезанных заголовка) и понятные причины карантина без смешивания статусов, а таблицы прибыли сохраняют прошлые данные с пометкой при сбое связи.",
      },
    ],
    impacts: [
      { label: { en: "Zero-risk test pool", ru: "Пул без риска" }, value: "9 → 123", tone: "violet" },
      { label: { en: "Price-feed drops", ru: "Обрывы цен" }, value: "5 → 0", tone: "ok" },
      { label: { en: "Risk history window", ru: "Горизонт риска" }, value: { en: "4d → 18d", ru: "4д → 18д" }, tone: "info" },
      { label: { en: "Hard stop residual", ru: "Остаток по стопу" }, value: "$1\u202F757 → $0", tone: "ok" },
      { label: { en: "Automated checks", ru: "Автопроверки" }, value: "5\u202F292 → 5\u202F480", tone: "warn" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: {
          en: "Broader zero-risk testing, macro ranking lift, 18-day risk & zero-drop live prices",
          ru: "Масштаб полигона без риска, точность прогноза, 18 дней риска и цены без обрывов",
        },
        subtitle: {
          en: "Measured gains from expanding the isolated testing pool, upgrading the 5-slot ranking ensemble, and fixing urgent live-fund safeguards.",
          ru: "Подтверждённые показатели после запуска 123 изолированных стратегий, 5-слотового макро-рейтинга и срочного усиления защиты капитала.",
        },
        rows: [
          {
            label: { en: "Zero-risk forward-tested strategies (0% capital)", ru: "Стратегии на проверке без риска (0% капитала)" },
            beforeLabel: "9",
            afterLabel: "123",
            beforePct: 7,
            afterPct: 100,
            deltaLabel: { en: "+114 strategies (13.7×)", ru: "+114 стратегий (13,7×)" },
            tone: "violet",
          },
          {
            label: { en: "Live price-feed disconnects in 40s check", ru: "Обрывы потока живых цен за 40 секунд" },
            beforeLabel: "5",
            afterLabel: "0",
            beforePct: 100,
            afterPct: 0,
            deltaLabel: { en: "Zero drops", ru: "0 обрывов" },
            tone: "ok",
          },
          {
            label: { en: "History window for live risk allocation", ru: "Горизонт истории для расчёта риска фонда" },
            beforeLabel: { en: "4 days", ru: "4 дн." },
            afterLabel: { en: "18 days", ru: "18 дн." },
            beforePct: 22,
            afterPct: 100,
            deltaLabel: { en: "4.5× wider", ru: "В 4,5× шире" },
            tone: "info",
          },
          {
            label: { en: "Residual position left on hard stop-loss", ru: "Остаток позиции после жёсткого стоп-лосса" },
            beforeLabel: "$1\u202F757",
            afterLabel: "$0",
            beforePct: 100,
            afterPct: 0,
            deltaLabel: { en: "100% exit", ru: "100% закрытие" },
            tone: "ok",
          },
          {
            label: { en: "Automated verification coverage", ru: "Автоматические проверки надёжности" },
            beforeLabel: "5\u202F292",
            afterLabel: "5\u202F480",
            beforePct: 97,
            afterPct: 100,
            deltaLabel: { en: "+188 checks", ru: "+188 проверок" },
            tone: "warn",
          },
        ],
      },
      {
        kind: "flow",
        title: {
          en: "Four upgrades connecting strategy discovery, live risk protection, and executive clarity",
          ru: "Четыре контура: от отбора 123 стратегий без риска до защиты боевого капитала",
        },
        subtitle: {
          en: "New strategies prove themselves at zero capital cost while live shields, macro rankings, and instant previews protect and clarify every decision.",
          ru: "Новые стратегии проходят проверку без вложения денег, а щиты риска, макро-прогноз и быстрые окна защищают и проясняют решения.",
        },
        steps: [
          {
            label: { en: "Zero-risk testing lab", ru: "Полигон 123 стратегий" },
            value: { en: "123 strategies · 0% risk", ru: "123 стратегии · 0% риска" },
            detail: { en: "Tracks 100 uncorrelated Goal-100 + 14 Super-Alpha 2.0 + 9 champions across 4 market phases", ru: "Проверяет 100 моделей Goal-100, 14 лидеров Super-Alpha 2.0 и 9 чемпионов в 4 фазах рынка" },
            tone: "violet",
          },
          {
            label: { en: "Macro-aware 5-slot ranking", ru: "Макро-прогноз 5 слотов" },
            value: { en: "+10.8% · 178 coins", ru: "+10,8% · 178 монет" },
            detail: { en: "Combines daily market volatility gauges and 5 models across 178 coins on schedule", ru: "Соединяет индексы волатильности и 5 моделей прогноза по 178 монетам по расписанию" },
            tone: "info",
          },
          {
            label: { en: "Live fund shields", ru: "Щиты боевого капитала" },
            value: { en: "18d risk · 100% stops", ru: "18д риск · 100% стопы" },
            detail: { en: "Holds maturing reserve lots ($0 swap), restores 18d risk, 0-drop prices & full stops", ru: "Держит резерв до погашения ($0), считает риск за 18д и полностью закрывает стопы" },
            tone: "warn",
          },
          {
            label: { en: "Executive clarity", ru: "Прозрачный кабинет" },
            value: { en: "Hover preview · Quick tabs", ru: "Превью · Быстрые вкладки" },
            detail: { en: "Hover-to-preview Top-20 cards, correlation grids, equity curves & clear status labels", ru: "Превью по наведению, корреляции, единые кривые капитала и ясные статусы на любом экране" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "13 updates by business focus", ru: "13 обновлений по направлениям" },
        totalLabel: { en: "13 PRs merged", ru: "13 PR влито" },
        diffSummary: { en: "246 files updated", ru: "246 файлов обновлено" },
        segments: [
          {
            category: "yield",
            count: 6,
            detail: {
              en: "123 isolated forward-test strategies, 5-slot macro ranking ensemble & full math/payback audit",
              ru: "123 стратегии на проверке без риска, 5-слотовый макро-прогноз и аудит математики окупаемости",
            },
          },
          {
            category: "ui",
            count: 4,
            detail: {
              en: "Top-20 hover previews, backtest-to-live curves, quick-nav Strategy Pipeline & mobile/status polish",
              ru: "Превью по наведению в Топ-20, кривые от бэктеста, быстрые вкладки конвейера и мобильный вид",
            },
          },
          {
            category: "safety",
            count: 2,
            detail: {
              en: "Urgent live-fund fixes (par hold, 18d risk, 0-drop prices, 100% stops) & security/execution hardening",
              ru: "Срочные щиты живого фонда (удержание до погашения, 18д риск, 100% стопы) и аудит безопасности",
            },
          },
          {
            category: "architecture",
            count: 1,
            detail: {
              en: "Priority DeFi market-data routing and accurate lending-market identifiers",
              ru: "Приоритетный канал рыночных данных и точные идентификаторы DeFi-площадок",
            },
          },
        ],
      },
    ],
    prs: [
      { number: 446, title: "fix(pipeline,forward-paper,uw-feed,ui): исправить статусы фаз, аудит /strategies/pipeline и мобильный хедер", date: "2026-12-23" },
      { number: 444, title: "fix(autopilot,yield-stack,market-data,xs): срочные исправления аудита 23 декабря", date: "2026-12-23" },
      { number: 443, title: "feat(crowdcent): ежедневный 5-слотовый v4 пайплайн и авто-обновление CBOE/DVOL", date: "2026-12-23" },
      { number: 442, title: "feat(crowdcent): v4 макро-режим CBOE/DVOL и Meta-Residual супер-ансамбль", date: "2026-12-23" },
      { number: 441, title: "fix(quant,autopilot,accounting): исправления SA2, движков, автопилота, payback и живой аналитики", date: "2026-12-23" },
      { number: 440, title: "fix(security,infra,scheduler,mm): аудит безопасности API, Compose/CI, шедулера, CrowdCent и MM/OrderLedger", date: "2026-12-23" },
      { number: 439, title: "fix(frontend): исправления аудита /strategies/pipeline, портфелей, гонок polling и Zero-Noise UI", date: "2026-12-23" },
      { number: 438, title: "feat(crowdcent): пайплайн hyperliquid-ranking (13 фичей HyperCore, fund-study, opt-in джоба)", date: "2026-12-23" },
      { number: 437, title: "fix(data): поддержка DefiLlama Pro API и исправление слагов HyperEVM в borrow_rates_public", date: "2026-12-23" },
      { number: 436, title: "feat(frontend): интуитивный редизайн /strategies/pipeline (быстрые вкладки, фокус на SA2/OOS, паспорт строки)", date: "2026-12-23" },
      { number: 435, title: "feat(forward-paper): 14 изолированных чисто-NumPy стратегий Super-Alpha 2.0 (109→123)", date: "2026-12-23" },
      { number: 433, title: "feat(frontend): превью портфеля по наведению, корреляции, PnL по дням и эквити с бэктестом", date: "2026-12-23" },
      { number: 431, title: "feat(forward-paper): 109 изолированных OOS-стратегий (9 чемпионов Colab + 100 Goal-100) на /strategies/pipeline", date: "2026-12-23" },
    ],
  },
  {
    id: "daily-2026-12-22",
    era: "ai-arena-v3",
    date: "2026-12-22",
    versionTag: "2026-12-22 · 13 PRs",
    categories: ["yield", "safety", "ui"],
    title: {
      en: "Tighter 20% directional risk cap, honest fee & yield accounting, and Top-20 Home leaderboard",
      ru: "Жёсткий лимит 20% на направленные корзины, честный учёт комиссий и рейтинг Топ-20 на главной",
    },
    summary: {
      en: "After a sharp +14% ZEC spike in 30 minutes cost the fund roughly $1\u202F100 across overlapping baskets, live directional exposure was capped at 20% (down from 55%) with a 4% volatility target and a strict 0.15% daily risk cap per coin—cutting typical directional daily swings by 47% ($945 → $497) and worst-day replay loss by 34% (-$2\u202F140 → -$1\u202F420). Accounting and yield safeguards were tightened across the board: unverified leveraged yield positions now unwind safely to 1x, rebalance cost tracking reflects full traded volume, freeze-mode exits can rotate directly into hedged carry, a shadow averaging upgrade raised 83-day start-date consistency to 99%, and the Home screen now leads with a live Top-20 Portfolios & Strategies leaderboard plus a live V5 fund guide.",
      ru: "После резкого рывка ZEC на +14% за полчаса, стоившего фонду около $1\u202F100 из-за совпадения позиций в трёх корзинах, общий лимит направленных стратегий снижен с 55% до 20% при цели волатильности 4% и ограничении риска до 0,15% капитала на одну монету — это снизило обычное дневное колебание корзин на 47% ($945 → $497) и худший дневной убыток на 34% (-$2\u202F140 → -$1\u202F420). Одновременно усилены точность учёта и защита резерва: неподтверждённое плечо автоматически сбрасывается в безопасный 1x режим, комиссии считаются с полного объёма сделок, при заморозке капитал может переходить в захеджированный carry, теневое сглаживание подняло стабильность от даты старта до 99%, а главная страница получила живой рейтинг Топ-20 портфелей и стратегий вместе с обновлённым гидом V5.",
    },
    highlights: [
      {
        category: "safety",
        en: "Cut the live directional basket ceiling from 55% to 20% (volatility target lowered from 9.5% to 4%) and added live per-coin risk sizing capped at 0.15% of fund capital per day, with a 5% safety buffer below coin limits. On 90-day live-position checks, typical daily directional swings fall 47% ($945 → $497); on 167-day replay, worst-day loss drops 34% (-$2\u202F140 → -$1\u202F420) and maximum drawdown drops 38% (1.24% → 0.77%) as freed capital shifts smoothly into the steady Yield Reserve.",
        ru: "Лимит направленных корзин в живом фонде снижен с 55% до 20% (цель колебаний с 9,5% до 4%), а риск каждой монеты теперь оценивается по текущим позициям и ограничен 0,15% капитала в день с 5% защитным запасом до потолка. На 90-дневных данных обычное дневное колебание корзин падает на 47% ($945 → $497), а на прогоне за 167 дней худший день сокращается на 34% (-$2\u202F140 → -$1\u202F420) и просадка — на 38% (1,24% → 0,77%) с перетоком свободного капитала в спокойный резерв.",
      },
      {
        category: "safety",
        en: "Hardened Yield Reserve protection and stress testing: leveraged positions without verified $100\u202Fk+ borrowing capacity or at least +1% net spread over unleveraged yield automatically step down to 1x base assets without phantom turnover penalties, over-limit issuers are trimmed precisely without rebuilding healthy lots (preventing -$539 style swap losses), and stress reports now test -5% and -10% de-pegs across the entire ~$100\u202Fk Yield Reserve.",
        ru: "Усилена защита доходного резерва и стресс-тесты: позиции с плечом без подтверждённого рынка займа от $100\u202Fk и запаса доходности от +1% автоматически переводятся в базовый режим 1x без ложных штрафов за оборот, превышение лимита на одного эмитента срезается точечно без пересборки здоровых лотов (исключая лишние потери уровня -$539), а стресс-тест теперь оценивает риск отклонения курса на -5% и -10% по всему резерву (~$100\u202Fk).",
      },
      {
        category: "yield",
        en: "Fixed two major accounting distortions and boosted freeze-mode flexibility: rebalance fee tracking now uses full traded volume instead of locked margin (revealing true exit costs such as ~$26 vs. $3.07 on a 35% exit) so the 14-day payback gate filters weak trades honestly, Yield Reserve rates reflect real live quotes (~14.7% vs. stale 17.05%), fund payback totals include actual historical results from closed sleeves, and during daily-loss freezes capital exiting directional baskets can rotate into hedged carry instead of sitting idle.",
        ru: "Устранены два искажения учёта и расширена гибкость в защитном режиме: стоимость перекладок теперь считается от реального объёма сделок (например, ~$26 вместо $3,07 при выходе на 35%), чтобы 14-дневный порог окупаемости честно отсекал слабые сделки, доходность резерва пересчитана по реальным котировкам (~14,7% вместо застрявших 17,05%), окупаемость фонда учитывает фактический результат закрытых рукавов, а при дневной заморозке капитал из направленных корзин может переходить в хеджированный carry.",
      },
      {
        category: "yield",
        en: "Aligned AI Council decision math and tested start-date-independent positioning: AI advisors now use the exact same expected-return and cost-payback rules as the live fund, AI Arena excludes outage-skipping or fallback-heavy models under a clean Dec 22 cohort baseline with updated provider pricing, 4 shadow V5 study portfolios track alternative risk mixes, and a new shadow smoothing rule lifted 83-day start-date correlation from 11% and 47% to 99% while cutting replay drawdown by more than half.",
        ru: "Выровнены правила Совета ИИ и проверена независимость позиций от даты старта: советники ИИ теперь получают ту же оценку доходности и те же фильтры окупаемости, что и боевой фонд, рейтинг AI Арены исключает модели со сбоями на новом чистом срезе с 22 декабря и актуальными тарифами провайдеров, запущены 4 сравнительных портфеля V5, а новое теневое правило сглаживания подняло совпадение позиций при разных датах старта с 11% и 47% до 99% при снижении просадки более чем вдвое.",
      },
      {
        category: "ui",
        en: "Launched the Top-20 Portfolios & Strategies leaderboard on the Home screen (with dedicated tabs, 1-minute updates, launch-to-date mini-charts, age in days, net returns after fees, and instant detail modals; PRO navigation is now default), unified Strategy Catalog and strategy-page returns with honest short-history and risk labels, and rewrote the /wiki guide in plain RU/EN for live V5 Graduated rules with a live 'Where the Money Sits' breakdown and 5\u202F292 automated checks.",
        ru: "На главной странице запущен рейтинг Топ-20 с отдельными вкладками «Портфели» и «Стратегии» (обновление раз в минуту, возраст в днях, мини-графики, чистая доходность после комиссий и окна деталей по клику; режим PRO включён по умолчанию), унифицированы годовые ставки и честные пометки риска в каталоге стратегий, гид /wiki переписан простым языком под живые правила V5 с блоком «Где лежат деньги», а число автопроверок выросло до 5\u202F292.",
      },
    ],
    impacts: [
      { label: { en: "Directional cap", ru: "Лимит корзин" }, value: "55% → 20%", tone: "ok" },
      { label: { en: "Daily basket swing", ru: "Дневной разброс" }, value: "$945 → $497 (-47%)", tone: "ok" },
      { label: { en: "Worst replay day", ru: "Худший день" }, value: "-$2\u202F140 → -$1\u202F420", tone: "info" },
      { label: { en: "Start-date parity", ru: "Стабильность старта" }, value: "11% → 99%", tone: "violet" },
      { label: { en: "Automated checks", ru: "Автопроверки" }, value: "5\u202F209 → 5\u202F292", tone: "warn" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: {
          en: "Lower directional risk, 99% start-date consistency & expanded safety checks",
          ru: "Ниже риск направленных корзин, 99% стабильности от даты старта и больше проверок",
        },
        subtitle: {
          en: "Measured improvements from tightening live directional caps, capping per-coin risk, and validating start-date-independent smoothing.",
          ru: "Подтверждённые показатели после снижения лимитов направленных корзин, ограничения риска на монету и проверки стабильного сглаживания.",
        },
        rows: [
          {
            label: { en: "Live allocation ceiling for directional baskets", ru: "Лимит направленных стратегий в живом фонде" },
            beforeLabel: "55%",
            afterLabel: "20%",
            beforePct: 100,
            afterPct: 36,
            deltaLabel: { en: "-35 pts cap", ru: "-35 п.п. лимита" },
            tone: "ok",
          },
          {
            label: { en: "Typical daily swing of directional baskets (90d)", ru: "Обычное дневное колебание корзин (90д)" },
            beforeLabel: "$945",
            afterLabel: "$497",
            beforePct: 100,
            afterPct: 53,
            deltaLabel: { en: "-47% swing", ru: "-47% колебаний" },
            tone: "ok",
          },
          {
            label: { en: "Worst-day loss across 167-day replay", ru: "Худший день на проверке за 167 дней" },
            beforeLabel: "-$2\u202F140",
            afterLabel: "-$1\u202F420",
            beforePct: 100,
            afterPct: 66,
            deltaLabel: { en: "-34% tail loss", ru: "-34% потерь" },
            tone: "info",
          },
          {
            label: { en: "Position match across launch dates (83d shadow)", ru: "Совпадение позиций при разном старте (83д)" },
            beforeLabel: "11%",
            afterLabel: "99%",
            beforePct: 11,
            afterPct: 99,
            deltaLabel: { en: "+88 pts parity", ru: "+88 п.п. точности" },
            tone: "violet",
          },
          {
            label: { en: "Automated verification coverage", ru: "Автоматические проверки надёжности" },
            beforeLabel: "5\u202F209",
            afterLabel: "5\u202F292",
            beforePct: 98,
            afterPct: 100,
            deltaLabel: { en: "+83 checks", ru: "+83 проверки" },
            tone: "warn",
          },
        ],
      },
      {
        kind: "flow",
        title: {
          en: "How the upgraded fund controls coin risk, true trade costs & executive reporting",
          ru: "Как обновлённый фонд контролирует риск монет, реальные комиссии и отчётность",
        },
        subtitle: {
          en: "Four connected layers protect against sharp coin spikes, verify reserve safety, keep AI advice honest, and surface Top-20 rankings.",
          ru: "Четыре рубежа защищают от резких скачков монет, проверяют надёжность резерва, выравнивают Совет ИИ и показывают рейтинг Топ-20.",
        },
        steps: [
          {
            label: { en: "Coin-level risk cap", ru: "Лимит риска на монету" },
            value: { en: "≤0.15% / coin", ru: "≤0,15% на монету" },
            detail: { en: "Measures live coin volatility and caps directional baskets at 20% (4% vol target)", ru: "Оценивает текущие монеты и держит корзины до 20% при цели 4%" },
            tone: "warn",
          },
          {
            label: { en: "Reserve & freeze shield", ru: "Защита резерва и пауз" },
            value: { en: "1x safe · freeze carry", ru: "1x база · хедж в паузе" },
            detail: { en: "Unwinds unverified leverage to 1x and shifts freeze exits into hedged carry", ru: "Сбрасывает неподтверждённое плечо в 1x и переводит капитал в хедж" },
            tone: "info",
          },
          {
            label: { en: "Full-volume cost & AI parity", ru: "Честные издержки и ИИ" },
            value: { en: "14d full-volume gate", ru: "Фильтр 14д от оборота" },
            detail: { en: "Prices full two-sided trade volume and gives AI advisors matching return rules", ru: "Учитывает полный оборот сделок и даёт Совету ИИ единые правила" },
            tone: "violet",
          },
          {
            label: { en: "Top-20 Home & live V5 wiki", ru: "Топ-20 и живой гид V5" },
            value: { en: "Portfolios & Strategies", ru: "Портфели и Стратегии" },
            detail: { en: "1-minute Home rankings with detail modals, unified APRs & live V5 fund guide", ru: "Минутный рейтинг на главной с окнами деталей, единым APR и гидом V5" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "13 updates by business focus", ru: "13 обновлений по направлениям" },
        totalLabel: { en: "13 PRs merged", ru: "13 PR влито" },
        diffSummary: { en: "165 files updated", ru: "165 файлов обновлено" },
        segments: [
          {
            category: "yield",
            count: 6,
            detail: {
              en: "Freeze-mode hedged carry, 4 V5 comparison trials, full-volume fee math, honest payback & start-date consistency",
              ru: "Перекладка в хедж при заморозке, 4 тест-сравнения V5, полный учёт комиссий, честная окупаемость и стабильность от старта",
            },
          },
          {
            category: "ui",
            count: 5,
            detail: {
              en: "Top-20 Portfolios & Strategies tabs on Home, detail modals, unified catalog APRs, AI Arena fairness & live V5 wiki",
              ru: "Вкладки «Портфели» и «Стратегии» на главной, окна деталей, единый APR, честная AI Арена и живой гид V5",
            },
          },
          {
            category: "safety",
            count: 2,
            detail: {
              en: "20% directional cap, 0.15% per-coin risk limit, 1x unverified reserve safety & full reserve de-peg stress tests",
              ru: "Лимит 20% на корзины, порог 0,15% на монету, сброс неподтверждённого плеча в 1x и стресс-тест всего резерва",
            },
          },
        ],
      },
    ],
    prs: [
      { number: 432, title: "feat(frontend): вкладки «Портфели» и «Стратегии» в рейтинге на главной", date: "2026-12-22" },
      { number: 430, title: "feat(frontend): топ-20 портфелей на главной с окном подробностей, PRO по умолчанию", date: "2026-12-22" },
      { number: 429, title: "feat(xs): теневая книга с линейной EMA — позиции Funding Shock/VR не зависят от даты старта", date: "2026-12-22" },
      { number: 428, title: "feat(autopilot): риск XS по текущим монетам, лимит монеты по волатильности, XS до 20%", date: "2026-12-22" },
      { number: 412, title: "feat(autopilot): замены в carry при заморозке, стресс депега Yield Stack и сравнение V5", date: "2026-12-22" },
      { number: 426, title: "fix(ui,docs): /wiki, README, документация и скиллы под действующую политику V5", date: "2026-12-22" },
      { number: 424, title: "fix(ai-arena,yield-stack,ui): синхронизация окупаемости, точечный forced_cap, цены API, честное сравнение и интерфейс Арены", date: "2026-12-22" },
      { number: 425, title: "fix(audit): PT loop 1x без рынка займа, payback 14д, XS↔XS, AI Арена и Tier-0", date: "2026-12-22" },
      { number: 423, title: "fix(ui): унифицировать APR каталога стратегий, ставки резервов, позиции XS, риск и вёрстку", date: "2026-12-22" },
      { number: 422, title: "fix(autopilot): симметричная окупаемость XS→XS, телеметрия aligned_xs_shrunk, точечный выход PT loop и LIMUSD в стресс-тесте", date: "2026-12-22" },
      { number: 421, title: "feat(autopilot): единая история XS для окупаемости, запас 5% у лимита на монету, выход из убыточного PT loop и стресс-тест депега", date: "2026-12-22" },
      { number: 420, title: "fix(reporting,mm): честная окупаемость фонда, LIVE_PROFILE=None, фильтр лидеров Арены, INV-02 за 24ч, Yield Stack в стоимости до взаимозачёта и снимок halted MM", date: "2026-12-22" },
      { number: 416, title: "fix(autopilot): переоценка PT loop по частям и издержки ребаланса от объёма сделок", date: "2026-12-22" },
    ],
  },
  {
    id: "daily-2026-12-21",
    era: "ai-arena-v3",
    date: "2026-12-21",
    versionTag: "2026-12-21 · 16 PRs",
    categories: ["yield", "safety", "ui", "architecture"],
    title: {
      en: "Live fund upgraded to V5 Graduated, 58% lower rebalance costs, earnings shields & zero-cost AI Council",
      ru: "Боевой фонд переведён на V5 Graduated, затраты на перекладки снижены на 58%, защита от отчётности и бесплатный Совет ИИ",
    },
    summary: {
      en: "Closed the root cause of a -$729 live drawdown (-$776 peak) by barring unproven strategy pools from live and overlay capital—first switching to V4 Graduated and then launching Autopilot · V5 Graduated with 40% in the core yield reserve and 55% concentrated in proven cross-exchange leaders (lifting top-strategy allocation 2.4× from 14.8% to 35.6%). A new 14-day fee-payback guard cut rebalance turnover in half ($74\u202F980 → $37\u202F490) and rebalance cost by 58% ($10.65 → $4.47), instant between-cycle stop-loss enforcement now protects the 12% limit, proactive earnings blackout shields exit all three US-equity strategies 2 days before corporate reports (where -10%+ drops are 4.06× more frequent), AI Council gained zero-cost direct access plus realistic 30-day reserve math, and the main dashboard became 702 KB (33%) lighter.",
      ru: "Устранена причина дневной просадки -$729 (пик -$776) и остановки живого фонда: непроверенный пул стратегий полностью исключён из основного и дополнительного капитала. Фонд сначала перешёл на V4 Graduated, а затем на боевой портфель V5 Graduated (40% в доходном резерве и 55% в проверенных лидерах, где после исправления порога колебаний доля лучших стратегий выросла в 2,4× — с 14,8% до 35,6%). Новый фильтр 14-дневной окупаемости сократил оборот перекладок вдвое ($74\u202F980 → $37\u202F490) и стоимость на 58% ($10,65 → $4,47), мгновенные стопы заработали между часовыми циклами, защитные окна перед квартальной отчётностью автоматически закрывают сделки во всех трёх стратегиях на акциях США (где риск обвала -10% выше в 4,06×), Совет ИИ получил бесплатное подключение и честный 30-дневный расчёт резерва, а главная сводка похудела на 702 КБ (-33%).",
    },
    highlights: [
      {
        category: "yield",
        en: "Upgraded the live fund out of legacy allocations that held ~44.5% of capital in an ungraduated pool—moving first to V4 Graduated and then launching Autopilot · V5 Graduated (40% Yield Stack core, 5% liquid cash reserve, 55% across proven leaders, 0% in unproven pools). Fixing volatility sizing (floor raised from 2% to 8%) boosted capital in the top three cross-exchange strategies 2.4× (from 14.8% to 35.6%) and added pre-trade order netting plus a 72-hour evaluation window (up to 48 models) inside the Strategy Pool.",
        ru: "Живой фонд выведен из прежней схемы, державшей ~44,5% капитала в непрошедшем отбор пуле: выполнен переход на V4 Graduated, а затем запущен боевой V5 Graduated (40% в доходном резерве, 5% в ликвидном буфере, 55% в проверенных лидерах и 0% в непроверенных пулах). Поднятие минимальной оценки колебаний (с 2% до 8%) увеличило долю трёх лучших стратегий в 2,4× (с 14,8% до 35,6%), а внутри пула добавлен взаимозачёт встречных сделок и честное 72-часовое окно отбора (до 48 моделей).",
      },
      {
        category: "safety",
        en: "Activated the Fee-Leak Guard (requiring 14-day fee payback and a 24-hour cooldown on costly non-protective regime shifts while never blocking emergency exits), cutting test-replay turnover by 50% ($74\u202F980 → $37\u202F490) and rebalance cost by 58% ($10.65 → $4.47). Instant between-cycle stop-loss checks now fire immediately for unified strategies, extra overlay positions count strictly toward per-coin caps (and stay at 0% in V5), a market-volatility guard halves active risk into cash reserve during calm-implied-vol regimes (tracked 1-to-1 in a shadow V5 lab), and staking loops enforce a 7.5% borrow ceiling.",
        ru: "Включён контур «Анти-слив комиссий» (порог окупаемости перекладки до 14 дней и суточная пауза для не-защитных смен режима без задержки экстренных выходов): на контрольном прогоне оборот упал вдвое ($74\u202F980 → $37\u202F490), а расходы — на 58% ($10,65 → $4,47). Мгновенные стопы на 12% теперь срабатывают между часовыми циклами, дополнительные слои учитываются в лимите на монету (в боевом V5 лимит 0%), фильтр рыночной волатильности вдвое снижает риск в спокойные фазы (с отдельной теневой лабораторией V5), а циклы доходности ограничены ставкой заимствования ≤7,5%.",
      },
      {
        category: "safety",
        en: "Launched an autonomous daily institutional feed from Unusual Whales with a tamper-proof historical archive and deployed proactive earnings blackout shields (-2 to +1 days around reports) across all three live US-equity strategies—automatically flattening open trades before earnings (where historical price swings are 1.84× wider and -10%+ drops occur 4.06× more often across 471 earnings days), blocking costly short trades above 15% borrow fee, and adding options-positioning signals for 10 crypto-linked stocks and 5 major ETFs (including IBIT, FBTC, ETHA, SPY, QQQ).",
        ru: "Запущен автономный ежедневный сбор данных Unusual Whales с неизменяемым архивом и проактивной защитой от квартальных отчётов (окно от -2 до +1 дня) сразу во всех трёх стратегиях на акциях США: открытые позиции автоматически закрываются до публикации отчёта (где разброс цен выше в 1,84×, а провалы глубже -10% случаются в 4,06× чаще на выборке 471 дня), дорогие шорты со ставкой выше 15% блокируются, а в аналитику добавлены индикаторы крупного опционного позиционирования по 10 акциям и 5 крупным ETF (IBIT, FBTC, ETHA, SPY, QQQ).",
      },
      {
        category: "yield",
        en: "Fixed three AI Council decision blind spots so advisors now see the true ~17% blended Yield Stack return (instead of 0%), receive accurate market-volatility gaps (-33.3%) and genuine cross-strategy correlations, and evaluate long-horizon reserve additions on a fair 30-day payback rule (keeping the strict 7-day bar for short-term trades). Migrated AI Council to a zero-cost direct provider connection with automatic self-repair and healthy backup failover, and launched three 0%-risk forward trackers in Strategy Pipeline (covering Coinbase, Kraken, Upbit, Bitfinex, Hyperliquid, and an options-flow candidate with +36.85% offline return and 0.96 risk-adjusted score) under a strict 6-class research protocol.",
        ru: "Устранены три слепые зоны Совета ИИ: советники теперь видят реальную доходность резерва (~17% вместо 0%), актуальный сдвиг волатильности (-33,3%) и неискажённую матрицу связей между стратегиями, а входы в долгосрочный резерв оцениваются по 30-дневной окупаемости (при сохранении жёсткого 7-дневного фильтра для коротких сделок). Подключение ИИ переведено на бесплатный прямой канал с самоисправлением ошибок и резервным переключением, а в конвейере стратегий без риска для капитала (0%) запущены три живых трекера по четырём мировым биржам и опционным потокам (офлайн-результат кандидата +36,85% при устойчивости 0,96) по новому строгому протоколу отбора.",
      },
      {
        category: "ui",
        en: "Cut main dashboard summary payload size by 702 KB (33% lighter) without changing any visible portfolio charts, added clear API-error badges in AI Arena, fixed false stale warnings on paused strategies, surfaced a live protection and ETF-positioning strip in Strategy Pipeline with continuous archive revision auditing (<0.5% alert rule) and exchange rate-limit backoff, and grew automated verification to 5\u202F209 checks.",
        ru: "Главная сводка кабинета стала легче на 702 КБ (-33%) без потери графиков, на AI Арене появились понятные индикаторы сбоев внешних провайдеров, отключённая метамодель больше не помечается ложно устаревшей, на экране конвейера заработала лента защитных фильтров и индикаторов ETF с непрерывным аудитом архива (порог тревоги 0,5%) и защитой от ограничений биржи Bitfinex, а число автопроверок выросло до 5\u202F209.",
      },
    ],
    impacts: [
      { label: { en: "Rebalance cost", ru: "Цена перекладки" }, value: "$10.65 → $4.47 (-58%)", tone: "ok" },
      { label: { en: "Top-XS budget", ru: "Доля лидеров V5" }, value: "14.8% → 35.6% (2.4×)", tone: "ok" },
      { label: { en: "Unproven pool cap", ru: "Риск нового пула" }, value: "44.5% → 0%", tone: "info" },
      { label: { en: "Dashboard weight", ru: "Вес главной сводки" }, value: "-702 KB (-33%)", tone: "violet" },
      { label: { en: "Automated checks", ru: "Автопроверки" }, value: "5\u202F150 → 5\u202F209", tone: "warn" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: {
          en: "Lower trading costs, 2.4× capital in proven leaders & leaner dashboard",
          ru: "Ниже расходы на сделки, в 2,4× больше капитала в лидерах и быстрее загрузка",
        },
        subtitle: {
          en: "Measured improvements from live V5 Graduated sizing, 14-day fee-payback controls, shadow-pool removal, and overview trimming.",
          ru: "Подтверждённые изменения после запуска боевого V5 Graduated, 14-дневного фильтра комиссий, вывода лишнего пула и облегчения сводки.",
        },
        rows: [
          {
            label: { en: "Capital allocated to top proven strategies", ru: "Доля капитала в лучших проверенных стратегиях" },
            beforeLabel: "14.8%",
            afterLabel: "35.6%",
            beforePct: 42,
            afterPct: 100,
            deltaLabel: { en: "2.4× active share", ru: "в 2,4× больше" },
            tone: "ok",
          },
          {
            label: { en: "Cost per portfolio rebalance cycle", ru: "Стоимость одной перекладки портфеля" },
            beforeLabel: "$10.65",
            afterLabel: "$4.47",
            beforePct: 100,
            afterPct: 42,
            deltaLabel: { en: "-58% cost", ru: "-58% расходов" },
            tone: "ok",
          },
          {
            label: { en: "Live & overlay share in unproven pool", ru: "Доля живого фонда в непроверенном пуле" },
            beforeLabel: "44.5%",
            afterLabel: "0%",
            beforePct: 100,
            afterPct: 4,
            deltaLabel: { en: "0% unproven risk", ru: "0% лишнего риска" },
            tone: "info",
          },
          {
            label: { en: "Main dashboard summary payload weight", ru: "Объём данных главной сводки кабинета" },
            beforeLabel: "100%",
            afterLabel: "67%",
            beforePct: 100,
            afterPct: 67,
            deltaLabel: { en: "-702 KB (-33%)", ru: "-702 КБ (-33%)" },
            tone: "violet",
          },
          {
            label: { en: "Automated verification coverage", ru: "Автоматические проверки надёжности" },
            beforeLabel: "5\u202F150",
            afterLabel: "5\u202F209",
            beforePct: 99,
            afterPct: 100,
            deltaLabel: { en: "+59 checks", ru: "+59 проверок" },
            tone: "warn",
          },
        ],
      },
      {
        kind: "flow",
        title: {
          en: "How the upgraded V5 fund protects capital and filters every trade",
          ru: "Как обновлённый боевой фонд V5 защищает капитал и отбирает каждую сделку",
        },
        subtitle: {
          en: "Four continuous layers screen earnings risk, stop fee churn, empower zero-cost AI reviews, and direct capital into proven strategies.",
          ru: "Четыре рубежа отсекают риск отчётности акций, гасят лишние комиссии, помогают Совету ИИ и направляют капитал в проверенные стратегии.",
        },
        steps: [
          {
            label: { en: "Earnings & market shield", ru: "Щит от отчётов и просадок" },
            value: { en: "4.06× tail guard", ru: "Защита от -10%" },
            detail: { en: "Exits US stocks before earnings (-2d to +1d) & halves risk in calm markets", ru: "Закрывает акции за 2 дня до отчёта и снижает риск при затишье" },
            tone: "warn",
          },
          {
            label: { en: "Fee-leak & instant stops", ru: "Фильтр комиссий и стопы" },
            value: { en: "≤14d payback · -58%", ru: "≤14д окупаемость" },
            detail: { en: "Halves turnover, nets core trades & enforces instant 12% stop-losses", ru: "Режет оборот вдвое, взаимозачитывает сделки и держит 12% стопы" },
            tone: "info",
          },
          {
            label: { en: "Zero-cost AI & OOS lab", ru: "Совет ИИ и тесты без риска" },
            value: { en: "17% yield · 30d view", ru: "Резерв 17% · 30д" },
            detail: { en: "Sees real reserve yield, recovers on errors & tracks 3 ideas at 0% capital", ru: "Видит реальную ставку, обходит сбои и ведёт 3 трекера на 0% капитала" },
            tone: "violet",
          },
          {
            label: { en: "V5 Graduated live fund", ru: "Боевой фонд V5" },
            value: { en: "40% core · 55% top XS", ru: "40% ядро · 55% лидеры" },
            detail: { en: "0% unproven pools, 2.4× capital in winners & 33% lighter overview", ru: "0% в сырых пулах, в 2,4× больше в лидерах и на 33% быстрее сводка" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "16 updates by business focus", ru: "16 обновлений по направлениям" },
        totalLabel: { en: "16 PRs merged", ru: "16 PR влито" },
        diffSummary: { en: "115 files updated", ru: "115 файлов обновлено" },
        segments: [
          {
            category: "yield",
            count: 10,
            detail: {
              en: "V5 Graduated launch, 58% lower rebalance cost, instant stops, earnings exit shields, AI math & 0%-risk trackers",
              ru: "Запуск V5, -58% цены перекладки, мгновенные стопы, защита от отчётов, расчёты ИИ и трекеры на 0% капитала",
            },
          },
          {
            category: "architecture",
            count: 3,
            detail: {
              en: "33% lighter main dashboard, exchange rate-limit backoff, zero-cost AI connection & research protocol",
              ru: "На 33% легче сводка, защита от лимитов биржи, бесплатный канал ИИ и строгий протокол исследований",
            },
          },
          {
            category: "ui",
            count: 2,
            detail: {
              en: "5 major ETF positioning tags, live protection strip & continuous archive revision audit",
              ru: "Индикаторы 5 крупных ETF, лента защитных фильтров и постоянный аудит чистоты архива данных",
            },
          },
          {
            category: "safety",
            count: 1,
            detail: {
              en: "Hard safety gates blocking costly non-protective shifts and risky staking borrow loops",
              ru: "Жёсткие барьеры против дорогих не-защитных переключений и рисковых циклов доходности",
            },
          },
        ],
      },
    ],
    prs: [
      { number: 418, title: "feat(hip3-rv,hip3-mm): extend proactive UW earnings blackout [-2d, +1d] to RV & TradFi MM", date: "2026-12-21" },
      { number: 417, title: "fix(ai-arena,api,forward-paper): 30d-фильтр Yield Stack в совете ИИ, -702 KB из /overview и backoff для Bitfinex", date: "2026-12-21" },
      { number: 415, title: "feat(uw-feed,doctor): add ETF GEX (IBIT/FBTC/ETHA/SPY/QQQ) & vintage integrity check", date: "2026-12-21" },
      { number: 414, title: "fix(ai-arena): вернуть DVOL-VRP в эпизоды, починить матрицу корреляций и добавить 30d payback для Yield Stack", date: "2026-12-21" },
      { number: 413, title: "feat(uw-feed,ui): continuous vintage revision audit, uw_feed_summary API & Live Desk strip", date: "2026-12-21" },
      { number: 411, title: "fix(autopilot): живые стопы XS под meta-combiner и оверлей внутри лимита на монету", date: "2026-12-21" },
      { number: 410, title: "feat(uw-feed): standalone UW daily feed, immutable vintage, HIP-3 guards & GEX forward paper", date: "2026-12-21" },
      { number: 409, title: "fix(autopilot,ai-arena): исправить 5 прод-ошибок V5 vol_floor, AI Council и stale metamodel", date: "2026-12-21" },
      { number: 408, title: "feat(ai-arena): заменить устаревший gemini-cli на Antigravity CLI (agy)", date: "2026-12-21" },
      { number: 406, title: "feat(ai-arena): fix Yield Stack APR, add Gemini CLI OAuth client, and upgrade AI Council", date: "2026-12-21" },
      { number: 405, title: "feat(autopilot): V5 Graduated + XS core pre-rounding netting + DVOL-VRP shadow lab", date: "2026-12-21" },
      { number: 404, title: "feat(autopilot): включить 14d payback и regime_shift_guard в боевом V4 Graduated", date: "2026-12-21" },
      { number: 403, title: "feat(forward-paper): изолированный 48h OOS-трекер C3 в воркере и /strategies/pipeline", date: "2026-12-21" },
      { number: 402, title: "fix: перевод живого фонда на V4 Graduated, запрет overlay на shadow PAP и фикс прунера (72ч / 48 мод.)", date: "2026-12-21" },
      { number: 401, title: "feat(risk): защитные гейты для regime_shift и LST-цикла kHYPE/stHYPE", date: "2026-12-21" },
      { number: 400, title: "feat(skills): протокол поиска альфы и бэклог доработки кандидатов", date: "2026-12-21" },
    ],
  },
  {
    id: "daily-2026-12-20",
    era: "ai-arena-v3",
    date: "2026-12-20",
    versionTag: "2026-12-20 · 4 PRs",
    categories: ["yield", "safety", "ui", "architecture"],
    title: {
      en: "9 isolated V3 portfolio trials, 40-leader Strategy Pool, stricter trade filter & fair AI Arena",
      ru: "9 тестовых портфелей V3, пул из 40 лидеров, строгий фильтр сделок и честная AI Арена",
    },
    summary: {
      en: "Expanded the active Strategy Pool allocation limit from 25 to 40 top models (out of 67), lifting 30-day after-fee returns from +5.80% to +6.51% while cutting maximum drawdown nearly in half (1.93% → 1.12%). Cross-exchange trades now require clearing full two-sided costs and Yield Stack returns, Yield Stack quote protection prevents false pauses, AI Arena rankings compare active models strictly on shared days, and 9 isolated V3 test portfolios (including six $250\u202Fk Funding and Reserve variants) began a 30-day comparison without risking main fund capital.",
      ru: "Лимит работающих моделей в пуле стратегий расширен с 25 до 40 лидеров (из 67 проверенных), что в 30-дневном тесте после комиссий повысило чистую доходность с +5,80% до +6,51% и почти вдвое снизило максимальную просадку (1,93% → 1,12%). Межбиржевые сделки теперь открываются только при окупаемости обеих комиссий сверх дохода резерва, защита котировок резерва убирает ложные паузы, рейтинг AI Арены учитывает только реальные решения на общих днях, а 9 изолированных тестовых портфелей V3 (включая шесть портфелей по $250\u202Fk для проверки долей ставок и резерва) начали 30-дневное сравнение без риска для основного фонда.",
    },
    highlights: [
      {
        category: "yield",
        en: "Expanded the Strategy Pool selection cap from 25 to 40 models (from 67 active strategies) with confirmed-history weighting and diversification checks: in a 30-day test across 26 assets after fees, net return rose from +5.80% to +6.51% (+14.14% → +18.58% at standardized exposure) while maximum drawdown dropped from 1.93% to 1.12%.",
        ru: "Лимит отбора в пул стратегий увеличен с 25 до 40 моделей (из 67 активных) с учётом подтверждённых часов и проверки разнообразия: в 30-дневном тесте по 26 активам после всех комиссий чистая доходность выросла с +5,80% до +6,51% (при нормированной нагрузке с +14,14% до +18,58%), а просадка сократилась с 1,93% до 1,12%.",
      },
      {
        category: "yield",
        en: "Launched 9 isolated paper portfolios sharing identical live market snapshots for 30+ day evaluation without altering core fund rules: 6 Funding & Reserve studies ($250\u202Fk each testing 2.5%–7% Funding allocations and a 12% cash reserve) plus 3 V3 Cost Lab portfolios separating protective transfers, regime shifts, and routine drift—and removed a double-counted overlay fee in stress tests.",
        ru: "Запущены 9 изолированных тестовых портфелей на единых рыночных снимках для проверки на горизонте 30+ дней без риска для основного фонда: 6 портфелей по $250\u202Fk для сравнения долей Funding (2,5%–7%) и 12% резерва, а также 3 варианта лаборатории расходов V3 с разделением затрат на защитные переводы, смену режима и плановую подстройку — плюс убран двойной учёт комиссии в стресс-тестах.",
      },
      {
        category: "safety",
        en: "Cross-exchange trades now enforce a strict profitability hurdle before opening or rotating—projected gain after both exchange fees and price slippage must beat Yield Stack returns on the locked margin (already rejecting a low-margin entry at 7.22% vs. the 11.16% hurdle). Separately, tests of slower 12-hour rebalancing and 6 public market-flow ideas failed validation, protecting capital from unproven trades.",
        ru: "Межбиржевые сделки теперь проходят строгий порог окупаемости перед открытием и заменой: чистая выгода после комиссий обеих бирж и сдвига цены должна превышать доходность резерва на занятый залог (новый фильтр уже отсёк слабый вход с прогнозом 7,22% при требовании 11,16%). Также отсеяны переход на 12-часовой цикл и 6 новых рыночных гипотез, не доказавших прибыль после комиссий.",
      },
      {
        category: "safety",
        en: "Yield Stack quote protection now keeps the 6 most recent verified rate snapshots and selects the latest valid quote at cycle start—preventing false pauses while preserving the 300-second freshness rule, 0.5% deviation stop, and full pause-reason logging—while V4/V5 allocations enforce a 2% minimum volatility floor for steadier sizing.",
        ru: "Защита доходного резерва теперь сохраняет 6 последних подтверждённых оценок курса и берёт актуальную на момент расчёта — это убирает ложные остановки начислений при сохранении 300-секундного окна свежести, порога отклонения 0,5% и полной записи причин паузы; для портфелей V4/V5 добавлен нижний порог колебаний 2% для более ровных долей.",
      },
      {
        category: "ui",
        en: "AI Arena leaderboard and champion selection now require real model decisions compared across shared trading days—preventing models that missed losing days or stalled on external service outages from taking first place—while portfolio comparisons and pipeline screens clearly present net-of-fees fund capital and separate active, signaling, and allocated models.",
        ru: "На AI Арене лидером и чемпионом теперь могут стать только модели с реальными решениями, оценённые на общих для всех днях, чтобы пропуск убыточных дней или сбой внешнего сервиса не давали незаслуженного лидерства; в отчётах по портфелям выделен чистый капитал после комиссий, а на экране конвейера разделены активные модели, сигналы и участники пула.",
      },
    ],
    impacts: [
      { label: { en: "Pool model cap", ru: "Лимит моделей пула" }, value: "25 → 40", tone: "info" },
      { label: { en: "30d net return", ru: "Чистая доходность 30д" }, value: "+5.80% → +6.51%", tone: "ok" },
      { label: { en: "30d max drawdown", ru: "Макс. просадка 30д" }, value: "1.93% → 1.12%", tone: "ok" },
      { label: { en: "V3 isolated trials", ru: "Тест-портфели V3" }, value: { en: "9 ($250\u202Fk ea.)", ru: "9 (по $250\u202Fk)" }, tone: "violet" },
      { label: { en: "Automated checks", ru: "Автопроверки" }, value: "5\u202F098 → 5\u202F150", tone: "warn" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: {
          en: "Higher 30-day net return, nearly halved drawdown & expanded V3 testing",
          ru: "Выше чистая доходность за 30 дней, вдвое ниже просадка и масштабный тест V3",
        },
        subtitle: {
          en: "Measured 30-day Strategy Pool results after lifting the selection cap from 25 to 40, plus 9 isolated V3 trials and expanded verification.",
          ru: "Подтверждённые итоги пула стратегий за 30 дней после роста лимита отбора с 25 до 40, плюс 9 изолированных портфелей V3 и рост автопроверок.",
        },
        rows: [
          {
            label: { en: "Active Strategy Pool allocation cap", ru: "Лимит отобранных моделей в пуле" },
            beforeLabel: "25",
            afterLabel: "40",
            beforePct: 63,
            afterPct: 100,
            deltaLabel: { en: "+60% breadth", ru: "+60% ширины" },
            tone: "info",
          },
          {
            label: { en: "30-day pool return after fees", ru: "Чистая доходность пула за 30 дней" },
            beforeLabel: "+5.80%",
            afterLabel: "+6.51%",
            beforePct: 89,
            afterPct: 100,
            deltaLabel: { en: "+0.71 pts net", ru: "+0,71 п.п. чистыми" },
            tone: "ok",
          },
          {
            label: { en: "30-day maximum drawdown (risk)", ru: "Максимальная просадка за 30 дней" },
            beforeLabel: "1.93%",
            afterLabel: "1.12%",
            beforePct: 100,
            afterPct: 58,
            deltaLabel: { en: "-42% drawdown", ru: "-42% просадки" },
            tone: "ok",
          },
          {
            label: { en: "V3 portfolio configurations compared live", ru: "Вариантов V3 в параллельной проверке" },
            beforeLabel: "1",
            afterLabel: "10",
            beforePct: 10,
            afterPct: 100,
            deltaLabel: { en: "+9 isolated trials", ru: "+9 тест-портфелей" },
            tone: "violet",
          },
          {
            label: { en: "Automated verification coverage", ru: "Автоматические проверки надёжности" },
            beforeLabel: "5\u202F098",
            afterLabel: "5\u202F150",
            beforePct: 99,
            afterPct: 100,
            deltaLabel: { en: "+52 checks", ru: "+52 проверки" },
            tone: "warn",
          },
        ],
      },
      {
        kind: "flow",
        title: {
          en: "How new safeguards filter trades and evaluate V3 improvements safely",
          ru: "Как новые защитные фильтры отсекают слабые сделки и проверяют улучшения V3",
        },
        subtitle: {
          en: "Four checks guard income continuity, verify every cross-exchange trade against reserve yield, keep AI rankings fair, and run 9 parallel V3 trials.",
          ru: "Четыре рубежа защищают начисления резерва, проверяют выгоду сделок сверх резерва, обеспечивают честный рейтинг ИИ и тестируют 9 вариантов V3.",
        },
        steps: [
          {
            label: { en: "Reserve quote guard", ru: "Защита курса резерва" },
            value: { en: "6 snapshots · net", ru: "6 снимков · чисто" },
            detail: { en: "Avoids false pauses & reports true capital after fees", ru: "Убирает ложные паузы и считает итог после комиссий" },
            tone: "info",
          },
          {
            label: { en: "Trade cost hurdle", ru: "Порог окупаемости" },
            value: { en: "Beat reserve yield", ru: "Выше резерва" },
            detail: { en: "Requires net profit above fees & margin yield (skipped 7.2% vs 11.2%)", ru: "Отсекает слабые входы (пропустил 7,2% при пороге 11,2%)" },
            tone: "warn",
          },
          {
            label: { en: "Fair AI & idea vetting", ru: "Честный отбор идей" },
            value: { en: "Shared days · 40 cap", ru: "Общие дни · 40 мод." },
            detail: { en: "Ranks active AIs fairly & rejects unproven market flows", ru: "Сравнивает ИИ по общим дням и отсекает слабые гипотезы" },
            tone: "violet",
          },
          {
            label: { en: "9 V3 trial portfolios", ru: "9 тест-портфелей V3" },
            value: { en: "30+ day proof", ru: "Проверка 30+ дней" },
            detail: { en: "Tests 3 cost setups & 6 funding/reserve mixes risk-free", ru: "Сверяет 3 схемы затрат и 6 долей резерва без риска" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "4 updates by business focus", ru: "4 обновления по направлениям" },
        diffSummary: { en: "75 files updated", ru: "75 файлов обновлено" },
        segments: [
          {
            category: "yield",
            count: 2,
            detail: {
              en: "9 isolated V3 test portfolios (Funding, Reserve & Cost Lab) plus 40-leader Strategy Pool expansion",
              ru: "9 изолированных тест-портфелей V3 (ставки, резерв и расходы) и расширение пула до 40 лидеров",
            },
          },
          {
            category: "safety",
            count: 1,
            detail: {
              en: "Cross-exchange margin-yield hurdle, Yield Stack quote guard & rejection of unproven ideas",
              ru: "Порог окупаемости межбиржевых сделок, защита курса резерва и отсев слабых гипотез",
            },
          },
          {
            category: "ui",
            count: 1,
            detail: {
              en: "Fair AI Arena leader rules, net-of-fees fund capital & clear pipeline model counts",
              ru: "Честный рейтинг AI Арены, чистый капитал после комиссий и раздельный учёт моделей в конвейере",
            },
          },
        ],
      },
    ],
    prs: [
      { number: 397, title: "Сравнить шесть вариантов весов Funding на отдельных бумажных портфелях V3", date: "2026-12-20" },
      { number: 396, title: "fix(ai-arena): HTTP-код ошибок провайдера и честный лидер Арены", date: "2026-12-20" },
      { number: 395, title: "Сократить издержки CEX × DEX и запустить сравнение V3 и исследование шести альф", date: "2026-12-20" },
      { number: 394, title: "Исправить начисления Yield Stack, веса V4/V5 и отбор моделей PAP", date: "2026-12-20" },
    ],
  },
  {
    id: "daily-2026-12-19",
    era: "ai-arena-v3",
    date: "2026-12-19",
    versionTag: "2026-12-19 · 16 PRs",
    categories: ["yield", "safety", "ui", "architecture"],
    title: {
      en: "Shadow V5 (30% target), 67 clean pool strategies, Yield Stack protection & /wiki guide",
      ru: "Теневой портфель V5 (цель 30%), 67 чистых стратегий в пуле, защита резерва и гид /wiki",
    },
    summary: {
      en: "The Strategy Pool was streamlined from 95 overlapping models down to a 29-model core and rebuilt across two orthogonal expansion waves into 67 independent strategies—lifting 90-day tested return from 33.12% to 45.11% annualized while cutting overlapping pairs from 86 to 8 and daily turnover from 7.82% to 6.48%. Two next-generation shadow portfolios (V4 and V5 targeting 30% annualized return inside existing risk ceilings) and a 20th strategy line entered evaluation, Autopilot stopped costly $100\u202Fk Yield Stack churn (~$453 saved per cycle), and leadership gained the interactive /wiki \"How It Works\" guide plus a sortable table for all 210 models.",
      ru: "Пул стратегий очистили от 66 дублирующихся моделей до ядра из 29 и двумя волнами расширили до 67 независимых стратегий—подняв расчётную доходность за 90 дней с 33,12% до 45,11% годовых при снижении пересечений с 86 до 8 и суточного оборота с 7,82% до 6,48%. В тестирование вышли теневые портфели V4 и V5 (цель 30% годовых внутри действующих лимитов) и 20-я линия дохода, Автопилот прекратил ложные перекладки резерва на $100\u202Fk (экономия ~$453 за серию), а в кабинете появились интерактивный гид «Как всё работает» (/wiki) и таблица отбора по 210 моделям.",
    },
    highlights: [
      {
        category: "yield",
        en: "Strategy Pool quality surged without adding market exposure: retiring 66 redundant models and adding 38 genuinely independent strategies across two selection waves grew the active pool to 67 models (out of 210 tested), raising 90-day annualized return from 33.12% to 45.11%, lifting risk-adjusted score from 15.97 to 19.17, holding maximum drawdown at -0.23%, and keeping only the top 25 leaders in live allocation.",
        ru: "Качество пула стратегий выросло без увеличения рыночного риска: вывод 66 дублирующих моделей и добавление 38 независимых стратегий за две волны довели активный пул до 67 моделей (из 210 в реестре), подняв доходность за 90 дней с 33,12% до 45,11% годовых и отдачу на риск с 15,97 до 19,17 при просадке не глубже -0,23% и отборе до 25 лучших лидеров в работу.",
      },
      {
        category: "yield",
        en: "Launched Shadow V4 and Shadow V5 (targeting 30% annualized return strictly inside existing hard risk ceilings) alongside a 20th active strategy line tracking protocol liquidity flows and liquidation magnets, while unlocking 2.5× fixed-rate yield loops (with a 30.2% safety buffer), collateral yield on Strategy Pool margin (0% → 3.85%), and V2 profit-taking and weekend protections across four market-neutral strategies.",
        ru: "Запущены теневые портфели V4 и V5 (цель 30% годовых строго внутри жёстких лимитов безопасности) и 20-я стратегия на потоках ликвидности и зонах ликвидаций; также открыты 2,5× циклы фиксированной доходности (с запасом прочности 30,2%), доходность на залог пула стратегий (0% → 3,85%) и обновлённые правила фиксации прибыли и защиты перед выходными сразу для четырёх нейтральных стратегий.",
      },
      {
        category: "safety",
        en: "Eliminated three sources of avoidable losses: Autopilot now keeps existing Yield Stack funds invested during brief oracle checks instead of triggering ~$453 in pointless $100\u202Fk round-trips (adding a 24-hour anti-ping-pong lock and 28-day fee payback rule), Crowding Fade enforces balanced 5×5 baskets with a -12% crash filter after a -$902 micro-cap drop, and lagging equity positions now release capital after 12 hours instead of staying stuck.",
        ru: "Устранены три источника лишних потерь: Автопилот больше не распродаёт доходный резерв на $100\u202Fk при кратком сбое проверки курса (экономия ~$453, защита от разворотов 24 часа и порог окупаемости комиссий до 28 дней), стратегия против перегрева толпы требует равные корзины 5×5 с фильтром обвалов -12% после урока на -$902, а слабые сделки ниже доходности резерва закрываются через 12 часов вместо бесконечного удержания.",
      },
      {
        category: "ui",
        en: "Added the interactive bilingual \"How It Works\" section (/wiki) featuring a 4-layer live decision map, Portfolio V3 capital breakdown, and a 5-scenario risk simulator, and replaced long strategy cards with a sortable, filterable table for browsing all 210 models with plain-language tooltips.",
        ru: "В меню появился интерактивный раздел «Как всё работает» (/wiki) с живой картой принятия решений, структурой капитала V3 и симулятором пяти защитных сценариев, а длинная лента карточек стратегий заменена быстрой таблицей с фильтрами, сортировкой и подсказками по всем 210 моделям.",
      },
      {
        category: "architecture",
        en: "Added a dedicated V3 AI challenger (up to ±10% bounded tilt around Portfolio V3 weights under identical risk caps) while isolating V2 and V3 challenger snapshots so benchmark comparisons stay strictly 1-to-1, and expanded automated verification to 5\u202F098 checks.",
        ru: "Запущен отдельный ИИ-претендент под профиль V3 (отклонение до ±10% от базовых долей V3 при идентичных лимитах риска) с полной изоляцией данных от моделей V2 для честного сравнения 1-в-1, а число автопроверок выросло до 5\u202F098.",
      },
    ],
    impacts: [
      { label: { en: "Pool return (90d)", ru: "Доходность пула (90д)" }, value: "33.1% → 45.1%", tone: "ok" },
      { label: { en: "Risk-adj. score", ru: "Отдача на риск" }, value: "15.97 → 19.17", tone: "ok" },
      { label: { en: "Active strategies", ru: "Стратегий в работе" }, value: "19 → 20", tone: "violet" },
      { label: { en: "Overlapping pairs", ru: "Схожих пар моделей" }, value: "86 → 8", tone: "info" },
      { label: { en: "Automated checks", ru: "Автопроверки" }, value: "5\u202F053 → 5\u202F098", tone: "warn" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: {
          en: "Cleaner Strategy Pool, higher net return & fewer redundant trades",
          ru: "Чище пул стратегий, выше чистая доходность и меньше лишнего оборота",
        },
        subtitle: {
          en: "Measured 90-day pool transformation from 95 overlapping models to 67 independent strategies and expanded verification on Dec 19.",
          ru: "Подтверждённые изменения пула за 90 дней после очистки от 66 дублей и двух волн отбора до 67 независимых стратегий, плюс рост автопроверок 19 декабря.",
        },
        rows: [
          {
            label: { en: "Strategy Pool annualized return (90d)", ru: "Годовая доходность пула стратегий (90д)" },
            beforeLabel: "33.12%",
            afterLabel: "45.11%",
            beforePct: 73,
            afterPct: 100,
            deltaLabel: { en: "+12.0 pts APR", ru: "+12,0 п.п. APR" },
            tone: "ok",
          },
          {
            label: { en: "Risk-adjusted performance score (90d)", ru: "Отдача на риск в пуле (90д)" },
            beforeLabel: "15.97",
            afterLabel: "19.17",
            beforePct: 83,
            afterPct: 100,
            deltaLabel: { en: "+20% efficiency", ru: "+20% к отдаче" },
            tone: "ok",
          },
          {
            label: { en: "Overlapping correlated model pairs", ru: "Пересекающихся пар моделей" },
            beforeLabel: "86",
            afterLabel: "8",
            beforePct: 100,
            afterPct: 9,
            deltaLabel: { en: "-91% overlap", ru: "-91% дублей" },
            tone: "info",
          },
          {
            label: { en: "Daily portfolio turnover", ru: "Суточный оборот сделок" },
            beforeLabel: "7.82%",
            afterLabel: "6.48%",
            beforePct: 100,
            afterPct: 83,
            deltaLabel: { en: "-17% churn", ru: "-17% оборота" },
            tone: "violet",
          },
          {
            label: { en: "Automated verification coverage", ru: "Автоматические проверки надёжности" },
            beforeLabel: "5\u202F053",
            afterLabel: "5\u202F098",
            beforePct: 99,
            afterPct: 100,
            deltaLabel: { en: "+45 checks", ru: "+45 проверок" },
            tone: "warn",
          },
        ],
      },
      {
        kind: "flow",
        title: {
          en: "How Autopilot now guards the Yield Stack and filters out bad trades",
          ru: "Как Автопилот теперь защищает доходный резерв и отсекает плохие сделки",
        },
        subtitle: {
          en: "Four new safety rules prevent costly panic exits, enforce balanced baskets, and scale shadow portfolios toward 30% APR.",
          ru: "Четыре новых защитных барьера убирают лишние комиссии при сбоях, балансируют корзины и тестируют путь к 30% годовых.",
        },
        steps: [
          {
            label: { en: "Oracle check pause", ru: "Пауза проверки курса" },
            value: { en: "Hold position", ru: "Удержание" },
            detail: { en: "Stops $100\u202Fk panic sales; pauses new buys only", ru: "Без продаж на $100\u202Fk; пауза только на новые входы" },
            tone: "info",
          },
          {
            label: { en: "Anti-churn payback", ru: "Защита от суеты" },
            value: { en: "24h · ≤ 28d", ru: "24ч · ≤ 28д" },
            detail: { en: "Requires net income gain & fast fee payback", ru: "Выход только при росте дохода и окупаемости" },
            tone: "warn",
          },
          {
            label: { en: "Balanced & crash-safe", ru: "Баланс и стоп-фильтры" },
            value: { en: "5×5 · -12% guard", ru: "5×5 · -12% стоп" },
            detail: { en: "$10M liquidity floor & 12h lagging-trade exit", ru: "От $10M ликвидности и выход из слабых за 12ч" },
            tone: "violet",
          },
          {
            label: { en: "Shadow V5 & 20th line", ru: "Shadow V5 и 20-я линия" },
            value: { en: "30% APR goal", ru: "Цель 30% APR" },
            detail: { en: "2.5× loops & 6 clean lines inside risk caps", ru: "Циклы 2,5× и 6 линий строго внутри лимитов" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "16 updates by business focus", ru: "16 обновлений по направлениям" },
        diffSummary: { en: "315 files updated", ru: "315 файлов обновлено" },
        segments: [
          {
            category: "yield",
            count: 10,
            detail: {
              en: "Shadow V4/V5 (30% target), 67 clean pool models (45.1% APR), 2.5× yield loops & 20th line",
              ru: "Теневые V4/V5 (цель 30%), 67 чистых моделей (45,1% годовых), циклы 2,5× и 20-я линия",
            },
          },
          {
            category: "safety",
            count: 3,
            detail: {
              en: "Stopped $100\u202Fk Yield Stack churn, 5×5 crash filter & 12h lagging-trade exit",
              ru: "Стоп лишним продажам $100\u202Fk, фильтр обвалов 5×5 и выход из слабых сделок за 12ч",
            },
          },
          {
            category: "ui",
            count: 2,
            detail: {
              en: "Interactive /wiki 'How It Works' guide with risk simulator & 210-model table",
              ru: "Интерактивный гид /wiki с симулятором риска и таблица на 210 моделей",
            },
          },
          {
            category: "architecture",
            count: 1,
            detail: {
              en: "Isolated V3 AI challenger policy for strict 1-to-1 benchmark comparisons",
              ru: "Изолированный ИИ-претендент V3 для честного сравнения 1-в-1 с Автопилотом",
            },
          },
        ],
      },
    ],
    prs: [
      { number: 391, title: "feat: Shadow V5 (цель 30% APR) и FX-нормализация cex_dex_basis", date: "2026-12-19" },
      { number: 390, title: "feat: добавить 16 некоррелируемых альф Волны-4 (51 → 67 активных, +5.4% APR)", date: "2026-12-19" },
      { number: 389, title: "feat(pap): волна 3 — 20 глобально ортогональных альф (31 -> 51, APR 39.8%, Sharpe 16.47)", date: "2026-12-19" },
      { number: 388, title: "feat(pap): дедупликация пула 95 -> 29 и 2 новые ортогональные альфы (PCA eigen, weekday/weekend)", date: "2026-12-19" },
      { number: 387, title: "feat(alpha): v2 для options_vrp, hip3_equity_rv, hip3_tradfi_mm и crowding_fade", date: "2026-12-19" },
      { number: 386, title: "feat(v4): живой shadow-портфель v4_ortho_2x и VolTargetSharpePolicy", date: "2026-12-19" },
      { number: 385, title: "feat(yield): PT 2.5x/LIMUSD, разблокировка CEXxDEX, Micro-Alpha и HIP-3", date: "2026-12-19" },
      { number: 384, title: "fix(fund): залоговая доходность PAP, разблокировка Portable Alpha и ALO 6h", date: "2026-12-19" },
      { number: 383, title: "feat(alpha): календарный спред VRP, консенсус CEXxDEX и рукав hlp_flow_liq_paper", date: "2026-12-19" },
      { number: 382, title: "fix(hip3): устранить deadlock выхода ниже Tier-0 (INV-04)", date: "2026-12-19" },
      { number: 381, title: "fix(pap): ортогональный отбор моделей, shrinkage t-stat и shadow_models_unisolated", date: "2026-12-19" },
      { number: 379, title: "fix(crowding-fade): симметричная корзина 5x5, фильтр falling-knife и выход без deadband", date: "2026-12-19" },
      { number: 378, title: "feat(frontend): интерактивный раздел справки /wiki о работе фонда", date: "2026-12-19" },
      { number: 377, title: "feat(ai-council): виртуальный челленджер astra_v3_tilt и изоляция пакетов по политике", date: "2026-12-19" },
      { number: 376, title: "fix(autopilot): остановить ложную ликвидацию yield stack при reserve_guard и минутный шторм urgent", date: "2026-12-19" },
      { number: 375, title: "feat(pipeline): таблица моделей в пуле с фильтрами, сортировкой и тултипами", date: "2026-12-19" },
    ],
  },
  {
    id: "daily-2026-12-18",
    era: "ai-arena-v3",
    date: "2026-12-18",
    versionTag: "2026-12-18 · 34 PRs",
    categories: ["yield", "architecture", "ui", "safety"],
    title: {
      en: "Portfolio V2 live, 95-model strategy pool, 5 new income lines & 3-lab AI Arena",
      ru: "Портфель V2 в работе, 95 стратегий в пуле, 5 новых линий дохода и AI Арена трёх лабораторий",
    },
    summary: {
      en: "The live demo fund moved from V1 to Portfolio V2—putting 25% into the expanded Strategy Alpha Pool while keeping 45% in the Yield Stack and 15% in reserve—and prepared Portfolio V3 with 2× fixed-rate loops (15.2%–18.8% annualized) plus five new market-neutral strategy lines entering 14-day testing (14 → 19 total strategies). The Strategy Pool scaled from 7 to 95 independent models with 74% internal netting and 6-hour rebalancing, while the new AI Arena (/ai-arena) tests three leading AI labs side by side against formula portfolios under strict safety and double-cost filters.",
      ru: "Живой демофонд перешёл с V1 на портфель V2—направив 25% капитала в расширенный пул стратегий при 45% в доходном резерве и 15% в базовом кэше—и подготовил портфель V3 с удвоенными фиксированными циклами (15,2%–18,8% годовых) и пятью новыми нейтральными стратегиями на 14-дневной проверке (всего 14 → 19 стратегий). Пул независимых моделей вырос с 7 до 95 с 74% взаимозачётом сделок и 6-часовым пересмотром, а новая «AI Арена» (/ai-arena) сравнивает решения трёх ИИ-лабораторий с формулами под строгим контролем риска и двойных издержек.",
    },
    highlights: [
      {
        category: "yield",
        en: "The demo fund switched to Portfolio V2 (45% Yield Stack, 25% Strategy Alpha Pool, 15% Tier-0 reserve, 10% cross-exchange arbitrage, 5% fixed-rate locks) after clearing concentration caps and tightening single-coin exposure to ≤ 1.88% of fund capital; Portfolio V3 is also ready for forward evaluation with 5% cash reserve, up to 15% return overlay, and 2× fixed-rate yield loops (15.2%–18.8% annualized with a 36% safety buffer).",
        ru: "Демофонд переведён на портфель V2 (45% доходный резерв, 25% пул стратегий, 15% базовый резерв, 10% межбиржевой арбитраж, 5% фиксированные ставки) при лимите на любую отдельную монету ниже 1,88% капитала; параллельно готов план V3 с долей кэша 5%, надстройкой доходности до 15% и 2× фиксированными циклами под 15,2%–18,8% годовых с 36% запасом прочности.",
      },
      {
        category: "yield",
        en: "Five new market-neutral income lines entered 14-day live quarantine (growing active strategies 14 → 19 and scheduled checks 36 → 42): two-sided Options Volatility, Traditional-Market Liquidity (across all 8 partner venues), Equity & Real-World Asset Relative Value, Cross-Exchange Basis across 9 exchanges, and Crowding Fade—each guarded by hard 5%–6% drawdown stops.",
        ru: "Пять новых рыночно-нейтральных линий дохода вышли на 14-дневное живое испытание (число стратегий выросло с 14 до 19, а регулярных задач контроля — с 36 до 42): двусторонняя волатильность опционов, маркетмейкинг на традиционных активах по 8 площадкам, относительная стоимость акций, межбиржевой базис на 9 биржах и торговля против перегретого толпового позиционирования — каждая с жёстким стопом 5%–6%.",
      },
      {
        category: "yield",
        en: "Lifting a 30-day statistical ceiling to a full year and replacing 19 models tied to illiquid coins allowed the Strategy Alpha Pool to scale from 7 to 95 independent strategies across 37+ liquid coins; slowing rebalancing from 1 hour to 6 hours delivered 74% internal position netting and raised backtested risk-adjusted performance from 6.50 to 9.05 (540d Binance) and from 9.39 to 12.42 (208d Hyperliquid, max drawdown -1.1%).",
        ru: "Снятие 30-дневного потолка накопления статистики до полного года и замена 19 моделей на неликвидных монетах позволили вырастить пул с 7 до 95 независимых стратегий на 37+ ликвидных монетах; переход с часового на 6-часовой пересмотр дал 74% взаимозачёта сделок и поднял отдачу на риск в испытаниях с 6,50 до 9,05 (540 дней Binance) и с 9,39 до 12,42 (208 дней Hyperliquid при просадке не глубже -1,1%).",
      },
      {
        category: "ui",
        en: "Launched the dedicated AI Arena page (/ai-arena) and the 3-lab benchmark suite comparing 12 virtual portfolios: four formula baselines, top single AI models (GPT-6.3, Gemini 4 Neon, Gemini 4 Helium, Claude Opus 5.5), a consensus blend, a 3-stage AI Council (Proposer → Auditor → CIO Judge), and an offline Auto-Champion selector that promotes a winner only after 14+ days of zero limit violations and positive excess return under 2× cost stress—beating the top formula on 30 real fund days (+0.99% vs +0.64%) while keeping live keys completely isolated from the web cabinet.",
        ru: "Запущена отдельная страница «AI Арена» (/ai-arena) и независимый полигон сравнения 12 виртуальных портфелей: четыре формульных эталона, ведущие модели трёх лабораторий (GPT-6.3, Gemini 4 Neon, Gemini 4 Helium, Claude Opus 5.5), медианный консенсус, трёхступенчатый Совет ИИ (Инициатор → Аудитор → Главный судья) и авто-отбор чемпиона. В испытаниях на 30 реальных днях лидеры ИИ обошли лучшую формулу (+0,99% против +0,64% при 0% нарушений лимитов), а авто-чемпион допускается только после 14+ дней чистой работы при двойных издержках, не имея прямого доступа к боевому фонду.",
      },
      {
        category: "safety",
        en: "Yield Stack reporting now mirrors real-world holdings instead of theoretical hourly best rates—locking fixed-rate bond yields at purchase, pricing real 0.05%–0.25% transfer and swap fees, and requiring 14-day payback on any switch—while a new safety-gate shadow audit tracks 24-hour outcomes of blocked trades so leadership can verify with real data whether blacklists and liquidity filters saved money or held back profitable entries.",
        ru: "Учёт доходного резерва теперь отражает реально удерживаемые инструменты вместо теоретических лучших ставок часа: фиксирует доходность облигаций при покупке, учитывает реальные комиссии за переходы и мосты (0,05%–0,25%) и требует окупаемости перекладки за 14 дней. Одновременно запущен теневой аудит защитных фильтров: через 24 часа система проверяет, уберегли ли блокировки и фильтры ликвидности от убытка или задержали выгодные сделки.",
      },
      {
        category: "architecture",
        en: "Activity Log now shows live Testnet market-maker orders, fixed-weight sleeves recover cleanly toward target weights after drawdowns, four carry engines share unified entry rules, two large legacy strategy engines were split into clean modular components verified identical across more than 26\u202F000 simulated scenarios, and automated checks grew from 4\u202F871 to 5\u202F053.",
        ru: "Лента операций теперь видит живые заявки тестового маркетмейкера, стратегии с фиксированной долей корректно возвращаются к целевому весу после просадки, все четыре межбиржевые стратегии переведены на единые правила входа, два крупных модуля разбиты на аккуратные блоки с побайтово идентичным поведением на 26\u202F000+ проверках, а общее число автотестов выросло с 4\u202F871 до 5\u202F053.",
      },
    ],
    impacts: [
      { label: { en: "Alpha pool models", ru: "Моделей в пуле" }, value: "7 → 95", tone: "ok" },
      { label: { en: "Active strategies", ru: "Стратегий в работе" }, value: "14 → 19", tone: "violet" },
      { label: { en: "30d AI vs formula", ru: "ИИ против формул (30д)" }, value: "+0.99% vs +0.64%", tone: "info" },
      { label: { en: "Automated checks", ru: "Автопроверки" }, value: "4\u202F871 → 5\u202F053", tone: "warn" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: {
          en: "Broader strategy lineup, higher risk-adjusted return & AI benchmark lead",
          ru: "Шире линейка стратегий, выше отдача на риск и отрыв ИИ-моделей",
        },
        subtitle: {
          en: "Measured gains across strategy pool scale, active books, 30-day real-data evaluation and verification depth on Dec 18.",
          ru: "Подтверждённые сдвиги по размеру пула моделей, числу стратегий, 30-дневным реальным испытаниям и охвату автопроверок за 18 декабря.",
        },
        rows: [
          {
            label: { en: "Independent models in Strategy Pool", ru: "Независимых моделей в пуле стратегий" },
            beforeLabel: "7",
            afterLabel: "95",
            beforePct: 7,
            afterPct: 100,
            deltaLabel: { en: "+88 models", ru: "+88 моделей" },
            tone: "ok",
          },
          {
            label: { en: "Active fund strategy lines", ru: "Активных стратегий в системе" },
            beforeLabel: "14",
            afterLabel: "19",
            beforePct: 74,
            afterPct: 100,
            deltaLabel: { en: "+5 strategies", ru: "+5 стратегий" },
            tone: "violet",
          },
          {
            label: { en: "Strategy Pool risk-adjusted score (540d / 208d)", ru: "Отдача на риск в пуле (540д / 208д)" },
            beforeLabel: "6.50 / 9.39",
            afterLabel: "9.05 / 12.42",
            beforePct: 72,
            afterPct: 100,
            deltaLabel: { en: "+39% / +32%", ru: "+39% / +32%" },
            tone: "ok",
          },
          {
            label: { en: "30-day real-data net gain (AI vs top formula)", ru: "Чистый плюс за 30 реальных дней (ИИ к формуле)" },
            beforeLabel: "+0.64%",
            afterLabel: "+0.99%",
            beforePct: 65,
            afterPct: 100,
            deltaLabel: { en: "0% violations", ru: "0% нарушений" },
            tone: "info",
          },
          {
            label: { en: "Automated verification coverage", ru: "Автоматические проверки надёжности" },
            beforeLabel: "4\u202F871",
            afterLabel: "5\u202F053",
            beforePct: 96,
            afterPct: 100,
            deltaLabel: { en: "+182 checks", ru: "+182 проверки" },
            tone: "warn",
          },
        ],
      },
      {
        kind: "flow",
        title: {
          en: "How AI Arena tests three AI labs without putting live capital at risk",
          ru: "Как AI Арена проверяет три ИИ-лаборатории без риска для реального капитала",
        },
        subtitle: {
          en: "Every AI decision runs on anonymized market snapshots behind hard risk ceilings and a 14-day double-cost gate.",
          ru: "Каждое решение ИИ принимается по обезличенным рыночным данным за жёсткими лимитами риска и 14-дневным фильтром двойных издержек.",
        },
        steps: [
          {
            label: { en: "Anonymized snapshot", ru: "Обезличенный снимок" },
            value: { en: "0 key leaks", ru: "0 утечек" },
            detail: { en: "Web cabinet & fund keys stay isolated", ru: "Ключи и личные данные изолированы" },
            tone: "info",
          },
          {
            label: { en: "3-Lab AI Council", ru: "Совет трёх лабораторий" },
            value: { en: "GPT · Gemini · Claude", ru: "GPT · Gemini · Claude" },
            detail: { en: "Proposer → Auditor → CIO Judge", ru: "Инициатор → Аудитор → Судья" },
            tone: "violet",
          },
          {
            label: { en: "14-day double-cost gate", ru: "14-дневный фильтр 2×" },
            value: { en: "Drawdown ≤ 0.5%", ru: "Просадка ≤ 0,5%" },
            detail: { en: "Zero limit breaches & 2× fee stress", ru: "Ноль нарушений при двойных комиссиях" },
            tone: "warn",
          },
          {
            label: { en: "Auto-Champion selector", ru: "Авто-отбор чемпиона" },
            value: { en: "7-day cooldown", ru: "Пауза 7 дней" },
            detail: { en: "Instant fallback if leader slips", ru: "Мгновенный откат при сбое лидера" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "34 updates by business focus", ru: "34 обновления по направлениям" },
        diffSummary: { en: "760 files updated", ru: "760 файлов обновлено" },
        segments: [
          {
            category: "yield",
            count: 25,
            detail: {
              en: "Portfolio V2/V3, 95-model pool, 5 new lines, Pendle 2× & AI Arena",
              ru: "Портфели V2/V3, пул из 95 моделей, 5 новых линий, Pendle 2× и AI Арена",
            },
          },
          {
            category: "architecture",
            count: 4,
            detail: {
              en: "3-lab AI routing, benchmark packaging & clean strategy engines",
              ru: "Маршрутизация 3 ИИ-лабораторий, пакет полигона и модульные ядра",
            },
          },
          {
            category: "ui",
            count: 3,
            detail: {
              en: "Dedicated /ai-arena page, daily strategy funnel & status badges",
              ru: "Страница /ai-arena, дневная воронка стратегий и понятные статусы",
            },
          },
          {
            category: "safety",
            count: 2,
            detail: {
              en: "Coin limit tightened to 7.5% & 24h shadow audit of blocked trades",
              ru: "Лимит монеты снижен до 7,5% и теневой аудит заблокированных сделок",
            },
          },
        ],
      },
    ],
    prs: [
      { number: 373, title: "feat(ai-arena): обновление моделей до v2.1 и мета-аллокатор ai_champion", date: "2026-12-18" },
      { number: 372, title: "feat(quant-alloc-bench): v2.1 — 3 лаборатории (GPT-6.3 xhigh, Gemini 4 Neon/Helium, Claude 5.5), stress-издержки 2x и марковский Track B", date: "2026-12-18" },
      { number: 371, title: "feat(ai-arena): отдельная страница /ai-arena с точными названиями моделей, графиком и разбором решений", date: "2026-12-18" },
      { number: 370, title: "feat(quant-alloc-bench): релиз QuantAllocBench v2.0 — Exact LP Oracle, 8 режимов, Track C/R и агентный tool-use", date: "2026-12-18" },
      { number: 369, title: "feat(ai-council): поддержка OpenAI /v1/responses API с многошаговым tool calling для gpt-6*, *-codex и *-pro", date: "2026-12-18" },
      { number: 368, title: "feat(quant-alloc-bench): параллельный прогон моделей с прогрессом и режим --unconstrained", date: "2026-12-18" },
      { number: 367, title: "feat(ai-council): поддержка множества моделей OpenAI и Anthropic, адаптация temperature и фикс схемы 3-Stage Council", date: "2026-12-18" },
      { number: 366, title: "feat(basis,crowding): рукава cex_dex_basis_paper и crowding_fade_paper", date: "2026-12-18" },
      { number: 365, title: "feat(hip3-equity-rv): рыночно-нейтральный рукав HIP-3 equity/RWA RV", date: "2026-12-18" },
      { number: 364, title: "feat(hip3,options-vrp): алиасы тикеров HIP-3, все 8 DEX и Long Gamma в VRP", date: "2026-12-18" },
      { number: 363, title: "feat(kaggle-bench): ноутбук kbench, бандлер датасета и заявка в фонд", date: "2026-12-18" },
      { number: 362, title: "feat(ai-arena): внедрить AI Arena и автономный бенчмарк QuantAllocBench", date: "2026-12-18" },
      { number: 361, title: "feat(yield): unblock live PT Loop 2x, 40% cash clamp, CEXxDEX gates, and Phase 2 overview API", date: "2026-12-18" },
      { number: 360, title: "feat(alpha): add options_vrp_paper and hip3_tradfi_mm_paper sleeves (Phase 2)", date: "2026-12-18" },
      { number: 359, title: "feat(portfolio): Portfolio V3 (fixed_v3), 5% cash floor, 15% Portable Alpha overlay", date: "2026-12-18" },
      { number: 358, title: "feat(yield): upgrade PAP to 2.25x, optimize carry sleeves, add Pendle PT 2x loops", date: "2026-12-18" },
      { number: 357, title: "feat(portfolio): switch live paper fund to Portfolio V2 (fixed_v2)", date: "2026-12-18" },
      { number: 356, title: "fix(risk): устранить дедлок концентрации PAP, вывести из QUARANTINE и снизить лимит монеты до 0.075", date: "2026-12-18" },
      { number: 355, title: "feat(alpha): расширить живой пул до 95 ортогональных альф (Helium Wave-2) и снизить churn ребаланса", date: "2026-12-18" },
      { number: 354, title: "Песочница HL Neutral: исключить стартовый прогрев из разбивки H1/H2 и M1-M3", date: "2026-12-18" },
      { number: 353, title: "feat(alpha): заменить 19 неликвидных моделей и расширить живой пул до 65 ортогональных альф (Helium)", date: "2026-12-18" },
      { number: 352, title: "fix(autopilot): рукава фиксированного профиля не держатся на старом весе запретом роста при просадке", date: "2026-12-18" },
      { number: 351, title: "feat(frontend): таблица дневной статистики конвейера стратегий и корректный UX для registry_pending_tick", date: "2026-12-18" },
      { number: 350, title: "feat(promoted-alphas): расширить конвейер стратегий до 50 независимых некоррелированных альф", date: "2026-12-18" },
      { number: 349, title: "feat(promoted-alphas): добавить 3 ортогональные кураторские альфы второго поколения (COMBO_7)", date: "2026-12-18" },
      { number: 348, title: "Yield Stack: фиксация ставки PT, переоценка и издержки по типу инструмента", date: "2026-12-18" },
      { number: 346, title: "Разнести hl_stat_arb_paper (3327 строк) по пакету apps/stat_arb + генератор split_monolith", date: "2026-12-18" },
      { number: 347, title: "UI конвейера стратегий: бейдж «Закреплена», локализация новых направлений и 540д OOU", date: "2026-12-18" },
      { number: 345, title: "Yield Stack: учёт по удерживаемому набору протоколов и платные перекладки", date: "2026-12-18" },
      { number: 344, title: "Аудит safety-гейтов: shadow-исходы для cooldown/blacklist и порогов ликвидности", date: "2026-12-18" },
      { number: 343, title: "Конвейер стратегий v2: снять дедлок 720ч, приоритет pinned-моделей и 4 кураторские альфы", date: "2026-12-18" },
      { number: 342, title: "Общие гейты входа carry-сливов: alpha/carry/entry_gates.py и CarryEntryProfile", date: "2026-12-18" },
      { number: 340, title: "Разнести hl_hip3_paper (2840 строк) по пакету apps/hip3", date: "2026-12-18" },
      { number: 339, title: "Activity Log видит ордера живого MM; executor-side джобы закреплены за общим адресом", date: "2026-12-18" },
    ],
  },
  {
    id: "daily-2026-12-17",
    era: "alpha-pool-live",
    date: "2026-12-17",
    versionTag: "2026-12-17 · 38 PRs",
    categories: ["yield", "architecture", "ui", "safety"],
    title: {
      en: "Market-neutral V1 fund, unified multi-portfolio engine and 15-second stop checks",
      ru: "Нейтральный фонд V1, единый мультипортфель и защита сделок за 15 секунд",
    },
    summary: {
      en: "The demo fund removed directional trend exposure after a -$508 slide and moved to a steady market-neutral V1 allocation with 45% in the Yield Stack (11.4% annualized) and 15% in reserve, now updating every hour. Ten competing portfolios—including Evidence, Max Sharpe and all seven forward-trial profiles—now run side by side on one unified engine with a 30-day double-cost Promotion Gate and dedicated comparison and detail pages, while live stop-loss checks every 15 seconds and restored Testnet market liquidity strengthen risk control.",
      ru: "Демофонд убрал направленный трендовый риск после просадки на -$508 и перешёл на стабильный нейтральный портфель V1 (45% в доходном резерве под 11,4% годовых и 15% в базовом резерве) с ежечасным пересмотром. Сразу десять портфелей—включая стратегии отбора, максимизации доходности к риску и все семь профилей испытания—теперь работают параллельно на одном движке с 30-дневным фильтром допуска при двойных издержках и новыми страницами сравнения, а проверка стопов каждые 15 секунд и возвращение ликвидности Testnet усилили защиту и исполнение.",
    },
    highlights: [
      {
        category: "yield",
        en: "After a -$508 directional loss in trend hedging pulled the demo fund from +$61 to -$650 versus reserve, leadership moved the fund first to a 2% directional cap and then to Portfolio V1: 45% Yield Stack, 20% CEX×DEX arbitrage, 15% Tier-0 reserve, 7% Funding-VR, 5% Micro-Alpha, 4% Funding-Shock and 4% CLV, with trend and HIP-3 at 0% and hourly updates instead of every 4 hours.",
        ru: "После направленного убытка -$508 в трендовой стратегии (сдвинувшего фонд с +$61 до -$650 к резерву) сначала ввели потолок в 2% на перекос, а затем перевели фонд на нейтральный портфель V1: 45% доходный резерв, 20% межбиржевой арбитраж, 15% базовый резерв, 7% Funding-VR, 5% Micro-Alpha, 4% Funding-Shock и 4% CLV при 0% в тренде и HIP-3 и ежечасном пересмотре вместо 4 часов.",
      },
      {
        category: "yield",
        en: "A unified multi-portfolio engine now runs ten portfolios in parallel from a single hourly snapshot—retiring a redundant 17\u202F100-line parallel simulator—and scores every challenger over 30 full days with 95% confidence, ≤ 0.5% drawdown and double fund costs before any policy change.",
        ru: "Единый мультипортфельный движок теперь параллельно ведёт десять портфелей по общему ежечасному снимку рынка—заменив лишний параллельный симулятор на 17\u202F100 строк—и проверяет каждого претендента 30 полных дней с 95% надёжностью, просадкой не выше 0,5% и двойными издержками фонда перед любым переключением.",
      },
      {
        category: "safety",
        en: "Cross-book protective stop-losses are now checked every 15 seconds between hourly cycles, every portfolio runs its own minute-by-minute risk guard, and fund rules live in one readable policy file protected by unbreakable safety ceilings.",
        ru: "Защитные стоп-лоссы по активным книгам стратегий теперь проверяются каждые 15 секунд между часовыми циклами, у каждого портфеля работает собственный поминутный контроль риска, а правила фонда хранятся в одном наглядном документе под жёсткими потолками безопасности, которые нельзя ослабить.",
      },
      {
        category: "yield",
        en: "Testnet order execution is unblocked after zero orders since Dec 1 by checking real Mainnet liquidity ($50M daily volume, $15M open interest) while keeping all test orders strictly on Testnet; the promoted strategy pool also scores models hourly while trading every 4 hours and rotated +6 new / ↑2 promoted / −6 retired (46 total, 25 active).",
        ru: "Исполнение тестовых ордеров на Testnet разблокировано после простоя с 1 декабря: проверка ликвидности монет ($50M суточного объёма и $15M открытого интереса) теперь опирается на данные реального рынка при строгой отправке ордеров только в Testnet; пул стратегий оценивается ежечасно при сделках раз в 4 часа и обновил состав (+6 новых / ↑2 повышены / −6 выведены из 46 моделей, 25 активны).",
      },
      {
        category: "ui",
        en: "Leadership gained a Portfolio Comparison page separating Fund Portfolios from Strategy Books with 5-second live valuations, dedicated detail pages for every portfolio, a full since-launch fund equity chart on home, cleaner Analytics risk placement, and automated Zero-Noise number formatting across all screens.",
        ru: "В кабинете появились страница сравнения портфелей с разделением на портфели фонда и книги стратегий (живая оценка каждые 5 секунд), персональные карточки каждого портфеля, график капитала за всё время с запуска на главной, перенос детальных блоков риска в «Аналитику» и автоматический контроль чистых цифр на всех экранах.",
      },
      {
        category: "architecture",
        en: "Platform resilience rose sharply: runaway audit logs now rotate automatically (capping logs that previously grew 10.8 MB per day), temporary market-data glitches retry safely without ever duplicating orders, slow background tasks hit clean timeouts, live server health stays non-blocking, an hourly guard confirms production matches the latest release, and test coverage expanded to 4\u202F871 checks.",
        ru: "Надёжность платформы заметно выросла: журналы аудита автоматически архивируются без переполнения диска (ранее один журнал рос на 10,8 МБ в сутки), сбои чтения рынка безопасно повторяются без дублирования ордеров, зависшие фоновые задачи прерываются по таймеру, добавлен ежечасный контроль свежести живого сайта, а покрытие автопроверками выросло до 4\u202F871 теста.",
      },
    ],
    impacts: [
      { label: { en: "V1 trend exposure", ru: "Риск тренда в V1" }, value: { en: "10% → 0%", ru: "10% → 0%" }, tone: "ok" },
      { label: { en: "Stop-loss check", ru: "Проверка стопов" }, value: { en: "60m → 15s", ru: "60 мин → 15 сек" }, tone: "warn" },
      { label: { en: "Live portfolios", ru: "Портфелей в работе" }, value: "1 → 10", tone: "violet" },
      { label: { en: "Automated checks", ru: "Автопроверки" }, value: "4\u202F022 → 4\u202F871", tone: "info" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: {
          en: "Sharper risk limits, faster protection & wider evaluation",
          ru: "Жёстче лимиты риска, быстрее защита и шире отбор портфелей",
        },
        subtitle: {
          en: "Key shifts in market neutrality, reaction speed, live portfolio count and verification coverage on Dec 17.",
          ru: "Главные сдвиги по нейтральности фонда, скорости реакции, числу портфелей и глубине автопроверок за 17 декабря.",
        },
        rows: [
          {
            label: { en: "Directional trend allocation (Crisis-CTA)", ru: "Доля направленного тренда (Crisis-CTA)" },
            beforeLabel: "10%",
            afterLabel: "0%",
            beforePct: 100,
            afterPct: 0,
            deltaLabel: { en: "Neutral book", ru: "Нейтральный фонд" },
            tone: "ok",
          },
          {
            label: { en: "Fund rebalancing & snapshot cadence", ru: "Частота пересмотра и снимков фонда" },
            beforeLabel: { en: "Every 4 hours", ru: "Раз в 4 часа" },
            afterLabel: { en: "Every hour", ru: "Каждый час" },
            beforePct: 25,
            afterPct: 100,
            deltaLabel: { en: "4× faster", ru: "В 4× чаще" },
            tone: "info",
          },
          {
            label: { en: "Cross-book stop-loss reaction", ru: "Проверка защитных стопов между циклами" },
            beforeLabel: { en: "60 min", ru: "60 мин" },
            afterLabel: { en: "15 sec", ru: "15 сек" },
            beforePct: 100,
            afterPct: 5,
            deltaLabel: { en: "240× faster", ru: "В 240× быстрее" },
            tone: "warn",
          },
          {
            label: { en: "Competing portfolios evaluated live", ru: "Портфелей в живом сравнении" },
            beforeLabel: "1",
            afterLabel: "10",
            beforePct: 10,
            afterPct: 100,
            deltaLabel: { en: "+9 portfolios", ru: "+9 портфелей" },
            tone: "violet",
          },
          {
            label: { en: "Automated verification coverage", ru: "Автоматические проверки надёжности" },
            beforeLabel: "4\u202F022",
            afterLabel: "4\u202F871",
            beforePct: 83,
            afterPct: 100,
            deltaLabel: { en: "+849 checks", ru: "+849 проверок" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "flow",
        title: {
          en: "How new portfolio strategies earn capital in the live fund",
          ru: "Как новая портфельная стратегия проходит отбор в живой фонд",
        },
        subtitle: {
          en: "Ten portfolios share identical hourly prices and pass a strict 30-day double-cost gate before policy changes.",
          ru: "Десять портфелей получают единые часовые цены и проходят 30-дневный фильтр при двойных издержках до смены политики.",
        },
        steps: [
          {
            label: { en: "Shared market snapshot", ru: "Общий снимок рынка" },
            value: { en: "Hourly", ru: "Каждый час" },
            detail: { en: "All portfolios see identical prices", ru: "Единые цены для всех портфелей" },
            tone: "info",
          },
          {
            label: { en: "Independent tracking", ru: "Независимый учёт" },
            value: { en: "1 min risk guard", ru: "Контроль риска 1 мин" },
            detail: { en: "Own limits, live marks & ledger", ru: "Свои лимиты и живая оценка" },
            tone: "violet",
          },
          {
            label: { en: "30-day Promotion Gate", ru: "30-дневный фильтр допуска" },
            value: { en: "2× cost stress", ru: "Двойные издержки" },
            detail: { en: "95% confidence, ≤ 0.5% drawdown", ru: "95% надёжность, просадка ≤ 0,5%" },
            tone: "warn",
          },
          {
            label: { en: "Policy review", ru: "Решение о переходе" },
            value: { en: "Owner approval", ru: "Одобрение владельца" },
            detail: { en: "Single rulebook, instant rollback", ru: "Единое правило, откат за секунды" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "38 updates by business focus", ru: "38 обновлений по направлениям" },
        diffSummary: { en: "696 files updated", ru: "696 файлов обновлено" },
        segments: [
          {
            category: "yield",
            count: 20,
            detail: {
              en: "Neutral V1 fund, multi-portfolio engine, live stops & Testnet liquidity",
              ru: "Нейтральный фонд V1, мультипортфель, живые стопы и ликвидность Testnet",
            },
          },
          {
            category: "architecture",
            count: 10,
            detail: {
              en: "Modular platform core, legacy cleanup, retry & timeout safety",
              ru: "Модульное ядро, удаление лишнего контура, защита от сбоев",
            },
          },
          {
            category: "ui",
            count: 6,
            detail: {
              en: "Portfolio comparison & detail pages, full history chart, clean numbers",
              ru: "Сравнение и карточки портфелей, полная история и чистые цифры",
            },
          },
          {
            category: "safety",
            count: 2,
            detail: {
              en: "Per-portfolio minute risk watch & verified analytics safeguards",
              ru: "Поминутный контроль каждого портфеля и эталонные проверки",
            },
          },
        ],
      },
    ],
    prs: [
      { number: 338, title: "Тест ETag/304 не зависит от границы временного окна", date: "2026-12-17" },
      { number: 337, title: "Сверка отчёта о фонде: причина Sharpe-warmup в readiness и proof_hash в promoted-alphas", date: "2026-12-17" },
      { number: 336, title: "Единый разбор env: hl_quant.common.env, реестр общих флагов и храповик прямых чтений", date: "2026-12-17" },
      { number: 335, title: "Общий HTTP-клиент с безопасными ретраями чтения, видимые деградации и храповики", date: "2026-12-17" },
      { number: 334, title: "Разнести hl_cross_dex_paper (3443 строки) по пакету apps/cross_dex", date: "2026-12-17" },
      { number: 333, title: "API: разбить build_api_context, response_model ключевых маршрутов, вложенные контракты, фасад live_desk", date: "2026-12-17" },
      { number: 332, title: "Вынести логику четырёх тяжёлых скриптов в hl_quant.apps + храповик размера scripts/", date: "2026-12-17" },
      { number: 331, title: "Лимит серий на семейство метрик Prometheus", date: "2026-12-17" },
      { number: 330, title: "Ограничить рост JSONL-журналов аудита: flock, ротация и чтение хвоста", date: "2026-12-17" },
      { number: 329, title: "Разбить scheduler.py на пакет hl_quant.scheduling за тонким фасадом", date: "2026-12-17" },
      { number: 328, title: "Границы слоёв v2: чистый domain, изоляция paper_l2/market_data_bus, без циклов и плоских шимов", date: "2026-12-17" },
      { number: 327, title: "Фронтенд: общий API-клиент, одна SIWE-сессия, опрос только видимой вкладки и локальные ErrorBoundary", date: "2026-12-17" },
      { number: 326, title: "In-process джобы соблюдают timeout_s: зависший обработчик не блокирует цикл", date: "2026-12-17" },
      { number: 325, title: "Числовая политика: общие форматтеры, гейт сырых toFixed и храповик размера компонентов", date: "2026-12-17" },
      { number: 324, title: "Образ hl-backend: без scripts/ и polars, доверие к X-Forwarded-* только от частных сетей", date: "2026-12-17" },
      { number: 323, title: "docker-compose.v2-dev.yml: общий env воркеров в якоре и проверка в CI", date: "2026-12-17" },
      { number: 322, title: "Развязать тик фонда и портфели: отдельная джоба fund_portfolios на снимке тика", date: "2026-12-17" },
      { number: 321, title: "Форвард-триал как когорта виртуальных портфелей: один движок для всех портфелей фонда", date: "2026-12-17" },
      { number: 320, title: "Храповик корня src/hl_quant и разбиение hl_analytics_risk на пакет analytics", date: "2026-12-17" },
      { number: 319, title: "Страница портфеля фонда /portfolio/:id и разделение сравнения на портфели фонда и книги стратегий", date: "2026-12-17" },
      { number: 318, title: "Убрать хрупкие замеры времени из тестов и следить, что прод не отстаёт от main", date: "2026-12-17" },
      { number: 317, title: "Единый контракт позиций PositionSnapshot и канонические ключи затрат", date: "2026-12-17" },
      { number: 316, title: "PortfolioStore: одна раскладка файлов для любого портфеля фонда, /portfolios/{id}, risk_watch на портфель", date: "2026-12-17" },
      { number: 315, title: "feat(autopilot): config/portfolios/autopilot.yaml как политика фонда + Promotion Gate", date: "2026-12-17" },
      { number: 314, title: "Удалить контур v2: Unified Portfolio + Central Treasury + Shadow Runner", date: "2026-12-17" },
      { number: 313, title: "Виртуальные портфели фонда: живые цены, кэш, метрики и общий загрузчик YAML", date: "2026-12-17" },
      { number: 312, title: "Мультипортфельный фонд: у каждого портфеля свой аллокатор", date: "2026-12-17" },
      { number: 311, title: "Живые цены на /portfolio/compare, стопы xs-книг между тиками, ежечасный Autopilot", date: "2026-12-17" },
      { number: 310, title: "Move the paper fund to portfolio V1 (neutral, fixed weights)", date: "2026-12-17" },
      { number: 309, title: "Страница сравнения работающих портфелей (/portfolio/compare)", date: "2026-12-17" },
      { number: 308, title: "Профиль N: нейтральный фонд без направленного риска Crisis-CTA", date: "2026-12-17" },
      { number: 307, title: "Пул promoted alpha: оценивать модели на каждом тике, торговать раз в 4 часа", date: "2026-12-17" },
      { number: 306, title: "График капитала фонда на главной — за всё время с запуска", date: "2026-12-17" },
      { number: 305, title: "PRO: блоки «Риск за день» и «Risk profiles» — с главной в /analytics", date: "2026-12-17" },
      { number: 304, title: "Scheduler: внеслотовые запуски аллокатора по риску больше не нарушение domain SLA", date: "2026-12-17" },
      { number: 303, title: "Testnet ALO: объём и OI для порогов входа брать с Mainnet", date: "2026-12-17" },
      { number: 302, title: "chore(alphas): ежедневное пополнение пула моделей (2026-12-17: +6/↑2/-6)", date: "2026-12-17" },
      { number: 300, title: "Профили риска Autopilot: сравнение forward trial на главной и в Grafana", date: "2026-12-17" },
    ],
  },
  {
    id: "daily-2026-12-16",
    era: "alpha-pool-live",
    date: "2026-12-16",
    versionTag: "2026-12-16 · 29 PRs",
    categories: ["yield", "architecture", "ui", "safety"],
    title: {
      en: "Doubled demo risk budget, redesigned cabinet and isolated Testnet market making",
      ru: "Удвоенный риск-бюджет демофонда, новый интерфейс и отдельный кошелёк маркетмейкера",
    },
    summary: {
      en: "Capital Autopilot moved the demo fund to Profile F, doubling position and strategy-group limits to target higher net returns (around 11–14% annualized in internal projections, up from ~9%) while leaving real-exchange execution unchanged. Both Simple and PRO interfaces received a full redesign with dedicated strategy pages, and Testnet market making launched on its own isolated wallet with transfer-safe loss protection.",
      ru: "Capital Autopilot перевёл демофонд на профиль F и вдвое расширил лимиты на монеты и группы стратегий: по расчётам это повышает ориентир чистой доходности примерно с 9% до 11–14% годовых без изменений в реальной торговле. В простом и PRO-режимах обновились главные экраны, каталог и отдельные страницы стратегий, а маркетмейкер на Testnet начал котировать с отдельного кошелька без ложных остановок при переводах.",
    },
    highlights: [
      {
        category: "yield",
        en: "Profile F doubles the demo fund’s limits on individual coins (1% to 2%), strategy baskets (15% to 30%), and daily/drawdown safety buffers, while raising the yield-asset per-issuer cap from 10% to 15% and keeping a 4% floor for top cross-exchange arbitrage even between active deals.",
        ru: "Профиль F удвоил лимиты демофонда на одну монету (с 1% до 2%), корзину стратегий (с 15% до 30%) и защитные запасы по дню и просадке, а также поднял лимит на одного эмитента в доходных активах с 10% до 15% и закрепил минимум 4% за лучшим межбиржевым арбитражем.",
      },
      {
        category: "yield",
        en: "The new-strategy pipeline now requires 7 full days of live proof for Sandbox and 14 days for Core (up from 48 hours), caps any single signal style at 30%, preserves live history across rule updates, rotates 9 new models into the 25-active pool, and clears a false -$200 paper market-making loss caused by a stock reverse split.",
        ru: "Конвейер новых стратегий теперь требует 7 полных дней живой проверки для «Песочницы» и 14 дней для основного пула (вместо 48 часов), ограничивает долю одного типа сигналов на уровне 30%, не сбрасывает историю при настройке правил, обновил пул (+9 / −9 моделей при 25 активных) и очистил бумажный учёт маркетмейкера от ложного убытка около $200 после дробления акций.",
      },
      {
        category: "ui",
        en: "Simple mode now works as a clean personal cabinet with permanent sidebar navigation and explicit demo-capital labels, PRO home adds four risk-watch cards and an intraday fund chart, every strategy gained its own detail page, and the home screen loads 21% lighter (653 KB to 518 KB) with a unified 64-pixel header.",
        ru: "Простой режим превратился в удобный личный кабинет с боковым меню и явными пометками демокапитала, в PRO появились четыре карточки дневного риска и внутридневной график, у каждой стратегии открылась отдельная страница, а загрузка главной стала на 21% легче (с 653 КБ до 518 КБ) с единой шапкой без сдвигов.",
      },
      {
        category: "safety",
        en: "Expected fund yield now uses Capital Autopilot’s own conservative estimates and deducts both management and performance fees (9.6% net vs. 9.9% gross on the latest live check, down from an inflated 14.2%). Internal transfers between own wallets no longer trigger false capital-floor stops or exchange reconciliation alerts.",
        ru: "Ожидаемая доходность фонда теперь считается по сдержанным оценкам Capital Autopilot за вычетом обеих комиссий — за управление и за результат (9,6% чистыми вместо прежней завышенной оценки 14,2%). Переводы между собственными кошельками больше не вызывают ложных срабатываний защитного стоп-крана и сверки с биржей.",
      },
      {
        category: "architecture",
        en: "Testnet market making launched on a dedicated isolated wallet with exchange-verified profit tracking and a 5% peak-drawdown stop, the Testnet order-book depth floor was tuned to $500 so small test orders can place again, hourly fund snapshots are archived automatically, and background checks plus dashboard pages respond noticeably faster.",
        ru: "Маркетмейкер на Testnet запущен на отдельном изолированном кошельке с учётом прибыли по данным биржи и защитой от просадки 5%, порог глубины стакана для Testnet настроен на $500 (чтобы небольшие тестовые ордера снова выставлялись), снимки демофонда архивируются каждый час, а расчёты и экранные отклики стали заметно быстрее.",
      },
    ],
    impacts: [
      { label: { en: "Target demo yield", ru: "Ориентир демофонда" }, value: { en: "~9% → 11–14%", ru: "~9% → 11–14%" }, tone: "ok" },
      { label: { en: "Admission proof", ru: "Порог допуска" }, value: { en: "48h → 7d / 14d", ru: "48ч → 7д / 14д" }, tone: "violet" },
      { label: { en: "Home load weight", ru: "Вес главной" }, value: { en: "653 KB → 518 KB", ru: "653 КБ → 518 КБ" }, tone: "info" },
      { label: { en: "Testnet MM stop", ru: "Защита MM Testnet" }, value: { en: "5% max drawdown", ru: "Стоп при просадке 5%" }, tone: "warn" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: {
          en: "Bigger demo capacity, stricter strategy rules",
          ru: "Больше ёмкость демофонда и строже отбор стратегий",
        },
        subtitle: {
          en: "Key risk limits, admission thresholds and loading weight updated on Dec 16.",
          ru: "Ключевые лимиты риска, пороги допуска стратегий и объём загрузки главной страницы.",
        },
        rows: [
          {
            label: { en: "Per-coin risk cap", ru: "Лимит риска на одну монету" },
            beforeLabel: "1%",
            afterLabel: "2%",
            beforePct: 50,
            afterPct: 100,
            deltaLabel: { en: "2× capacity", ru: "В 2× выше" },
            tone: "ok",
          },
          {
            label: { en: "Yield-asset issuer cap", ru: "Лимит на одного эмитента" },
            beforeLabel: "10%",
            afterLabel: "15%",
            beforePct: 67,
            afterPct: 100,
            deltaLabel: { en: "+5 pp", ru: "+5 п.п." },
            tone: "ok",
          },
          {
            label: { en: "Sandbox entry history", ru: "История для входа в «Песочницу»" },
            beforeLabel: { en: "48 hours", ru: "48 часов" },
            afterLabel: { en: "7 days", ru: "7 дней" },
            beforePct: 29,
            afterPct: 100,
            deltaLabel: { en: "3.5× stricter", ru: "В 3,5× строже" },
            tone: "violet",
          },
          {
            label: { en: "Core pool entry history", ru: "История для основного пула" },
            beforeLabel: { en: "7 days", ru: "7 дней" },
            afterLabel: { en: "14 days", ru: "14 дней" },
            beforePct: 50,
            afterPct: 100,
            deltaLabel: { en: "2× stricter", ru: "В 2× строже" },
            tone: "violet",
          },
          {
            label: { en: "Home bundle size", ru: "Объём первой загрузки главной" },
            beforeLabel: { en: "653 KB", ru: "653 КБ" },
            afterLabel: { en: "518 KB", ru: "518 КБ" },
            beforePct: 100,
            afterPct: 79,
            deltaLabel: { en: "-21% lighter", ru: "На 21% легче" },
            tone: "info",
          },
        ],
      },
      {
        kind: "flow",
        title: {
          en: "How capital stays protected during wallet transfers",
          ru: "Как защита капитала отличает переводы от реальных убытков",
        },
        subtitle: {
          en: "Moving funds to the isolated Testnet market-making wallet no longer triggers false stops.",
          ru: "Перевод средств на отдельный кошелёк маркетмейкера больше не вызывает ложных остановок.",
        },
        steps: [
          {
            label: { en: "Separate wallet", ru: "Отдельный кошелёк" },
            value: { en: "Isolated MM", ru: "Изолированный учёт" },
            tone: "info",
          },
          {
            label: { en: "Fund transfer", ru: "Перевод средств" },
            value: { en: "Share-adjusted base", ru: "Долевая поправка базы" },
            tone: "violet",
          },
          {
            label: { en: "Exchange check", ru: "Сверка с биржей" },
            value: { en: "Net flow counted", ru: "С учётом перевода" },
            tone: "info",
          },
          {
            label: { en: "Safety guard", ru: "Защита от потерь" },
            value: { en: "Halts only on real loss", ru: "Стоп только при убытке" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "breakdown",
        title: { en: "29 improvements by business focus", ru: "29 улучшений по направлениям" },
        diffSummary: { en: "249 files updated", ru: "249 файлов обновлено" },
        segments: [
          {
            category: "yield",
            count: 17,
            detail: {
              en: "Profile F, issuer caps, stricter admission & clean history",
              ru: "Профиль F, лимиты эмитентов, строгий отбор и чистый учёт",
            },
          },
          {
            category: "architecture",
            count: 6,
            detail: {
              en: "Isolated Testnet MM, faster responses & smooth scheduling",
              ru: "Отдельный кошелёк MM, быстрые отклики и планировщик",
            },
          },
          {
            category: "ui",
            count: 4,
            detail: {
              en: "Redesigned Simple cabinet, PRO home & Strategy pages",
              ru: "Личный кабинет, главный экран PRO и страницы стратегий",
            },
          },
          {
            category: "safety",
            count: 2,
            detail: {
              en: "Dual-fee net yield forecast & accurate health checks",
              ru: "Прогноз после обеих комиссий и точный 24/7 контроль",
            },
          },
        ],
      },
    ],
    prs: [
      { number: 299, title: "Testnet: порог глубины стакана $500 через HL_TESTNET_MIN_TOP5_DEPTH_USD", date: "2026-12-16" },
      { number: 298, title: "Paper MM: поправка истории и честный холостой ход, когда нет монет для котирования", date: "2026-12-16" },
      { number: 297, title: "Paper MM: убрать из истории фантомный убыток −$199.6 от сплита xyz:SNXX", date: "2026-12-16" },
      { number: 296, title: "Автопилот: своё название Capital Autopilot вместо имени флагмана Neutral Trade", date: "2026-12-16" },
      { number: 295, title: "Сверка с биржей: переводы после снимка не дают ложного расхождения", date: "2026-12-16" },
      { number: 294, title: "MM на Testnet: отдельный кошелёк MM со своим ключом", date: "2026-12-16" },
      { number: 293, title: "MM на Testnet: котировки на отдельном сабаккаунте и живой P&L с биржи", date: "2026-12-16" },
      { number: 292, title: "Порог потери капитала: база по долям, перевод на свой кошелёк не останавливает деск", date: "2026-12-16" },
      { number: 291, title: "Страница стратегии по макету и линейные иконки в меню", date: "2026-12-16" },
      { number: 290, title: "Paper MM: не считать сплит HIP-3 акции рыночным движением", date: "2026-12-16" },
      { number: 289, title: "Конвейер стратегий: уровни по живой t-статистике, без сброса истории, редкий ребаланс и калибровка на странице", date: "2026-12-16" },
      { number: 288, title: "Поднять лимит эмитента в Yield Stack, держать пол CEX×DEX и проверить редкий ребаланс XS", date: "2026-12-16" },
      { number: 287, title: "Профиль F: удвоить риск-бюджет бумажного фонда и перевести на него Autopilot", date: "2026-12-16" },
      { number: 286, title: "Считать L1-дрейф v2 в долях NAV и не держать пул promoted-alphas на отыгранной просадке", date: "2026-12-16" },
      { number: 285, title: "Не блокировать промоушен v2 одним всплеском CPU и оценивать INV-04 для Spot+Perp по EWMA", date: "2026-12-16" },
      { number: 284, title: "Ускорить forward trial автопилота: черновые леджеры профилей без fsync и одно чтение книг рукавов на все профили", date: "2026-12-16" },
      { number: 283, title: "Облегчить первую загрузку главной и убрать лишние опросы и перерисовки", date: "2026-12-16" },
      { number: 282, title: "Live Desk: singleflight для счёта и раздельные пулы для счёта и арбитража", date: "2026-12-16" },
      { number: 281, title: "Планировщик: не держать замок журнала во время ожидания зависимостей и не запускать просроченные слоты", date: "2026-12-16" },
      { number: 280, title: "Ускорить 404 таймлайна сделки и ответ /overview?include=", date: "2026-12-16" },
      { number: 279, title: "Ускорить pyright: вынести хвосты длинных циклов MM и cross-dex во вложенные функции", date: "2026-12-16" },
      { number: 278, title: "Ускорить CI и релиз: pyright параллельно pytest, сборка образов параллельно проверкам", date: "2026-12-16" },
      { number: 277, title: "Единая шапка, каталог и страница стратегии по макетам, плотная мобильная версия", date: "2026-12-16" },
      { number: 276, title: "Сверять журнал сделок XS с позициями и чинить легаси-подрезки", date: "2026-12-16" },
      { number: 275, title: "Считать ожидаемую доходность фонда по оценкам автопилота и за вычетом обеих комиссий", date: "2026-12-16" },
      { number: 274, title: "chore(alphas): ежедневное пополнение пула моделей (2026-12-16: +9/↑7/-9)", date: "2026-12-16" },
      { number: 273, title: "Обновить главную по макетам: PRO-дашборд и Простой режим как личный кабинет", date: "2026-12-16" },
      { number: 272, title: "Распределять тестовый ансамбль ResearchLAB поровну между моделями", date: "2026-12-16" },
      { number: 270, title: "Ежечасно архивировать состояние демофонда для экспериментов с распределением капитала", date: "2026-12-16" },
    ],
  },
  {
    id: "daily-2026-12-15",
    era: "alpha-pool-live",
    date: "2026-12-15",
    versionTag: "2026-12-15 · 6 PRs",
    categories: ["yield", "safety", "architecture"],
    title: { en: "One calculation for dollars and percentages", ru: "Один расчёт для долларов и процентов" },
    summary: {
      en: "Autopilot now uses the same fund values after fees for daily and weekly results in dollars and percent. Both calculations start from the last accepted value at or before the cutoff, even when a reading is missing.",
      ru: "За сутки и неделю Автопилот теперь считает прибыль в долларах и доходность в процентах по одной истории демофонда после комиссий. Если на начало периода нет замера, оба расчёта берут последнюю подтверждённую оценку до него."
    },
    highlights: [
      {
        category: "yield",
        en: "The funding estimate for CEX and DEX pairs no longer deducts fees already reflected in past results. A funding strategy with at least 10 days of history gets a 1% allocation cap if both its past return and its forecast fall below the reserve rate.",
        ru: "В прогнозе для пар CEX и DEX убрали повторный вычет уже оплаченных комиссий. Для стратегий фандинга с историей от 10 дней действует лимит в 1% капитала, если и результат, и прогноз ниже ставки резерва."
      },
      {
        category: "safety",
        en: "After a protective exit due to a price gap or conflicting price feeds, HIP-3 waits 24 hours before reopening the same asset across venues. Boros keeps the last margin amount locked when fresh margin data is missing.",
        ru: "После защитного выхода из-за расхождения цен или показаний оракулов HIP-3 на сутки приостанавливает новые сделки по этому активу на всех площадках. В симуляции Boros при отсутствии свежих данных последнее обеспечение остаётся заблокированным."
      },
      {
        category: "architecture",
        en: "The research team can compare two allocations on copies of the same demo portfolio. Both face identical market moves. The simulator sends no orders, and the outcomes are hypothetical.",
        ru: "Теперь можно сравнить два способа распределения капитала на копиях одного демопортфеля. Оба проходят одинаковые движения рынка. Симулятор не отправляет ордера, а результаты относятся только к заданным сценариям."
      },
      {
        category: "yield",
        en: "Two new trial profiles bring the total to five. One uses observed returns to size positions. The other tests a 1.5% limit per asset. The fund continues to use profile B.",
        ru: "В сравнении теперь пять профилей риска. Один из двух новых вариантов распределяет средства по накопленной доходности, второй проверяет лимит 1,5% на актив. Фонд продолжает работать с профилем B."
      }
    ],
    impacts: [
      { label: { en: "HIP-3 pause", ru: "Пауза HIP-3" }, value: { en: "24 hours", ru: "24 часа" }, tone: "info" },
      { label: { en: "Risk profiles", ru: "Профили риска" }, value: { en: "3 → 5", ru: "3 → 5" }, tone: "violet" }
    ],
    visuals: [
      {
        kind: "flow",
        title: { en: "How two allocations face the same market", ru: "Как сравнить два портфеля на одном рынке" },
        subtitle: {
          en: "The simulator tests what could happen if prices fall, funding reverses or the reserve rate drops.",
          ru: "Симулятор проверяет, что может произойти при падении цен, смене знака фандинга или снижении ставки резерва."
        },
        steps: [
          { label: { en: "Starting point", ru: "На старте" }, value: { en: "One fund snapshot", ru: "Один снимок фонда" }, tone: "info" },
          { label: { en: "Same scenarios", ru: "Равные условия" }, value: { en: "Two allocations", ru: "Два портфеля" }, tone: "violet" },
          { label: { en: "Compare", ru: "Сравниваем" }, value: { en: "Net results and drawdowns", ru: "Итог после комиссий и просадки" }, tone: "ok" }
        ]
      },
      {
        kind: "breakdown",
        title: { en: "Changes by purpose", ru: "Обновления по задачам" },
        segments: [
          { category: "yield", count: 3 },
          { category: "safety", count: 2 },
          { category: "architecture", count: 1 }
        ]
      }
    ],
    prs: [
      { number: 268, title: "Сохранить защитную маржу Boros при сокращении срока до погашения", date: "2026-12-15" },
      { number: 267, title: "Согласовать доходность Автопилота за сутки и неделю с денежным результатом", date: "2026-12-15" },
      { number: 266, title: "Сравнивать варианты распределения капитала на одинаковых сценариях рынка", date: "2026-12-15" },
      { number: 265, title: "Ограничить доли стратегий с доходностью ниже резерва и убрать двойной вычет комиссий", date: "2026-12-15" },
      { number: 263, title: "Добавить два профиля риска в сравнительное испытание", date: "2026-12-15" },
      { number: 261, title: "Приостанавливать повторный вход HIP-3 после защитного выхода", date: "2026-12-15" }
    ]
  },
  {
    id: "daily-2026-12-14",
    era: "alpha-pool-live",
    date: "2026-12-14",
    versionTag: "2026-12-14 · 10 PRs",
    categories: ["yield", "safety", "architecture"],
    title: { en: "How does Autopilot check a high funding rate?", ru: "Как Автопилот проверяет высокую ставку?" },
    summary: {
      en: "A brief jump in funding can make a strategy look more profitable than it has been. For selected funding strategies, Autopilot now weighs the current quote against the strategy’s actual history in the demo fund. The result is an estimate of future returns.",
      ru: "Скачок ставки фандинга может скрыть скромный результат стратегии. Теперь для ряда таких стратегий Автопилот сверяет текущую ставку с тем, сколько стратегия действительно заработала в деморежиме. Итоговая оценка остаётся прогнозом."
    },
    highlights: [
      {
        category: "yield",
        en: "If the estimate falls below the reserve rate, the strategy gets less weight in the initial allocation. Trimming a position to meet a coin limit no longer delays the next scheduled review.",
        ru: "Если прогноз ниже ставки резерва, Автопилот уменьшает базовую долю стратегии. Сокращение позиции из-за лимита на монету больше не отодвигает плановый пересмотр портфеля."
      },
      {
        category: "safety",
        en: "HIP-3 demo positions now have an extra exit rule when prices on two venues move too far apart relative to entry. Market-making reports exclude signals that have been switched off.",
        ru: "Для демосделок HIP-3 добавили условие выхода на случай, если разница цен между площадками сильно изменилась с момента входа. В отчёте маркетмейкера отключённые сигналы исключены из оценки активных."
      },
      {
        category: "yield",
        en: "Three risk profiles need 30 full days of comparison. After a one-time restart, routine updates shared by all profiles preserve the observation period. Changing a profile, benchmark or starting capital starts a new comparison.",
        ru: "Для сравнения трёх вариантов управления риском нужны 30 полных дней. После разового перезапуска общие обновления сохраняют историю наблюдений. Изменение профиля, ориентира для сравнения или стартового капитала начинает новый отсчёт."
      },
      {
        category: "architecture",
        en: "While a report refreshes, Analytics can show the previous figures for the selected period. Check the timestamp for the latest available calculation.",
        ru: "Пока идёт пересчёт, «Аналитика» может показать предыдущие данные за выбранный период. Время расчёта указано в сводке."
      }
    ],
    impacts: [
      { label: { en: "Risk profiles", ru: "Профили риска" }, value: { en: "3 under review", ru: "3 варианта" }, tone: "info" },
      { label: { en: "Required history", ru: "Нужно наблюдать" }, value: { en: "30 full days", ru: "30 полных дней" }, tone: "violet" }
    ],
    visuals: [
      {
        kind: "flow",
        title: { en: "How trading history shapes the forecast", ru: "Как история сделок влияет на прогноз" },
        subtitle: {
          en: "The longer the track record, the more it counts. The forecast cannot exceed the quote after costs.",
          ru: "Чем длиннее история, тем больше её вес. Прогноз ограничен текущей ставкой за вычетом расходов."
        },
        steps: [
          { label: { en: "Market rate", ru: "Ставка рынка" }, value: { en: "Deduct fees", ru: "Вычесть комиссии" }, tone: "info" },
          { label: { en: "Past results", ru: "Вес истории" }, value: { en: "Up to 90%", ru: "До 90%" }, tone: "violet" },
          { label: { en: "Forecast", ru: "Прогноз" }, value: { en: "Compare with reserve", ru: "Сравнить с резервом" }, tone: "ok" }
        ]
      },
      {
        kind: "breakdown",
        title: { en: "What changed today", ru: "Что изменилось за день" },
        segments: [
          { category: "yield", count: 6 },
          { category: "safety", count: 2 },
          { category: "architecture", count: 2 }
        ]
      }
    ],
    prs: [
      { number: 262, title: "Сохранять 30-дневное сравнение профилей при общих обновлениях", date: "2026-12-14" },
      { number: 260, title: "Ускорить запуск фоновых расчётов стратегий", date: "2026-12-14" },
      { number: 259, title: "Показать составляющие прогноза доходности в диагностике Автопилота", date: "2026-12-14" },
      { number: 258, title: "Сохранить график ребалансировки и учитывать доходность резерва при распределении капитала", date: "2026-12-14" },
      { number: 257, title: "Стабилизировать повторную проверку истории портфеля на медленных машинах", date: "2026-12-14" },
      { number: 256, title: "Учитывать фактическую доходность и закрывать демопозиции HIP-3 при резком изменении разницы цен", date: "2026-12-14" },
      { number: 255, title: "Убрать лишние пересчёты при загрузке обзора", date: "2026-12-14" },
      { number: 254, title: "Исключить отключённые сигналы из оценки маркетмейкера", date: "2026-12-14" },
      { number: 253, title: "Показывать последний расчёт аналитики во время обновления", date: "2026-12-14" },
      { number: 252, title: "Добавить четыре модели в исследовательский пул и вывести четыре прежние", date: "2026-12-14" }
    ]
  },
  {
    id: "daily-2026-12-13",
    era: "alpha-pool-live",
    date: "2026-12-13",
    versionTag: "2026-12-13 · 14 PRs",
    categories: [
      "yield",
      "architecture",
      "safety",
      "ui"
    ],
    title: { en: "What would the demo fund earn after exit costs?", ru: "Сколько останется после закрытия сделок?" },
    summary: {
      en: "In Simple mode, the Fund page shows the change since launch, estimated exit costs and the result if positions closed at current prices. This is an estimate for the demo fund. Actual costs can change.",
      ru: "В простом режиме откройте «Фонд». Рядом с результатом со старта видны расходы на выход и итог, если закрыть позиции по текущим ценам. Это оценка для демофонда. При закрытии расходы могут измениться."
    },
    highlights: [
      {
        category: "ui",
        en: "If you see the previous layout, switch from PRO to Simple at the top. Overview separates today’s estimate from recorded history. Strategies shows the amount invested alongside each strategy’s own return.",
        ru: "Если видите прежний интерфейс, вверху переключитесь с PRO на «Простой». В «Обзоре» оценка за сегодня отделена от истории. В «Стратегиях» рядом с суммой вложений видна собственная доходность каждой стратегии."
      },
      {
        category: "ui",
        en: "Markets shows annualized funding gaps before costs. In Analytics, switch between net return and drawdown. The chart uses daily values, while the summary also captures intraday declines.",
        ru: "«Рынок» показывает разницу ставок в годовом выражении до расходов. В «Аналитике» переключайте график между доходностью после комиссий и просадкой. На графике видны итоги дня, а в сводке учтены и снижения внутри дня."
      },
      {
        category: "ui",
        en: "Select a day on the What’s New chart to open its release. Select it again to return to the full timeline.",
        ru: "Нажмите на день на графике «Что нового», чтобы открыть выпуск за эту дату. Повторное нажатие вернёт всю ленту."
      },
      {
        category: "yield",
        en: "Autopilot now includes small fees before moving demo capital. The report explains why a switch was skipped.",
        ru: "Перед переводом средств демофонда Автопилот учитывает даже небольшие комиссии. В отчёте видно, почему он пропустил смену позиции."
      },
      {
        category: "yield",
        en: "HIP-3 uses the lower of the current and smoothed rates. Boros deducts costs over the full term of the contract.",
        ru: "Для HIP-3 берём меньшую из текущей и сглаженной ставок. Для Boros вычитаем расходы за весь срок контракта."
      },
      {
        category: "safety",
        en: "If the USDT0 exchange rate cannot be confirmed, new funds stay idle. After a deviation, two readings must confirm recovery.",
        ru: "Если курс USDT0 к USDC не подтверждён, новые средства остаются без процентов. После отклонения нужны два замера в пределах допуска."
      },
      {
        category: "architecture",
        en: "Strategy versions now share the same market snapshot for comparison. Only confirmed payments count towards results.",
        ru: "Для сравнения версий стратегий используем один снимок рынка. В результат включаем только подтверждённые выплаты."
      }
    ],
    impacts: [
      {
        label: { en: "Simple mode", ru: "Простой режим" },
        value: { en: "5 updated views", ru: "5 обновлённых разделов" },
        tone: "ok"
      },
      {
        label: { en: "Recovery check", ru: "Подтверждение курса" },
        value: { en: "2 readings", ru: "2 замера" },
        tone: "info"
      }
    ],
    visuals: [
      {
        kind: "flow",
        title: { en: "How the demo reserve resumes earning", ru: "Когда деморезерв снова начинает приносить проценты" },
        steps: [
          {
            label: { en: "Rate outside limits", ru: "Курс вне допуска" },
            value: { en: "Pause", ru: "Пауза" },
            tone: "info"
          },
          {
            label: { en: "Back in range", ru: "Возврат в диапазон" },
            value: { en: "Two readings", ru: "Два замера" },
            tone: "violet"
          },
          {
            label: { en: "Checks passed", ru: "Проверки пройдены" },
            value: { en: "Placement allowed", ru: "Можно размещать" },
            tone: "ok"
          }
        ]
      },
      {
        kind: "breakdown",
        title: { en: "Updates by primary focus", ru: "Обновления по основной задаче" },
        segments: [
          { category: "yield", count: 4 },
          { category: "architecture", count: 2 },
          { category: "safety", count: 3 },
          { category: "ui", count: 5 }
        ]
      }
    ],
    prs: [
      { number: 250, title: "Упростить обзор рынка, доходности и рисков демофонда", date: "2026-12-13" },
      { number: 249, title: "Упростить Автопилот-фонд и каталог стратегий в стиле главного экрана", date: "2026-12-13" },
      { number: 248, title: "Упростить главную Live Desk и разделить оценку капитала, историю и вклад стратегий", date: "2026-12-13" },
      { number: 247, title: "Показать выпуски за 11–13 декабря и открывать новости дня с графика", date: "2026-12-13" },
      { number: 245, title: "Укрепить границы подпакетов бэкенда и ускорить пакетный расчёт пула нейтральных моделей", date: "2026-12-13" },
      { number: 244, title: "Взвешивать доходность по залогу и разделять расходы по времени открытия сделок", date: "2026-12-13" },
      { number: 243, title: "Учитывать окупаемость HIP‑3 и Boros, размещать свободный резерв и проверять временные стопы XS", date: "2026-12-13" },
      { number: 242, title: "Повторно загружать пропущенный funding в общем расчёте XS после закрытия позиций", date: "2026-12-13" },
      { number: 241, title: "Изолировать версии стратегий, устранить утечку будущих данных и учитывать только подтверждённый funding", date: "2026-12-13" },
      { number: 239, title: "Согласовать суточный счётчик критических нарушений в Prometheus и Live Desk", date: "2026-12-13" },
      { number: 238, title: "Включить gzip для метрик и CSV и уточнить причины INV-06 у Boros и HIP-3", date: "2026-12-13" },
      { number: 237, title: "Учесть расходы на ротацию в ребалансе и исправить диагностику комиссий и отказов", date: "2026-12-13" },
      { number: 235, title: "Защитить резервы демофонда и разделить результат и прогноз доходности", date: "2026-12-13" },
      { number: 234, title: "Ускорить сбор метрик Live Desk и расчёт расписания без потери свежести данных", date: "2026-12-13" }
    ]
  },
  {
    id: "daily-2026-12-12",
    era: "alpha-pool-live",
    date: "2026-12-12",
    versionTag: "2026-12-12 · 17 PRs",
    categories: [
      "safety",
      "yield",
      "architecture",
      "ui"
    ],
    title: { en: "How close is the demo fund to its limit?", ru: "Какой запас остался до лимита риска?" },
    summary: { en: "The demo fund now includes HIP-3 prices in its minute-by-minute checks. You can see the remaining room for losses, and a restart preserves the daily stop.", ru: "Демофонд каждую минуту учитывает цены HIP-3. На экране виден запас до дневного лимита потерь. Если защита уже сработала, перезапуск её не отключит." },
    highlights: [
      {
        category: "safety",
        en: "Stale risk estimates disappear from the dashboard. A failed calculation no longer wipes out a recorded loss.",
        ru: "Устаревшие оценки риска исчезают с экрана. Если расчёт прервался, зафиксированный убыток сохраняется."
      },
      {
        category: "yield",
        en: "For losing XS positions held for two days, the loss threshold tightens to 6% unless a stricter limit applies.",
        ru: "Для убыточных позиций XS после двух суток порог потерь снижается до 6%, если уже не действует более строгий лимит."
      },
      {
        category: "architecture",
        en: "Strategy cards, charts and CSV downloads reuse a single portfolio calculation, speeding up navigation.",
        ru: "Карточки стратегий, графики и выгрузка CSV используют общий расчёт портфеля. Переключаться между стратегиями стало быстрее."
      }
    ],
    impacts: [
      {
        label: { en: "Risk check", ru: "Проверка риска" },
        value: { en: "Every minute", ru: "Каждую минуту" },
        tone: "info"
      }
    ],
    visuals: [
      {
        kind: "flow",
        title: { en: "What survives a restart", ru: "Как сохраняется дневная защита" },
        steps: [
          {
            label: { en: "Loss limit reached", ru: "Лимит исчерпан" },
            value: { en: "Stop", ru: "Остановка" },
            tone: "info"
          },
          {
            label: { en: "Before restart", ru: "До перезапуска" },
            value: { en: "Loss saved", ru: "Убыток записан" },
            tone: "violet"
          },
          {
            label: { en: "After restart", ru: "После перезапуска" },
            value: { en: "Stop remains", ru: "Защита активна" },
            tone: "ok"
          }
        ]
      },
      {
        kind: "breakdown",
        title: { en: "Updates by primary focus", ru: "Обновления по основной задаче" },
        segments: [
          { category: "safety", count: 6 },
          { category: "yield", count: 5 },
          { category: "architecture", count: 5 },
          { category: "ui", count: 1 }
        ]
      }
    ],
    prs: [
      { number: 232, title: "Ускорить карточки стратегий и экспорт CSV в Live Desk", date: "2026-12-12" },
      { number: 231, title: "Проверять типы всего бэкенда и учитывать изолированную маржу из реестра", date: "2026-12-12" },
      { number: 230, title: "Разделить расчёт и исполнение пар Spot/Perp и CEX/DEX", date: "2026-12-12" },
      { number: 229, title: "Разделить оценку, планирование и исполнение портфеля XS Alpha", date: "2026-12-12" },
      { number: 228, title: "Проверять восстановление и скорость расчёта портфеля до выпуска", date: "2026-12-12" },
      { number: 227, title: "Сохранять историю и позиции демостратегий с восстановлением после сбоя", date: "2026-12-12" },
      { number: 226, title: "Проверять типы планировщика и стратегий и обрабатывать отсутствие истории финансирования XS", date: "2026-12-12" },
      { number: 225, title: "Разделить расчёт Autopilot на этапы и восстановить резервную оценку BTC DVOL", date: "2026-12-12" },
      { number: 224, title: "Повторять отложенный расчёт демофонда и скрывать устаревшие оценки риска", date: "2026-12-12" },
      { number: 223, title: "Сохранить убыток и аварийную остановку при сбоях расчёта демофонда", date: "2026-12-12" },
      { number: 222, title: "Учитывать цены HIP-3 при минутном контроле демофонда и показать запас до лимита", date: "2026-12-12" },
      { number: 221, title: "Ускорить проверку нейтральных моделей и устранить ошибки допуска в демофонд", date: "2026-12-12" },
      { number: 220, title: "Ограничить риск демофонда и отделить чистый результат от прогноза кэрри", date: "2026-12-12" },
      { number: 217, title: "refactor(domain): engine в StrategyRegistry и контракт P&L сливов вместо ручных списков", date: "2026-12-12" },
      { number: 216, title: "refactor(carry): правила выхода carry-сливов в alpha/carry/lifecycle.py + golden-снапшоты", date: "2026-12-12" },
      { number: 219, title: "fix(xs): тайм-стоп залежавшихся лузеров — после 48ч стоп по монете сужается до 600 bps", date: "2026-12-12" },
      { number: 218, title: "chore(alphas): ежедневное пополнение пула моделей (2026-12-12)", date: "2026-12-12" }
    ]
  },
  {
    id: "daily-2026-12-11",
    era: "alpha-pool-live",
    date: "2026-12-11",
    versionTag: "2026-12-11 · 25 PRs",
    categories: [
      "yield",
      "safety",
      "ui",
      "architecture"
    ],
    title: { en: "One strong day carries less weight", ru: "Один удачный день меньше влияет на прогноз" },
    summary: { en: "Autopilot discounts exceptional days when estimating returns. The combined allocation limit for XS strategies fell from 32% to 15% of the portfolio.", ru: "Автопилот сглаживает влияние рекордных дней на оценку доходности. Общий лимит для группы стратегий XS снизился с 32% до 15% портфеля." },
    highlights: [
      {
        category: "yield",
        en: "The model pool report now includes price movements when explaining gains and losses.",
        ru: "В отчёте по пулу моделей теперь видно, какую часть прибыли или убытка дало изменение цен."
      },
      {
        category: "safety",
        en: "The stop for an individual coin now caps losses allowed by the strategy rules even when volatility rises.",
        ru: "При росте волатильности стратегия больше не может расширить стоп сверх заданного для монеты порога."
      },
      {
        category: "ui",
        en: "The glossary and analytics load when opened, reducing the work needed to show the first screen.",
        ru: "Словарь и аналитика загружаются при открытии. Для показа первого экрана требуется меньше данных."
      }
    ],
    impacts: [
      {
        label: { en: "XS allocation cap", ru: "Лимит группы XS" },
        value: { en: "32% → 15%", ru: "32% → 15%" },
        tone: "info"
      }
    ],
    visuals: [
      {
        kind: "flow",
        title: { en: "How Autopilot assesses XS strategies", ru: "Как Автопилот оценивает стратегии XS" },
        steps: [
          {
            label: { en: "Daily returns", ru: "Результаты по дням" },
            value: { en: "Trim extremes", ru: "Сгладить пики" },
            tone: "info"
          },
          {
            label: { en: "Estimated return", ru: "Прогноз" },
            value: { en: "Compare to reserve", ru: "Сравнить с резервом" },
            tone: "violet"
          },
          {
            label: { en: "Group allocation", ru: "Доля группы" },
            value: { en: "Up to 15%", ru: "До 15%" },
            tone: "ok"
          }
        ]
      },
      {
        kind: "breakdown",
        title: { en: "Updates by primary focus", ru: "Обновления по основной задаче" },
        segments: [
          { category: "yield", count: 6 },
          { category: "safety", count: 5 },
          { category: "ui", count: 2 },
          { category: "architecture", count: 12 }
        ]
      }
    ],
    prs: [
      { number: 215, title: "feat(xs): опциональная alt-index нейтрализация, vol-parity ног и кап 24h-волатильности шортов", date: "2026-12-11" },
      { number: 214, title: "fix(autopilot): устойчивая к выбросам оценка APR xs-сливов и кап xs-кластера 0.15", date: "2026-12-11" },
      { number: 213, title: "fix(analytics): P&L-мост promoted pool, INV-06 для него и cost/alpha Autopilot", date: "2026-12-11" },
      { number: 212, title: "fix(xs): per_coin_stop_loss_bps как жёсткий потолок стопа по монете", date: "2026-12-11" },
      { number: 211, title: "fix(autopilot): называть ограничение шага ребаланса в clamp_reason", date: "2026-12-11" },
      { number: 210, title: "chore(tests): никогда не загружать локальный .env в os.environ во время тестов", date: "2026-12-11" },
      { number: 209, title: "refactor(autopilot): разбить hl_autopilot (9492 строки) на пакет hl_quant/autopilot", date: "2026-12-11" },
      { number: 208, title: "refactor(diagnostics): разбить hl_telemetry_diagnostics (7012 строк) на пакет diagnostics/telemetry", date: "2026-12-11" },
      { number: 207, title: "chore(alphas): ежедневное пополнение пула моделей (2026-12-11)", date: "2026-12-11" },
      { number: 206, title: "refactor(metrics): разбить render_prometheus_metrics (2187 строк) на коллекторы hl_quant.telemetry", date: "2026-12-11" },
      { number: 205, title: "Включить listing_short и promoted_alpha_pool в проверку INV-11 и дать promoted_alpha_pool канонический id", date: "2026-12-11" },
      { number: 204, title: "refactor(api): разбить create_app() на api/context.py и 12 доменных модулей api/routers/*", date: "2026-12-11" },
      { number: 202, title: "refactor(scheduler): дефолты параметров джобов в config/strategies/scheduler_defaults.yaml + golden-снапшот JobSpec", date: "2026-12-11" },
      { number: 203, title: "Ввести единый реестр стратегий domain/strategy_registry и вывести из него разрозненные словари (P1.1)", date: "2026-12-11" },
      { number: 201, title: "Перевести корневые модули hl_quant на канонические хелперы common.num/common.io (P1.2)", date: "2026-12-11" },
      { number: 200, title: "chore(typecheck): pyright для v2-ядра (0 ошибок) + шаг в CI", date: "2026-12-11" },
      { number: 199, title: "Синхронизировать цифры в README/AGENTS/wiki/skills с кодом и добавить тест от дрейфа документации", date: "2026-12-11" },
      { number: 198, title: "Вынести канонические хелперы as_float/opt_finite_float/as_int и read_json_safe/write_json_atomic в hl_quant.common (P1.1)", date: "2026-12-11" },
      { number: 195, title: "Запускать проверку контракта OpenAPI ↔ types.ts при изменении только TS-стороны контракта", date: "2026-12-11" },
      { number: 194, title: "Включить ruff flake8-bugbear (B) и закрыть его находки без изменения поведения", date: "2026-12-11" },
      { number: 197, title: "Сузить проглатываемые исключения и логировать их с редактированием секретов (P0.2)", date: "2026-12-11" },
      { number: 196, title: "perf(frontend): ленивый глоссарий и загрузка /overview, /analytics по вкладке (P0.4)", date: "2026-12-11" },
      { number: 193, title: "Синхронизировать детектор fee_churn_warning с текущим live-кэрри и 4ч-агрегацию CUSUM для дисковых тиков", date: "2026-12-11" },
      { number: 192, title: "Устранить блокировку ребаланса payback_hurdle_failed, ложное обнуление hip3 и порог roe_hurdle в spot_perp", date: "2026-12-11" },
      { number: 191, title: "chore(alphas): ежедневное пополнение пула моделей (2026-12-11)", date: "2026-12-11" }
    ]
  },
  {
    id: "daily-2026-12-10",
    era: "alpha-pool-live",
    date: "2026-12-10",
    versionTag: "2026-12-10 · 13 PRs",
    categories: ["yield", "architecture", "ui", "safety"],
    title: {
      en: "Drawdown Protection, 14 Yield Upgrades, 25-Model Pool & Clearer Strategy Pipeline",
      ru: "Защита от просадок, 14 улучшений доходности, пул из 25 моделей и простой Конвейер стратегий",
    },
    summary: {
      en: "Shipped 13 updates across capital protection, profitability, system stability, and executive reporting: activated automatic drawdown braking and blocked scaling into losing strategies, delivered 14 portfolio yield and execution upgrades, expanded the vetted strategy pool to its 25-model cap with strict 0% trial isolation, launched and streamlined the interactive Strategy Pipeline screen, and switched Telegram digests to concise plain-Russian takeaways.",
      ru: "Внедрили 13 обновлений по защите капитала, доходности, надёжности и отчётности: включили автоматический тормоз при ухудшении результатов и запретили увеличивать долю убыточных стратегий, реализовали 14 резервов роста доходности и точности исполнения, расширили пул проверенных стратегий до лимита в 25 моделей с жёсткой изоляцией без риска для денег фонда, запустили и упростили экран «Конвейер стратегий», а также перевели уведомления в Telegram на краткие выводы простым языком без громоздких таблиц.",
    },
    highlights: [
      {
        en: "Automatic drawdown brake & tighter risk caps (PR #178, #183): activated live performance-decay braking, blocked adding capital to losing strategies, removed the forced 6% floor on weak short-term strategies (6% → 0%), lowered the yield-overlay cap from 35% to 12%, and enforced strict 0% capital isolation for newly added trial models until they prove 48h+ and 168h+ of live stability.",
        ru: "Автоматический тормоз при просадке и строгие лимиты риска (PR #178, #183): включили защиту от деградации стратегий, запретили доливать капитал в убыточные направления, убрали обязательную 6%-ю долю у слабых краткосрочных стратегий (6% → 0%), снизили лимит на оверлей доходности с 35% до 12% и гарантировали новым моделям полную изоляцию (0% денег фонда), пока они не докажут стабильность за 48ч и 168ч.",
        category: "safety",
      },
      {
        en: "14 portfolio yield & execution-realism upgrades (PR #186, #188): enabled 100% idle-cash sweep, lowered cross-exchange round-trip fees to 0.037%, cut idle cross-exchange reserve floors from 18% to 4%, unlocked spot-futures carry over a 21-day cost horizon, synchronized hourly rebalancing with zero-fee internal crossing, prioritized higher-quality funding strategies (up to 20%), and added realistic fill-rate modeling to paper tests.",
        ru: "14 улучшений доходности и реалистичности тестов (PR #186, #188): подключили автоматическое размещение всего свободного кэша, снизили издержки межбиржевых сделок до 0.037%, уменьшили обязательный остаток в арбитраже с 18% до 4%, разблокировали спот-фьючерсные сделки на 21-дневном горизонте окупаемости, синхронизировали часовую ребалансировку с взаимозачётом без лишних комиссий, повысили приоритет качественных фандинг-стратегий (до 20%) и приблизили бумажные тесты к реальному рынку.",
        category: "yield",
      },
      {
        en: "Strategy pool expanded to 25 active models with automatic rotation (PR #177, #189): vetted and onboarded 16 new market-neutral strategies across funding, momentum, and reversal styles, reaching the 25-model active cap while retiring 1 weaker candidate automatically.",
        ru: "Пул проверенных стратегий вырос до 25 активных моделей (PR #177, #189): отобрали и добавили 16 новых рыночно-нейтральных моделей по разным рыночным сценариям, вышли на рабочий потолок пула в 25 моделей и автоматически вывели 1 более слабую модель.",
        category: "yield",
      },
      {
        en: "Smoother market-making, anti-overtrading & crash-free rebalancing (PR #181, #186): fixed a portfolio optimizer crash when exiting coins, restricted Testnet automation to the top 15 liquid assets (keeping live-money automation locked off), widened protective spreads by 2.5× at US market open, and required expected 7-day profit gains to be at least 2× trading costs before rebalancing.",
        ru: "Надёжная ребалансировка, защита маркет-мейкинга и фильтр лишних сделок (PR #181, #186): устранили сбой расчёта портфеля при выходе из монет, ограничили тестовую автоматику 15 самыми ликвидными активами (автоторговля реальными деньгами по-прежнему отключена), расширили защитные спреды в 2.5× на открытии рынка США и ввели правило: сделка проводится, только если ожидаемая 7-дневная выгода минимум вдвое выше комиссий.",
        category: "architecture",
      },
      {
        en: "Visual Strategy Pipeline & distraction-free navigation (PR #184, #187): launched the interactive 0 → Live Capital showcase showing how strategies pass 7 validation stages, then distilled the screen down to 3 key executive metrics, a clean 4-column roster (instead of 9), and quiet sidebar/header indicators.",
        ru: "Наглядный Конвейер стратегий и чистый интерфейс без шума (PR #184, #187): запустили интерактивный экран «0 → Капитал» с 7 этапами допуска стратегий, а затем убрали лишний визуальный шум — оставили 3 главных показателя на первом экране, компактную таблицу из 4 колонок вместо 9 и спокойные меню, подсвечивающие только реальные события.",
        category: "ui",
      },
      {
        en: "Plain-Russian Telegram digests & executive chronicle history (PR #179, #180, #182, #185): replaced technical Telegram tables with crisp plain-Russian summaries (grouping multi-coin alerts into single clear sentences) and upgraded the entire /whats-new timeline with animated executive charts.",
        ru: "Понятные сводки в Telegram и обновлённая история платформы (PR #179, #180, #182, #185): убрали громоздкие таблицы из уведомлений в Telegram, заменив их краткими выводами на обычном русском языке, а весь раздел «Что нового» перевели на деловой язык с анимированными графиками.",
        category: "ui",
      },
    ],
    impacts: [
      { label: { en: "Updates shipped", ru: "Обновлений за день" }, value: "13", tone: "violet" },
      { label: { en: "Vetted model pool", ru: "Моделей в пуле" }, value: { en: "25 active", ru: "25 активных" }, tone: "ok" },
      { label: { en: "Yield & safety upgrades", ru: "Улучшений доходности" }, value: "+14", tone: "info" },
      { label: { en: "Weak-strategy floor", ru: "Мин. доля слабых" }, value: "6% → 0%", tone: "ok" },
    ],
    visuals: [
      {
        kind: "breakdown",
        title: {
          en: "Where Effort Went on Dec 10",
          ru: "Куда направили усилия 10 декабря",
        },
        subtitle: {
          en: "13 shipped updates across executive clarity, portfolio yield, capital protection, and stability",
          ru: "13 внедрённых обновлений по 4 направлениям: удобство управления, доходность, защита и стабильность",
        },
        totalLabel: { en: "13 updates", ru: "13 обновлений" },
        diffSummary: { en: "123 files updated", ru: "123 файла" },
        segments: [
          {
            category: "ui",
            count: 6,
            detail: {
              en: "Strategy Pipeline screen, 4-column simplified UI, plain-Russian Telegram digests & executive chronicle",
              ru: "Экран «Конвейер стратегий», 4-колоночный интерфейс, понятный Telegram и деловая хроника",
            },
          },
          {
            category: "yield",
            count: 4,
            detail: {
              en: "14 yield & execution upgrades, 16 new vetted models (25-model cap) & quality-weighted budget",
              ru: "14 резервов доходности, 16 новых моделей (потолок 25) и приоритет по качеству",
            },
          },
          {
            category: "safety",
            count: 2,
            detail: {
              en: "Automatic drawdown brake, block on scaling losing sleeves & strict 0% trial isolation",
              ru: "Тормоз при спаде, запрет доливки в убыточные и жёсткая изоляция новичков (0%)",
            },
          },
          {
            category: "architecture",
            count: 1,
            detail: {
              en: "Stability fix preventing portfolio optimizer crashes when exiting coins",
              ru: "Защита расчёта портфеля от сбоя при полном выходе из монеты",
            },
          },
        ],
      },
      {
        kind: "flow",
        title: {
          en: "How Autopilot Protects Capital & Routes Yield",
          ru: "Как Автопилот защищает капитал и перенаправляет доходность",
        },
        subtitle: {
          en: "Automated 5-step safeguard from drawdown braking to proven yield allocation",
          ru: "Автоматическая 5-шаговая защита: от остановки просадок к лучшим источникам дохода",
        },
        steps: [
          {
            label: { en: "Drawdown Brake", ru: "Тормоз при спаде" },
            value: { en: "Auto-check", ru: "Автопроверка" },
            detail: { en: "Blocks scaling losing strategies", ru: "Запрет доливки в убыточные" },
            tone: "warn",
          },
          {
            label: { en: "Trial Isolation", ru: "Изоляция новичков" },
            value: { en: "0% risk", ru: "0% риска" },
            detail: { en: "25 new models earn live proof first", ru: "25 моделей копятся без денег фонда" },
            tone: "violet",
          },
          {
            label: { en: "Clean Exit", ru: "Полный выход" },
            value: { en: "To 0%", ru: "До 0%" },
            detail: { en: "No stuck 1%–6% losing stubs", ru: "Без зависших остатков 1%–6%" },
            tone: "info",
          },
          {
            label: { en: "Reserve Yield", ru: "Резервный доход" },
            value: { en: "100% sweep", ru: "100% кэша" },
            detail: { en: "Zero idle cash left uninvested", ru: "Свободный кэш сразу работает" },
            tone: "info",
          },
          {
            label: { en: "Proven Earners", ru: "Лидеры роста" },
            value: { en: "Up to 20%", ru: "До 20%" },
            detail: { en: "Quality priority & gain ≥ 2× cost", ru: "Приоритет качества и выгода ≥ 2× издержек" },
            tone: "ok",
          },
        ],
      },
      {
        kind: "comparison",
        title: {
          en: "Risk Caps & Execution Efficiency (Before → After)",
          ru: "Лимиты рисков и эффективность работы (До → После)",
        },
        subtitle: {
          en: "Measured improvements in capital protection, strategy capacity, and interface simplicity",
          ru: "Подтверждённое снижение лимитов риска, рост пула стратегий и упрощение экранов",
        },
        rows: [
          {
            label: { en: "Forced floor on weak strategies", ru: "Обязательная доля слабых стратегий" },
            beforeLabel: "6%",
            afterLabel: "0%",
            beforePct: 100,
            afterPct: 4,
            deltaLabel: { en: "Zero forced risk", ru: "Убран риск" },
            tone: "ok",
          },
          {
            label: { en: "Yield-overlay max allocation", ru: "Лимит на оверлей доходности" },
            beforeLabel: "35%",
            afterLabel: "12%",
            beforePct: 100,
            afterPct: 34,
            deltaLabel: { en: "−66% risk limit", ru: "−66% лимита" },
            tone: "ok",
          },
          {
            label: { en: "Cross-exchange idle floor", ru: "Обязательный остаток в арбитраже" },
            beforeLabel: "18%",
            afterLabel: "4%",
            beforePct: 100,
            afterPct: 22,
            deltaLabel: { en: "4.5× more flexible", ru: "в 4.5× гибче" },
            tone: "info",
          },
          {
            label: { en: "Active vetted models in pool", ru: "Проверенные модели в пуле" },
            beforeLabel: "10",
            afterLabel: "25",
            beforePct: 40,
            afterPct: 100,
            deltaLabel: { en: "2.5× larger pool", ru: "в 2.5× больше" },
            tone: "violet",
          },
          {
            label: { en: "Strategy table density", ru: "Колонок в списке стратегий" },
            beforeLabel: { en: "9 cols", ru: "9 колонок" },
            afterLabel: { en: "4 cols", ru: "4 колонки" },
            beforePct: 100,
            afterPct: 44,
            deltaLabel: { en: "2× cleaner view", ru: "в 2× проще" },
            tone: "info",
          },
        ],
      },
    ],
    prs: [
      {
        number: 189,
        title: "chore(alphas): ежедневное пополнение пула моделей (2026-12-10: +1/↑0/-1)",
        date: "2026-12-10",
      },
      {
        number: 188,
        title: "feat(autopilot,carry,paper): аллокация по качеству XS, разгрузка stat_arb/cex_dex, калибровка spot_perp/фильтров и реалистичный ALO",
        date: "2026-12-10",
      },
      {
        number: 187,
        title: "feat(ui): упростить конвейер стратегий, шапку и меню до главной сути без визуального шума",
        date: "2026-12-10",
      },
      {
        number: 186,
        title: "feat(portfolio): реализовать 8 приоритетов доходности Autopilot, кэрри, MM и Testnet",
        date: "2026-12-10",
      },
      {
        number: 185,
        title: "feat(telegram): concise human plain-Russian chat notifications without tables",
        date: "2026-12-10",
      },
      {
        number: 184,
        title: "feat(ui): visual Strategy Pipeline page (0 → Live Capital) at /strategies/pipeline",
        date: "2026-12-10",
      },
      {
        number: 183,
        title: "fix(alpha-pool,sandbox): shadow capital isolation, strict live tier proof, OOS slice neutrality & 14d horizon flag",
        date: "2026-12-10",
      },
      {
        number: 182,
        title: "feat(whats-new): plain executive language across full history & clarity-focused visual animations",
        date: "2026-12-10",
      },
      {
        number: 181,
        title: "fix(optimizer): slice leading covariance submatrix when active coins form prefix of cov_symbols",
        date: "2026-12-10",
      },
      {
        number: 180,
        title: "feat(whats-new): executive business-friendly copy & lightweight animated visualizations",
        date: "2026-12-10",
      },
      {
        number: 179,
        title: "feat(whats-new): Dec 9 entry, per-entry change visualizations & daily git/PR collector",
        date: "2026-12-10",
      },
      {
        number: 178,
        title: "fix(autopilot): enable CUSUM brake, tighten XSec/Portable Alpha caps, and block bleeding scale-ups",
        date: "2026-12-10",
      },
      {
        number: 177,
        title: "chore(alphas): ежедневное пополнение пула моделей (2026-12-10: +15/↑0/-0)",
        date: "2026-12-10",
      },
    ],
  },
  {
    id: "daily-2026-12-09",
    era: "alpha-pool-live",
    date: "2026-12-09",
    versionTag: "2026-12-09 · 10 PRs",
    categories: ["yield", "architecture", "ui", "safety"],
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
        diffSummary: { en: "127 files updated", ru: "127 файлов" },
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
            beforeLabel: { en: "3.37 s", ru: "3.37 сек" },
            afterLabel: { en: "0.01 s", ru: "0.01 сек" },
            beforePct: 100,
            afterPct: 3,
            deltaLabel: { en: "257× faster", ru: "в 257× быстрее" },
            tone: "ok",
          },
          {
            label: { en: "System health check time", ru: "Проверка здоровья системы" },
            beforeLabel: { en: "0.44 s", ru: "0.44 сек" },
            afterLabel: { en: "0.005 s", ru: "0.005 сек" },
            beforePct: 100,
            afterPct: 3,
            deltaLabel: { en: "79× faster", ru: "в 79× быстрее" },
            tone: "ok",
          },
          {
            label: { en: "Home page data transfer", ru: "Объём данных Главной" },
            beforeLabel: { en: "395 KB", ru: "395 КБ" },
            afterLabel: { en: "132 KB", ru: "132 КБ" },
            beforePct: 100,
            afterPct: 33,
            deltaLabel: { en: "67% lighter", ru: "на 67% легче" },
            tone: "info",
          },
          {
            label: { en: "Initial web app size", ru: "Размер веб-приложения" },
            beforeLabel: { en: "246 KB", ru: "246 КБ" },
            afterLabel: { en: "114 KB", ru: "114 КБ" },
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
    versionTag: "v2.2 · Release",
    categories: ["yield", "architecture", "safety", "ui"],
    title: {
      en: "Smarter Deal Protection, Unlocked Yield & 80× Faster System Monitoring",
      ru: "Мягкая защита убыточных сделок, рост доходности и ускорение мониторинга в 80 раз",
    },
    summary: {
      en: "Resolved 27 live audit findings and shipped 10 high-impact upgrades: gentler two-step protection on losing trades instead of abrupt exits, more efficient use of strategy capital, 80× faster system monitoring, and cleaner order reporting.",
      ru: "Закрыли 27 замечаний по итогам живой проверки и внедрили 10 ключевых улучшений: вместо резкого закрытия убыточных сделок заработало плавное сокращение риска, сняты лишние ограничения для доходных стратегий, мониторинг ускорился в 80 раз, а лишний шум в журнале сделок сократился на 94%.",
    },
    highlights: [
      {
        en: "Gradual loss protection instead of abrupt exits: underperforming positions now trim by 50% first and exit completely only if losses deepen, while keeping long and short sides balanced and rebalancing three times more often.",
        ru: "Плавная защита сделок вместо резкого закрытия: при просадке позиция сначала аккуратно сокращается наполовину и закрывается полностью только при ухудшении ситуации, сохраняя баланс портфеля и обновляясь в 3 раза чаще.",
        category: "yield",
      },
      {
        en: "Unlocked idle yield opportunities: replaced coarse price estimates with real live market quotes, added automatic replacement of underperforming slots, and opened a safe 5% trial cap for fixed-rate income trades.",
        ru: "Разблокировали потенциал доходных стратегий: перешли с примерных оценок на точные рыночные цены, добавили автоматическую замену слабых сделок на более выгодные и открыли осторожный 5%-лимит для стратегий с фиксированной ставкой.",
        category: "yield",
      },
      {
        en: "80× faster monitoring & faster portfolio math: split heavy analytics from live status checks (0.49s → 0.006s), sped up portfolio calculations by 3.6×, and added cross-exchange liquidity previews for any pair of venues.",
        ru: "Ускорение мониторинга в 80 раз и быстрый расчёт портфеля: отделили тяжёлую аналитику от живого контроля (с 0.49 до 0.006 сек), ускорили расчёт распределения капитала в 3.6 раза и добавили оценку ликвидности для пар между любыми двумя биржами.",
        category: "architecture",
      },
      {
        en: "Cleaner reporting & stricter safety guards: cut redundant order-log chatter by 94%, blocked trading on markets without fresh calibration, and fixed reporting inaccuracies in spread history and partial trade closures.",
        ru: "Чистая отчётность и надёжные предохранители: сократили лишние записи в журнале ордеров на 94%, запретили котировки на непроверенных рынках и устранили расхождения в учёте частичных закрытий сделок.",
        category: "safety",
      },
    ],
    impacts: [
      { label: { en: "Monitoring speed", ru: "Скорость мониторинга" }, value: { en: "80× faster", ru: "в 80× быстрее" }, tone: "info" },
      { label: { en: "Portfolio math", ru: "Расчёт портфеля" }, value: { en: "3.6× faster", ru: "в 3.6× быстрее" }, tone: "ok" },
      { label: { en: "Log noise", ru: "Шум журнала" }, value: "-94%", tone: "ok" },
      { label: { en: "Automated checks", ru: "Автопроверок" }, value: "2\u202F749", tone: "violet" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: { en: "Platform Speed & Efficiency Gains", ru: "Ускорение и разгрузка системы" },
        subtitle: {
          en: "Measured improvements from the Dec 8 major platform release",
          ru: "Подтверждённые замеры после крупного релиза от 8 декабря",
        },
        rows: [
          {
            label: { en: "Monitoring refresh time", ru: "Скорость обновления мониторинга" },
            beforeLabel: { en: "0.49 s", ru: "0.49 сек" },
            afterLabel: { en: "0.006 s", ru: "0.006 сек" },
            beforePct: 100,
            afterPct: 3,
            deltaLabel: { en: "80× faster", ru: "в 80× быстрее" },
            tone: "ok",
          },
          {
            label: { en: "Portfolio optimization time", ru: "Скорость расчёта портфеля" },
            beforeLabel: { en: "4.3 ms", ru: "4.3 мс" },
            afterLabel: { en: "1.2 ms", ru: "1.2 мс" },
            beforePct: 100,
            afterPct: 28,
            deltaLabel: { en: "3.6× faster", ru: "в 3.6× быстрее" },
            tone: "info",
          },
          {
            label: { en: "Redundant order log noise", ru: "Лишние записи журнала ордеров" },
            beforeLabel: { en: "6\u202F626/h", ru: "6\u202F626/ч" },
            afterLabel: { en: "400/h", ru: "400/ч" },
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
    versionTag: "UX & Radar",
    categories: ["ui", "yield"],
    title: {
      en: "Instant Platform Search (⌘K), Collapsible Navigation & 17-Exchange Deal Calculator",
      ru: "Мгновенный поиск по платформе (⌘K), удобное меню и калькулятор сделок по 17 биржам",
    },
    summary: {
      en: "Made everyday portfolio review much faster: added universal ⌘K search across sections and open deals, a collapsible sidebar, interactive charts, a 7-day spread & trade-size calculator for any pair across 17 exchanges, and smoother Autopilot capital rotation.",
      ru: "Сделали ежедневную работу с платформой значительно удобнее: добавили мгновенный поиск ⌘K по разделам и открытым сделкам, сворачиваемое меню, живые графики, детальный калькулятор доходности и глубины рынка по любой паре из 17 бирж, а также сняли лишние задержки перераспределения капитала в Автопилоте.",
    },
    highlights: [
      {
        en: "Universal ⌘K search lets you jump straight to any section, open fund position, strategy card, or quick action in one keystroke.",
        ru: "Быстрый поиск ⌘K мгновенно находит любой раздел, открытую сделку фонда, стратегию или действие с любого экрана.",
        category: "ui",
      },
      {
        en: "Interactive 17-exchange spread calculator: clicking any opportunity in the scanner opens a 7-day return chart and shows real trade execution cost for your chosen deal size.",
        ru: "Калькулятор межбиржевой доходности: клик по любой строке радара 17 бирж открывает 7-дневный график доходности и расчёт реальных издержек для нужной суммы сделки.",
        category: "ui",
      },
      {
        en: "Smoother Autopilot capital allocation: unified risk-monitor settings and removed outdated barriers so capital flows more efficiently into top-performing strategies.",
        ru: "Более эффективная работа капитала: синхронизировали настройки риск-контроля и убрали лишние ограничения, мешавшие Автопилоту направлять средства в самые доходные стратегии.",
        category: "yield",
      },
    ],
    impacts: [
      { label: { en: "Exchanges", ru: "Бирж в радаре" }, value: { en: "17 venues", ru: "17 бирж" }, tone: "info" },
      { label: { en: "Quick navigation", ru: "Навигация" }, value: { en: "⌘K + Presets", ru: "⌘K + фильтры" }, tone: "violet" },
      { label: { en: "Workspace layout", ru: "Меню экрана" }, value: { en: "Collapsible", ru: "Сворачиваемое" }, tone: "ok" },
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
    versionTag: "Smart Autopilot",
    categories: ["yield", "architecture", "ui"],
    title: {
      en: "Adaptive Smart Autopilot, Verified 4-Model Strategy Bundle & Strategy Showcase",
      ru: "Адаптивный Автопилот, проверенная связка из 4 стратегий и витрина всех стратегий",
    },
    summary: {
      en: "Upgraded Autopilot to sense changing market regimes and automatically slow down during drawdowns, added a stress-tested bundle of 4 market-neutral models, and turned the Strategies page into a clear comparison showcase.",
      ru: "Научили Автопилот определять смену рыночной обстановки и автоматически притормаживать стратегии при начале просадки, подключили проверенную связку из 4 рыночно-нейтральных моделей и превратили каталог стратегий в удобную сравнительную витрину.",
    },
    highlights: [
      {
        en: "Adaptive Autopilot protection: detects calm vs. turbulent markets, triggers an automatic drawdown brake when a strategy loses edge, and puts idle reserve cash to work safely.",
        ru: "Умный Автопилот: распознаёт спокойный и штормовой рынок, автоматически снижает долю стратегии при ухудшении результатов и бережно направляет свободный резерв в доходные инструменты.",
        category: "yield",
      },
      {
        en: "Stress-tested 4-model strategy bundle passed strict independent checks — including higher fee scenarios and testing without relying on any single coin.",
        ru: "Связка из 4 рыночно-нейтральных моделей прошла жёсткие независимые стресс-тесты — включая повышенные комиссии и проверку устойчивости без зависимости от одной монеты.",
        category: "yield",
      },
      {
        en: "Rebuilt the navigation menu and turned the Strategies section into an interactive showcase showing capital share, annual return, and mini trend charts at a glance.",
        ru: "Упростили структуру бокового меню и превратили раздел стратегий в наглядную витрину с долей капитала, доходностью и мини-графиками по каждой стратегии.",
        category: "ui",
      },
    ],
    impacts: [
      { label: { en: "Data loading", ru: "Скорость данных" }, value: "50×–100×", tone: "info" },
      { label: { en: "Strategy vetting", ru: "Проверка моделей" }, value: { en: "Stress-tested", ru: "Стресс-тесты" }, tone: "ok" },
      { label: { en: "Pair trading stops", ru: "Защита парных сделок" }, value: { en: "Market-adaptive", ru: "Гибкий стоп" }, tone: "warn" },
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
    versionTag: "Core v2.2",
    categories: ["architecture", "safety"],
    title: {
      en: "Next-Generation Platform Foundation: 3 Isolated Reliability Layers & Unified Trade Ledger",
      ru: "Новое поколение надёжности: 3 независимых контура работы и единый журнал сделок",
    },
    summary: {
      en: "Rebuilt the platform's engine into three independent layers — live market feeds, trading execution, and portfolio analytics — so heavy reports can never slow down live price monitoring or order control, backed by a tamper-resistant trade ledger.",
      ru: "Перевели платформу на новую модульную основу с тремя независимыми контурами — сбор рыночных цен, контроль торговли и аналитика портфеля. Теперь тяжёлые отчёты никак не влияют на скорость работы в реальном времени, а каждая операция фиксируется в едином защищённом журнале.",
    },
    highlights: [
      {
        en: "Single source of truth for instruments and orders: every price, asset rule, and trade event is now recorded in one consistent, crash-safe audit log.",
        ru: "Единый достоверный учёт: все параметры активов и история каждого ордера хранятся в одном защищённом от сбоев журнале, исключая расхождения между модулями.",
        category: "architecture",
      },
      {
        en: "Three isolated service layers: live exchange prices flow through one shared real-time channel while portfolio rebalancing, treasury cash management, and reporting run cleanly without interfering with each other.",
        ru: "Разделение на 3 независимых контура: живые цены с бирж поступают по общему быстрому каналу, а управление резервами, ребалансировка и аналитика работают изолированно и не мешают друг другу.",
        category: "architecture",
      },
      {
        en: "Safe shadow testing & 50×–100× faster dashboard data: new portfolio engines must prove themselves side-by-side against the current system before switching over, while backend responses accelerated by up to 100×.",
        ru: "Безопасное параллельное тестирование и ускорение отчётов в 50–100 раз: новые алгоритмы сначала обкатываются в теневом режиме рядом с текущими, а скорость отдачи данных на экран выросла в десятки раз.",
        category: "safety",
      },
    ],
    impacts: [
      { label: { en: "Reliability layers", ru: "Контуров защиты" }, value: { en: "3 isolated", ru: "3 контура" }, tone: "info" },
      { label: { en: "Order audit log", ru: "Журнал сделок" }, value: { en: "Crash-safe", ru: "Неразрушимый" }, tone: "ok" },
      { label: { en: "Dashboard speed", ru: "Скорость отдачи" }, value: "50×–100×", tone: "violet" },
    ],
    visuals: [
      {
        kind: "flow",
        title: {
          en: "How the 3-Layer Platform Protects Stability",
          ru: "Как 3 независимых контура обеспечивают стабильность платформы",
        },
        subtitle: {
          en: "Heavy reporting and analytics are completely separated from live market data and order controls",
          ru: "Аналитика и отчёты изолированы от живого потока цен и контроля сделок",
        },
        steps: [
          {
            label: { en: "1. Live Market Feed", ru: "1. Живые цены" },
            value: { en: "Shared stream", ru: "Единый поток" },
            detail: { en: "Instant quotes without duplicate load", ru: "Мгновенные котировки без лишней нагрузки" },
            tone: "info",
          },
          {
            label: { en: "2. Trade & Risk Control", ru: "2. Торговля и риски" },
            value: { en: "Audit ledger", ru: "Единый журнал" },
            detail: { en: "Every order logged & safety-checked", ru: "Запись и проверка каждой операции" },
            tone: "warn",
          },
          {
            label: { en: "3. Shadow Verification", ru: "3. Теневой тест" },
            value: { en: "Side-by-side", ru: "Параллельно" },
            detail: { en: "New logic proves edge before switch", ru: "Проверка новинок до переключения" },
            tone: "violet",
          },
          {
            label: { en: "4. Executive Dashboard", ru: "4. Панель отчётов" },
            value: { en: "50×–100× faster", ru: "в 50–100× быстрее" },
            detail: { en: "Read-only & zero impact on trading", ru: "Только чтение, нулевое влияние на торги" },
            tone: "ok",
          },
        ],
      },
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
    versionTag: "Quality Audit",
    categories: ["yield", "safety", "architecture"],
    title: {
      en: "7-Direction Quality Audit, Honest Strategy Testing Sandbox & Release Before/After Tracking",
      ru: "Большой аудит по 7 направлениям, честный полигон стратегий и сравнение релизов «До и После»",
    },
    summary: {
      en: "Completed 14 stabilization and quality updates in a single cycle: launched a strict strategy testing sandbox with 7-day forward verification to eliminate backtest illusions, improved protection on volatile new-listing trades, and enabled clear before/after release tracking.",
      ru: "За один интенсивный цикл провели 14 обновлений качества и надёжности: открыли строгий полигон с 7-дневной проверкой новых стратегий на реальном рынке (исключающий «подгонку под прошлое»), усилили защиту в сделках по новым монетам и добавили сравнение результатов до и после каждого релиза.",
    },
    highlights: [
      {
        en: "Honest strategy testing sandbox (PR #156): every new strategy is verified on unseen future market data for 7 days before consideration, alongside smarter forecasting of how long profitable rate spreads last (PR #151).",
        ru: "Честный полигон проверки стратегий (PR #156): каждая новая идея проходит 7-дневный экзамен на будущих данных без «подглядывания», а прогнозирование устойчивости доходных ставок стало точнее (PR #151).",
        category: "yield",
      },
      {
        en: "Stronger execution & release accountability (PR #150): added coordinated two-sided trade control, intraday risk stops for newly listed tokens, and automatic before/after performance comparison for every release.",
        ru: "Контроль парных сделок и прозрачность релизов (PR #150): добавлены согласованное открытие обеих сторон сделки, внутридневные защитные стопы для новых листингов и сравнение показателей до/после каждого обновления.",
        category: "safety",
      },
      {
        en: "Faster dashboard loading & deep stability cleanup (PR #146–#160): enabled progressive loading so key numbers appear first, balanced portfolio risk correlations, and cleared dozens of edge-case issues across all strategies.",
        ru: "Быстрое открытие экранов и масштабная чистка (PR #146–#160): главные показатели теперь загружаются в первую очередь, улучшен баланс рисков между стратегиями и устранены десятки мелких сбоев.",
        category: "architecture",
      },
    ],
    impacts: [
      { label: { en: "Updates shipped", ru: "Обновлений" }, value: "14", tone: "info" },
      { label: { en: "Audit areas", ru: "Направлений аудита" }, value: { en: "7 pillars", ru: "7 направлений" }, tone: "ok" },
      { label: { en: "Strategy testing", ru: "Полигон проверки" }, value: { en: "7-day exam", ru: "7-дневный экзамен" }, tone: "violet" },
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
    versionTag: "13 Strategies · 17 Venues",
    categories: ["yield", "ui", "architecture"],
    title: {
      en: "Major Expansion to 13 Strategies & 17 Exchanges, Activity Log & Plain-Language Guide",
      ru: "Расширение до 13 стратегий и 17 бирж, «Лог работы» и понятный справочник стратегий",
    },
    summary: {
      en: "Doubled the platform's market reach in a 22-update sprint: launched 6 new market-neutral strategies, connected 9 additional global exchanges, added a transparent Activity Log and plain-language Strategy Guide, and sped up automated quality checks by 35×.",
      ru: "За 22 обновления резко расширили масштаб платформы: запустили 6 новых рыночно-нейтральных стратегий, подключили ещё 9 крупных бирж (итого 17), добавили прозрачный «Лог работы» и справочник стратегий простыми словами, а автоматические проверки ускорили в 35 раз.",
    },
    highlights: [
      {
        en: "6 new diversified income strategies covering market-neutral mean reversion, funding-rate spikes, intraday volatility patterns, and newly listed tokens.",
        ru: "Запущены 6 новых диверсифицированных стратегий, зарабатывающих на возврате цен к балансу, перекосах ставок финансирования, внутридневной активности и новых листингах.",
        category: "yield",
      },
      {
        en: "Global market coverage expanded by +9 exchanges: connected Aster, Gate.io, Bitget, MEXC, Kraken Futures, Deribit, Phemex, Variational, and GRVT for wider arbitrage opportunities.",
        ru: "Охват рынка вырос на 9 новых бирж: подключены Aster, Gate.io, Bitget, MEXC, Kraken Futures, Deribit, Phemex, Variational и GRVT — больше возможностей для поиска выгодных спредов.",
        category: "yield",
      },
      {
        en: "Transparency for leadership: launched the Activity Log showing every event, interactive deal charts, persistent wallet sign-in, and a plain-language Strategy Guide explaining how each strategy makes money.",
        ru: "Прозрачность для команды и руководства: добавлены вкладка «Лог работы» со всеми событиями, детальные графики каждой сделки, удобное сохранение входа и раздел «Описание стратегий» простым языком.",
        category: "ui",
      },
      {
        en: "Higher capital efficiency & faster releases: collateral now earns yield while backing positions, offsetting orders are netted to save fees, and automated testing dropped from 4 minutes to 7 seconds.",
        ru: "Выше эффективность капитала и скорость развития: залоговые средства теперь приносят дополнительный доход, встречные сделки взаимозачитываются для экономии комиссий, а проверка качества ускорилась с 4 минут до 7 секунд.",
        category: "architecture",
      },
    ],
    impacts: [
      { label: { en: "Active strategies", ru: "Активных стратегий" }, value: "13", tone: "ok" },
      { label: { en: "New exchanges", ru: "Новых бирж" }, value: "+9", tone: "info" },
      { label: { en: "Quality check speed", ru: "Скорость проверок" }, value: { en: "35× faster", ru: "в 35× быстрее" }, tone: "violet" },
    ],
    visuals: [
      {
        kind: "comparison",
        title: {
          en: "Platform Scale Jump on Dec 5 (Before → After)",
          ru: "Скачок масштаба платформы 5 декабря (До → После)",
        },
        subtitle: {
          en: "More strategies and exchanges mean better diversification and steadier returns",
          ru: "Больше стратегий и бирж — выше диверсификация и стабильнее доходность",
        },
        rows: [
          {
            label: { en: "Active trading strategies", ru: "Активных стратегий" },
            beforeLabel: "7",
            afterLabel: "13",
            beforePct: 54,
            afterPct: 100,
            deltaLabel: { en: "+6 strategies", ru: "+6 стратегий" },
            tone: "ok",
          },
          {
            label: { en: "Connected global exchanges", ru: "Подключённых бирж" },
            beforeLabel: "8",
            afterLabel: "17",
            beforePct: 47,
            afterPct: 100,
            deltaLabel: { en: "+9 exchanges", ru: "+9 бирж" },
            tone: "info",
          },
          {
            label: { en: "Automated check runtime", ru: "Время автопроверок" },
            beforeLabel: { en: "4 min", ru: "4 мин" },
            afterLabel: { en: "7 s", ru: "7 сек" },
            beforePct: 100,
            afterPct: 3,
            deltaLabel: { en: "35× faster", ru: "в 35× быстрее" },
            tone: "violet",
          },
        ],
      },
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
    versionTag: "20%+ Return Scale",
    categories: ["yield", "safety"],
    title: {
      en: "Scaling Toward 20%+ Annual Return: 4× Deal Capacity, 9 Revenue-Leak Fixes & Safeguarded Execution",
      ru: "Рост к цели 20%+ годовых: 4× объём сделок, закрытие 9 потерь дохода и защищённое исполнение",
    },
    summary: {
      en: "Removed 9 hidden sources of lost return across core strategies, expanded cross-exchange capacity fourfold, and introduced safeguarded two-step order execution on Testnet that automatically detects and resolves incomplete trades.",
      ru: "Устранили 9 скрытых точек потери доходности в ключевых стратегиях, в 4 раза увеличили рабочий объём межбиржевого арбитража и внедрили защищённое пошаговое исполнение сделок на тестовом контуре, которое автоматически ловит и закрывает незавершённые позиции.",
    },
    highlights: [
      {
        en: "Safeguarded two-step trade execution on Testnet: enters the second side only after verifying the first, with an automatic watchdog that prevents unhedged leftover positions (PR #123).",
        ru: "Защищённое пошаговое исполнение на тестовом контуре: вторая сторона сделки открывается только после подтверждения первой, а автоконтроль мгновенно ловит и закрывает «зависшие» остатки (PR #123).",
        category: "safety",
      },
      {
        en: "4× larger cross-exchange capacity & smoother scaling: increased trade size limits safely, split larger orders into gentler chunks to reduce price impact, and improved return targets for pair trading (PR #114–#122).",
        ru: "Рост рабочего объёма в 4 раза: безопасно расширили лимиты межбиржевых сделок, научились дробить крупные заявки для снижения потерь на проскальзывании и усилили отбор доходных пар (PR #114–#122).",
        category: "yield",
      },
      {
        en: "Honest trade accounting & missed-opportunity tracking: ensured every closed trade is recorded accurately, separated results after each release, and measured the real value of filtered-out trades against a safe baseline yield (PR #120).",
        ru: "Честный учёт и контроль упущенной выгоды: гарантировали точность журнала всех сделок, разделили статистику по релизам и добавили оценку отклонённых сделок относительно базового безрискового дохода (PR #120).",
        category: "safety",
      },
    ],
    impacts: [
      { label: { en: "Cross-exchange capacity", ru: "Объём арбитража" }, value: { en: "4× larger", ru: "в 4× больше" }, tone: "ok" },
      { label: { en: "Revenue leaks closed", ru: "Закрыто потерь" }, value: { en: "9 levers", ru: "9 точек роста" }, tone: "info" },
      { label: { en: "Trade execution", ru: "Исполнение сделок" }, value: { en: "2-step guard", ru: "Двойная защита" }, tone: "warn" },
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
    versionTag: "12 Control Rules",
    categories: ["safety", "ui", "architecture"],
    title: {
      en: "12 Automatic Financial Control Rules, Hourly Deal Histories & Notification Center",
      ru: "12 автоматических правил финансового контроля, почасовая история сделок и центр уведомлений",
    },
    summary: {
      en: "Launched an automated 24/7 health auditor that continuously verifies 12 strict financial and risk rules — from profit reconciliation to market neutrality — alongside hour-by-hour timelines for every deal and a clean top-right alert panel.",
      ru: "Запустили круглосуточного цифрового аудитора, который автоматически проверяет 12 строгих правил (точность учёта прибыли, баланс рисков, качество котировок), добавили почасовую историю каждой сделки от открытия до закрытия и вынесли все важные сигналы в удобный центр уведомлений.",
    },
    highlights: [
      {
        en: "12 automated financial rules running 24/7: continuously verify that every dollar of profit reconciles, positions stay market-neutral, trading turnover stays low, and market-making prices remain properly calibrated.",
        ru: "12 автоматических правил контроля 24/7: система сама проверяет сходимость прибыли до доллара, нейтральность к колебаниям рынка, отсутствие лишних комиссий и актуальность настроек.",
        category: "safety",
      },
      {
        en: "Hour-by-hour deal history: inspect the exact path of any open or closed deal — accumulated yield, fees paid, and net profit hour by hour from entry to exit.",
        ru: "Почасовая история каждой сделки: по любой позиции можно проследить весь путь от входа до закрытия — как копилась доходность, какие списались комиссии и как менялся итоговый результат.",
        category: "architecture",
      },
      {
        en: "Unified Notification Center in the top-right header (PR #107): shows important warnings and emergency-stop status immediately from any page, plus updated external reporting documentation (PR #111).",
        ru: "Центр уведомлений в верхней панели (PR #107): важные предупреждения и статус стоп-крана видны мгновенно с любого экрана, а справка по внешним отчётам полностью синхронизирована (PR #111).",
        category: "ui",
      },
    ],
    impacts: [
      { label: { en: "Automatic rules", ru: "Правил контроля" }, value: { en: "12 checks", ru: "12 правил" }, tone: "warn" },
      { label: { en: "Deal tracking", ru: "Детализация сделок" }, value: { en: "Hourly", ru: "По часам" }, tone: "info" },
      { label: { en: "Profit leaks fixed", ru: "Устранено потерь" }, value: { en: "8+ areas", ru: "8+ точек" }, tone: "ok" },
    ],
    visuals: [
      {
        kind: "flow",
        title: {
          en: "24/7 Automated Quality & Risk Audit Loop",
          ru: "Как работает круглосуточный автоконтроль качества и рисков",
        },
        subtitle: {
          en: "Every deal and balance check is audited automatically without manual spreadsheets",
          ru: "Каждая сделка и баланс проверяются автоматически — без ручных сверок",
        },
        steps: [
          {
            label: { en: "1. Live Deals", ru: "1. Сделки фонда" },
            value: { en: "Hourly log", ru: "Почасовой учёт" },
            detail: { en: "Profit, funding & fees tracked", ru: "Фиксация дохода и комиссий" },
            tone: "info",
          },
          {
            label: { en: "2. 12 Control Rules", ru: "2. 12 правил" },
            value: { en: "Auto-audit", ru: "Автоаудит" },
            detail: { en: "Accounting, neutrality & safety", ru: "Сходимость, баланс и риски" },
            tone: "violet",
          },
          {
            label: { en: "3. Alert Center", ru: "3. Уведомления" },
            value: { en: "Instant alert", ru: "Мгновенно" },
            detail: { en: "Clear status in top header", ru: "Понятный сигнал в шапке" },
            tone: "warn",
          },
          {
            label: { en: "4. Protection", ru: "4. Защита" },
            value: { en: "Auto-pause", ru: "Автопауза" },
            detail: { en: "Halts risk before losses grow", ru: "Остановка при отклонениях" },
            tone: "ok",
          },
        ],
      },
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
    versionTag: "Health & Yield",
    categories: ["yield", "architecture", "safety"],
    title: {
      en: "Deep System Health Diagnostics, Test-vs-Live Reconciliation & Yield Optimization",
      ru: "Глубокая диагностика здоровья системы, сверка тестов с реалом и рост доходности",
    },
    summary: {
      en: "Added comprehensive system diagnostics that automatically compare simulated results with live Testnet execution, upgraded backup network connections for stable on-chain yields, and fine-tuned core strategies for stronger net returns.",
      ru: "Запустили единую диагностику, которая автоматически сверяет расчётные результаты с реальным исполнением на тестовом контуре, добавили резервные подключения для стабильной работы ончейн-доходности и провели два этапа оптимизации ключевых стратегий.",
    },
    highlights: [
      {
        en: "Unified health & reconciliation suite (PR #100): tracks system diagnostics, compares paper vs. live Testnet execution side by side, and adds 10 new live monitoring indicators.",
        ru: "Единая диагностика и мост сверки (PR #100): система автоматически сравнивает расчётные и фактические результаты сделок и добавляет 10 новых индикаторов контроля.",
        category: "architecture",
      },
      {
        en: "Two waves of profitability tuning (PR #93–#99): lowered trading fee drag, added backup network connections and stablecoin peg protection for on-chain reserves, and improved risk balance in pair trading.",
        ru: "Два этапа роста доходности (PR #93–#99): снизили комиссионные издержки, добавили резервные каналы связи и защиту привязки стейблкоинов в ончейн-резерве, а также выровняли риски парной торговли.",
        category: "yield",
      },
    ],
    impacts: [
      { label: { en: "Monitoring indicators", ru: "Индикаторов контроля" }, value: "+10", tone: "info" },
      { label: { en: "On-chain reliability", ru: "Надёжность резерва" }, value: { en: "Backup links", ru: "Резервные каналы" }, tone: "ok" },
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
    versionTag: "Read-Only & Security",
    categories: ["ui", "yield", "safety"],
    title: {
      en: "Read-Only External Reporting Keys, Fixed-Rate Income Strategies & Security Policy",
      ru: "Безопасные ключи только для чтения отчётов, фиксированная доходность и политика безопасности",
    },
    summary: {
      en: "Opened a dedicated section for generating safe read-only reporting keys (zero ability to trade or move funds), added fixed-rate funding strategies and short-term alpha, upgraded Market Radar, and formalized the company Security Policy.",
      ru: "Запустили раздел для выпуска ключей внешнего доступа строго «только на чтение» (без права торговать или переводить средства), подключили стратегии фиксации доходности и краткосрочных сигналов, обновили радар рынка и утвердили единую политику безопасности.",
    },
    highlights: [
      {
        en: "Safe external reporting access (PR #91): create read-only keys via wallet confirmation to pull live statistics into external dashboards or spreadsheets with zero trading risk.",
        ru: "Безопасный доступ для внешней аналитики (PR #91): можно выпустить ключ строго «только для просмотра статистики» — без малейшей возможности совершать сделки или управлять средствами.",
        category: "ui",
      },
      {
        en: "New income engines & smarter Market Radar (PR #84–#89): added fixed-rate yield locking and short-term signal strategies alongside a major upgrade to how the radar ranks the best opportunities.",
        ru: "Новые источники дохода и обновлённый радар (PR #84–#89): подключены фиксация выгодных ставок и краткосрочные стратегии, а сканер рынка научился точнее ранжировать лучшие возможности.",
        category: "yield",
      },
      {
        en: "Formal Security Policy & blind-spot monitoring (PR #83, #90): documented every security boundary and threat scenario, added extra monitoring for previously hidden risks, and translated key monitoring widgets to Russian.",
        ru: "Политика безопасности и устранение слепых зон (PR #83, #90): зафиксировали строгие правила защиты платформы, закрыли слепые зоны мониторинга и перевели ключевые панели контроля на русский язык.",
        category: "safety",
      },
    ],
    impacts: [
      { label: { en: "External access", ru: "Внешний доступ" }, value: { en: "Read-only", ru: "Только чтение" }, tone: "violet" },
      { label: { en: "New strategies", ru: "Новые стратегии" }, value: "+2", tone: "ok" },
      { label: { en: "Security standard", ru: "Стандарт защиты" }, value: { en: "Formalized", ru: "Утверждён" }, tone: "warn" },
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
    versionTag: "Dashboard v2",
    categories: ["ui", "yield", "architecture"],
    title: {
      en: "4 Clear Sections, Simple/PRO View Toggle, Safe Personal Wallet View & Smarter Pricing",
      ru: "4 понятных раздела, режим «Простой / PRO», безопасный просмотр кошелька и умные котировки",
    },
    summary: {
      en: "Redesigned the entire interface into 4 intuitive sections with a Simple mode for quick executive review, added safe fee-free MetaMask sign-in to view real account balances, isolated experimental strategies into a separate Sandbox, and upgraded price-forecasting models.",
      ru: "Полностью перестроили интерфейс в 4 понятных раздела с «Простым» режимом для быстрого обзора, добавили безопасный вход через MetaMask для просмотра личного счёта (без комиссий и без права торговать), отделили экспериментальные идеи в «Песочницу» и улучшили точность ценовых моделей.",
    },
    highlights: [
      {
        en: "4 clear workspaces + Simple/PRO toggle (PR #74–#76): organized the platform into Portfolio, Market Radar, Strategies, and System, added safe read-only wallet viewing, and expanded cross-exchange tracking to 8 venues.",
        ru: "4 логичных раздела и режим «Простой / PRO» (PR #74–#76): разделили экраны на Портфель, Радар рынка, Стратегии и Систему, добавили безопасный просмотр личного кошелька и расширили сравнение до 8 бирж.",
        category: "ui",
      },
      {
        en: "Smarter pricing & cleaner strategy separation (PR #76–#79): isolated early R&D experiments so they never distort main fund metrics, and upgraded market-making models to avoid unfavorable trades.",
        ru: "Точнее котировки и чистая статистика фонда (PR #76–#79): экспериментальные стратегии вынесены в отдельную Песочницу, чтобы не искажать общие показатели, а модели маркет-мейкинга научились лучше обходить невыгодные сделки.",
        category: "yield",
      },
      {
        en: "Full knowledge base & lower fee waste (PR #73, #80): published an 11-page internal guide and stopped strategies from closing deals before their trading fees pay back.",
        ru: "Полная база знаний и экономия на комиссиях (PR #73, #80): собрали 11-страничное руководство по платформе и защитили стратегии от преждевременного закрытия сделок до окупаемости комиссий.",
        category: "architecture",
      },
    ],
    impacts: [
      { label: { en: "Wallet view", ru: "Просмотр счёта" }, value: { en: "MetaMask (safe)", ru: "MetaMask (read-only)" }, tone: "violet" },
      { label: { en: "View modes", ru: "Режимы экрана" }, value: { en: "Simple / PRO", ru: "Простой / PRO" }, tone: "ok" },
      { label: { en: "Experiments", ru: "Эксперименты" }, value: { en: "Isolated Sandbox", ru: "В Песочнице" }, tone: "info" },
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
    versionTag: "Safety & Strategies",
    categories: ["yield", "safety", "ui"],
    title: {
      en: "Cross-Exchange & Pair Trading, Liquidity Reserve, Global Emergency Stop & Plain-Russian Telegram Reports",
      ru: "Межбиржевые и парные стратегии, резерв ликвидности, общий стоп-кран и понятные отчёты в Telegram",
    },
    summary: {
      en: "A landmark 22-update sprint that launched cross-exchange and pair-trading strategies, built a two-tier cash safety reserve, added a 6-factor Launch Readiness score and Global Emergency Stop, and made every Telegram alert automatically readable in plain Russian.",
      ru: "Крупнейший спринт из 22 обновлений: запустили арбитраж между крупными биржами и парную торговлю без зависимости от курса биткоина, создали двухуровневый резерв ликвидности, ввели оценку готовности стратегий по 6 критериям, глобальный стоп-кран и понятные пояснения всех отчётов в Telegram на простом русском языке.",
    },
    highlights: [
      {
        en: "New diversified strategies (PR #51, #57, #61): launched cross-exchange trading (OKX, Bybit, Binance), market-neutral pair trading, automated market making, and US market trading hours for stock-linked markets.",
        ru: "Новые стратегии дохода (PR #51, #57, #61): заработали межбиржевой арбитраж (OKX, Bybit, Binance), парная торговля с нулевой зависимостью от рынка, маркет-мейкинг и учёт расписания американского рынка для токенизированных акций.",
        category: "yield",
      },
      {
        en: "Institutional capital protection (PR #50–#64): added a two-tier liquid safety reserve, Global Emergency Stop, strict Mainnet launch checklist, and a 6-criteria Readiness Score for every strategy.",
        ru: "Надёжный контур защиты капитала (PR #50–#64): внедрили двухуровневый резерв ликвидности, глобальный стоп-кран на случай шторма, строгий фильтр допуска к реальным деньгам и оценку готовности каждой стратегии по 6 критериям.",
        category: "safety",
      },
      {
        en: "Clear reporting everywhere (PR #46, #63): added detailed strategy cards with history feed and Excel/CSV export, plus an AI assistant that translates every Telegram report into plain, readable Russian.",
        ru: "Понятная отчётность в один клик (PR #46, #63): появились подробные карточки стратегий с выгрузкой таблиц (CSV) и ИИ-помощник, который переводит все сводки в Telegram на простой и понятный русский язык.",
        category: "ui",
      },
    ],
    impacts: [
      { label: { en: "Updates shipped", ru: "Обновлений" }, value: "22", tone: "info" },
      { label: { en: "Strategy scoring", ru: "Оценка готовности" }, value: { en: "6 criteria", ru: "6 критериев" }, tone: "ok" },
      { label: { en: "Protection", ru: "Аварийная защита" }, value: { en: "Global Stop", ru: "Общий стоп-кран" }, tone: "warn" },
    ],
    visuals: [
      {
        kind: "flow",
        title: {
          en: "Multi-Layer Capital Safety Shield",
          ru: "Многоуровневая защита капитала фонда",
        },
        subtitle: {
          en: "Every strategy passes readiness scoring while reserves and emergency stops protect downside",
          ru: "Каждая стратегия оценивается по 6 критериям, а резерв и стоп-кран страхуют капитал",
        },
        steps: [
          {
            label: { en: "Cash Reserve", ru: "Резерв средств" },
            value: { en: "2 safety tiers", ru: "2 уровня резерва" },
            detail: { en: "Always-available liquidity cushion", ru: "Подушка ликвидности всегда готова" },
            tone: "info",
          },
          {
            label: { en: "Readiness Score", ru: "Оценка готовности" },
            value: { en: "6 criteria", ru: "6 критериев" },
            detail: { en: "Profit, stability, fees & capacity", ru: "Прибыль, риск, комиссии, объём" },
            tone: "violet",
          },
          {
            label: { en: "Launch Gate", ru: "Фильтр допуска" },
            value: { en: "Strict check", ru: "Строгий допуск" },
            detail: { en: "Only proven strategies scale up", ru: "Растут только проверенные стратегии" },
            tone: "warn",
          },
          {
            label: { en: "Emergency Stop", ru: "Стоп-кран" },
            value: { en: "Auto-halt", ru: "Автоостановка" },
            detail: { en: "Instant pause + Telegram alert", ru: "Мгновенная пауза и сигнал в Telegram" },
            tone: "ok",
          },
        ],
      },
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
    versionTag: "Safety Audit",
    categories: ["safety", "ui"],
    title: {
      en: "Capital & Payback Screen, Hard Loss-Limit Protection & 100+ Security Audit Fixes",
      ru: "Экран «Капитал и окупаемость», жёсткий предел потерь и более 100 исправлений аудита",
    },
    summary: {
      en: "Completed a deep security and reliability sweep across 17 rapid updates: launched the Capital & Payback screen to see exactly when strategies cover their fees, locked in a permanent capital-floor stop, hid sensitive wallet addresses in public screens, and resolved 100+ audit findings.",
      ru: "За 17 быстрых обновлений провели глубокую проверку безопасности и точности расчётов: добавили экран «Капитал и окупаемость» для контроля возврата комиссий, закрепили неснижаемый лимит защиты капитала, скрыли полные адреса кошельков и устранили более 100 замечаний аудита.",
    },
    highlights: [
      {
        en: "Capital & Payback screen (PR #45): shows clearly how quickly each strategy recovers entry fees and avoids illiquid markets on the test environment.",
        ru: "Вкладка «Капитал и окупаемость» (PR #45): наглядно показывает срок окупаемости комиссий по каждой стратегии и защищает от сделок на неликвидных рынках.",
        category: "ui",
      },
      {
        en: "Permanent loss-floor stop & wallet privacy (PR #34, #39, #40): locked in an absolute capital floor that can never drift lower, tracked true peak-to-trough drawdown, and masked full wallet addresses in public responses.",
        ru: "Неснижаемый стоп по капиталу и приватность (PR #34, #39, #40): установили жёсткую границу защиты капитала, честный учёт максимальной просадки и автоматическое скрытие полных адресов кошельков.",
        category: "safety",
      },
      {
        en: "100+ reliability & accounting improvements (PR #29–#44): eliminated false alarms, verified order cancellations, and tightened profit and funding calculations across every strategy.",
        ru: "Более 100 улучшений надёжности и учёта (PR #29–#44): убрали ложные тревоги, добавили перепроверку отменённых заявок и выровняли точность расчёта прибыли и ставок по всем стратегиям.",
        category: "safety",
      },
    ],
    impacts: [
      { label: { en: "Audit fixes", ru: "Исправлено замечаний" }, value: "100+", tone: "warn" },
      { label: { en: "Account privacy", ru: "Приватность счёта" }, value: { en: "Masked IDs", ru: "Скрытие адресов" }, tone: "ok" },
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
    versionTag: "Launch v1.0",
    categories: ["architecture", "yield", "ui"],
    title: {
      en: "Platform Launch: Live Dashboard, Autopilot, First Income Strategies, 64-Panel Monitoring & RU/EN Interface",
      ru: "Запуск платформы с нуля: кабинет инвестора, Автопилот, первые стратегии, 64 панели контроля и RU/EN",
    },
    summary: {
      en: "Built a complete, self-contained investment platform from scratch in just 48 hours (28 updates): automated server operations, Autopilot portfolio manager, first market-neutral funding strategies, an Analytics & Risk dashboard, 64 live monitoring panels, and a bilingual RU/EN interface with plain-language hints.",
      ru: "За 48 часов с нуля собрали полностью автономную инвестиционную платформу (28 обновлений): веб-кабинет, автоматическую круглосуточную работу стратегий, Автопилот для распределения капитала, первые рыночно-нейтральные стратегии, раздел «Аналитика и риски», 64 панели мониторинга и двуязычный интерфейс RU/EN с понятными подсказками.",
    },
    highlights: [
      {
        en: "Complete cloud foundation (PR #1–#14): launched the web interface, automated data collection, continuous quality checks, and 12 scheduled background tasks with Telegram failure alerts.",
        ru: "Надёжный фундамент (PR #1–#14): запустили веб-кабинет, автоматическую доставку обновлений, круглосуточный сбор данных по 12 расписаниям и оповещения в Telegram при любых сбоях.",
        category: "architecture",
      },
      {
        en: "First capital-management strategies (PR #12, #16, #17): launched the multi-strategy Autopilot allocator, market-neutral spot-and-futures funding income with a 10% safety reserve, and cross-market arbitrage tracking.",
        ru: "Первые стратегии управления капиталом (PR #12, #16, #17): заработали Автопилот с автоматическим перераспределением средств, рыночно-нейтральный доход на ставках финансирования с 10%-резервом и межрыночный арбитраж.",
        category: "yield",
      },
      {
        en: "Executive analytics & bilingual clarity (PR #15–#27): built the Analytics & Risk tab, 64-panel live monitoring board, 15-minute risk checks, and instant RU/EN language switching with plain-language explanations.",
        ru: "Аналитика, мониторинг и понятный интерфейс (PR #15–#27): добавлены вкладка «Аналитика и риски», 64 панели контроля в реальном времени, проверка рисков каждые 15 минут и переключатель RU/EN с простыми подсказками.",
        category: "ui",
      },
    ],
    impacts: [
      { label: { en: "48h launch pace", ru: "Запуск за 48ч" }, value: { en: "28 updates", ru: "28 обновлений" }, tone: "info" },
      { label: { en: "Live monitoring", ru: "Панели контроля" }, value: { en: "64 panels", ru: "64 панели" }, tone: "ok" },
      { label: { en: "Interface languages", ru: "Языки кабинета" }, value: "RU / EN", tone: "violet" },
    ],
    visuals: [
      {
        kind: "breakdown",
        title: {
          en: "48-Hour Launch Foundation (Nov 26–27)",
          ru: "Что собрали за первые 48 часов запуска (26–27 ноября)",
        },
        subtitle: {
          en: "28 foundational updates that brought the entire platform online",
          ru: "28 базовых обновлений, с которых началась работа платформы",
        },
        totalLabel: { en: "28 updates", ru: "28 обновлений" },
        diffSummary: { en: "48 hours", ru: "48 часов" },
        segments: [
          {
            category: "architecture",
            count: 9,
            detail: { en: "Web platform, cloud deployment & 12 scheduled tasks", ru: "Веб-кабинет, облачный запуск и 12 автозадач" },
          },
          {
            category: "safety",
            count: 9,
            detail: { en: "Early risk audits, capital guards & Telegram alerts", ru: "Первые проверки рисков, стоп-защита и алерты в Telegram" },
          },
          {
            category: "yield",
            count: 5,
            detail: { en: "Autopilot & first market-neutral income strategies", ru: "Автопилот и первые стратегии рыночно-нейтрального дохода" },
          },
          {
            category: "ui",
            count: 5,
            detail: { en: "Analytics tab, 64 monitoring panels & RU/EN tooltips", ru: "Аналитика, 64 панели мониторинга и подсказки RU/EN" },
          },
        ],
      },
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
