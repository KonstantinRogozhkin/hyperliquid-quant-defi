import { useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { fmtPct, fmtUsd, signCls } from "../helpers";
import { useLang } from "../i18n";
import { STRATEGY_GUIDES } from "../strategyGuides";
import type { OverviewPayload, PaybackOpenPositionRow, WorkspaceId } from "../types";

export interface PaletteItem {
  id: string;
  group: "section" | "strategy" | "deal" | "action";
  icon: string;
  title: string;
  subtitle?: string;
  meta?: string;
  metaCls?: string;
  keywords: string;
  onSelect: () => void;
}

const GROUP_LABELS: Record<PaletteItem["group"], { en: string; ru: string }> = {
  section: { en: "Sections", ru: "Разделы" },
  strategy: { en: "Strategies", ru: "Стратегии" },
  deal: { en: "Open Fund Deals", ru: "Открытые сделки фонда" },
  action: { en: "Quick Actions", ru: "Быстрые действия" },
};

const GROUP_ORDER: readonly PaletteItem["group"][] = ["section", "deal", "strategy", "action"];

export function CommandPalette({
  open,
  onClose,
  data,
  proMode,
  onTogglePro,
  onRefresh,
  onNavigate,
  onSelectDeal,
  onSelectStrategy,
}: {
  open: boolean;
  onClose: () => void;
  data: OverviewPayload | null;
  proMode: boolean;
  onTogglePro?: () => void;
  onRefresh: () => void;
  onNavigate: (ws: WorkspaceId, sub?: string) => void;
  onSelectDeal?: (deal: PaybackOpenPositionRow) => void;
  onSelectStrategy?: (strategyId: string) => void;
}) {
  const { lang, setLang, t } = useLang();
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) {
      setQuery("");
      setActiveIdx(0);
      return;
    }
    inputRef.current?.focus();
  }, [open]);

  const allItems = useMemo<PaletteItem[]>(() => {
    const items: PaletteItem[] = [
      {
        id: "sec-home",
        group: "section",
        icon: "🏠",
        title: t("Overview", "Главная · Обзор"),
        subtitle: t("10-second fund & market pulse", "Пульс фонда, кошелька и рынка за 10 секунд"),
        meta: "/",
        keywords: "home overview start главная обзор дашборд пульс",
        onSelect: () => onNavigate("home"),
      },
      {
        id: "sec-fund",
        group: "section",
        icon: "💼",
        title: t("Autopilot Fund ($250k)", "Автопилот-фонд ($250k)"),
        subtitle: t("Active deals, capital allocation & demo equity", "Открытые сделки, распределение капитала и баланс"),
        meta: "/portfolio/fund",
        keywords: "portfolio fund autopilot demo 250k deals портфель фонд автопилот сделки демо",
        onSelect: () => onNavigate("portfolio", "summary"),
      },
      {
        id: "sec-portfolios",
        group: "section",
        icon: "📊",
        title: t("Compare portfolios", "Сравнение портфелей"),
        subtitle: t("Running books side by side: results, equity curves, open positions", "Работающие портфели рядом: результаты, кривые капитала, открытые позиции"),
        meta: "/portfolio/compare",
        keywords: "compare portfolios books positions equity curves сравнение портфели позиции кривые капитала",
        onSelect: () => onNavigate("portfolios"),
      },
      {
        id: "sec-payback",
        group: "section",
        icon: "📈",
        title: t("30D / 90D Payback & Forecast", "Окупаемость и прогноз 30/90д"),
        subtitle: t("Entry fee recovery, churn detectors & Go-Live Gate", "Окупаемость комиссий, детектор churn и Go-Live Gate"),
        meta: "/portfolio/fund/payback",
        keywords: "payback forecast breakeven fees go-live окупаемость прогноз комиссии",
        onSelect: () => onNavigate("portfolio", "payback"),
      },
      {
        id: "sec-wallet",
        group: "section",
        icon: "🦊",
        title: t("My Wallet (MetaMask SIWE)", "Мой кошелёк (MetaMask SIWE)"),
        subtitle: t("Personal Hyperliquid Mainnet / Testnet account (read-only)", "Личный счёт Hyperliquid Mainnet / Testnet (только чтение)"),
        meta: "/portfolio/wallet",
        keywords: "wallet metamask real account mainnet siwe кошелёк кошелек реальный счёт",
        onSelect: () => onNavigate("wallet"),
      },
      {
        id: "sec-spreads",
        group: "section",
        icon: "⚡",
        title: t("Cross-Exchange Spreads (8 Venues)", "Межбиржевые спреды (8 бирж)"),
        subtitle: t("Live funding arbitrage across CEX & DEX with L2 depth", "Живой арбитраж фандинга на 8 биржах и глубина стакана L2"),
        meta: "/markets/spreads",
        keywords: "radar spreads funding arb binance bybit okx lighter сканер спреды фандинг арбитраж",
        onSelect: () => onNavigate("radar", "spreads"),
      },
      {
        id: "sec-yield",
        group: "section",
        icon: "🏛",
        title: t("HIP-3 Equities & Boros Fixed Yield", "Акции HIP-3 и фикс. ставки Boros"),
        subtitle: t("Same-chain equity funding, Boros locks & Yield Stack", "Фандинг акций без мостов, Boros и сравнение с HLP"),
        meta: "/markets/yield",
        keywords: "hip3 equities stocks boros fixed yield spot perp акции сырье фикс ставки",
        onSelect: () => onNavigate("radar", "yield"),
      },
      {
        id: "sec-signals",
        group: "section",
        icon: "🐋",
        title: t("Market Signals & Whales", "Сигналы рынка и киты"),
        subtitle: t("Liquidation walls, HLP skew, book stress & L1Read oracles", "Стенки ликвидаций, перекос HLP, стресс стакана и оракулы"),
        meta: "/markets/signals",
        keywords: "signals whales liquidation hlp stress onchain alerts киты ликвидации алерты сигналы",
        onSelect: () => onNavigate("radar", "signals"),
      },
      {
        id: "sec-strategies",
        group: "section",
        icon: "🤖",
        title: t("Strategy Catalog (Live Table)", "Каталог стратегий (Таблица)"),
        subtitle: t("All sleeves, weights, APR, readiness & sparklines", "Все рукава, веса Автопилота, APR, готовность и спарклайны"),
        meta: "/strategies",
        keywords: "strategies catalog table vaults стратегии каталог витрина таблица",
        onSelect: () => onNavigate("strategies", "showcase"),
      },
      {
        id: "sec-guide",
        group: "section",
        icon: "📖",
        title: t("Plain-Language Strategy Guide", "Описание стратегий простыми словами"),
        subtitle: t("How each engine earns, trade examples & risk guards", "Как зарабатывает каждая стратегия, примеры сделок и риски"),
        meta: "/strategies/guide",
        keywords: "guide docs explain how it works гайд описание справочник как работает",
        onSelect: () => onNavigate("strategies", "guide"),
      },
      {
        id: "sec-pipeline",
        group: "section",
        icon: "🧬",
        title: t("Strategy Pipeline (0 → Live Prod)", "Конвейер стратегий (0 → Прод)"),
        subtitle: t(
          "Visual 7-stage selection funnel, OOS 1d/7d/14d holds & 3-stage capital vault (0%→6%→15%)",
          "Визуальный пайплайн отбора: T0, OOS 1д/7д/14д, CI-шлюз и 3-ступенчатая защита капитала (0%→6%→15%)",
        ),
        meta: "/strategies/pipeline",
        keywords: "pipeline funnel oos shadow sandbox core graduation alpha pool 0 prod конвейер пайплайн отбор защита капитала",
        onSelect: () => onNavigate("pipeline"),
      },
      {
        id: "sec-analytics",
        group: "section",
        icon: "📊",
        title: t("Performance & Risk Analytics", "Доходность и риски"),
        subtitle: t("Leaderboard, NAV curves, correlations & BTC beta", "Лидерборд, кривые NAV, корреляции и бета к BTC"),
        meta: "/analytics",
        keywords: "analytics risk nav sharpe correlation beta leaderboard аналитика риски графики корреляции",
        onSelect: () => onNavigate("analytics"),
      },
      {
        id: "sec-lab",
        group: "section",
        icon: "🧪",
        title: t("Testnet & Market Making (0% weight)", "Полигон Testnet и MM (0% вес)"),
        subtitle: t("Live Testnet ALO execution, attribution & κ calibration", "Боевой тест ALO на Testnet, атрибуция и калибровка κ"),
        meta: "/lab",
        keywords: "lab testnet alo mm market making sandbox полигон тестнет маркет мейкинг песочница",
        onSelect: () => onNavigate("lab", "execution"),
      },
      {
        id: "sec-research",
        group: "section",
        icon: "🔬",
        title: t("R&D Research Archive", "Лаборатория R&D (Архив)"),
        subtitle: t("Observation-only Metamodel & 52d settlement OOS study", "Наблюдательная Метамодель и 52-дневное исследование :00"),
        meta: "/lab/research",
        keywords: "research metamodel settlement oos archive исследования метамодель архив",
        onSelect: () => onNavigate("lab", "lab"),
      },
      {
        id: "sec-changelog",
        group: "section",
        icon: "✨",
        title: t("What's New · Changelog", "Что нового · История релизов"),
        subtitle: t("Visual timeline of 161+ PRs, v2.2 engine & Waves 1–3", "Таймлайн 161+ PR, архитектуры v2.2 и всех обновлений"),
        meta: "/whats-new",
        keywords: "whats new changelog releases timeline history pr updates что нового чейнджлог релизы история таймлайн обновления",
        onSelect: () => onNavigate("changelog"),
      },
      {
        id: "sec-activity",
        group: "section",
        icon: "📜",
        title: t("Activity Log", "Лог работы"),
        subtitle: t("Unified feed of trades, risk checks, jobs & deploys", "Единая лента сделок, риск-проверок, задач и деплоев"),
        meta: "/ops/activity",
        keywords: "activity log events audit feed лог события аудит лента",
        onSelect: () => onNavigate("activity"),
      },
      {
        id: "sec-api",
        group: "section",
        icon: "🔌",
        title: t("Read-Only API & Tokens", "API и токены (Read-Only)"),
        subtitle: t("Mint stats:read bearer token & explore 30+ endpoints", "Выпуск read-only токена и документация по эндпоинтам"),
        meta: "/ops/api",
        keywords: "api token bearer curl python docs endpoints апи токен документация",
        onSelect: () => onNavigate("api"),
      },
      {
        id: "sec-system",
        group: "section",
        icon: "⚙️",
        title: t("System Health & Background Jobs", "Система и фоновые задачи"),
        subtitle: t("Worker heartbeat, 21 cron jobs, SLA freshness & SHA", "Пульс воркера, 21 задача cron, свежесть данных и SHA"),
        meta: "/ops/system",
        keywords: "system worker cron jobs freshness sla sha система воркер задачи здоровье",
        onSelect: () => onNavigate("system"),
      },
    ];

    // Live open deals from payback
    const openDeals = data?.payback?.open_positions ?? [];
    for (const d of openDeals.slice(0, 30)) {
      const stratLabel = lang === "ru" ? d.strategy_label_ru : d.strategy_label_en;
      items.push({
        id: `deal-${d.strategy_id}-${d.symbol}`,
        group: "deal",
        icon: "💎",
        title: `${d.symbol} · ${stratLabel}`,
        subtitle: `${d.direction} · ${fmtUsd(d.notional_usd, 0)}`,
        meta: `${fmtPct(d.live_apr_pct, 1)} APR · ${fmtUsd(d.net_pnl_usd)}`,
        metaCls: signCls(d.net_pnl_usd),
        keywords: `${d.symbol} ${d.strategy_id} ${d.strategy_label_en} ${d.strategy_label_ru} ${d.direction} deal position сделка позиция`,
        onSelect: () => {
          if (onSelectDeal) {
            onSelectDeal(d);
          } else {
            onNavigate("portfolio", "summary");
          }
        },
      });
    }

    // Strategies catalog from STRATEGY_GUIDES
    for (const guide of STRATEGY_GUIDES) {
      items.push({
        id: `strat-${guide.id}`,
        group: "strategy",
        icon: guide.group === "sandbox" ? "🧪" : "🧭",
        title: lang === "ru" ? guide.title.ru : guide.title.en,
        subtitle: lang === "ru" ? guide.tagline.ru : guide.tagline.en,
        meta: guide.group.toUpperCase(),
        keywords: [
          guide.id,
          ...(guide.aliases ?? []),
          guide.title.en,
          guide.title.ru,
          guide.tagline.en,
          guide.tagline.ru,
        ].join(" "),
        onSelect: () => {
          if (guide.hasDetailModal && onSelectStrategy) {
            onSelectStrategy(guide.id);
          } else {
            onNavigate("strategies", "guide");
          }
        },
      });
    }

    // Quick actions
    items.push(
      ...(onTogglePro ? [{
        id: "act-mode",
        group: "action" as const,
        icon: "🎛",
        title: proMode
          ? t("Switch to Simple mode", "Переключить в Простой режим")
          : t("Switch to PRO mode", "Переключить в режим PRO"),
        subtitle: t("Toggle advanced quant columns & telemetry", "Показать или скрыть расширенные quant-метрики"),
        meta: proMode ? "PRO → Simple" : "Simple → PRO",
        keywords: "pro simple mode detail режим простой про",
        onSelect: onTogglePro,
      }] : []),
      {
        id: "act-lang",
        group: "action",
        icon: "🌐",
        title: lang === "ru" ? "Switch interface to English (EN)" : "Переключить интерфейс на русский (RU)",
        subtitle: t("Instant bilingual switch", "Мгновенное переключение языка интерфейса"),
        meta: lang === "ru" ? "RU → EN" : "EN → RU",
        keywords: "language english russian lang язык русский английский",
        onSelect: () => setLang(lang === "ru" ? "en" : "ru"),
      },
      {
        id: "act-refresh",
        group: "action",
        icon: "🔄",
        title: t("Refresh telemetry now", "Обновить данные прямо сейчас"),
        subtitle: t("Fetch latest /api/v1/overview and /api/v1/analytics", "Запросить свежие снимки overview и analytics"),
        keywords: "refresh reload sync обновить перезагрузить",
        onSelect: onRefresh,
      },
    );

    return items;
  }, [data, lang, onNavigate, onRefresh, onSelectDeal, onSelectStrategy, onTogglePro, proMode, setLang, t]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) {
      // Show compact curated set when query is empty: sections + top deals + actions
      const sections = allItems.filter((i) => i.group === "section").slice(0, 10);
      const deals = allItems.filter((i) => i.group === "deal").slice(0, 4);
      const actions = allItems.filter((i) => i.group === "action");
      return [...sections, ...deals, ...actions];
    }
    const tokens = q.split(/\s+/).filter(Boolean);
    return allItems
      .filter((item) => {
        const hay = `${item.title} ${item.subtitle ?? ""} ${item.meta ?? ""} ${item.keywords}`.toLowerCase();
        return tokens.every((tok) => hay.includes(tok));
      })
      .slice(0, 24);
  }, [allItems, query]);

  const grouped = useMemo(() => {
    const out: Array<{ group: PaletteItem["group"]; items: Array<{ item: PaletteItem; flatIndex: number }> }> = [];
    let flatIndex = 0;
    for (const grp of GROUP_ORDER) {
      const grpItems = filtered.filter((i) => i.group === grp);
      if (grpItems.length === 0) continue;
      out.push({
        group: grp,
        items: grpItems.map((item) => ({ item, flatIndex: flatIndex++ })),
      });
    }
    return out;
  }, [filtered]);

  const flatList = useMemo(() => grouped.flatMap((g) => g.items.map((x) => x.item)), [grouped]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query, open]);

  if (!open) return null;

  const selectIndex = (idx: number) => {
    const hit = flatList[idx];
    if (!hit) return;
    hit.onSelect();
    onClose();
  };

  const handleKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      onClose();
      return;
    }
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (flatList.length > 0) setActiveIdx((i) => (i + 1) % flatList.length);
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      if (flatList.length > 0) setActiveIdx((i) => (i - 1 + flatList.length) % flatList.length);
      return;
    }
    // Only intercept Enter when focus is on the search input; focused buttons (Esc, result items)
    // must keep their native Enter activation.
    if (e.key === "Enter" && e.target === inputRef.current) {
      e.preventDefault();
      selectIndex(activeIdx);
    }
  };

  return (
    <div
      className="cmdk-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      onKeyDown={handleKeyDown}
    >
      <div
        className="cmdk-dialog"
        role="dialog"
        aria-modal="true"
        aria-label={t("Quick navigation and search", "Быстрый поиск и навигация")}
        data-testid="command-palette"
      >
        <div className="cmdk-input-row">
          <span className="cmdk-search-icon" aria-hidden="true">
            🔍
          </span>
          <input
            ref={inputRef}
            type="search"
            className="cmdk-input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t(
              "Jump to section, strategy, coin, or action…",
              "Перейти в раздел, стратегию, монету или действие…",
            )}
            aria-label={t("Search sections, strategies, and deals", "Поиск разделов, стратегий и сделок")}
          />
          <button type="button" className="btn btn-sm" onClick={onClose}>
            Esc
          </button>
        </div>

        <div className="cmdk-body">
          {flatList.length === 0 ? (
            <div className="cmdk-empty muted">
              {t("Nothing matched your search.", "По вашему запросу ничего не найдено.")}
            </div>
          ) : (
            grouped.map((grp) => (
              <div key={grp.group} className="cmdk-group">
                <div className="cmdk-group-title">
                  {lang === "ru" ? GROUP_LABELS[grp.group].ru : GROUP_LABELS[grp.group].en}
                </div>
                {grp.items.map(({ item, flatIndex }) => {
                  const isActive = flatIndex === activeIdx;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={`cmdk-item ${isActive ? "cmdk-item-active" : ""}`}
                      onMouseEnter={() => setActiveIdx(flatIndex)}
                      onFocus={() => setActiveIdx(flatIndex)}
                      onClick={() => selectIndex(flatIndex)}
                    >
                      <span className="cmdk-item-icon" aria-hidden="true">
                        {item.icon}
                      </span>
                      <span className="cmdk-item-text">
                        <span className="cmdk-item-title">{item.title}</span>
                        {item.subtitle && <span className="cmdk-item-sub">{item.subtitle}</span>}
                      </span>
                      {item.meta && (
                        <span className={`cmdk-item-meta mono ${item.metaCls ?? ""}`}>{item.meta}</span>
                      )}
                    </button>
                  );
                })}
              </div>
            ))
          )}
        </div>

        <div className="cmdk-footer">
          <span className="muted">↑↓ {t("navigate", "выбор")}</span>
          <span className="muted">↵ {t("open", "открыть")}</span>
          <span className="muted">Esc {t("close", "закрыть")}</span>
        </div>
      </div>
    </div>
  );
}
