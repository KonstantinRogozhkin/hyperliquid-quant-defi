import { useCallback, useEffect, useMemo, useState } from "react";
import { useLang, type Lang } from "../i18n";
import type {
  ApiTokenCurrentResponse,
  ApiTokenIssueResponse,
  ApiTokenVerifyResponse,
  AuthSessionPayload,
} from "../types";

interface Eip1193Provider {
  request: (args: { method: string; params?: unknown[] }) => Promise<unknown>;
}

interface EndpointDoc {
  method: "GET" | "POST";
  path: string;
  auth: "public" | "optional_bearer" | "bearer_or_siwe" | "siwe_cookie" | "bearer";
  summaryEn: string;
  summaryRu: string;
  params?: string;
}

export const API_ENDPOINTS: EndpointDoc[] = [
  {
    method: "GET",
    path: "/api/v1/auth/api-token/verify",
    auth: "bearer",
    summaryEn: "Verify your read-only API token, scope (stats:read), wallet address, and expiration.",
    summaryRu: "Проверить валидность read-only токена, scope (stats:read), адрес кошелька и срок действия.",
  },
  {
    method: "GET",
    path: "/api/v1/auth/api-token/current",
    auth: "siwe_cookie",
    summaryEn: "Show the last minted read-only token again (HttpOnly cookie, same signed-in wallet only).",
    summaryRu: "Повторно показать последний выпущенный read-only токен (HttpOnly-cookie, только тому же кошельку).",
  },
  {
    method: "GET",
    path: "/api/v1/live/account",
    auth: "bearer_or_siwe",
    params: "network=mainnet|testnet, address=0x..., force=false",
    summaryEn: "Live Hyperliquid clearinghouse, spot balances, open orders, fills, and vault equities for your authorized wallet.",
    summaryRu: "Живые позиции, спот-балансы, открытые ордера, сделки и хранилища Hyperliquid для вашего авторизованного кошелька.",
  },
  {
    method: "GET",
    path: "/api/v1/overview",
    auth: "public",
    params: "include=all|summary|anomalies|scheduler|payback",
    summaryEn: "Full live desk snapshot: paper sleeves, Autopilot state, worker status, artifact freshness, and payback.",
    summaryRu: "Полный снимок деска: бумажные сливы, состояние Autopilot, статус воркера, свежесть артефактов и payback.",
  },
  {
    method: "GET",
    path: "/api/v1/analytics",
    auth: "public",
    params: "window=itd|7d|24h|since_deploy, epoch_id=...",
    summaryEn: "Unified leaderboard (Gross/Net APY, Sharpe, Max DD), daily NAV curves, readiness matrix, correlation matrix, and betas.",
    summaryRu: "Единый лидерборд (Gross/Net APY, Sharpe, Max DD), дневные кривые NAV, матрица готовности, корреляции и беты.",
  },
  {
    method: "GET",
    path: "/api/v1/payback",
    auth: "public",
    summaryEn: "Fee recovery progress, daily net carry velocity, churn detectors, and Mainnet Go-Live Gate readiness.",
    summaryRu: "Прогресс окупаемости комиссий, дневная скорость чистого carry, детектор churn и готовность к Mainnet Go-Live.",
  },
  {
    method: "GET",
    path: "/api/v1/trades",
    auth: "public",
    params: "strategy=spot_perp_paper|cross_dex_paper|cex_dex_paper|hip3_paper|stat_arb_paper|boros_paper|micro_alpha_paper|xsec_alpha_paper|xs_funding_shock_paper|xs_session_vol_paper|xs_clv_pressure_paper|xs_funding_vr_paper|listing_short_paper|promoted_alpha_pool_paper, status=closed|open|all, limit=100, window=itd|7d|24h|since_deploy, epoch_id=...",
    summaryEn: "Normalized trade journal across 14 paper strategies: entry/exit APR, fees, hold_hours, MAE/MFE bps, payback flag, and exit_reason.",
    summaryRu: "Нормализованный журнал сделок по 14 paper-стратегиям: APR входа/выхода, комиссии, время удержания, MAE/MFE, окупаемость и причина закрытия.",
  },
  {
    method: "GET",
    path: "/api/v1/promoted-alphas",
    auth: "public",
    summaryEn: "Daily-replenished promoted neutral alpha pool roster, per-model live paper attribution, tiers (Shadow/Sandbox/Core), quarantine status, and internal netting.",
    summaryRu: "Ежедневно пополняемый реестр отобранных нейтральных альф: живые метрики каждой модели, уровни (Shadow/Sandbox/Core), карантин и внутренний неттинг.",
  },
  {
    method: "GET",
    path: "/api/v1/trades/{trade_id}/timeline",
    auth: "public",
    summaryEn: "Hourly mark-to-market lifecycle timeline (APR, cumulative funding, fees, and net P&L snapshots) for a specific trade.",
    summaryRu: "Почасовой timeline конкретной сделки: динамика APR, накопленного фандинга, комиссий и чистого P&L от входа до выхода.",
  },
  {
    method: "GET",
    path: "/api/v1/positions/spread-history",
    auth: "public",
    params: "strategy_id=hip3_paper|cex_dex_paper|cross_dex_paper|stat_arb_paper|spot_perp_paper|autopilot, symbol=NATGAS|xyz:NVDA/xyz:AVGO|BTC (CTA)",
    summaryEn: "Hourly price history of both legs of an open paper position plus the spread between them (bps), entry marks and data sources.",
    summaryRu: "Почасовая история цен обеих ног открытой paper-позиции и спреда между ними (б.п.), цены входа и источники данных.",
  },
  {
    method: "GET",
    path: "/api/v1/scanner/pair-history",
    auth: "public",
    params: "kind=hip3|spot_perp, base=GOOGL|HYPE, short=xyz:GOOGL, long=io:GOOGL, source=persistence|live",
    summaryEn: "7-day history behind a Market Radar row: hourly prices of both legs and their basis (bps), hourly realized funding per leg and net carry APR, and the HIP-3 scanner's own 30-min history.",
    summaryRu: "История за 7 дней по строке сканера: почасовые цены обеих ног и базис (б.п.), почасовой фактический фандинг по ногам и чистый кэри APR, а также 30-минутная история самого сканера HIP-3.",
  },
  {
    method: "GET",
    path: "/api/v1/diagnostics/doctor",
    auth: "public",
    params: "window=24h|7d|itd|since_deploy, epoch_id=...",
    summaryEn: "Automated quant health audit: 12 system invariants (INV-01..INV-12), anomaly list, MM calibration, and Testnet ALO diagnostics.",
    summaryRu: "Автоматический квантовый аудит здоровья: 12 системных инвариантов (INV-01..INV-12), аномалии, MM и диагностика Testnet ALO.",
  },
  {
    method: "GET",
    path: "/api/v1/diagnostics/gates",
    auth: "public",
    params: "window=24h|7d|itd|since_deploy, limit=10, epoch_id=...",
    summaryEn: "Opportunity-cost report: gate rejection counts, counterfactual 24h shadow outcomes, and top rejected high-APR signals.",
    summaryRu: "Отчёт по упущенным возможностям: счётчики отказов по фильтрам, shadow-исходы за 24ч и топ отклонённых высокодоходных сигналов.",
  },
  {
    method: "GET",
    path: "/api/v1/autopilot/attribution",
    auth: "public",
    params: "window=itd|7d|24h|since_deploy, epoch_id=...",
    summaryEn: "Autopilot P&L bridge by sleeve, reconciliation waterfall, rebalance log with turnover/costs, look-through idle cash & HLP, and correlations.",
    summaryRu: "Разбор P&L Autopilot по сливам, сверка атрибуции, лог ребалансов, сквозная (look-through) аллокация кэша/HLP и корреляции.",
  },
  {
    method: "GET",
    path: "/api/v1/live/reconciliation-bridge",
    auth: "public",
    params: "window=7d|24h|itd|since_deploy, epoch_id=...",
    summaryEn: "Paper-vs-Testnet execution reconciliation bridge: fill drift, slippage delta, circuit-breaker state, and order audit parity.",
    summaryRu: "Мост сверки paper vs Testnet: расхождения исполнений, дельта проскальзывания, статус circuit breaker и аудит ордеров.",
  },
  {
    method: "GET",
    path: "/api/v1/mm/diagnostics",
    auth: "public",
    summaryEn: "Market-making calibration freshness, T-KAN alpha IC, adverse-selection pause reasons, and half-spread diagnostics per symbol.",
    summaryRu: "Диагностика маркет-мейкинга: свежесть калибровки, T-KAN alpha IC, причины пауз adverse selection и полуспреды по символам.",
  },
  {
    method: "GET",
    path: "/api/v1/v2/architecture",
    auth: "public",
    summaryEn: "Read-only Architecture v2.1/v2.2 telemetry summary: SQLite WAL OrderLedger status, WS MarketDataBus freshness, LowLatency runner, Unified Portfolio Optimizer & Central Treasury, and Shadow Runner promotion reports.",
    summaryRu: "Read-only сводка архитектуры v2.1/v2.2: статус SQLite WAL OrderLedger, свежесть WS MarketDataBus, LowLatency-раннер, Unified Portfolio Optimizer & Central Treasury и отчёты Shadow Runner.",
  },
  {
    method: "GET",
    path: "/api/v1/risk/stress",
    auth: "public",
    summaryEn: "Per-venue margin headroom % and 6 deterministic stress scenarios (BTC +/-20%, Alts -35%, Funding inversion, HLP lockup, USDT0 depeg).",
    summaryRu: "Запас маржи по биржам (%) и 6 стресс-сценариев (BTC +/-20%, альты -35%, инверсия фандинга, лок HLP, депег USDT0).",
  },
  {
    method: "GET",
    path: "/api/v1/autopilot",
    auth: "public",
    summaryEn: "Raw Capital Autopilot state, recent NAV ticks (up to 200), and rebalance history (up to 100).",
    summaryRu: "Состояние Capital Autopilot, последние тики NAV (до 200) и история ребалансировок (до 100).",
  },
  {
    method: "GET",
    path: "/api/v1/portfolios",
    auth: "public",
    summaryEn: "Every running portfolio side by side: results vs Tier-0, daily equity curves, status and the positions open now.",
    summaryRu: "Все работающие портфели рядом: результаты против Tier-0, дневные кривые капитала, статус и открытые сейчас позиции.",
  },
  {
    method: "GET",
    path: "/api/v1/portfolios/live",
    auth: "public",
    summaryEn: "Open P&L, equity and position marks at live prices from the market-data daemon, with how fresh those prices are.",
    summaryRu: "Открытый P&L, капитал и цены позиций по живым ценам из демона рыночных данных, с указанием, насколько свежи эти цены.",
  },
  {
    method: "GET",
    path: "/api/v1/portfolios/{portfolio_id}",
    auth: "public",
    summaryEn: "One fund portfolio in full (autopilot or pf_<id>): results and curve, open positions, limits, minute risk watch, recent ticks and rebalances.",
    summaryRu: "Один портфель фонда целиком (autopilot или pf_<id>): результаты и кривая, открытые позиции, лимиты, минутный риск-контроль, последние тики и ребалансы.",
  },
  {
    method: "GET",
    path: "/api/v1/spot-perp",
    auth: "public",
    summaryEn: "Spot+Perp delta-neutral sleeve state, latest funding scanner snapshot, recent ticks, and trades.",
    summaryRu: "Состояние дельта-нейтрального слива Spot+Perp, последний скан фандинга, тики и журнал сделок.",
  },
  {
    method: "GET",
    path: "/api/v1/metamodel/positions",
    auth: "public",
    summaryEn: "Active paper positions and metadata for the cross-venue Metamodel allocator.",
    summaryRu: "Активные бумажные позиции и метаданные кросс-биржевого Metamodel аллокатора.",
  },
  {
    method: "GET",
    path: "/api/v1/hip3/persistence",
    auth: "public",
    summaryEn: "HIP-3 builder arbitrage, Boros fixed-rate lock snapshot, HyperEVM yield stack, and frontier persistence history.",
    summaryRu: "Арбитраж HIP-3 билдеров, снапшот фиксированных ставок Boros, HyperEVM yield stack и история персистентности.",
  },
  {
    method: "GET",
    path: "/api/v1/attribution",
    auth: "public",
    summaryEn: "BTC-deconfounded Testnet post-trade attribution, recent Testnet execution audits, risk probe, and MM session calibration.",
    summaryRu: "Пост-трейд атрибуция Testnet (с очисткой от BTC), последние аудиты исполнений, риск-проба и сессия калибровки MM.",
  },
  {
    method: "GET",
    path: "/api/v1/events/latest",
    auth: "public",
    summaryEn: "Latest on-chain event alpha snapshot (whale flows, liquidations) and HyperEVM DeFi lending rates.",
    summaryRu: "Последний снапшот ончейн-событий (потоки китов, ликвидации) и ставок HyperEVM DeFi.",
  },
  {
    method: "GET",
    path: "/api/v1/strategies/{strategy_id}",
    auth: "public",
    summaryEn: "Detailed strategy tear-sheet: mandate, summary metrics, daily gross/net share price series, positions, and liquidity ladder.",
    summaryRu: "Детальная карточка стратегии: мандат, сводные метрики, дневная кривая gross/net share price, позиции и лестница ликвидности.",
  },
  {
    method: "GET",
    path: "/api/v1/strategies/{strategy_id}/export.csv",
    auth: "public",
    summaryEn: "Download daily gross/net share price and return history for a strategy as CSV.",
    summaryRu: "Выгрузка дневной истории gross/net share price и доходности выбранной стратегии в формате CSV.",
  },
  {
    method: "GET",
    path: "/api/v1/updates",
    auth: "public",
    params: "strategy_id=..., limit=50",
    summaryEn: "Chronological feed of strategy updates, rebalances, and notable operational events.",
    summaryRu: "Хронологическая лента обновлений по стратегиям, ребалансировок и значимых событий деска.",
  },
  {
    method: "GET",
    path: "/api/v1/activity",
    auth: "public",
    params: "limit=500 (max 2000)",
    summaryEn:
      "Unified Activity Log: every recorded system action (testnet executor cycles, MM orders, circuit breaker, scheduler job runs, rebalances, paper trades, deploys) newest first, with level/category/mode counts.",
    summaryRu:
      "Единый лог работы: все записанные действия системы (циклы testnet-исполнителя, ордера MM, стоп-кран, запуски job планировщика, ребалансы, paper-сделки, деплой) от новых к старым, со счётчиками по уровню/категории/режиму.",
  },
  {
    method: "GET",
    path: "/api/v1/live/arb-spreads",
    auth: "public",
    params: "min_day_vol_usd=250000, min_oi_usd=0, limit=80, include_cross_venue=false, force=false",
    summaryEn: "Live cross-exchange funding arbitrage spreads across 17 venues: Hyperliquid, Binance, Bybit, OKX, Gate.io, Bitget, MEXC, Kraken Futures, Deribit USDC, Phemex, Lighter, Extended, Aster, dYdX v4, Paradex, Variational, and GRVT.",
    summaryRu: "Живые кросс-биржевые спреды фандинга по 17 площадкам: Hyperliquid, Binance, Bybit, OKX, Gate.io, Bitget, MEXC, Kraken Futures, Deribit USDC, Phemex, Lighter, Extended, Aster, dYdX v4, Paradex, Variational и GRVT.",
  },
  {
    method: "GET",
    path: "/api/v1/live/arb-depth",
    auth: "public",
    params: "coin=BTC, venue=bybit, clip_usd=10000, short_hl=true, force=false",
    summaryEn: "Executable L2 order-book depth, VWAP slippage, and executable entry basis for a coin/venue pair.",
    summaryRu: "Исполнимая глубина стакана L2, VWAP-проскальзывание и реальный базис входа для выбранной монеты и биржи.",
  },
  {
    method: "GET",
    path: "/api/v1/live/arb-history",
    auth: "public",
    params: "coin=BTC, venue=bybit|v1:v2, short_hl=true, force=false",
    summaryEn: "7-day hourly two-leg prices, entry basis spread (bps), and realized net funding APR history for an HL-anchored or cross-venue (v1:v2) arbitrage pair.",
    summaryRu: "7-дневная почасовая история цен обеих ног, базисного спреда (bps) и реализованного чистого фандинга APR для пары с HL или кросс-площадочной пары (v1:v2).",
  },
  {
    method: "GET",
    path: "/api/v1/metrics",
    auth: "optional_bearer",
    summaryEn: "Prometheus / OpenMetrics text exposition for Grafana dashboards and Alertmanager rules (supports optional Bearer auth when HL_METRICS_BEARER_TOKEN is configured).",
    summaryRu: "Экспорт метрик в формате Prometheus / OpenMetrics для Grafana и алертов (поддерживает опциональный Bearer-токен при заданном HL_METRICS_BEARER_TOKEN).",
  },
  {
    method: "GET",
    path: "/api/v1/scheduler/status",
    auth: "public",
    summaryEn: "Background worker heartbeat, build SHA, and per-job SLA freshness status.",
    summaryRu: "Пульс фонового воркера, build SHA и статус свежести всех фоновых задач.",
  },
  {
    method: "GET",
    path: "/api/v1/build-info.json",
    auth: "public",
    summaryEn: "Deployed backend/frontend build metadata: immutable git commit SHA and build timestamp.",
    summaryRu: "Метаданные текущей сборки в проде: иммутабельный git commit SHA и время билда.",
  },
  {
    method: "GET",
    path: "/api/v1/healthz",
    auth: "public",
    summaryEn: "Lightweight liveness probe returning service health and build SHA.",
    summaryRu: "Лёгкий health-check эндпоинт со статусом сервиса и SHA сборки.",
  },
];

function getEthereumProvider(): Eip1193Provider | null {
  if (typeof window === "undefined") return null;
  const eth = (window as unknown as { ethereum?: Eip1193Provider }).ethereum;
  return eth && typeof eth.request === "function" ? eth : null;
}

function buildSiweMessage(params: {
  domain: string;
  address: string;
  uri: string;
  chainId: number;
  nonce: string;
  issuedAt: string;
  expirationTime: string;
}): string {
  return [
    `${params.domain} wants you to sign in with your Ethereum account:`,
    params.address,
    "",
    "Sign in to Hyperliquid Quant DeFi Live Desk (read-only API token & portfolio stats, zero gas).",
    "",
    `URI: ${params.uri}`,
    "Version: 1",
    `Chain ID: ${params.chainId}`,
    `Nonce: ${params.nonce}`,
    `Issued At: ${params.issuedAt}`,
    `Expiration Time: ${params.expirationTime}`,
  ].join("\n");
}

function parseChainId(raw: unknown): number {
  if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) return Math.floor(raw);
  if (typeof raw === "string") {
    const s = raw.trim();
    const parsed = s.startsWith("0x") ? Number.parseInt(s, 16) : Number.parseInt(s, 10);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  return 1;
}

async function copyText(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fallback below
    }
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "true");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

function escapeMarkdownTableCell(value: string): string {
  return value.replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
}

export function buildApiDocsMarkdown(baseUrl: string, lang: Lang, token?: string | null): string {
  const cleanBase = baseUrl.replace(/\/+$/, "");
  const tok = token?.trim() || "<YOUR_READ_ONLY_TOKEN>";
  const isRu = lang === "ru";

  const lines: string[] = [
    isRu ? "# Hyperliquid Quant DeFi — Read-Only API Документация" : "# Hyperliquid Quant DeFi — Read-Only API Reference",
    "",
    isRu
      ? `Базовый URL: \`${cleanBase}\``
      : `Base URL: \`${cleanBase}\``,
    "",
    isRu ? "## 1. Авторизация (Read-Only Bearer Token)" : "## 1. Authentication (Read-Only Bearer Token)",
    "",
    isRu
      ? "Токен выдаётся после входа через MetaMask (SIWE, `personal_sign`, без газа) и имеет права **только на чтение статистики (`scope: stats:read`)** — никаких торговых операций или доступа к приватным ключам."
      : "Tokens are minted after MetaMask SIWE authentication (`personal_sign`, zero gas) and carry **read-only statistics permissions (`scope: stats:read`)** — zero trading actions or private key access.",
    "",
    "```bash",
    `export HL_API_TOKEN="${tok}"`,
    "",
    isRu ? "# Проверка токена" : "# Verify token",
    `curl -fsS -H "Authorization: Bearer $HL_API_TOKEN" "${cleanBase}/api/v1/auth/api-token/verify"`,
    "",
    isRu ? "# Чтение живого аккаунта Hyperliquid (Mainnet)" : "# Read live Hyperliquid account (Mainnet)",
    `curl -fsS -H "Authorization: Bearer $HL_API_TOKEN" "${cleanBase}/api/v1/live/account?network=mainnet"`,
    "```",
    "",
    isRu ? "## 2. Быстрый старт на Python (`httpx`)" : "## 2. Python Quick-Start (`httpx`)",
    "",
    "```python",
    "import httpx",
    "",
    `BASE_URL = "${cleanBase}"`,
    `TOKEN = "${tok}"`,
    'headers = {"Authorization": f"Bearer {TOKEN}"}',
    "",
    "with httpx.Client(base_url=BASE_URL, headers=headers, timeout=15.0) as client:",
    '    verify = client.get("/api/v1/auth/api-token/verify").json()',
    '    account = client.get("/api/v1/live/account", params={"network": "mainnet"}).json()',
    '    analytics = client.get("/api/v1/analytics").json()',
    '    trades = client.get("/api/v1/trades", params={"status": "closed", "limit": 50}).json()',
    '    doctor = client.get("/api/v1/diagnostics/doctor", params={"window": "24h"}).json()',
    '    gates = client.get("/api/v1/diagnostics/gates", params={"window": "24h"}).json()',
    '    attribution = client.get("/api/v1/autopilot/attribution").json()',
    '    mm_diag = client.get("/api/v1/mm/diagnostics").json()',
    '    recon = client.get("/api/v1/live/reconciliation-bridge", params={"window": "7d"}).json()',
    '    stress = client.get("/api/v1/risk/stress").json()',
    "```",
    "",
    isRu ? "## 3. Эндпоинты (Read-Only)" : "## 3. Read-Only Endpoints",
    "",
    isRu
      ? "| Метод | Путь | Авторизация | Параметры | Описание |"
      : "| Method | Path | Auth | Query Params | Description |",
    "| --- | --- | --- | --- | --- |",
  ];

  for (const ep of API_ENDPOINTS) {
    const authLabel =
      ep.auth === "bearer"
        ? "Bearer `hlro_...`"
        : ep.auth === "bearer_or_siwe"
          ? "Bearer `hlro_...` / SIWE"
          : ep.auth === "siwe_cookie"
            ? "SIWE Cookie"
            : ep.auth === "optional_bearer"
              ? isRu
                ? "Публичный / опц. Bearer (`HL_METRICS_BEARER_TOKEN`)"
                : "Public / Optional Bearer (`HL_METRICS_BEARER_TOKEN`)"
              : isRu
                ? "Публичный (Read-Only)"
                : "Public (Read-Only)";
    const desc = escapeMarkdownTableCell(isRu ? ep.summaryRu : ep.summaryEn);
    const params = ep.params ? `\`${escapeMarkdownTableCell(ep.params)}\`` : "—";
    lines.push(
      `| \`${escapeMarkdownTableCell(ep.method)}\` | \`${escapeMarkdownTableCell(ep.path)}\` | ${escapeMarkdownTableCell(authLabel)} | ${params} | ${desc} |`,
    );
  }

  lines.push(
    "",
    isRu ? "## 4. Примеры запросов (`curl`)" : "## 4. Example Requests (`curl`)",
    "",
    "```bash",
    isRu ? "# Сводка и аналитика портфеля" : "# Portfolio overview & analytics leaderboard",
    `curl -fsS "${cleanBase}/api/v1/overview"`,
    `curl -fsS "${cleanBase}/api/v1/analytics"`,
    "",
    isRu ? "# Журнал сделок, timeline и квантовая диагностика" : "# Trade journal, timeline & quant diagnostics",
    `curl -fsS "${cleanBase}/api/v1/trades?status=closed&limit=100"`,
    `curl -fsS "${cleanBase}/api/v1/diagnostics/doctor?window=24h"`,
    `curl -fsS "${cleanBase}/api/v1/diagnostics/gates?window=24h"`,
    `curl -fsS "${cleanBase}/api/v1/mm/diagnostics"`,
    `curl -fsS "${cleanBase}/api/v1/live/reconciliation-bridge?window=7d"`,
    "",
    isRu ? "# Разбор P&L Autopilot, стресс-тесты и CSV-выгрузка стратегии" : "# Autopilot attribution, stress tests & strategy CSV export",
    `curl -fsS "${cleanBase}/api/v1/autopilot/attribution"`,
    `curl -fsS "${cleanBase}/api/v1/risk/stress"`,
    `curl -fsS "${cleanBase}/api/v1/strategies/autopilot/export.csv"`,
    "",
    isRu ? "# Prometheus-метрики и информация о сборке" : "# Prometheus metrics & build metadata",
    `curl -fsS "${cleanBase}/api/v1/metrics"`,
    `curl -fsS "${cleanBase}/api/v1/build-info.json"`,
    "```",
    "",
  );
  return lines.join("\n");
}

export function ApiWorkspace({
  walletSession,
  onSessionChange,
}: {
  walletSession: AuthSessionPayload | null;
  onSessionChange?: (session: AuthSessionPayload | null) => void;
}) {
  const { lang, t } = useLang();
  const [session, setSession] = useState<AuthSessionPayload | null>(walletSession);
  const [authBusy, setAuthBusy] = useState(false);
  const [tokenBusy, setTokenBusy] = useState(false);
  const [verifyBusy, setVerifyBusy] = useState(false);
  const [ttlDays, setTtlDays] = useState<number>(30);
  const [issuedToken, setIssuedToken] = useState<ApiTokenIssueResponse | null>(null);
  const [showToken, setShowToken] = useState<boolean>(false);
  const [verifyResult, setVerifyResult] = useState<ApiTokenVerifyResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copiedToken, setCopiedToken] = useState<boolean>(false);
  const [copiedDocs, setCopiedDocs] = useState<boolean>(false);

  const hasEthereum = getEthereumProvider() !== null;
  const originUrl = typeof window !== "undefined" && window.location?.origin ? window.location.origin : "https://hl.rogozhkin.com";

  useEffect(() => {
    if (walletSession !== null) {
      setSession(walletSession);
    }
  }, [walletSession]);

  useEffect(() => {
    if (walletSession !== null) return;
    let active = true;
    void fetch("/api/v1/auth/session", { cache: "no-store" })
      .then((res) => (res.ok ? (res.json() as Promise<AuthSessionPayload>) : null))
      .then((doc) => {
        if (!active || !doc) return;
        setSession(doc);
        onSessionChange?.(doc);
      })
      .catch(() => {
        // Keep unauthenticated default
      });
    return () => {
      active = false;
    };
  }, [walletSession, onSessionChange]);

  // Restore the last minted token after a reload. The backend keeps it in an HttpOnly cookie and
  // returns it only to a SIWE session of the same wallet — nothing is written to localStorage.
  const sessionAddress = session?.authenticated ? (session.address ?? null) : null;
  useEffect(() => {
    if (!sessionAddress) {
      setIssuedToken(null);
      setVerifyResult(null);
      setShowToken(false);
      return;
    }
    let active = true;
    void fetch("/api/v1/auth/api-token/current", { cache: "no-store", credentials: "same-origin" })
      .then((res) => (res.ok ? (res.json() as Promise<ApiTokenCurrentResponse>) : null))
      .then((doc) => {
        if (!active) return;
        setIssuedToken((prev) => {
          if (prev && prev.address.toLowerCase() === sessionAddress.toLowerCase()) return prev;
          if (!doc || !doc.present) return null;
          const { present: _present, ...tok } = doc;
          return tok;
        });
      })
      .catch(() => {
        // Keep whatever is already shown
      });
    return () => {
      active = false;
    };
  }, [sessionAddress]);

  const docsMarkdown = useMemo(
    () => buildApiDocsMarkdown(originUrl, lang, issuedToken?.token ?? null),
    [originUrl, lang, issuedToken?.token],
  );

  const previewMarkdown = useMemo(
    () =>
      buildApiDocsMarkdown(
        originUrl,
        lang,
        issuedToken ? (showToken ? issuedToken.token : issuedToken.token_preview) : null,
      ),
    [originUrl, lang, issuedToken, showToken],
  );

  const handleSignIn = useCallback(async () => {
    const provider = getEthereumProvider();
    if (!provider) {
      setErrorMsg(
        t(
          "MetaMask / EIP-1193 wallet extension not detected in this browser.",
          "Расширение MetaMask / EIP-1193 не найдено в этом браузере.",
        ),
      );
      return;
    }
    setAuthBusy(true);
    setErrorMsg(null);
    try {
      const accounts = (await provider.request({ method: "eth_requestAccounts" })) as string[];
      const selected = Array.isArray(accounts) && accounts[0] ? String(accounts[0]) : "";
      if (!selected) {
        throw new Error(t("No wallet account returned by MetaMask.", "MetaMask не вернул адрес кошелька."));
      }
      const chainRaw = await provider.request({ method: "eth_chainId" });
      const chainId = parseChainId(chainRaw);

      const nonceRes = await fetch(`/api/v1/auth/nonce?chain_id=${chainId}`, { cache: "no-store" });
      if (!nonceRes.ok) {
        throw new Error(t(`Failed to obtain SIWE nonce (HTTP ${nonceRes.status})`, `Не удалось получить SIWE nonce (HTTP ${nonceRes.status})`));
      }
      const nonceDoc = (await nonceRes.json()) as {
        nonce: string;
        domain: string;
        uri: string;
        chain_id: number;
        issued_at: string;
        expiration_time: string;
      };
      const message = buildSiweMessage({
        domain: nonceDoc.domain,
        address: selected,
        uri: nonceDoc.uri,
        chainId: nonceDoc.chain_id || chainId,
        nonce: nonceDoc.nonce,
        issuedAt: nonceDoc.issued_at,
        expirationTime: nonceDoc.expiration_time,
      });
      const signature = (await provider.request({
        method: "personal_sign",
        params: [message, selected],
      })) as string;

      const verifyRes = await fetch("/api/v1/auth/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ address: selected, message, signature }),
      });
      if (!verifyRes.ok) {
        const errBody = (await verifyRes.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(errBody?.detail || t(`SIWE verification failed (HTTP ${verifyRes.status})`, `Ошибка проверки SIWE (HTTP ${verifyRes.status})`));
      }
      const sess = (await verifyRes.json()) as AuthSessionPayload;
      setSession(sess);
      onSessionChange?.(sess);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setAuthBusy(false);
    }
  }, [onSessionChange, t]);

  const handleGenerateToken = useCallback(async () => {
    setTokenBusy(true);
    setErrorMsg(null);
    setVerifyResult(null);
    setCopiedToken(false);
    try {
      const res = await fetch("/api/v1/auth/api-token", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ttl_days: ttlDays }),
      });
      if (!res.ok) {
        const errBody = (await res.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(errBody?.detail || t(`Token generation failed (HTTP ${res.status})`, `Ошибка генерации токена (HTTP ${res.status})`));
      }
      const doc = (await res.json()) as ApiTokenIssueResponse;
      setIssuedToken(doc);
      setShowToken(true);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setTokenBusy(false);
    }
  }, [ttlDays, t]);

  const handleVerifyToken = useCallback(async () => {
    if (!issuedToken?.token) return;
    setVerifyBusy(true);
    setErrorMsg(null);
    try {
      const res = await fetch("/api/v1/auth/api-token/verify", {
        cache: "no-store",
        headers: { Authorization: `Bearer ${issuedToken.token}` },
      });
      if (!res.ok) {
        const errBody = (await res.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(errBody?.detail || t(`Token verification failed (HTTP ${res.status})`, `Ошибка проверки токена (HTTP ${res.status})`));
      }
      const doc = (await res.json()) as ApiTokenVerifyResponse;
      setVerifyResult(doc);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setVerifyBusy(false);
    }
  }, [issuedToken, t]);

  const handleLogout = useCallback(async () => {
    setErrorMsg(null);
    try {
      await fetch("/api/v1/auth/logout", { method: "POST" });
    } catch {
      // ignore
    }
    const emptySess: AuthSessionPayload = {
      authenticated: false,
      address: null,
      is_admin: false,
      admin_lock_enabled: Boolean(session?.admin_lock_enabled),
      expires_at_utc: null,
      available_accounts: [],
    };
    setSession(emptySess);
    setIssuedToken(null);
    setVerifyResult(null);
    setShowToken(false);
    onSessionChange?.(emptySess);
  }, [onSessionChange, session?.admin_lock_enabled]);

  const handleCopyToken = useCallback(async () => {
    if (!issuedToken?.token) return;
    const ok = await copyText(issuedToken.token);
    if (ok) {
      setCopiedToken(true);
      window.setTimeout(() => setCopiedToken(false), 2500);
    }
  }, [issuedToken]);

  const handleCopyDocs = useCallback(async () => {
    const ok = await copyText(docsMarkdown);
    if (ok) {
      setCopiedDocs(true);
      window.setTimeout(() => setCopiedDocs(false), 2500);
    }
  }, [docsMarkdown]);

  const handleDownloadDocs = useCallback(() => {
    const blob = new Blob([docsMarkdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "hyperliquid-quant-defi-api.md";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, [docsMarkdown]);

  return (
    <div className="stack" data-testid="api-workspace">
      <section className="card" style={{ padding: "16px" }}>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
          <div>
            <h2 className="section-title">
              {t("Read-Only API Access & Token", "Read-Only доступ к API и токен")}
            </h2>
            <div className="section-sub">
              {t(
                "Sign in with MetaMask (SIWE, zero gas) to mint a read-only bearer token (scope: stats:read) for reading your portfolio & telemetry.",
                "Авторизуйтесь через MetaMask (SIWE, без газа), чтобы сгенерировать read-only токен (scope: stats:read) для чтения статистики.",
              )}
            </div>
          </div>
          <span className="pill pill-info">{t("Scope: stats:read (Read-Only)", "Права: stats:read (только чтение)")}</span>
        </div>

        {errorMsg && (
          <div className="error-box" role="alert" style={{ marginTop: 12 }}>
            {errorMsg}
          </div>
        )}

        {!session?.authenticated ? (
          <div style={{ marginTop: 14, display: "flex", flexWrap: "wrap", alignItems: "center", gap: 12 }}>
            <button
              type="button"
              className="btn"
              disabled={authBusy}
              onClick={() => void handleSignIn()}
            >
              {authBusy
                ? t("Signing in with MetaMask...", "Подпись в MetaMask...")
                : t("🦊 Sign In with MetaMask (Read-Only)", "🦊 Войти через MetaMask (Read-Only)")}
            </button>
            {!hasEthereum && (
              <span className="muted" style={{ fontSize: "0.85rem" }}>
                {t(
                  "Install MetaMask or an EIP-1193 wallet to sign in.",
                  "Установите MetaMask или другой EIP-1193 кошелёк для входа.",
                )}
              </span>
            )}
          </div>
        ) : (
          <div style={{ marginTop: 14, display: "flex", flexDirection: "column", gap: 12 }}>
            <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 10 }}>
              <span className="pill pill-ok">
                {t("Connected:", "Подключён:")} {session.address}
              </span>
              {session.expires_at_utc && (
                <span className="muted" style={{ fontSize: "0.85rem" }}>
                  {t("Session expires:", "Сессия до:")} {session.expires_at_utc}
                </span>
              )}
              <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: "0.85rem" }}>
                <span className="muted">{t("Token TTL:", "Срок токена:")}</span>
                <select
                  className="select"
                  aria-label={t("Token TTL", "Срок токена")}
                  value={ttlDays}
                  onChange={(e) => setTtlDays(Number(e.target.value))}
                >
                  <option value={7}>{t("7 days", "7 дней")}</option>
                  <option value={30}>{t("30 days", "30 дней")}</option>
                  <option value={90}>{t("90 days", "90 дней")}</option>
                </select>
              </label>
              <button
                type="button"
                className="btn"
                disabled={tokenBusy}
                onClick={() => void handleGenerateToken()}
              >
                {tokenBusy
                  ? t("Generating...", "Генерация...")
                  : issuedToken
                    ? t("🔄 Regenerate Read-Only Token", "🔄 Перегенерировать токен")
                    : t("🔑 Generate Read-Only Token", "🔑 Сгенерировать Read-Only токен")}
              </button>
              <button type="button" className="btn btn-sm" onClick={() => void handleLogout()}>
                {t("Sign Out", "Выйти")}
              </button>
            </div>

            {issuedToken && (
              <div
                className="card"
                data-testid="issued-token-box"
                style={{ padding: "12px 14px", background: "rgba(15, 23, 42, 0.55)" }}
              >
                <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                  <strong style={{ fontSize: "0.9rem" }}>
                    {t("Your Read-Only API Token", "Ваш Read-Only API токен")} ({issuedToken.scope})
                  </strong>
                  <span className="muted" style={{ fontSize: "0.8rem" }}>
                    {t("Expires:", "Истекает:")} {issuedToken.expires_at_utc}
                  </span>
                </div>
                <div style={{ marginTop: 8, display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
                  <code
                    data-testid="api-token-value"
                    style={{
                      padding: "6px 10px",
                      borderRadius: 6,
                      background: "rgba(0,0,0,0.35)",
                      fontFamily: "var(--mono, monospace)",
                      fontSize: "0.85rem",
                      wordBreak: "break-all",
                      flex: "1 1 320px",
                    }}
                  >
                    {showToken ? issuedToken.token : issuedToken.token_preview}
                  </code>
                  <button type="button" className="btn btn-sm" onClick={() => setShowToken((v) => !v)}>
                    {showToken ? t("Hide", "Скрыть") : t("Show", "Показать")}
                  </button>
                  <button type="button" className="btn btn-sm" onClick={() => void handleCopyToken()}>
                    {copiedToken ? t("✓ Copied", "✓ Скопировано") : t("📋 Copy Token", "📋 Копировать токен")}
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={verifyBusy}
                    onClick={() => void handleVerifyToken()}
                  >
                    {verifyBusy ? t("Checking...", "Проверка...") : t("Verify", "Проверить")}
                  </button>
                </div>
                <div className="muted" style={{ marginTop: 6, fontSize: "0.8rem" }}>
                  {t(
                    "Kept in a secure HttpOnly cookie (never in localStorage) until it expires or you sign out — it is shown again after a page reload while you are signed in with this wallet.",
                    "Хранится в защищённой HttpOnly-cookie (не в localStorage) до истечения срока или выхода — после обновления страницы токен снова виден, пока вы вошли этим кошельком.",
                  )}
                </div>
                {verifyResult && (
                  <div className="pill pill-ok" style={{ marginTop: 8, display: "inline-block" }}>
                    {t("Token valid", "Токен валиден")} · {verifyResult.scope} · {verifyResult.address}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </section>

      <section className="card" style={{ padding: "16px" }}>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
          <div>
            <h2 className="section-title">
              {t("API Documentation & Markdown Reference", "Документация API и экспорт в Markdown")}
            </h2>
            <div className="section-sub">
              {t(
                "Copy all read-only API instructions, endpoint contracts, curl & Python snippets as Markdown with one click.",
                "Скопируйте все инструкции по API, список эндпоинтов, примеры curl и Python в формате Markdown одной кнопкой.",
              )}
            </div>
          </div>
          <div className="controls">
            <button type="button" className="btn" onClick={() => void handleCopyDocs()}>
              {copiedDocs ? t("✓ Docs Copied (.md)", "✓ Доки скопированы (.md)") : t("📋 Copy Docs (.md)", "📋 Скопировать доки (.md)")}
            </button>
            <button type="button" className="btn btn-sm" onClick={handleDownloadDocs}>
              {t("⬇ Download .md", "⬇ Скачать .md")}
            </button>
          </div>
        </div>

        <div className="table-wrap" style={{ marginTop: 14 }}>
          <table>
            <thead>
              <tr>
                <th>{t("Method", "Метод")}</th>
                <th>{t("Endpoint", "Эндпоинт")}</th>
                <th>{t("Auth", "Доступ")}</th>
                <th>{t("Query Params", "Параметры")}</th>
                <th>{t("Description", "Описание")}</th>
              </tr>
            </thead>
            <tbody>
              {API_ENDPOINTS.map((ep) => (
                <tr key={ep.path}>
                  <td>
                    <code>{ep.method}</code>
                  </td>
                  <td>
                    <code>{ep.path}</code>
                  </td>
                  <td>
                    {ep.auth === "bearer"
                      ? "Bearer"
                      : ep.auth === "bearer_or_siwe"
                        ? "Bearer / SIWE"
                        : ep.auth === "siwe_cookie"
                          ? "SIWE"
                          : ep.auth === "optional_bearer"
                            ? t("Public / Opt. Bearer", "Публичный / опц. Bearer")
                            : t("Public", "Публичный")}
                  </td>
                  <td className="muted" style={{ fontSize: "0.82rem" }}>
                    {ep.params ?? "—"}
                  </td>
                  <td>{lang === "ru" ? ep.summaryRu : ep.summaryEn}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div style={{ marginTop: 14 }}>
          <div style={{ fontSize: "0.85rem", fontWeight: 600, marginBottom: 6 }}>
            {t("Quick-Start Markdown Preview", "Предпросмотр Markdown-инструкции")}
          </div>
          <pre
            data-testid="api-docs-markdown-preview"
            style={{
              margin: 0,
              padding: "12px",
              borderRadius: 8,
              background: "rgba(0,0,0,0.35)",
              fontSize: "0.8rem",
              maxHeight: 280,
              overflow: "auto",
              whiteSpace: "pre-wrap",
            }}
          >
            {previewMarkdown}
          </pre>
        </div>
      </section>
    </div>
  );
}
