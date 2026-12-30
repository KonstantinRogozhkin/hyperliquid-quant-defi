import type { Lang } from "./i18n";

export interface EndpointDoc {
  method: "GET" | "POST";
  path: string;
  auth: "public" | "optional_bearer" | "bearer_or_siwe" | "siwe_cookie" | "bearer";
  summaryEn: string;
  summaryRu: string;
  params?: string;
}

function escapeMarkdownTableCell(value: string): string {
  return value.replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
}

export function buildApiDocsMarkdown(
  endpoints: readonly EndpointDoc[],
  baseUrl: string,
  lang: Lang,
  token?: string | null,
): string {
  const cleanBase = baseUrl.replace(/\/+$/, "");
  const tok = token?.trim() || "<YOUR_READ_ONLY_TOKEN>";
  const isRu = lang === "ru";

  const lines: string[] = [
    isRu ? "# Hyperliquid Quant DeFi — Read-Only API Документация" : "# Hyperliquid Quant DeFi — Read-Only API Reference",
    "",
    isRu ? `Базовый URL: \`${cleanBase}\`` : `Base URL: \`${cleanBase}\``,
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

  for (const ep of endpoints) {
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
