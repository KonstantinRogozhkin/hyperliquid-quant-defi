# `hyperliquid-quant-defi` (`hl_quant`) — Техническая Wiki

Добро пожаловать в полную инженерную документацию автономного full-stack стека **`hyperliquid-quant-defi`**:
- **`src/hl_quant/` (`49` модулей)** — без внешних монорепозиториев и DuckDB;
- **FastAPI Backend (`25` маршрутов)** — read-only телеметрия, OpenMetrics `/metrics`, `/api/v1/payback`, MetaMask **SIWE** и живые 8-площадочные спреды (`/api/v1/live/arb-spreads`);
- **4-пространственное React + Vite + TypeScript SPA** — режимы `Simple / PRO` и `Real / Demo`, рабочие зоны `Portfolio`, `Strategies`, `Live Account` (`SIWE`), `Analytics & Risk` и изолированный **Sandbox** для исследовательских контуров;
- **Docker `worker` (`21` UTC-задача)** — атомарные Parquet/JSON леджеры, Telegram-алерты с cooldown, `Idle HLP Auto-Sweep` и утренний дайджест окупаемости;
- **CI/CD & Agent Skills** — **`659` unit-тестов `pytest`** (`97` файлов) + **`55` проверок `Vitest`**, неизменяемые образы `:sha-<commit>` в GHCR / Dokploy и **4 специализированных скилла для ИИ-агентов** в `.agents/skills/`.

---

## Архитектура системы

```mermaid
flowchart LR
    subgraph Feeds["Live Market & On-Chain Feeds"]
        HL["HyperCore L1<br/>WS bbo + l2Book + trades + REST"]
        HIP3["HIP-3 Builders<br/>xyz · io · para (Growth Mode · 23x5)"]
        VEN8["Lighter · Extended · dYdX · Paradex<br/>+ OKX · Bybit · Binance"]
        EVM["HyperEVM Chain 999<br/>L1Read · V3 Pools · Boros · HLP"]
    end

    subgraph Engine["hl_quant Core (49 Modules · 21 UTC Jobs)"]
        MM["A-S MM v3 + T-KAN LOB<br/>Non-Adv κ · asym α_tox · <8µs"]
        EXEC["Testnet ALO Executor<br/>STP · Concave Slicing · Surveillance"]
        CARRY["Spot+Perp · 5-DEX · CEXxDEX<br/>Stat-Arb · HIP-3 Split-Margin"]
        AUTO["Autopilot + Payback Gate<br/>CTA -3σ Guard · HLP Sweep · Netting"]
        EVENT["15m On-Chain & Risk Probes<br/>H2–H6 · Boros TTM · Recon · ex-BTC Attr"]
    end

    subgraph Desk["Observability & 4-Workspace SPA"]
        API["FastAPI (:8000)<br/>25 Routes · SIWE · OpenMetrics"]
        SPA["React/TS Live Desk + Grafana<br/>Simple/PRO · Real/Demo · Sandbox"]
    end

    HL --> MM --> API
    HL --> EXEC --> EVENT --> API
    VEN8 --> CARRY --> AUTO --> API
    HIP3 --> CARRY
    EVM --> EVENT
    API --> SPA
```

---

## Навигация по Wiki (11 страниц)

| Раздел | О чём страница |
|---|---|
| [🧭 Autopilot, Окупаемость и Q4 2026 Quant R&D](Autopilot-Payback-and-Q4-2026-Quant-Upgrades) | Мастер-аллокатор `Autopilot` (`CTA -3.0σ` squeeze guard, HLP sweep, кросс-неттинг), `Stat-Arb`, `CEX×DEX` LVR-стресс, `Capital & Payback`, Go-Live Gate и проектные скиллы |
| [📐 Маркет-мейкер Avellaneda–Stoikov v3 и `T-KAN`](Avellaneda-Stoikov-Market-Making) | Разделение `adverse` / `non-adverse` филлов ($\kappa_{\text{non-adv}}$), непрерывная асимметрия $\alpha_{\text{tox}}$, pure-NumPy `T-KAN` (`p50 = 7.46 µs`) + `RollingAlphaDecayMonitor`, логит-котирование исходов `[0, 1]` |
| [🧪 Testnet `ALO` экзекутор, `STP` и `ex-BTC` атрибуция](Hyperliquid-Testnet-Execution-and-Attribution) | `95.7%` `ALO` fill rate, адаптивная нарезка под вогнутый импакт, межрукавный `STP`, pre-trade `surveillance_meta`, 15м сверка и очищенный от `BTC`-беты markout |
| [🏛️ HIP-3 (`23x5`, Split-Margin), Pendle Boros TTM и Yield Stack](HIP3-Boros-and-HyperEVM-Yield-Stack) | `xyz/io/para` арбитраж (`MU +83.9%`, `NVDA +41.3%`, `SKHX` блок оракула), сессии США `23x5` и `KRX`, динамический TTM-порог `Boros` и `kHYPE+Boros` vs `HLP` |
| [📈 Paper L2, Микроструктура стакана и 5-DEX v2](Hyperliquid-Paper-Tracker-and-Cross-DEX) | Восстановление глубины `replenishment_half_life_sec`, вогнутый импакт $\eta$, 5-DEX сканер (`810` перпов) и `HL × Lighter × Extended` Paper v2 |
| [⛓️ HyperEVM Chain 999 (`L1Read`, `USDT0`) и HLP Hedge](HyperEVM-DeFi-and-HLP-Scanner) | Прямые `eth_call` чтения V3 пулов, `L1Read` (`0.00 б.п.`), поправка на пег `USDT0/USDC` и дельта-хедж анализатор дочерних волтов HLP |
| [🏆 Карта ликвидаций, `:00` OOS (`60 370` расчётов) и H6](Liquidation-Heatmap-Funding-Alpha-and-Tear-Sheet) | Направленные киты H2 (`ETH $52M`), 3 режима H6 (`CROWDED_FUNDING_BASIS`), deposit-clean HLP `pnlHistory` и 52-дневное OOS исследование `:00` фандинга |
| [🧬 Альфа-фабрика и изоляция в Sandbox (`1.5 → 5.0 б.п.`)](Hyperliquid-Alpha-Research-and-Metamodel) | 58 гипотез в 6 семействах, 60-мин `bbo` аудит реальной цены исполнения `5.0 б.п.` (`55%` fill), честный вынос высокооборотной метамодели в UI `Sandbox` |
| [🐳 Docker, Dokploy & Full-Stack CI/CD](Docker-Dokploy-Fullstack-CICD) | 3 контейнера (`frontend`, `backend`, `worker` с 21 джобом), неизменяемые образы `:sha-*` в GHCR, 30-панельная Grafana и Ruleset `Protect main` |
| [⚙️ Операции, 21 задача `worker` и Agent Skills](Operations-Crons-and-Runbook) | Полная таблица 21 контейнерной задачи и 7 локальных кронов, диагностические CLI, бэкапы `data/` и 4 скилла `.agents/skills/` |

---

## Быстрый старт

```bash
uv sync --all-extras
make lint           # ruff check src scripts tests (0 warnings)
make test           # 659 pytest unit tests across 97 modules
make frontend-test  # 55 Vitest checks (React 4-Workspace SPA)
make docker-up      # local Nginx + React SPA + FastAPI on http://localhost:8080
```
