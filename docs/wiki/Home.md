# `hyperliquid-quant-defi` (`hl_quant`) — Техническая Wiki

Инженерная документация автономного full-stack стека **`hyperliquid-quant-defi`**. Проект не зависит от внешних монорепозиториев, PyTorch и DuckDB.

- **`src/hl_quant/`** — Python-пакет: стратегии, микроструктура, маркет-мейкинг, фонд, риск и диагностика.
- **FastAPI Backend (45 маршрутов `/api/v1`)** — read-only телеметрия, OpenMetrics `/metrics`, `/api/v1/portfolios`, `/api/v1/payback`, `/api/v1/diagnostics/doctor` (`INV-01..INV-12`), MetaMask **SIWE** и read-only Bearer-токены `hlro_...` с отзывом по `jti`, спреды фандинга по 17 площадкам.
- **Live Desk (React + TypeScript)** — короткое меню «Простой» и полное PRO: фонд, сравнение портфелей, AI Арена, сканер рынка, каталог и конвейер стратегий, доходность и риски, Testnet. Простое объяснение фонда с живыми долями — [hl.rogozhkin.com/wiki](https://hl.rogozhkin.com/wiki).
- **Docker `worker` (48 UTC-задач)** — paper-книги, сканеры, тик фонда, виртуальные портфели, проверки Testnet и Telegram-алерты. Рядом работает демон `market-data` с живыми ценами.
- **Фонд** — бумажный, политика **V5 Graduated** из `config/portfolios/autopilot.yaml`.
- **CI/CD** — защищённый `main`, обязательные проверки `tests` и `frontend`, неизменяемые образы `:sha-<commit>` в GHCR, выкатка через Dokploy; 5 скиллов для ИИ-агентов в `.agents/skills/`.

---

## Архитектура системы

```mermaid
flowchart LR
    subgraph Feeds["Live Market & On-Chain Feeds"]
        HL["HyperCore L1<br/>WS bbo + l2Book + trades + REST"]
        HIP3["HIP-3 Builders<br/>xyz · io · para (Growth Mode · 23x5)"]
        VEN["9 CEX + 7 DEX<br/>фандинг, стаканы, базис"]
        EVM["HyperEVM Chain 999<br/>L1Read · V3 Pools · Boros · HLP"]
    end

    subgraph Engine["hl_quant worker (48 UTC Jobs)"]
        MM["A-S MM v3.1 + T-KAN LOB<br/>Non-Adv κ · asym α_tox · <8µs"]
        EXEC["Testnet ALO Executor<br/>STP · IOC Hedge · Concave Slicing"]
        CARRY["Spot+Perp · 5-DEX · CEXxDEX<br/>Stat-Arb · HIP-3 · 5 XS Sleeves"]
        AUTO["Autopilot V5 Graduated<br/>Risk Limits · Payback · Netting"]
        VIRT["Virtual Portfolios<br/>Forward Trial · AI Arena · Promotion Gate"]
        EVENT["15m On-Chain & Doctor Probes<br/>H2–H6 · INV-01..12 · Recon · Sandbox"]
    end

    subgraph Desk["API & Live Desk"]
        API["FastAPI (:8000)<br/>45 Routes · SIWE · Bearer · OpenMetrics"]
        SPA["React/TS Live Desk + Grafana<br/>Simple/PRO · EN/RU"]
    end

    HL --> MM --> API
    HL --> EXEC --> EVENT --> API
    VEN --> CARRY --> AUTO --> API
    AUTO -->|same snapshot| VIRT --> API
    HIP3 --> CARRY
    EVM --> EVENT
    API --> SPA
```

---

## Навигация по Wiki (11 страниц)

| Раздел | О чём страница |
|---|---|
| [🧭 Autopilot, Окупаемость и Q4 2026 Quant R&D](Autopilot-Payback-and-Q4-2026-Quant-Upgrades) | Политика фонда V5 Graduated: лимиты, тик по шагам, окупаемость, защита; виртуальные портфели, AI Арена и Promotion Gate; неттинг, Go-Live Gate и симулятор сценариев |
| [📐 Маркет-мейкер Avellaneda–Stoikov v3 и `T-KAN`](Avellaneda-Stoikov-Market-Making) | Разделение `adverse` / `non-adverse` филлов ($\kappa_{\text{non-adv}}$), непрерывная асимметрия $\alpha_{\text{tox}}$, pure-NumPy `T-KAN` (`p50 = 7.46 µs`) + `RollingAlphaDecayMonitor`, логит-котирование исходов `[0, 1]` |
| [🧪 Testnet `ALO` экзекутор, `STP` и `ex-BTC` атрибуция](Hyperliquid-Testnet-Execution-and-Attribution) | `95.7%` `ALO` fill rate, адаптивная нарезка под вогнутый импакт, межрукавный `STP`, pre-trade `surveillance_meta`, 15м сверка и очищенный от `BTC`-беты markout |
| [🏛️ HIP-3 (`23x5`, Split-Margin), Pendle Boros TTM и Yield Stack](HIP3-Boros-and-HyperEVM-Yield-Stack) | `xyz/io/para` арбитраж (`MU +83.9%`, `NVDA +41.3%`, `SKHX` блок оракула), сессии США `23x5` и `KRX`, динамический TTM-порог `Boros` и `kHYPE+Boros` vs `HLP` |
| [📈 Paper L2, Микроструктура стакана и 5-DEX v2](Hyperliquid-Paper-Tracker-and-Cross-DEX) | Восстановление глубины `replenishment_half_life_sec`, вогнутый импакт $\eta$, 5-DEX сканер (`810` перпов) и `HL × Lighter × Extended` Paper v2 |
| [⛓️ HyperEVM Chain 999 (`L1Read`, `USDT0`) и HLP Hedge](HyperEVM-DeFi-and-HLP-Scanner) | Прямые `eth_call` чтения V3 пулов, `L1Read` (`0.00 б.п.`), поправка на пег `USDT0/USDC` и дельта-хедж анализатор дочерних волтов HLP |
| [🏆 Карта ликвидаций, `:00` OOS (`60 370` расчётов) и H6](Liquidation-Heatmap-Funding-Alpha-and-Tear-Sheet) | Направленные киты H2 (`ETH $52M`), 3 режима H6 (`CROWDED_FUNDING_BASIS`), deposit-clean HLP `pnlHistory` и 52-дневное OOS исследование `:00` фандинга |
| [🧬 Альфа-фабрика и изоляция в Sandbox (`1.5 → 5.0 б.п.`)](Hyperliquid-Alpha-Research-and-Metamodel) | 58 гипотез в 6 семействах, 60-мин `bbo` аудит реальной цены исполнения `5.0 б.п.` (`55%` fill), честный вынос высокооборотной метамодели в UI `Sandbox` |
| [🐳 Docker, Dokploy & Full-Stack CI/CD](Docker-Dokploy-Fullstack-CICD) | Контейнеры `frontend`, `backend`, `worker` и `market-data`, неизменяемые образы `:sha-*` в GHCR и Ruleset `Protect main` |
| [⚙️ Операции, задачи `worker` и Agent Skills](Operations-Crons-and-Runbook) | Таблица всех 48 задач воркера, 7 локальных кронов, диагностические CLI, бэкапы `data/` и 5 скиллов `.agents/skills/` |

---

## Быстрый старт

```bash
uv sync --all-extras
make lint           # ruff check src scripts tests (0 warnings)
make test           # full pytest unit, invariant & security suite
make frontend-test  # Vitest suite (Live Desk)
make docker-up      # local Nginx + React SPA + FastAPI on http://localhost:8080
```
