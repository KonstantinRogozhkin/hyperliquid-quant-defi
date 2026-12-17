# Операции, 32 задачи `worker`, Кроны и Agent Skills

Практическое руководство по запуску, контейнерному планировщику (`32` UTC-задачи), локальным кронам, диагностике и проектным скиллам для ИИ-агентов (`.agents/skills/`).

---

## 1. Контракт безопасности

- Все боевые ордера жёстко привязаны к **`https://api.hyperliquid-testnet.xyz`** (мок-USDC, нулевой риск реальных средств).
- Секреты хранятся строго в локальном gitignored `.env` (см. шаблон `.env.example`):
  - `HL_TESTNET_PRIVATE_KEY` / `HL_TESTNET_ACCOUNT_ADDRESS` — API-кошелёк Testnet без права вывода;
  - `HL_TESTNET_MIN_TOP5_DEPTH_USD` (по умолчанию `500` в задачах воркера) — минимальная глубина топ-5 уровней стакана Testnet с каждой стороны для новых входов. Поверх неё всегда действует проверка «глубина ≥ 5 × размер ордера». Стаканы Testnet держат $500–3k даже на BTC/ETH, поэтому прежний порог $5k блокировал все монеты;
  - `HL_TESTNET_LIQUIDITY_CTX_SOURCE` (по умолчанию `mainnet`) — откуда берутся объём за 24ч и OI для порогов входа `HL_TESTNET_MIN_ENTRY_DAY_VOL_USD` ($50M) и `HL_TESTNET_MIN_ENTRY_OI_USD` ($15M). Берутся из публичного `info` Mainnet (только чтение), потому что на Testnet даже у BTC объём около $2M и с 1 по 17 декабря 2026 года фильтр токсичных активов блокировал все монеты. Цены, премия и фандинг по-прежнему берутся с Testnet. Монета, которой нет на Mainnet, и сбой чтения Mainnet блокируют новые входы. `testnet` возвращает прежнее поведение;
  - `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` / `TELEGRAM_THREAD_ID` — уведомления Telegram Bot API 10.1+ (`sendRichMessage`): автоматически переводятся в короткие сообщения простым русским языком без таблиц через `telegram_ai_explainer.py` (живой ИИ-разбор при наличии `GEMINI_API_KEY` / `OPENAI_API_KEY` / `OPENROUTER_API_KEY` / `ANTHROPIC_API_KEY`, либо встроенный русскоязычный анализатор; таблицы отключены по умолчанию — `HL_TELEGRAM_TABLE_MODE=never`, принудительный вывод — `always`).
- Все cron-обёртки используют атомарный ядровый `flock` через `python -m hl_quant.ops_lock` (`<repo>/.neira/state/locks/*.flock` — стабильный путь, общий для cron и интерактивного shell, в отличие от `${TMPDIR}` на macOS; автоматически освобождается ядром при `SIGKILL`/падении) — параллельные дубли и залипшие lock-файлы невозможны.
- Инсталляторы `scripts/ops/install_*cron*.sh` отказываются (exit 3) переустанавливать локальные cron-блоки, если в текущем crontab есть строки `# Disabled ... (cutover to Dokploy worker)` от `cutover_local_crons_to_dokploy.py`; принудительно — `HL_FORCE_LOCAL_CRONS=1`.

---

## 2. Все 7 локальных Cron-контуров

| Расписание | Обёртка (`scripts/ops/`) | Назначение | Артефакты (`data/paper/`) |
|---|---|---|---|
| `50 * * * *` | `run_hyperliquid_snapshot_tick.sh` | Часовые снимки `predictedFundings` и состояния рынков | `data/raw/hyperliquid/snapshot/` |
| `5 */4 * * *` | `run_hl_metamodel_paper_tick.sh` | Observation-only shadow paper-трекер на измеренных `5.0 б.п.` | `data/paper/hl_metamodel/` |
| `10 */4 * * *` | `run_hl_testnet_executor_tick.sh` | Живой Testnet `ALO` ребалансер (`cross:3x`, `onlyIsolated` guard) | `data/paper/hl_testnet_audit.jsonl` |
| `17 */4 * * *` | `run_hl_cross_dex_paper_tick.sh` | Cross-DEX Paper v2 (`HL × Lighter × Extended`, Persistence + H1 Combo) | `data/paper/hl_cross_dex_paper/` |
| `20 */4 * * *` | `run_hl_frontier_persistence_tick.sh` | Frontier Persistence Tracker (`HIP-3` + `Pendle Boros` + `HyperEVM Yield Stack`) | `data/paper/hl_frontier_history/` |
| `*/15 * * * *` | `run_hl_onchain_event_tick.sh` | On-Chain Event Alpha (`H2/H4/H5/H6` + deposit-clean HLP PnL + 4ч cooldown + 6ч кэш китов) | `data/paper/hl_onchain_events/` |
| `0 6 * * *` (`09:00 UTC`) | `run_hl_testnet_attribution_daily.sh` | Пост-трейд атрибуция (`ALO Fill`, `ADL Rank`, `API Quota`) + авторефреш HTML-дашборда | `data/paper/hl_testnet_attribution/` |

### Единая установка / миграция всех 7 кронов

```bash
zsh scripts/ops/install_all_hl_crons.sh
```

Скрипт автоматически делает резервную копию текущего `crontab` в `.neira/temp/`, удаляет старые/дублирующиеся блоки Hyperliquid и устанавливает все 7 расписаний на текущий репозиторий (используя короткий временный путь `/tmp`, чтобы обойти 99-символьный лимит аргумента macOS BSD `crontab`).

---

## 3. Команды разработки и ручной диагностики

```bash
# Установка окружения
uv sync --extra dev --extra testnet

# Проверка линтера и всех unit-тестов (идентично GitHub Actions CI)
make lint
make test
make frontend-test
make frontend-build
make docker-up   # локальный запуск Nginx + React SPA + FastAPI на http://localhost:8080

# Безопасные 100% read-only живые сканы (без ключей API)
make scan-hip3
make scan-boros
make scan-evm
make bench-mm
.venv/bin/python scripts/analytics/run_cross_dex_arb_scan.py --min-day-vol-usd 500000 --top-n 10
.venv/bin/python scripts/analytics/run_hl_onchain_event_tick.py
.venv/bin/python scripts/analytics/run_hl_frontier_persistence_tick.py
.venv/bin/python scripts/analytics/run_hl_hip3_paper_tick.py

# Безопасный перенос локальных macOS-кронов на 21-джобовый Dokploy worker (с бэкапом)
python3 scripts/ops/cutover_local_crons_to_dokploy.py --public-url https://hl-quant.example.com --apply

# Пересборка автономного HTML-дашборда и 30-панельного Grafana JSON
make dashboard
.venv/bin/python scripts/ops/build_grafana_dashboard.py

# Исторический A/B бэктест Spot+Perp (Baseline vs 7d-фильтр + HLP Auto-Sweep) за 60 дней
.venv/bin/python scripts/analytics/run_hl_spot_perp_backtest.py --coins BTC,ETH,SOL,HYPE,PAXG,ZEC --days 60

# Монте-Карло симулятор Autopilot: 100 вариантов будущего × 14 дней + 4 стресс-сценария,
# сравнение текущего конфига с кандидатом (read-only: живые data/ не меняются)
.venv/bin/python scripts/analytics/run_hl_autopilot_scenarios.py --paths 100 --days 14 \
  --candidate max_rebalance_step_weight=0.12

# Ручная отправка утреннего Telegram-дайджеста окупаемости (в проде уходит автоматически >= 08:00 UTC)
.venv/bin/python scripts/analytics/run_hl_payback_digest.py

# Ротируемый .tar.gz бэкап накопленных леджеров data/ (хранит последние 14 архивов)
.venv/bin/python scripts/ops/backup_hl_data.py --keep 14

# Синхронизация docs/wiki/*.md -> GitHub Wiki
zsh scripts/ops/publish_wiki.sh
```

---

## 4. Проектные скиллы для ИИ-агентов (`.agents/skills/`)

Репозиторий включает **4 модульных runbook-скилла** (автоматически обнаруживаются Antigravity, Claude Code, Codex и Gemini CLI по принципу progressive disclosure):
1. **`hl-mm-and-microstructure`** (`.agents/skills/hl-mm-and-microstructure/SKILL.md`) — запись `bbo + l2Book`, калибровка $(\kappa, \kappa_{\text{non-adv}})$ и `replenishment_half_life_sec`, обучение `< 20 µs` `T-KAN` (`hl_lob_tkan.py`), запуск MM / `ALO` экзекутора с `STP`, `surveillance_meta` и `ex-BTC` атрибуцией.
2. **`hl-carry-hip3-and-boros`** (`.agents/skills/hl-carry-hip3-and-boros/SKILL.md`) — дельта-нейтральные рукава (`Spot+Perp`, `5-DEX`, `CEX×DEX` с `maker_subslot_lvr_bps`, `Stat-Arb`), `HIP-3` split-margin и сессии `23x5`/`KRX`, `Pendle Boros` TTM-пороги, логит-котирование `[0, 1]` и `Autopilot` (`CTA -3.0σ` guard, HLP sweep, `Payback`).
3. **`hl-live-desk-and-observability`** (`.agents/skills/hl-live-desk-and-observability/SKILL.md`) — разработка и проверка 25 маршрутов FastAPI (`ARTIFACT_SLA_MINUTES`), метрик OpenMetrics, 30-панельной Grafana и 4 рабочих пространств React SPA (`Simple/PRO`, `Real/Demo`, `SIWE`, `Sandbox`).
4. **`hl-pr-release-and-dokploy`** (`.agents/skills/hl-pr-release-and-dokploy/SKILL.md`) — работа в изолированном `git worktree` при грязном дереве, прохождение обязательных проверок `Protect main (PR + CI)`, публикация Wiki и выкатка/откат неизменяемых образов `:sha-*` в Dokploy.
