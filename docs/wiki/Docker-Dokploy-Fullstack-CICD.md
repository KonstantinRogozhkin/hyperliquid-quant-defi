# Docker, Dokploy & Full-Stack CI/CD

Архитектура production-развёртывания **`hyperliquid-quant-defi`** в Docker / Dokploy с неизменяемыми SHA-образами в GHCR и защищённой веткой `main`.

---

## 1. Топология контейнеров (`docker-compose.dokploy.yml`)

| Сервис | Образ (GHCR) | Монтирование / порты | Роль и изоляция секретов |
|---|---|---|---|
| **`frontend`** | `ghcr.io/konstantinrogozhkin/hl-frontend:sha-<SHA>` | `expose: 80` (через Dokploy Traefik HTTPS) | Nginx `1.27-alpine` + **Live Desk на React/Vite/TS** (`Simple/PRO`, EN/RU, вход через SIWE), `/build-info.json`, `/nginx-health`, динамический Docker DNS `resolver 127.0.0.11` для прокси `/api/* → http://backend:8000`. Секретов не получает. |
| **`backend`** | `ghcr.io/konstantinrogozhkin/hl-backend:sha-<SHA>` | `hl-data:/app/data:ro`, internal `:8000` | Read-only `FastAPI` + `uvicorn` (`hl_quant.api.app`, маршруты `/api/v1`). Эндпоинты `/healthz`, `/build-info.json`, `/metrics`, `/api/v1/overview`, `/api/v1/analytics`, `/api/v1/payback`, `/api/v1/diagnostics/doctor` (`INV-01..12`), `/api/v1/diagnostics/gates`, `/api/v1/autopilot/attribution`, `/api/v1/live/reconciliation-bridge`, `/api/v1/risk/stress`, `/api/v1/auth/*` (SIWE + Read-Only Bearer `hlro_...` с отзывом по `jti`), `/api/v1/live/account`, `/api/v1/live/arb-spreads`, `/api/v1/scheduler/status`. Ключи кошелька и Telegram **не** прокидываются. |
| **`worker`** | `ghcr.io/konstantinrogozhkin/hl-worker:sha-<SHA>` | `hl-data:/app/data:rw`, `hl-backups:/app/backups:rw` (ежедневные копии), без портов (`stop_grace_period: 30s`) | Контейнерный UTC-планировщик `hl_quant.scheduler` (все задачи: [таблица в Runbook](Operations-Crons-and-Runbook); среди них `cex_dex_paper`, `stat_arb_paper`, `hlp_delta_hedge`, `testnet_reconciliation`, `mm_paper_queue`, `spot_perp_paper`, `autopilot_allocator`, `hip3_paper`, 5 `xs_*` рукавов, `testnet_attribution`, `testnet_risk_probe`; фоновый per-artifact bootstrap, 1x ретрай read-only джобов, Telegram-алерты с 1ч cooldown, утренний дайджест окупаемости, per-job lock'и и атомарный heartbeat `hl_worker_status.json`). `HL_ENABLE_TESTNET_EXECUTION=false` по умолчанию. |
| **`market-data`** | образ `hl-worker` | `hl-data:/app/data:rw`, без портов и секретов | WebSocket-демон живых цен: пишет `hl_live_marks/snapshot.json`. Его читают `/api/v1/portfolios/live` и контроль стопов XS-книг между тиками. |

---

## 2. CI/CD и защита `main`

- **GitHub Ruleset `Protect main (PR + CI)`:** прямой push, force-push и удаление `main` заблокированы; обязательны Pull Request и зелёные чеки **`tests`** (Python `ruff` + `pytest`) и **`frontend`** (`Vitest` + TypeScript `tsc --noEmit` + `vite build`), все GitHub Actions на нативном Node 24.
- **Состав чека `tests` (`ci.yml`):** `changes` определяет затронутые пути, затем параллельно идут `typecheck` (`make typecheck` — pyright двумя процессами: самый тяжёлый файл отдельно, остальное дерево в 3 потока), `unit` (`pytest` тремя параллельными частями равной длительности из `scripts/ops/ci_test_shard.py`, секунды медленных файлов записаны в `tests/fixtures/test_durations.json`; `ruff` и `make check-portfolio` в первой) и при изменениях Docker — `docker-smoke`; обязательный `tests` агрегирует их и падает, если любая нужная джоба не завершилась успехом. Общая установка окружения — composite action `.github/actions/setup-python-dev`.
- **Один прогон на `main`:** если push запускает `release.yml`, Python-проверки для этого SHA выполняет он (`verify-typecheck`, `verify-unit`), а `ci.yml` их не повторяет (`scripts/ops/release_verifies_push.py`). Push, который релиз не запускает (`tests/**`, `Makefile`, `docs/grafana/**`), проверяет `ci.yml`.
- **Быстрый path-skip внутри джоб (`ci.yml`):** при docs/backend-only PR `frontend` завершается за ~4s (не подвешивая required checks); при frontend-only PR аналогично быстро завершается `tests`.
- **Авторелиз при мерже в `main` (`release.yml`):**
  1. `gate`: проверяет, что в `main` нет более нового коммита со своим релизом (не деплоит устаревший SHA при серии мержей). Docs-коммит релиза не запускает и чужой не отменяет.
  2. `verify-typecheck` (pyright), `verify-unit` (`ruff`, `check-portfolio`, `pytest` тремя частями) и `verify-frontend` (`tsc`, Vitest) идут на точном релизном `SHA` параллельно со сборкой образов.
  3. `build-and-push`: собирает `hl-backend`, `hl-worker`, `hl-frontend` с `BUILD_SHA=$GITHUB_SHA`, прогоняет **pre-push container smoke tests** (`/healthz`, `/build-info.json`, `/api/v1/overview`, worker SDK и планировщик, standalone Nginx `/nginx-health`), ждёт успеха всех `verify-*` и только после этого пушит immutable `:sha-<GITHUB_SHA>` + `:latest` в публичный GHCR (`ghcr.io`).
  4. `deploy-dokploy` (при `vars.DOKPLOY_DEPLOY_ENABLED == 'true'`, `needs` включает все `verify-*` и `build-and-push`): вызывает `scripts/ops/deploy_dokploy.py`, обновляет `DEPLOY_SHA` через Dokploy API (`compose.update`), запускает `compose.deploy`, дожидается `status == done` и проверяет совпадение `sha` на живых `/build-info.json`, `/api/v1/build-info.json` и `worker_status.build_sha`.

---

## 3. Быстрый запуск и откат

- **Локальный full-stack предпросмотр (`http://localhost:8080`):**
  ```bash
  make docker-up
  ```
- **Мгновенный откат в Dokploy:** поменять `DEPLOY_SHA` на нужный 40-символьный SHA предыдущего релиза в Environment и нажать **Deploy** — пересборка не требуется. Перед откатом проверьте версию `state.json`: раздел 2c страницы [Операции](Operations-Crons-and-Runbook).
- **Безопасный cutover локальных macOS-кронов на Dokploy `worker`:**
  ```bash
  # Dry-run с проверкой живого heartbeat /api/v1/scheduler/status
  python3 scripts/ops/cutover_local_crons_to_dokploy.py --public-url https://hl.example.com
  # Применить (сохраняет бэкап в data/crontab_backups/ и комментирует только блоки hyperliquid-quant-defi)
  python3 scripts/ops/cutover_local_crons_to_dokploy.py --public-url https://hl.example.com --apply
  ```
- Полная пошаговая инструкция (переменные Dokploy, секреты GitHub, `--keep-local-testnet` и `--restore`): [docs/DEPLOYMENT_DOKPLOY.md](https://github.com/KonstantinRogozhkin/hyperliquid-quant-defi/blob/main/docs/DEPLOYMENT_DOKPLOY.md).
