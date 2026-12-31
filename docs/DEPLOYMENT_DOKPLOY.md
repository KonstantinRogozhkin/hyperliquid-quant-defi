# Docker & Dokploy CI/CD Deployment Guide

This repository ships as a Docker Compose stack (three main containers plus the `market-data` daemon) behind Dokploy Traefik:

- **`frontend`** (`nginx:1.27-alpine` + React/Vite/TS Live Desk SPA): serves the live quant desk UI, `/build-info.json`, and proxies `/api/*` → `http://backend:8000` (single public domain, zero CORS setup).
- **`backend`** (`python:3.11-slim` + `FastAPI`/`uvicorn`): read-only telemetry, SIWE wallet session & analytics API (`/api/v1/overview`, `/api/v1/analytics`, `/api/v1/payback`, `/api/v1/spot-perp`, `/api/v1/autopilot`, `/api/v1/live/arb-spreads`, `/api/v1/live/account`, `/metrics`, `/api/v1/metrics`, `/healthz`, `/build-info.json`) mounted on `/app/data:ro`, never receives wallet private keys or Telegram tokens.
- **`worker`** (`python:3.11-slim` + `hl_quant.scheduler` + `--extra testnet`, `stop_grace_period: 30s`): runs all UTC jobs of the [Runbook table](wiki/Operations-Crons-and-Runbook.md) (including `spot_perp_paper`, `cross_dex_paper`, `cex_dex_paper`, `stat_arb_paper`, `hip3_paper`, `mm_paper_queue`, `autopilot_allocator`, `hlp_delta_hedge`, 4h `testnet_attribution`, and 15m `testnet_risk_probe` + `testnet_reconciliation` + `onchain_events`, plus read-only scanners `cross_dex_scan`, `hyperevm_defi_scan`, `liq_funding_alpha`, `mm_calibration`, and `settlement_study`), drains active child process groups cleanly on `SIGTERM` within the `30s` stop grace window (recording interrupted jobs as `interrupted` rather than `failed`), supports safe ad-hoc `python -m hl_quant.scheduler --run-once <job>` runs with per-job kernel `flock` and lock-merged status updates into `hl_worker_status.json` (preserving the live daemon's `heartbeat_utc` and sibling job states), sends cooldown-gated Telegram alerts on job failure/recovery, writes atomically to shared volume `hl-data:/app/data:rw`, and seeds any missing read-only artifacts in the background on startup.
- **`market-data`** (worker image, no secrets, read-only to the exchange): the WebSocket market-data daemon (`scripts/ops/run_hl_market_data_daemon.py --snapshot-dir /app/data/paper/hl_live_marks`). It subscribes to BTC/ETH/SOL plus every coin held in the paper books (`HL_MARKET_DATA_POSITION_COINS=1`) and writes `hl_live_marks/snapshot.json` every 2.5 s. The backend reads it for `/api/v1/portfolios/live` (live open P&L on `/portfolio/compare`), and the worker's live stop watch (`HL_LIVE_STOP_WATCH=true`) reads it to start an `--exit-only` tick of an `xs*` book when a leg breaks its stop between hourly ticks. With `HL_USE_XS_META_COMBINER=true` that tick (`run_hl_xs_sleeve_exit_only_tick.py --sleeve <book>`) runs under the combiner's job lock and with the combiner's config; the promoted pool is never watched. Without the daemon both fall back to tick prices.

---

## 1. Local Docker Preview

Preview the full stack locally against your existing `./data/paper` folder at `http://localhost:8080`:

```bash
docker compose up --build
```

To also run the background `worker` locally (keep local macOS crons disabled first to avoid duplicate ticks):

```bash
docker compose --profile worker up --build
```

---

## 2. One-Time Dokploy Setup

1. In Dokploy, create a new **Compose** service connected to GitHub repository `KonstantinRogozhkin/hyperliquid-quant-defi`:
   - **Branch:** `main`
   - **Compose Path:** `./docker-compose.dokploy.yml`
   - **Auto Deploy:** **OFF** (GitHub Actions controls releases strictly after CI & container smoke checks pass).
2. In the Dokploy Compose **Environment** tab, configure:

```dotenv
IMAGE_REGISTRY=ghcr.io
IMAGE_NAMESPACE=konstantinrogozhkin
DEPLOY_SHA=<initial-40-char-sha-from-main>

# Worker behavior (read-only bootstrap populates all tabs within ~60s on first start)
HL_WORKER_BOOTSTRAP_READONLY=true

# Optional Telegram alerts (worker only; accepts TELEGRAM_* or TELEGRAM_SIGNAL_*)
HL_TELEGRAM_ENABLED=true
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
TELEGRAM_THREAD_ID=

# Fund tick every hour at :40 (compose default true; without the flag the code runs it every 4 hours)
HL_AUTOPILOT_HOURLY=true

# Daily copy of the fund's data to the hl-backups volume (same server, not an offsite backup): disk limits in GB
HL_BACKUP_MAX_TOTAL_GB=10
HL_BACKUP_MIN_FREE_GB=5

# Optional AI Arena decisions for virtual portfolios (OFF by default, never moves the live fund)
HL_AI_COUNCIL_ENABLED=false

# Optional Hyperliquid Testnet execution (strictly OFF by default)
HL_ENABLE_TESTNET_EXECUTION=false
HL_TESTNET_PRIVATE_KEY=
HL_TESTNET_ACCOUNT_ADDRESS=
HL_TESTNET_MAX_CHILD_USD=250

# Optional backend SIWE & diagnostics flags
HL_AUTH_SECRET=
# Comma-separated 0x addresses. Empty: any wallet may sign in and sees only its own account.
# Set but unreadable: nobody can sign in until it is fixed.
HL_ADMIN_WALLETS=
HL_METRICS_BEARER_TOKEN=
# Anything except empty, 0, false, no and off requires HL_METRICS_BEARER_TOKEN.
HL_REQUIRE_METRICS_AUTH=false
HL_EXPOSE_ACCOUNT_ADDRESS=false
HL_ENABLE_API_DOCS=false
```

3. In the Dokploy **Domains** tab, attach your HTTPS domain (e.g. `hl.example.com`) to:
   - **Service:** `frontend`
   - **Container Port:** `80`
   - **HTTPS:** enabled (Let's Encrypt via Dokploy Traefik).
4. Make sure the GHCR packages `hl-backend`, `hl-worker`, and `hl-frontend` are **Public** (or add GHCR registry credentials in Dokploy if you switch them to Private).

---

## 3. One-Time GitHub Repository Secrets & Variables

Under **GitHub → Settings → Secrets and variables → Actions**:

### Repository Secrets
| Name | Example / Description |
|---|---|
| `DOKPLOY_API_URL` | `https://your-dokploy-host/api` |
| `DOKPLOY_API_KEY` | Dokploy API key (`Settings → Profile → API Keys`) |
| `DOKPLOY_COMPOSE_ID` | Target Compose ID from Dokploy URL |

### Repository Variables
| Name | Example / Description |
|---|---|
| `DOKPLOY_DEPLOY_ENABLED` | `true` (leave unset or `false` to build & push GHCR images only) |
| `DOKPLOY_PUBLIC_URL` | `https://hl.example.com` (used for live `/build-info.json` and `/api/v1/healthz` verification) |

---

## 4. Release & Rollback Flow

1. Every change enters `main` via a **Pull Request** gated by `ci.yml` (`tests` + `frontend`).
2. Merging to `main` triggers `.github/workflows/release.yml`:
   - `gate`: verifies that `main` has no newer commit that needs a release of its own. A newer docs commit starts no release, so it does not stop this one.
   - `verify-typecheck` (sharded pyright), `verify-unit` (`ruff`, `check-portfolio`, `pytest` in three parallel parts) and `verify-frontend` (`tsc` + Vitest) run on the exact release SHA in parallel with the image build. `ci.yml` does not repeat the Python checks for a push that starts this workflow.
   - `build-and-push`: builds `hl-backend`, `hl-worker`, `hl-frontend` with `BUILD_SHA=$GITHUB_SHA`, runs pre-push container smoke tests (`/healthz`, `/build-info.json`, `/api/v1/overview`, worker scheduler & SDK check), waits until every `verify-*` job succeeded, and only then pushes immutable `ghcr.io/<owner>/hl-*:sha-<GITHUB_SHA>` tags.
   - `deploy-dokploy` (needs every `verify-*` job and `build-and-push`): calls `scripts/ops/deploy_dokploy.py` to pin `DEPLOY_SHA=<GITHUB_SHA>` in Dokploy, trigger `compose.deploy`, wait for `status == done`, and assert frontend, backend, and `worker_status.build_sha` all serve the exact `GITHUB_SHA`.
3. **Instant Rollback:** set `DEPLOY_SHA=<previous-40-char-sha>` in Dokploy Environment and click **Deploy** (no rebuild needed; every historical SHA image remains immutable in GHCR).

---

## 5. Cutting Over from Local macOS Crons

Once the Dokploy `worker` tab under **Scheduler & Ops** reports fresh heartbeats and green jobs, use the pre-flight cutover script (it checks live `/build-info.json`, `/api/v1/healthz`, and `/api/v1/scheduler/status`, saves a timestamped backup under `data/crontab_backups/`, and preserves all unrelated cron entries):

```bash
# 1. Dry-run (verifies Dokploy worker heartbeat + prints unified crontab diff)
python3 scripts/ops/cutover_local_crons_to_dokploy.py --public-url https://hl.example.com

# 2a. Cut over all 7 schedules (when Dokploy worker has HL_ENABLE_TESTNET_EXECUTION=true)
python3 scripts/ops/cutover_local_crons_to_dokploy.py --public-url https://hl.example.com --expect-testnet-worker --apply

# 2b. Or cut over the 6 data/paper/alert schedules while keeping local testnet_executor active
#     (only allowed while the Dokploy worker is read-only, HL_ENABLE_TESTNET_EXECUTION=false)
python3 scripts/ops/cutover_local_crons_to_dokploy.py --public-url https://hl.example.com --keep-local-testnet --apply

# 3. Instant rollback from backup if ever needed
python3 scripts/ops/cutover_local_crons_to_dokploy.py --restore data/crontab_backups/crontab_<timestamp>.txt --apply
```

Single-executor guard: the script exits with code 2 and leaves the crontab untouched when the cutover would leave **two** Testnet executors or **none**:

- `--keep-local-testnet` while the Dokploy worker has `HL_ENABLE_TESTNET_EXECUTION=true` (both would rebalance the same account at `:10 */4`), or while the worker state cannot be checked (`--skip-remote-check`). Override: `--force-dual-executor`.
- Disabling the local executor while the Dokploy worker is read-only, which would stop execution silently. Override: `--allow-no-testnet-executor`.

---

## 6. Optional Architecture v2.2 3-Plane Process Split

By default, the production `worker` container runs with `HL_WORKER_PLANE=all` (a single process running all UTC jobs). When scaling toward Mainnet or isolating heavy batch calibration (`mm_calibration`, analytics, stress tests) from low-latency quoting and execution, you can run the optional `v2-planes` profile locally or replicate the same command split in Dokploy:

```bash
# Start frontend + read-only backend + isolated Data / Execution / Batch planes locally
docker compose --profile v2-planes up --build
```

Services in the `v2-planes` profile:
- **`market-data`**: read-only public WebSocket daemon (`scripts/ops/run_hl_market_data_daemon.py`), zero signing keys, writes atomic `hl_market_data_bus/snapshot.json`.
- **`low-latency-runner`**: event-driven MM/pre-settlement runner (`scripts/ops/run_hl_low_latency_runner.py --dry-run` by default) reading the shared snapshot with `max_quote_age_ms=1500`.
- **`worker-exec`**: `python -m hl_quant.scheduler --plane execution` (`HL_WORKER_PLANE=execution`, `HL_ENABLE_TESTNET_EXECUTION=false` by default).
- **`worker-batch`**: `python -m hl_quant.scheduler --plane batch` (`HL_WORKER_PLANE=batch`, `HL_ENABLE_TESTNET_EXECUTION=false` hard-off).

Read-only telemetry for all v2.1/v2.2 subsystems is exposed safely via `GET /api/v1/v2/architecture` and OpenMetrics `hl_v2_*` gauges (reading only atomic JSON summaries without opening SQLite WAL files on `backend`'s `:ro` mount).
