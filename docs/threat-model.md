# Threat Model — Hyperliquid Quant DeFi

- **Repository:** `KonstantinRogozhkin/hyperliquid-quant-defi`
- **Companion Policy & Review Rules:** [`SECURITY.md`](../SECURITY.md)
- **Last Updated:** 2026-12-24

This threat model grounds automated (Codex Security) and human pull-request security reviews in the actual architecture, trust boundaries, assets, and mitigations of the repository.

---

## 1. System Overview & Trust Topology

The production deployment (`docker-compose.dokploy.yml`) runs as a three-container Docker Compose stack behind Dokploy Traefik, paired with GitHub Actions CI/CD and optional local macOS cron wrappers:

```mermaid
flowchart LR
    subgraph Internet["Zone 0: Untrusted Internet"]
        Browser["Browser SPA + EIP-1193 Wallet\n(MetaMask / Rabby / Phantom)"]
        Scraper["External Client / Prometheus"]
    end

    subgraph Edge["Zone 1: Edge TLS & Proxy"]
        Traefik["Dokploy Traefik\n(TLS / Let's Encrypt)"]
        Nginx["frontend container\n(nginx:1.27-alpine, port 80,\nCSP + rate-limit, no secrets)"]
    end

    subgraph Backend["Zone 2: Read-Only API"]
        FastAPI["backend container\n(FastAPI/uvicorn, UID 1000,\nSIWE + telemetry, NO trading/LLM keys)"]
    end

    subgraph Storage["Zone 3: Shared Ledger Volume"]
        DataVol[("hl-data volume\n/app/data\natomic JSON/Parquet/JSONL")]
    end

    subgraph Worker["Zone 4: Privileged Worker"]
        Sched["worker container\n(48-job scheduler.py, UID 1000,\nflock locks, opt-in Testnet key,\nTelegram + LLM keys)"]
    end

    subgraph External["Zone 5: External APIs & Exchanges"]
        HLInfo["Hyperliquid Mainnet /info\n(read-only public API)"]
        HLTest["Hyperliquid Testnet\n/info + /exchange"]
        Venues["CEX/DEX Public Feeds +\nHyperEVM RPC"]
        TGLLM["Telegram Bot API +\nGemini/OpenAI/OpenRouter/Anthropic"]
    end

    subgraph CICD["Zone 6: Release Control Plane"]
        GHA["GitHub Actions\n(ci.yml / release.yml)"]
        GHCR["GHCR immutable\n:sha-<40-hex> images"]
        Dokploy["Dokploy API\n(compose.update + deploy)"]
    end

    Browser -->|HTTPS| Traefik
    Scraper -->|HTTPS| Traefik
    Traefik --> Nginx
    Nginx -->|"/api/*, /metrics, /healthz"| FastAPI
    FastAPI -.->|":ro mount"| DataVol
    FastAPI -->|"on-demand read-only (3-5s cache)"| HLInfo
    FastAPI -->|"on-demand read-only"| Venues
    Sched -->|":rw atomic writes"| DataVol
    Sched -->|"read-only market/state"| HLInfo
    Sched -->|"opt-in ALO orders (hard-pinned)"| HLTest
    Sched --> Venues
    Sched -->|"alerts + AI summaries"| TGLLM
    GHA --> GHCR
    GHA -->|"deploy_dokploy.py"| Dokploy
```

### Core Architectural Properties
- **Privilege separation:** `backend` has **read-only** filesystem access (`hl-data:/app/data:ro`) and **zero** exchange private keys, Telegram tokens, or LLM API keys. Only `worker` holds write access to `hl-data` and optional signing/alert credentials.
- **Zero database:** State is stored in atomic temp-file-and-replace JSON/Parquet/JSONL artifacts (`hl-data`); SIWE authentication uses stateless HMAC-signed cookies and HMAC-signed single-use nonces with an in-memory bounded replay table.
- **Default-off execution:** `HL_ENABLE_TESTNET_EXECUTION=false` by default; `hl_testnet_executor.py` and the code behind it (`execution/contracts.py`, `execution/adapters/`, `execution/testnet/`) are hard-pinned to `https://api.hyperliquid-testnet.xyz`. Separate mainnet micro-execution (`cross_usdc_micro_execution.py`) is CLI-only and fail-closed behind `HL_ALLOW_MAINNET_MICRO_EXECUTION=I_UNDERSTAND_REAL_MONEY`.

---

## 2. Protected Assets & Sensitivity Tiers

| Tier | Asset | Location / Env Vars | Impact if Compromised |
| --- | --- | --- | --- |
| **Tier 0 — Critical Credentials & Signing** | Hyperliquid Testnet API/Agent key & CEX/Mainnet micro-exec keys | `HL_TESTNET_PRIVATE_KEY`, `HL_TESTNET_SUBACCOUNTS_JSON`, local `.env`, Dokploy env | Unauthorized order placement, position manipulation, or real-funds loss if mainnet opt-in is abused. |
| **Tier 0 — Release & Infra Credentials** | Dokploy API key, GitHub Actions tokens, GHCR push | `DOKPLOY_API_KEY`, `DOKPLOY_API_URL`, `DOKPLOY_COMPOSE_ID`, `GITHUB_TOKEN` | Production container takeover, secret exfiltration from Dokploy compose env. |
| **Tier 1 — Auth & Operational Secrets** | SIWE HMAC key, Metrics token, Telegram & LLM keys | `HL_AUTH_SECRET`, `HL_METRICS_BEARER_TOKEN`, `TELEGRAM_*_BOT_TOKEN`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY` | Session forgery (Admin impersonation), unauthorized alerts/phishing, LLM billing abuse, metrics exposure. |
| **Tier 1 — Execution Risk State** | Global circuit breaker, drawdown/capital floor, executor audit ledger | `circuit_breaker.json`, `hl_testnet_drawdown.json`, `hl_testnet_audit.jsonl`, `hl_reconciliation/latest.json` | Disabled kill-switch, bypassed drawdown/capital floor, unlogged orders. |
| **Tier 2 — Authenticated Account Data** | Admin wallet list, watched Mainnet wallets, live account positions/fills | `HL_ADMIN_WALLETS`, `HL_MAINNET_WATCH_ADDRESSES`, `GET /api/v1/live/account` | Unauthorized disclosure of private/watched wallet holdings and trading activity (IDOR). |
| **Tier 3 — Public Desk Telemetry** | Paper strategies, market scanners, analytics, build metadata | `/api/v1/overview`, `/api/v1/analytics`, `/api/v1/live/arb-spreads`, `/build-info.json` | Integrity/availability impact (corrupted UI, cache DoS, address unmasking if redaction fails). |

---

## 3. Entry Points & Attack Surface

### A. HTTP Endpoints (`docker/nginx.conf` -> `src/hl_quant/api/app.py` + `src/hl_quant/api/routers/*.py`)
| Route(s) | Method | Auth | Untrusted Inputs | Key Controls |
| --- | --- | --- | --- | --- |
| `/`, `/index.html`, `/assets/*`, `/build-info.json`, `/nginx-health` | `GET` | Public | Path, headers | Static Nginx serving, strict CSP, `nosniff`, `SAMEORIGIN`. |
| `/healthz`, `/api/v1/healthz`, `/api/v1/build-info.json` | `GET` | Public | Headers | Read-only status, `Cache-Control: no-store`. |
| `/metrics`, `/api/v1/metrics` | `GET` | Optional Bearer (`HL_METRICS_BEARER_TOKEN`) or fail-closed 403 (`HL_REQUIRE_METRICS_AUTH=true`) | `Authorization` header | Constant-time `hmac.compare_digest`, Nginx `limit_req`, input sanitization when unauthenticated. |
| `/api/v1/overview`, `/analytics`, `/payback`, `/spot-perp`, `/autopilot`, `/autopilot/attribution`, `/metamodel/positions`, `/hip3/persistence`, `/events/latest`, `/attribution`, `/scheduler/status`, `/promoted-alphas`, `/portfolios`, `/portfolios/live`, `/diagnostics/doctor`, `/diagnostics/gates`, `/mm/diagnostics`, `/risk/stress`, `/live/reconciliation-bridge`, `/v2/architecture` | `GET` | Public | Headers | Read-only snapshots via `sanitize_json`, 2s fingerprint cache, `limit_req`. |
| `/api/v1/strategies/{strategy_id}`, `/export.csv`, `/api/v1/updates` | `GET` | Public | `strategy_id`, `limit` | Allowlist lookup, length/range clamping, bounded `subroute_cache` (no `None` caching), sanitized `Content-Disposition`. |
| `/api/v1/live/arb-spreads`, `/arb-depth`, `/arb-history` | `GET` | Public | Venue, symbol, `min_day_vol_usd`, `limit`, `force` | `_enforce_live_fanout_rate_limit`, clamped query bounds, 4-5s TTL cache + in-flight deduplication, fixed venue allowlist (no URL input); Hyperliquid reads of `/arb-history` share the process-wide budget below. |
| `/api/v1/auth/nonce` | `GET` | Public | `chain_id`, `Host` | Stateless HMAC-signed 50-char hex nonce (5m TTL, domain-bound), DoS-resistant against cache eviction. |
| `/api/v1/auth/verify`, `/api/v1/auth/logout` | `POST` | Public / Cookie | JSON `{address, message, signature}`, `Origin`, `Host` | `_enforce_same_origin`, EIP-191 recovery, domain/URI/time validation, bounded `_used_nonces` replay guard, `HttpOnly; SameSite=Strict` cookie. |
| `/api/v1/auth/session` | `GET` | Optional Cookie | `hl_desk_session` cookie | Constant-time HMAC verification, expiry & `HL_ADMIN_WALLETS` re-check. |
| `/api/v1/auth/api-token` | `POST` | **SIWE Cookie Required** | `ttl_days`, `Origin`, `Host` | `_enforce_same_origin`, clamped TTL, read-only `hlro_` token kept in an `HttpOnly; SameSite=Strict` cookie. |
| `/api/v1/auth/api-token/current`, `/api/v1/auth/api-token/verify` | `GET` | SIWE cookie / Bearer | Cookies, `Authorization` header | Token shown only to a session of the same wallet; HMAC, expiry and `jti` revocation checks. |
| `/api/v1/trades`, `/trades/{trade_id}/timeline`, `/positions/spread-history`, `/scanner/pair-history`, `/portfolios/{portfolio_id}`, `/activity` | `GET` | Public | IDs, symbols, `strategy`, `status`, `window`, `limit` | Allowlisted ids, strict regex on symbols (no path input), clamped limits, unknown ids never cached, `sanitize_json` redaction; the two history routes read exchanges on demand and have a per-IP fan-out limit (`api/fanout_limits.py`), a process-wide budget of 400 Hyperliquid request weight a minute (`common/hl_weight.py`; the worker shares the IP and its 1,200) and a 20s cache of failed reads. |
| `/api/v1/live/account` | `GET` | **SIWE Cookie or read-only Bearer Required** | `network`, `address`, `force` | `401` if unauthenticated, `normalize_evm_address`, `can_access_address` IDOR check (`403`), `network in {"mainnet","testnet"}`. |
| `/api/docs`, `/api/openapi.json` | `GET` | Public (opt-in only) | Query/headers | Disabled by default (`HL_ENABLE_API_DOCS=false`). |

### B. Background Worker, CLI & Ops Entrypoints
- `src/hl_quant/scheduler.py`: Runs 48 UTC jobs, most of them as child subprocesses, with per-job kernel `flock`, `SIGTERM` process-group draining, redacted stderr/alerts.
- `src/hl_quant/ops_lock.py` & `scripts/ops/*.sh`: Kernel `flock` wrapper for local cron execution.
- `scripts/analytics/run_hl_testnet_executor.py`, `scripts/analytics/run_hl_mm_testnet.py`, `src/hl_quant/cross_usdc_micro_execution.py`: Explicit CLI order-execution entrypoints (the Testnet executor CLI delegates to `src/hl_quant/apps/testnet_executor/`).
- `scripts/ops/deploy_dokploy.py`, `scripts/ops/cutover_local_crons_to_dokploy.py`, `scripts/ops/backup_hl_data.py`, `scripts/ops/publish_wiki.sh`: Infrastructure deployment, cron migration, backup, and wiki sync tooling.

### C. External Data Inputs (Untrusted Network Boundary)
- Market/account JSON from Hyperliquid `/info`, Binance, Bybit, OKX, Lighter, Extended, dYdX v4, Paradex, Pendle Boros, and HyperEVM RPC.
- LLM JSON completions returned by Gemini / OpenAI / OpenRouter / Anthropic (`telegram_ai_explainer.py`).

### D. CI/CD Workflows
- `.github/workflows/ci.yml`: Triggered on PRs to `main` (untrusted fork/contributor diffs possible).
- `.github/workflows/release.yml`: Triggered on pushes to protected `main` and `workflow_dispatch`; builds/pushes GHCR images and deploys to Dokploy.

---

## 4. Trust Boundaries & Attacker Profiles

### Trust Boundaries
1. **TB1 — Internet -> Dokploy Traefik / Nginx (`frontend`):** Untrusted HTTP clients enter TLS-terminated edge proxy. Traefik/Nginx normalize `Host`, `X-Forwarded-Proto`, `X-Forwarded-For`, apply rate limiting, and inject security headers.
2. **TB2 — `frontend` -> `backend` (`api/app.py`, `api/routers/*`):** Internal Docker bridge only. `backend` validates SIWE tokens, same-origin headers, query bounds, and authorization (`can_access_address`).
3. **TB3 — `backend` (`:ro`) <-> `hl-data` <-> `worker` (`:rw`):** Shared volume isolates read-only web traffic from privileged worker state and credentials.
4. **TB4 — `worker` / `backend` -> External Exchanges, RPC & LLM APIs:** External responses are untrusted data (can contain malformed values, NaN/Inf, spoofed HTML, prompt injections, or oversized payloads).
5. **TB5 — Pull Request -> Protected `main` -> Release / Dokploy:** Untrusted code or instruction-file changes must be blocked by PR review + required CI (`tests`, `frontend`) before touching `release.yml` secrets.

### Attacker Profiles
- **A1 — Unauthenticated Internet Attacker:** Can hit all public HTTP routes, spoof headers/origins, attempt SIWE forgery/replay, probe path traversal, or attempt cache/CPU DoS.
- **A2 — Authenticated Non-Admin SIWE User:** Holds a valid self-wallet cookie (when `HL_ADMIN_WALLETS` is empty); tries to escalate to Admin or inspect another wallet via `/api/v1/live/account` (IDOR).
- **A3 — Compromised Upstream API / Malicious On-Chain Data:** Injects extreme prices (`NaN`/`Inf`/0), stale feeds, HTML/script strings, or prompt-injection payloads into market or on-chain fields.
- **A4 — Malicious PR / Compromised Dependency:** Submits subtle changes to relax execution guards, leak secrets in logs/CI, weaken CSP/auth, or poison `AGENTS.md` / `SECURITY.md` / workflow files.

---

## 5. Priority Threat Scenarios & Mitigations

### T1 — Accidental Mainnet Execution or Unbounded Automated Trading Loss
- **Affected paths:** `src/hl_quant/hl_testnet_executor.py`, `src/hl_quant/execution/contracts.py`, `src/hl_quant/execution/adapters/`, `src/hl_quant/execution/testnet/`, `src/hl_quant/cross_usdc_micro_execution.py`, `src/hl_quant/hl_circuit_breaker.py`, `src/hl_quant/scheduler.py`, `scripts/analytics/run_hl_testnet_executor.py`, `src/hl_quant/apps/testnet_executor/`, `scripts/analytics/run_hl_mm_testnet.py`, `scripts/ops/cutover_local_crons_to_dokploy.py`.
- **Existing controls:** Hard-pinned `TESTNET_API_URL`, `HL_ENABLE_TESTNET_EXECUTION=false` default, `require_mainnet_execution_opt_in()` (`HL_ALLOW_MAINNET_MICRO_EXECUTION=I_UNDERSTAND_REAL_MONEY`), `require_agent_wallet`, `RiskLimits` (`max_child_usd`, `max_drawdown_pct`, `max_capital_loss_pct`, `HARD_DATA_VIOLATIONS`), `circuit_breaker.json` manual-ack latching, and single-executor cutover guard.
- **Reviewer focus:** Flag any refactor that makes `TESTNET_API_URL` configurable from env/args, flips default execution flags to `true`, skips kill-switch/circuit-breaker checks, allows non-finite (`NaN`/`Inf`) prices/sizes to pass validation, or permits dual concurrent executors.

### T2 — Credential, Key, or Private Address Exfiltration
- **Affected paths:** `docker-compose.dokploy.yml`, `src/hl_quant/api/app.py`, `src/hl_quant/api/routers/metrics.py`, `src/hl_quant/scheduler.py`, `src/hl_quant/telegram_ai_explainer.py`, `src/hl_quant/cross_usdc_micro_execution.py`, `scripts/ops/deploy_dokploy.py`, `.github/workflows/release.yml`.
- **Existing controls:** `backend` has zero trading/Telegram/LLM/Dokploy env vars; `sanitize_json` / `_redact_error_text` / `_redact_worker_error` / `_redact_ai_error` / `_redact_snippet` scrub 64-hex keys, Telegram tokens, API keys, and mask EVM addresses; `FORBIDDEN_ARTIFACT_KEYS` strips private fields from micro-execution evidence.
- **Reviewer focus:** Flag any secret added to `backend`/`frontend` compose env, any raw exception/stderr returned to HTTP responses or logs without redaction, any new dict field holding wallet addresses not covered by `_ADDRESS_KEYS`, or any CI step printing env vars.

### T3 — SIWE Authentication Bypass, Replay, CSRF, or IDOR
- **Affected paths:** `src/hl_quant/api/siwe_auth.py` (re-exported by `src/hl_quant/live_desk.py`), `src/hl_quant/api/app.py`, `src/hl_quant/api/routers/auth.py`, `src/hl_quant/api/routers/live.py`, `frontend/src/components/LiveAccountTab.tsx`, `docker/nginx.conf`.
- **Existing controls:** EIP-191 signer recovery, exact domain + URI host check, timestamp windows, HMAC-signed stateless nonces, bounded `_used_nonces` replay table (429 on saturation), `HttpOnly; SameSite=Strict; Path=/api/v1; Secure` cookie, `_enforce_same_origin` on `POST /auth/verify` and `/auth/logout`, `can_access_address` IDOR check, `HL_ADMIN_WALLETS` enforced on both mint and verify, and `X-Forwarded-Host $http_host` in Nginx.
- **Reviewer focus:** Flag relaxed domain/URI comparison, non-constant-time MAC comparisons, unbounded nonce/replay dicts, cookies missing `HttpOnly`/`SameSite=Strict`/`Secure`, bypassing `can_access_address`, or trusting client-supplied `X-Forwarded-Host`.

### T4 — Public Endpoint DoS, Path Traversal, Header/CSV Injection & SSRF
- **Affected paths:** `src/hl_quant/api/app.py`, `src/hl_quant/api/routers/*.py`, `src/hl_quant/hl_strategy_updates.py`, `src/hl_quant/api/live_*.py` (re-exported by `src/hl_quant/live_desk.py`), `docker/nginx.conf`.
- **Existing controls:** Nginx `limit_req` (`10r/s`, burst 30), bounded LRU `subroute_cache` (128 entries, skips `None`; trade-timeline 404s go to a separate 256-entry LRU miss cache under the same input fingerprint, so unknown IDs never evict positive entries), sleeve-scoped trade-timeline lookup by ID prefix, bounded `?include=` overview byte cache (16 entries) and `LiveDeskService._cache` (128 entries), clamped query limits, allowlisted `strategy_id`, sanitized `Content-Disposition` filename, fixed upstream venue URLs, explicit `httpx` timeouts.
- **Reviewer focus:** Flag new user-controlled path/query parameters used in file paths, cache keys, outbound HTTP URLs, or response headers; flag unescaped external strings written to CSV exports.

### T5 — Frontend XSS, CSP Erosion, or Malicious Browser Wallet Signing
- **Affected paths:** `frontend/src/**`, `docker/nginx.conf`, `docker/frontend.Dockerfile`.
- **Existing controls:** React auto-escaping (no `dangerouslySetInnerHTML`), strict Nginx CSP (`script-src 'self'; object-src 'none'`), read-only EIP-1193 `personal_sign` flow in `LiveAccountTab.tsx`, zero Web3 SDK supply-chain bloat.
- **Reviewer focus:** Flag any raw HTML injection, weakened CSP (`unsafe-inline`/`unsafe-eval` in `script-src`), secrets placed in `localStorage`, or new wallet RPC methods beyond read-only SIWE.

### T6 — Upstream Data Poisoning & Telegram AI Prompt/HTML Injection
- **Affected paths:** `src/hl_quant/telegram_ai_explainer.py`, `src/hl_quant/hl_onchain_event_alpha.py`, `src/hl_quant/scheduler.py`.
- **Existing controls:** Structured JSON output parsing with deterministic fallback, HTML escaping on rendered output, `_redact_ai_error`, operator-only LLM config.
- **Reviewer focus:** Flag unescaped LLM output or external coin/protocol strings injected directly into Telegram HTML (`parse_mode=HTML`), or external data allowed to trigger automated trading/ops actions from AI text.

### T7 — Subprocess Injection, Lock Races & Backup/Artifact Tampering
- **Affected paths:** `src/hl_quant/scheduler.py`, `src/hl_quant/ops_lock.py`, `src/hl_quant/storage/data_backup.py`, `scripts/ops/backup_hl_data.py`, `scripts/ops/*.sh`.
- **Existing controls:** Explicit argv `subprocess.Popen` (no `shell=True`), kernel `flock` single-instance locking, atomic temp-file + `replace()` writes. Daily data copies go to a volume mounted only in `worker` (`hl-backups`), leave out key files and any file with a secret of the worker, and are unpacked with `filter="data"`. The volume is on the same server and writable by every process of `worker`: it covers accidents, not a compromised worker or a lost disk.
- **Reviewer focus:** Flag `shell=True`, unquoted shell variable expansion in `scripts/ops/*.sh`, non-atomic writes to risk/circuit-breaker JSON files, or unsafe archive extraction.

### T8 — CI/CD, Container & Agent Instruction Supply-Chain Compromise
- **Affected paths:** `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `docker/*.Dockerfile`, `scripts/ops/deploy_dokploy.py`, `pyproject.toml`, `uv.lock`, `frontend/package-lock.json`, `AGENTS.md`, `SECURITY.md`, `docs/threat-model.md`.
- **Existing controls:** Protected `main` ruleset (`tests` + `frontend` required), least-privilege workflow `permissions`, `persist-credentials: false`, locked dependency installs, non-root `appuser` containers, pre-push smoke tests, immutable `:sha-<40-hex>` deployment, `autoDeploy == false` verification.
- **Known residual risk — the promoted-alpha strategy sandbox is not a security boundary:** `src/hl_quant/strategy_sandbox.py` runs the models of `config/promoted_alphas/models` every hour in the `worker` container as the same user. Its AST check restricts names and imports, not what the attributes of allowed packages lead to, so a hostile model could read files and process environments (Testnet, Telegram and LLM keys), write to `hl-data`, or read forward returns past the look-ahead check. The effective control is review: a model runs only after its source is merged to protected `main` with a matching `sha256`. Review model code as production code with access to worker secrets and reject any use of package internals or file readers and writers (`load*`, `read_*`, `to_*`). Real isolation needs a separate user or container without secrets, network and the data volume.
- **Reviewer focus:** Flag workflow expression injection (`${{ github.event.* }}` inside `run:`), elevated `permissions`, mutable image tags deployed to production, unlocked dependency installs, root container regressions, or instruction-file tampering.

---

## 6. Deployment Assumptions & Out-of-Scope Threats

Automated and manual reviews should treat the following as **deployment facts** unless a PR explicitly changes them:
- Dokploy Traefik terminates TLS with valid certificates and is the sole public ingress to `frontend:80`; `backend:8000` is reachable only over the private Docker network.
- `HL_TESTNET_PRIVATE_KEY` belongs to a dedicated Hyperliquid Testnet API/Agent wallet with **no withdrawal permissions** and no Mainnet funds.
- The Dokploy host OS, Docker daemon, and GitHub repository admins are trusted.
- Physical access, compromised user browsers/MetaMask extensions, and upstream exchange outages (Hyperliquid/CEX downtime) are outside application-code control (though fail-closed risk handling on upstream errors IS in scope).

---

## 7. Security Regression Test Map

| Threat Area | Automated Test Coverage |
| --- | --- |
| T1 (Execution hard-pin, risk limits, circuit breaker, mainnet opt-in, dual-executor guard) | `tests/test_hl_testnet_executor.py`, `tests/test_testnet_execution_high_fixes.py`, `tests/test_testnet_capital_floor_and_true_max_dd.py`, `tests/test_pr5_netting_circuit_breaker_and_agent_wallet.py`, `tests/test_circuit_breaker_h6_systemic.py`, `tests/test_cross_usdc_micro_execution.py`, `tests/test_cutover_local_crons.py` |
| T2 & T4 (API sanitization, metrics bearer auth, redaction, bounded caches, header sanitization) | `tests/test_api_app.py`, `tests/test_comprehensive_audit_hardening.py`, `tests/test_deploy_dokploy.py`, `tests/test_scheduler.py` |
| T3 & T5 (SIWE crypto verification, nonce replay, same-origin CSRF, IDOR, frontend wallet flow) | `tests/test_live_desk_siwe.py`, `frontend/src/__tests__/LiveAccountTab.test.tsx`, `frontend/src/__tests__/App.test.tsx` |
| T6 & T7 (Telegram AI redaction/escaping, worker locks, atomic backup) | `tests/test_telegram_ai_explainer.py`, `tests/test_scheduler.py`, `tests/test_data_backup.py` |
