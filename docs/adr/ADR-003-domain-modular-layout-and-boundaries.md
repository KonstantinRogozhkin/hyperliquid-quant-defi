# ADR-003: Domain Modular Layout, Enforced AST Boundaries & Declarative Config Layer

- **Status:** Accepted (Phase 3 modularization stacked on `feat/v2.1-registry-execution-core-ledger`; `main` remains frozen during the 7–14-day Forward Judge clean-sample window)
- **Date:** 2026-12-06
- **Builds On:** [ADR-001 (Architecture v2.1)](ADR-001-v2.1-registry-execution-core-ledger.md), [ADR-002 (Architecture v2.2)](ADR-002-v2.2-data-bus-unified-optimizer-shadow.md)
- **Scope:**
  - Domain modular package hierarchy under `src/hl_quant/` (`domain/`, `data/`, `portfolio/`, `treasury/`, `execution/`, `storage/`, `shadow/`, `apps/`, `common/`, `api/`)
  - Declarative versioned YAML configs under `config/` + `src/hl_quant/common/config_loader.py`
  - AST architectural invariant suite (`tests/invariants/test_architecture_boundaries.py`) and fast `Makefile` lanes (`test-invariants`, `test-v2`)
  - Strangler-fig migration rules for legacy flat monoliths

---

## 1. Context

ADR-001 and ADR-002 introduced the core v2.1/v2.2 building blocks (`InstrumentRegistry`, `FactorStore`, `OrderLedger`, `ExecutionCore`, `MarketDataBus`, `UnifiedPortfolioOptimizer`, `CentralTreasuryEngine`, `ShadowRunner`), but the repository still used a flat `src/hl_quant/*.py` directory containing 60+ modules alongside multi-thousand-line legacy files (`hl_mm_avellaneda_stoikov.py`, `hl_autopilot.py`, `hl_testnet_executor.py`).

Without explicit package layers, machine-enforced import boundaries, and a versioned declarative `config/` hierarchy:
1. Pure domain/math/risk logic can silently acquire network, SQLite, or venue SDK dependencies.
2. Read-only API/metrics surfaces (`api/`, `metrics.py`) rely on manual review alone to avoid opening live WAL SQLite ledgers or importing live execution adapters.
3. Paper simulation (`paper_l2.py`) and hard-pinned Testnet execution (`hl_testnet.py`) lack automated AST guardrails against accidental SDK leakage or `base_url` overrides.
4. Strategy and environment defaults remain scattered across Python literals rather than auditable, secret-free YAML files.

---

## 2. Decision

### 2.1 Domain Modular Package Layout
Organize v2.x capabilities into cohesive, bounded subpackages under `src/hl_quant/` (each module strictly `<= 1,200` lines):

| Package | Responsibility | Allowed Dependencies |
| --- | --- | --- |
| `src/hl_quant/domain/` | Pure instruments, calendars, fee tiers, eligibility policies, risk factors, canonical contracts | Stdlib + `numpy` only (zero I/O, zero outer layers) |
| `src/hl_quant/common/` | Safe declarative YAML config loader & cross-layer typed builders | Stdlib + `yaml.safe_load` + domain/portfolio/treasury/shadow dataclasses |
| `src/hl_quant/data/` | Read-only public WebSocket `MarketDataBus`, `MarketDataDaemon`, atomic snapshot IPC | `domain/`, `websockets`, stdlib |
| `src/hl_quant/portfolio/` | Pure-NumPy TC-aware `UnifiedPortfolioOptimizer` and intent netting | `domain/`, `numpy`, stdlib (no I/O, storage, or adapters) |
| `src/hl_quant/treasury/` | Desk-wide cross/isolated margin & idle-capital `CentralTreasuryEngine` | `domain/`, stdlib (no I/O, storage, or adapters) |
| `src/hl_quant/storage/` | Append-only SQLite WAL `OrderLedger`, boot reconciliation, read-only JSON summary export | `domain/`, `sqlite3`, stdlib |
| `src/hl_quant/execution/` | Venue-agnostic `ExecutionCore`, `VenueAdapter` protocol, offline `adapters/paper_l2.py`, hard-pinned `adapters/hl_testnet.py` | `domain/`, `storage/`, venue SDK only inside `adapters/hl_testnet.py` |
| `src/hl_quant/shadow/` | `ParameterBundle`, `ParameterStore`, parallel `ShadowRunner`, `ForwardJudgePromoter` | `domain/`, `execution/` (paper adapter), `numpy` |
| `src/hl_quant/apps/` | Event-driven `LowLatencyExecutionRunner` and plane-isolated runtime orchestration | Composes `domain/`, `data/`, `execution/`, `portfolio/`, `treasury/`, `shadow/` |
| `src/hl_quant/api/` & `metrics.py` (+ `telemetry/` collectors) | Strictly read-only FastAPI backend (`hl-data:/app/data:ro`) & OpenMetrics exporter (`metrics.py` facade over the ordered `telemetry/collectors` pipeline) | JSON/Parquet snapshots only (never `sqlite3`, `storage`, or live execution) |

### 2.2 Declarative Versioned `config/` Layer
Introduce a secret-free, versioned YAML layer loaded exclusively through `hl_quant.common.config_loader`:
- `config/instruments.yaml`: canonical `hip3_standard_fee_markets`, `toxic_blacklist`, and `default_eligibility_policy`.
- `config/strategies/mm_hip3.yaml`: low-latency HIP-3 Growth Mode MM parameters (`max_quote_age_ms`, `max_feed_stale_ms`, `hip3_growth_only`, `hip3_growth_maker_fee_bps`, `btc_dvol_warn`, `btc_dvol_halt`).
- `config/strategies/unified_portfolio.yaml`: `optimizer` and `treasury` sections mapping to `PortfolioOptimizerConfig` and `CentralTreasuryConfig`.
- `config/strategies/shadow_promotion.yaml`: `promotion_policy` section mapping to `PromotionPolicy`.
- `config/strategies/scheduler_defaults.yaml`: `jobs.<job>.HL_*` string defaults for scheduler job CLI parameters, resolved in `build_job_specs()` as `os.environ.get(name, default)` (explicit env always wins). Loaded by `load_scheduler_param_defaults()`, which additionally rejects any env name matching `SCHEDULER_DEFAULTS_DENIED_ENV_TOKENS` (execution opt-in / job gates, the whole `HL_TESTNET_*` surface, mainnet, kill-switch / circuit breaker / capital-loss, credentials, worker infrastructure), non-string values and duplicates.
- `config/envs/{paper,testnet,mainnet}.yaml`: environment profiles with `mode`, `equity_usd`, `max_child_usd`, `worker_plane`, and mandatory `enable_testnet_execution: false` / `enable_mainnet_execution: false` (`mainnet.yaml` additionally mandates `read_only: true`).

`src/hl_quant/common/config_loader.py` enforces:
1. Strict `yaml.safe_load` parsing only (never `yaml.load`).
2. Strict strategy/env allowlists and canonical path containment (rejecting `..`, `/`, `\`, and unknown profile names).
3. Immutable `SECURITY_PROTECTED_CONFIG_KEYS` denylist rejecting `testnet_api_url`, `api_url`, `base_url`, `hl_enable_testnet_execution`, `hl_allow_mainnet_micro_execution`, `require_agent_wallet`, `manual_ack_required`, `max_capital_loss_pct`, `private_key`, `hl_auth_secret`, auth tokens, and secret-like literals.
4. Strict `val is False` enforcement on `enable_testnet_execution` and `enable_mainnet_execution` anywhere in the YAML tree.

### 2.3 Enforced AST Architecture Boundaries
`tests/invariants/test_architecture_boundaries.py` (run via `make test-invariants` and `make test-v2`) statically parses Python ASTs (including resolved relative imports) and YAML configs to enforce 7 hard rules on every PR:
1. `src/hl_quant/domain/**` never imports `httpx`, `websockets`, `sqlite3`, `fastapi`, `uvicorn`, `hl_quant.execution`, `hl_quant.storage`, `hl_quant.data`, `hl_quant.api`, `hl_quant.scheduler`, or `scripts`.
2. `src/hl_quant/api/**`, `src/hl_quant/metrics.py` and `src/hl_quant/telemetry/**` never import `sqlite3`, `hl_quant.storage`, `hl_quant.execution.adapters.hl_testnet`, `hl_quant.hl_testnet_executor`, or `hl_quant.cross_usdc_micro_execution`.
3. No file in `src/hl_quant/**` ever imports `scripts` or `research`.
4. `src/hl_quant/portfolio/**` and `src/hl_quant/treasury/**` never import `httpx`, `websockets`, `sqlite3`, `hl_quant.execution.adapters`, or `hl_quant.storage`.
5. `src/hl_quant/execution/adapters/paper_l2.py` never imports `hyperliquid`, `httpx`, or `websockets`; `src/hl_quant/execution/adapters/hl_testnet.py` has no `base_url` parameter and pins `TESTNET_API_URL`.
6. Every `config/**/*.{yaml,yml}` parses cleanly with `yaml.safe_load`, contains no 64-hex keys or bot tokens, and never sets `enable_testnet_execution: true` or `enable_mainnet_execution: true`.
7. Every Python module inside the 9 v2 domain packages is `<= 1,200` lines (excluding legacy flat compatibility shims).

### 2.4 Strangler-Fig Migration Rules for Legacy Flat Modules
Large legacy flat modules (`hl_mm_avellaneda_stoikov.py`, `hl_autopilot.py`, `hl_testnet_executor.py`) are migrated incrementally without big-bang rewrites:
1. **Zero-Breakage Re-Export Shims:** Flat top-level modules (`instrument_registry.py`, `order_ledger.py`, `execution_core.py`, `market_data_bus.py`, `portfolio_optimizer.py`, `central_treasury.py`, `shadow_runner.py`, `low_latency_runner.py`) remain valid import paths re-exporting symbols from their new domain packages so existing scripts, API routes, and 2,000+ tests never break.
2. **Pure Core First:** Extract pure mathematical, pricing, calendar, and risk primitives out of legacy monoliths into `domain/`, `portfolio/`, and `treasury/` first—preserving `< 20 µs` p50 MM hot-loop latency (`make bench-mm`).
3. **Edge Isolation Second:** Move external HTTP/WS/SDK/SQLite side effects exclusively behind `data/`, `storage/`, and `execution/adapters/`.
4. **No Monolith Growth:** New features and config tuning MUST land in the modular v2 packages and declarative `config/` YAML files rather than expanding legacy flat files; legacy entrypoints delegate into the new components until retired.

---

## 3. Security & Compatibility Invariants Preserved

1. **Testnet Hard-Pin & Default-Off:** `TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"` and `HL_ENABLE_TESTNET_EXECUTION=false` remain hard-pinned in code and untouchable from `config/`.
2. **Read-Only Backend (`:ro`) & API Compatibility:** `api/**`, `metrics.py` and `telemetry/**` remain isolated from SQLite and live execution; all `/api/v1/*` JSON schemas remain unchanged.
3. **Zero New Third-Party Dependencies:** Uses stdlib `ast`, `pathlib`, `re`, and existing `pyyaml` (`yaml.safe_load`) only.
