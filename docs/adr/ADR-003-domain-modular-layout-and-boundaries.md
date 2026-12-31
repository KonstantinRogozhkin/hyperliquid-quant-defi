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

> **2026-12-17:** the v2.2 `UnifiedPortfolioOptimizer`, `CentralTreasuryEngine` and `ShadowRunner` / `ForwardJudgePromoter` contour was removed. Portfolios run through one engine: the Autopilot tick and the virtual portfolios of `config/portfolios/`.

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
| `src/hl_quant/domain/` | Pure instruments, calendars, fee tiers, eligibility policies, risk factors, L2 book snapshot types (`books.py`), canonical contracts | Allowlist: stdlib (minus I/O modules), `numpy`/`pandas`, `hl_quant.domain.*`, `hl_quant.common.num`. Zero file/env I/O; persistence lives in `storage/snapshots.py` |
| `src/hl_quant/common/` | Safe declarative YAML config loader & cross-layer typed builders | Stdlib + `yaml.safe_load` + domain/portfolio/treasury/shadow dataclasses |
| `src/hl_quant/data/` | Read-only public WebSocket `MarketDataBus`, `MarketDataDaemon`, atomic snapshot IPC | `domain/`, `common/`, `websockets`, stdlib (never `execution*` or `hl_mm_*`; the paper adapter is a structural `PaperBookSink`) |
| `src/hl_quant/portfolio/` | Pure-NumPy portfolio math shared by the Autopilot and the paper books (projection, regimes, Bayes/CUSUM, capacity) | `domain/`, `numpy`, stdlib (no I/O, storage, or adapters) |
| `src/hl_quant/storage/` | Append-only SQLite WAL `OrderLedger`, boot reconciliation, read-only JSON summary export, `InstrumentRegistry` / `FactorStore` JSON snapshots | `domain/`, `common/`, `sqlite3`, stdlib |
| `src/hl_quant/execution/` | Venue-agnostic `ExecutionCore`, `VenueAdapter` protocol, pure response `envelopes.py`, offline `adapters/paper_l2.py`, hard-pinned `adapters/hl_testnet.py` | `domain/`, `risk/`, `storage/`; venue SDK / `hl_testnet_executor` only in `core.py` and `adapters/hl_testnet.py` (package `__init__`s resolve lazily) |
| `src/hl_quant/apps/` | Event-driven `LowLatencyExecutionRunner`, plane-isolated runtime orchestration, disk-reading reconcilers such as `mm_universe.resolve_unified_mm_universe` | Composes `domain/`, `data/`, `execution/`, `portfolio/`, `treasury/`, `shadow/` |
| `src/hl_quant/api/` & `metrics.py` (+ `telemetry/` collectors) | Strictly read-only FastAPI backend (`hl-data:/app/data:ro`) & OpenMetrics exporter (`metrics.py` facade over the ordered `telemetry/collectors` pipeline) | JSON/Parquet snapshots only (never `sqlite3`, `storage`, or live execution) |

### 2.2 Declarative Versioned `config/` Layer
Introduce a secret-free, versioned YAML layer loaded exclusively through `hl_quant.common.config_loader`:
- `config/instruments.yaml`: canonical `toxic_blacklist` with its TTL review metadata.
- `config/strategies/mm_hip3.yaml`: low-latency HIP-3 Growth Mode MM parameters (`max_quote_age_ms`, `max_feed_stale_ms`, `hip3_growth_only`, settlement window).
- `config/strategies/scheduler_defaults.yaml`: `jobs.<job>.HL_*` string defaults for scheduler job CLI parameters, resolved in `build_job_specs()` as `os.environ.get(name, default)` (explicit env always wins). Loaded by `load_scheduler_param_defaults()`, which additionally rejects any env name matching `SCHEDULER_DEFAULTS_DENIED_ENV_TOKENS` (execution opt-in / job gates, the whole `HL_TESTNET_*` surface, mainnet, kill-switch / circuit breaker / capital-loss, credentials, worker infrastructure), non-string values and duplicates.
- `config/envs/{paper,testnet,mainnet}.yaml`: environment profiles with `mode`, `worker_plane`, and mandatory `enable_testnet_execution: false` / `enable_mainnet_execution: false` (`mainnet.yaml` additionally mandates `read_only: true`).

A key that nothing reads does not stay in these files (`tests/test_config_keys_have_readers.py`): on 2026-12-30 the DVOL thresholds, the default liquidity policy, the HIP-3 fee list and the profile sizes were removed, because changing them changed nothing.

`src/hl_quant/common/config_loader.py` enforces:
1. Strict `yaml.safe_load` parsing only (never `yaml.load`).
2. Strict strategy/env allowlists and canonical path containment (rejecting `..`, `/`, `\`, and unknown profile names).
3. Immutable `SECURITY_PROTECTED_CONFIG_KEYS` denylist rejecting `testnet_api_url`, `api_url`, `base_url`, `hl_enable_testnet_execution`, `hl_allow_mainnet_micro_execution`, `require_agent_wallet`, `manual_ack_required`, `max_capital_loss_pct`, `private_key`, `hl_auth_secret`, auth tokens, and secret-like literals.
4. Strict `val is False` enforcement on `enable_testnet_execution` and `enable_mainnet_execution` anywhere in the YAML tree.

### 2.3 Enforced AST Architecture Boundaries
`tests/invariants/test_architecture_boundaries.py` (run via `make test-invariants` and `make test-v2`) statically parses Python ASTs (including resolved relative and function-local imports) and YAML configs to enforce these rules on every PR:
1. **`domain/` is a pure leaf (allowlist, 2026-12-17):** `src/hl_quant/domain/**` imports only the stdlib (minus `asyncio`, `http`, `socket`, `sqlite3`, `subprocess`, `tempfile`, `urllib` and other I/O modules), `numpy`, `pandas`, `hl_quant.domain.*` and `hl_quant.common.num`, and calls no file/env I/O (`open`, `read_text`, `write_text`, `os.environ`, `to_parquet`, ...). Pinned compat exceptions, each with a reason in the test and removable only by shrinking: the lazy PEP 562 alias `domain.mm_universe.resolve_unified_mm_universe` and the read-only `InstrumentRegistry.load_json`, both kept for scripts.
2. `src/hl_quant/api/**`, `src/hl_quant/metrics.py`, `telemetry/**`, `diagnostics/**` and `analytics/**` never import `sqlite3`, `hl_quant.storage`, `hl_quant.execution.adapters.hl_testnet`, `hl_quant.hl_testnet_executor`, or `hl_quant.cross_usdc_micro_execution`.
3. No file in `src/hl_quant/**` ever imports `scripts` or `research`.
4. `src/hl_quant/portfolio/**` never imports `httpx`, `websockets`, `sqlite3`, `hl_quant.execution.adapters`, or `hl_quant.storage`.
5. `src/hl_quant/execution/adapters/paper_l2.py` never imports `hyperliquid`, `httpx`, or `websockets`; `src/hl_quant/execution/adapters/hl_testnet.py` has no `base_url` parameter and pins `TESTNET_API_URL`.
6. Every `config/**/*.{yaml,yml}` parses cleanly with `yaml.safe_load`, contains no 64-hex keys or bot tokens, and never sets `enable_testnet_execution: true` or `enable_mainnet_execution: true`.
7. Every Python module inside the v2 packages (`V2_DOMAIN_PACKAGES`) is `<= 1,200` lines.
8. `alpha/**` and `risk/**` stay pure (no network, SQLite, storage, execution, API or scheduler imports).
9. `.gitignore` root-anchors runtime dirs; 10. `autopilot/**` never imports API, scheduler or live adapters; 11. newly promoted alpha bundles pass ruff hygiene.
12. **No package cycles:** the v2 packages form a DAG at package level, counting function-local and `TYPE_CHECKING` imports. Two edges are pinned to single files because they cannot form a module-level cycle: `common/config_loader.py -> domain` (builds `EligibilityPolicy` from YAML; `hl_quant.common` loads `config_loader` lazily) and `domain/mm_universe.py -> apps` (the lazy script alias of rule 1).
13. **No flat shims from v2:** v2 packages import canonical modules, never the root re-export shims (`execution_core`, `instrument_registry`, `order_ledger`, `market_data_bus`, `low_latency_runner`, `hl_analytics_risk`, `hl_autopilot`, `hl_diagnostics_doctor`, `hl_telemetry_diagnostics`). Remaining importers are pinned in `_PENDING_SHIM_IMPORTS` (may only shrink): `api/` (separate workstream) and the two diagnostics facades (follow-up).
14. **Import isolation:** a fresh interpreter importing `hl_quant.execution.adapters.paper_l2` or `hl_quant.data.market_data_bus` loads neither `httpx`, nor `hl_quant.hl_testnet_executor`, nor `hl_quant.hl_mm_avellaneda_stoikov`.
15. **No wall clock in pure code:** `domain/`, `alpha/`, `risk/` and `portfolio/` never call `time.time`, `time.monotonic`, `datetime.now`, `datetime.utcnow` or similar; callers pass the tick time. The only exceptions are pinned `now if now is not None else time.time()` fallbacks (`_CLOCK_FALLBACK_SITES`, may only shrink).

Two ratchets next to it hold what the package rules cannot see:
- `tests/invariants/test_import_cycles.py`: module-level imports form no cycle, and with function-local imports counted the largest group of modules that import each other in a circle has at most `MAX_COMPONENT_MODULES` members (7; it was 125 before 2026-12-30). That measure leaves out the `__init__` files of parent packages, which Python also runs; with them the largest group is 46 (`MAX_COMPONENT_WITH_PACKAGES`, it was 287), and 29 modules are part of any cycle (`MAX_CYCLIC_MODULES`, it was 141). The limits may only go down.
- `tests/invariants/test_function_length_ratchet.py`: no new function in `src/hl_quant/**` is longer than 200 lines, and the older long ones, frozen in `tests/fixtures/function_lengths_baseline.json`, may only shrink.

The cron slots of the worker jobs are plain data in `common/job_schedule.py`, the only place with run times. The job table `scheduling/jobs/` and the read-only health view both read it, so the view does not load the worker; `tests/invariants/test_job_schedule_mirror.py` checks that both resolve the `*_HOURLY` flags alike.

### 2.4 Strangler-Fig Migration Rules for Legacy Flat Modules
Large legacy flat modules (`hl_mm_avellaneda_stoikov.py`, `hl_autopilot.py`, `hl_testnet_executor.py`) are migrated incrementally without big-bang rewrites:
1. **Zero-Breakage Re-Export Shims:** Flat top-level modules (`instrument_registry.py`, `order_ledger.py`, `execution_core.py`, `market_data_bus.py`, `low_latency_runner.py`, `hl_analytics_risk.py`, `hl_autopilot.py`, ...) remain valid import paths re-exporting symbols from their new domain packages so existing scripts and tests never break. They are for callers outside the v2 packages only (rule 13); v2 code imports the canonical module.
2. **Pure Core First:** Extract pure mathematical, pricing, calendar, and risk primitives out of legacy monoliths into `domain/`, `portfolio/`, and `treasury/` first—preserving `< 20 µs` p50 MM hot-loop latency (`make bench-mm`; the unit test allows 50 µs on shared CI runners).
3. **Edge Isolation Second:** Move external HTTP/WS/SDK/SQLite side effects exclusively behind `data/`, `storage/`, and `execution/adapters/`.
4. **No Monolith Growth:** New features and config tuning MUST land in the modular v2 packages and declarative `config/` YAML files rather than expanding legacy flat files; legacy entrypoints delegate into the new components until retired.

---

## 3. Security & Compatibility Invariants Preserved

1. **Testnet Hard-Pin & Default-Off:** `TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"` and `HL_ENABLE_TESTNET_EXECUTION=false` remain hard-pinned in code and untouchable from `config/`.
2. **Read-Only Backend (`:ro`) & API Compatibility:** `api/**`, `metrics.py` and `telemetry/**` remain isolated from SQLite and live execution; all `/api/v1/*` JSON schemas remain unchanged.
3. **Zero New Third-Party Dependencies:** Uses stdlib `ast`, `pathlib`, `re`, and existing `pyyaml` (`yaml.safe_load`) only.
