---
name: hl-live-desk-and-observability
description: >-
  Guides changes to the FastAPI read-only & SIWE backend, the React/Vite/TypeScript Live Desk
  SPA (Simple/PRO, SIWE wallet, /wiki guide, /whats-new), OpenMetrics telemetry, and
  Grafana/Prometheus assets. Use when editing src/hl_quant/api/app.py, src/hl_quant/api/routers/*.py, src/hl_quant/live_desk.py,
  src/hl_quant/metrics.py, src/hl_quant/telemetry/, frontend/, or docs/grafana/.
---

# Live Desk SPA, FastAPI Backend & Observability

## Architecture & Security Boundaries

1. **Zero Secrets in `backend` and `frontend`:**
   - `backend` (`src/hl_quant/api/app.py`) mounts `/app/data:ro` read-only and never receives wallet private keys or Telegram tokens.
   - MetaMask **SIWE** (`src/hl_quant/live_desk.py`, `/api/v1/auth/*`, `/api/v1/live/account`) verifies EIP-191 wallet signatures solely to read public Hyperliquid clearinghouse/fill state for the signed-in user's address — never request signing of Hyperliquid L1 trading actions or private keys.
2. **Artifact Freshness SLAs (`ARTIFACT_SLA_MINUTES`):**
   - Every scheduled job's output artifact has an explicit staleness SLA in `src/hl_quant/api/app.py` (4h jobs require `>= 300` min SLA to absorb jitter/retries without false stale alarms). Whenever adding a new job in `src/hl_quant/scheduler.py`, register its artifact SLA in `app.py` and gauge in the matching `src/hl_quant/telemetry/collectors/*.py` module.
3. **Live Desk SPA (`frontend/`):**
   - Navigation lives in `NAV_GROUPS` (PRO: Overview, Portfolio, Markets, Strategies, Tools) and `SIMPLE_NAV` (short client menu) in `frontend/src/App.tsx`; paths live in `frontend/src/routes.ts`. A new section needs an entry in each, plus `WorkspaceId` in `frontend/src/types/system.ts`.
   - Keep observation-only / negative-expectancy research sleeves (such as the `5.0 bps` 6-family metamodel) out of headline portfolio KPIs (`tests/test_experiments_separation.py`).
   - Every text exists in **EN and RU**: inline `t("en", "ru")` from `frontend/src/i18n.tsx`, or `{ en, ru }` objects in data files. Labels in `glossary.ts` need a tooltip in both `glossaryTipsEn.ts` and `glossaryTipsRu.ts` (enforced by `tsc`).
   - Numbers go through the formatters in `helpers.ts` (`numericPolicyGate.test.ts`), and components may only shrink (`componentSizeRatchet.test.ts`): put new code in a new component instead of raising a baseline.
   - Global table styles set `min-width` and `white-space: nowrap`. Reset both in a table meant for narrow screens, and check 375, 1024 and 1440 px for horizontal scroll.
   - Never show an invented value while data is loading: render `—` or say that live data is missing.
   - **`/wiki` explains the live fund policy.** Its numbers come only from `frontend/src/fundPolicy.json`; texts are in `fundGuideData.ts`, logic in `fundWikiModel.ts`. When `config/portfolios/autopilot.yaml`, the rebalance flags or a guard constant changes, update the JSON, the texts it affects and the table in `docs/wiki/Autopilot-Payback-and-Q4-2026-Quant-Upgrades.md` in the same PR (`tests/invariants/test_fund_wiki_policy_mirror.py` fails otherwise).
4. **Prometheus & Grafana Sync (`docs/grafana/`):**
   - Never hand-edit `docs/grafana/hyperliquid_quant_defi_dashboard.json` without updating its generator `scripts/ops/build_grafana_dashboard.py`.
   - Every PromQL metric referenced in `hyperliquid_quant_defi_dashboard.json`, `prometheus_alerts.yml`, or `grafana_alert_rules.yml` must be emitted by the `/metrics` exporter (`src/hl_quant/metrics.py` facade over `src/hl_quant/telemetry/collectors/*`; `tests/test_grafana_assets.py` enforces 100% parity).
5. **Live `/metrics` Wiring & Artifact Schema Verification:**
   - Always pass `data_root=resolved_data_root` into `render_prometheus_metrics(...)` in `src/hl_quant/api/routers/metrics.py`.
   - Whenever adding read-only file/JSON gauges in `telemetry/collectors/*`, verify live output on `GET /metrics` against actual container artifact names and keys (e.g., `hl_order_ledger/order_ledger.sqlite3`, `hl_xsec_alpha_paper/state.json -> last_signal_meta`) — synthetic unit fixtures alone do not catch live filename/key drift.
6. **Single-Thread BLAS in Worker & Runner Containers:**
   - Pin `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` in worker/runner container environments so NumPy linear algebra inside the Autopilot allocator stays `< 1 ms` without OpenBLAS thread-pool contention spikes.

## Standard Update Procedure

1. Update backend payload / metrics in `src/hl_quant/api/app.py` (helpers), the matching `src/hl_quant/api/routers/<domain>.py` handler, and the matching `src/hl_quant/telemetry/collectors/*.py` module (keeping new JSON fields backward-compatible with defaults).
2. If Grafana panels or alerts change, edit `scripts/ops/build_grafana_dashboard.py` and run:
   ```bash
   .venv/bin/python scripts/ops/build_grafana_dashboard.py
   ```
3. Update TypeScript interfaces: a route with a response model gets them from `src/hl_quant/api/schemas.py` through `make update-api-types` (never edit `frontend/src/types.generated.ts`), the others live in `frontend/src/types/*.ts`. Then update EN/RU strings next to the component, and workspace components in `frontend/src/components/`.
4. Verify all backend, Grafana, and frontend checks before opening a PR:
   ```bash
   make lint
   .venv/bin/pytest -q tests/test_api_app.py tests/test_metrics.py tests/test_grafana_assets.py \
     tests/test_live_desk_siwe.py tests/test_experiments_separation.py
   make frontend-test
   make frontend-build
   ```

## Daily `/whats-new` Release Chronicle Workflow

Keep the `/whats-new` timeline (`frontend/src/changelogData.ts`, `frontend/src/changelogMeta.ts`) updated at the end of each active development day:

1. Fetch `origin/main` and run the read-only git/PR collector in `America/Sao_Paulo` time:
   ```bash
   .venv/bin/python scripts/ops/collect_daily_changelog_context.py --ref origin/main --tz America/Sao_Paulo --format markdown
   ```
2. If `Needs update: False`, stop and report `NO_OP` (the collector automatically ignores pure `changelogData.ts`/`changelogMeta.ts` PRs to avoid self-loops).
3. For each uncovered day, work in an isolated `.neira/wt-whats-new-<YYYY-MM-DD>` worktree branched from `origin/main` (never disturb uncommitted root checkout work):
   - **Executive / Business-First Copy (Mandatory):** write the entry `title`, `summary`, `highlights`, `impacts`, era labels, and `visuals` captions in plain, jargon-free business language (both RU and EN) intended for leadership/management who are not deep engineers. Translate technical work into tangible business outcomes (profitability, capital protection, reliability, speed, reporting clarity) — avoid raw engineering terms (`pickle`, `AST`, `SWR`, `WOFF2`, `HAC`, `YAML`, internal file/function/endpoint names) outside the collapsible `prs` ledger.
   - Prepend a bilingual (EN + RU) `ChangelogEntry` (`id: "daily-<YYYY-MM-DD>"`, `isFeatured: true`, removing `isFeatured` from the prior top entry) with concise summary, categorized highlights, Zero-Noise impact chips (use `\u202F` narrow no-break space, never English commas `,`), complete PR ledger (`#NNN`), and 1–3 structured `visuals` (`breakdown` business-pillar footprint + at least one `flow` or `comparison` visual grounded in real PR outcomes/benchmarks; lightweight CSS animations render automatically and respect `prefers-reduced-motion`, and `flow` steps accept bilingual `{ en, ru }` `value` labels).
   - Append the day's bar to `DAILY_VELOCITY`, refresh the top era's `range` (or add a new era when a major milestone phase begins), update `CHANGELOG_HERO_METRICS`, and set `LATEST_CHANGELOG_ID` in `frontend/src/changelogMeta.ts`.
   - Re-run `collect_daily_changelog_context.py --ref origin/main` to verify zero uncovered PRs remain, run `make frontend-test && make frontend-build` (plus `make lint && make test` if Python files changed), and ship via the protected-main PR workflow (`hl-pr-release-and-dokploy`).
