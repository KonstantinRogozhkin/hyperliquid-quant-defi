<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="hyperliquid-quant-defi — Hyperliquid quantitative trading, adverse-aware Avellaneda-Stoikov market making, T-KAN LOB microprice, HIP-3 Growth Mode arbitrage, Pendle Boros fixed funding, and the Live Quant Desk">
</p>

<p align="center">
  <a href="https://github.com/KonstantinRogozhkin/hyperliquid-quant-defi/wiki"><b>Full Technical Wiki (11 pages)</b></a> ·
  <a href="docs/DEPLOYMENT_DOKPLOY.md"><b>Docker &amp; Dokploy CI/CD Guide</b></a> ·
  <a href="docs/reports/2026-11-26/hl_defi_trader_portfolio_brief.md"><b>Portfolio &amp; Case Studies (EN + RU)</b></a> ·
  <a href="docs/reports/2026-11-26/hl_trading_tear_sheet.md"><b>Executive Tear-Sheet</b></a> ·
  <a href=".agents/skills/"><b>Workspace Agent Skills (5)</b></a>
</p>

---

## What It Is

A standalone full-stack Hyperliquid suite for quantitative DeFi research, market making, paper trading and Testnet execution. It does not depend on external monorepos, PyTorch or DuckDB.

- **Python package `hl_quant`** (`src/hl_quant/`): strategies, microstructure, market making, the fund allocator, risk controls and diagnostics.
- **FastAPI backend**: read-only telemetry (`/api/v1/overview`, `/analytics`, `/portfolios`, `/trades`, `/payback`, `/diagnostics/doctor` with invariants `INV-01..INV-12`), OpenMetrics at `/metrics`, MetaMask **SIWE** sessions and revocable read-only `hlro_...` tokens.
- **React + TypeScript Live Desk**: EN/RU, a full **PRO** menu (the short **Simple** mode is switched off for now, see `frontend/src/uiMode.ts`), funding spreads across 17 venues, strategy catalog, portfolio comparison and AI Arena.
- **Docker `worker`** (`hl_quant.scheduler`): paper books, scanners, the fund tick, virtual portfolios, Testnet probes and Telegram alerts. A separate `market-data` daemon streams live prices.
- **CI/CD**: protected `main`, required checks `tests` and `frontend`, immutable `:sha-<commit>` images in GHCR, deployment through Dokploy.

### The live paper fund

The fund runs the **V5 Graduated** policy (`v5_live_graduated`): a stablecoin yield core, market-neutral active strategies weighted by return and volatility, and a liquid Tier-0 reserve. The unfunded Portable Alpha overlay is off.

- [`config/portfolios/autopilot.yaml`](config/portfolios/autopilot.yaml) **is** the policy. A change of allocator or limit is a reviewed PR to this file; ceilings in code (`SAFETY_CEILINGS`) cannot be exceeded from config.
- The other files in `config/portfolios/` are virtual portfolios: forward-trial profiles, statistical allocators, AI Arena models and councils. They decide on the same snapshot of the books and never touch the fund's money.
- A candidate can replace the policy only after the **Promotion Gate** (30 aligned days and four more checks) and a manual PR.
- Plain-language guide with live shares: [hl.rogozhkin.com/wiki](https://hl.rogozhkin.com/wiki). Limits and mechanics: [Autopilot wiki page](docs/wiki/Autopilot-Payback-and-Q4-2026-Quant-Upgrades.md).

> **Live telemetry:** [`/api/v1/overview`](https://hl.rogozhkin.com/api/v1/overview), [`/api/v1/analytics`](https://hl.rogozhkin.com/api/v1/analytics), [`/api/v1/diagnostics/doctor`](https://hl.rogozhkin.com/api/v1/diagnostics/doctor), [`/api/v1/metrics`](https://hl.rogozhkin.com/api/v1/metrics).

## Research Results (`2026-11-26` Snapshot)

These are dated measurements, not current performance. Current numbers are on the Live Desk.

| Module | Scope | Result | Report / Proof |
|---|---|---|---|
| **Avellaneda–Stoikov MM v3 + T-KAN LOB** | Mainnet WS $(\kappa, \kappa_{\text{non-adv}})$ + Testnet `BTC+ETH` + pure-NumPy `T-KAN` (supersedes MM v2) | `ETH κ=0.544`, `BTC κ=0.327`; **100% Maker, `+$0.0165` net PnL, ETH `+4.51 bps` 5s markout**; MM **`p50 = 6.62 µs`** & `T-KAN` **`p50 = 7.46 µs`** (`RollingAlphaDecayMonitor` IC gate); Lalor–Swishchuk adverse/non-adverse split & Broker-Trader asymmetric $\alpha_{\text{tox}}$ | [Calibration Report](docs/reports/2026-11-26/hl_mm_ws_calibration.md) · [MM Wiki](docs/wiki/Avellaneda-Stoikov-Market-Making.md) |
| **Testnet `ALO` Executor, `STP` & Attribution** | 4h `Alo` rebalancer + 15m risk/recon probes + BTC-deconfounded audit | **95.7% real `ALO` Fill Rate (`22/23`)**, VW Markout **`+2.33 bps`** (+ causal **ex-BTC de-confounded markout**), cross-subaccount **Self-Trade Prevention (`STP`)**, pre-trade `surveillance_meta`, concave-impact child slicing, exact `isolated`/`cross` `ADL Rank` | [Execution & Attr Wiki](docs/wiki/Hyperliquid-Testnet-Execution-and-Attribution.md) |
| **Autopilot Allocator & Payback** | Fund allocator, cross-sleeve netting, Capital & Payback | Vol-target Sharpe allocator with graduation gates, rebalances only when fees pay back, opposing coin orders netted before rounding, per-coin and net-delta limits, rolling **Mainnet Go-Live Gate** | [Autopilot Wiki](docs/wiki/Autopilot-Payback-and-Q4-2026-Quant-Upgrades.md) |
| **Funding Carry (`5-DEX` + `CEX×DEX` + `Spot+Perp`)** | 810 DEX perps + Hyperliquid against CEX perps + native Spot+Perp | Persistence Gate (`>=2` spaced ticks), tight L2 VWAP cap (`<=4–5 bps`), `<=25%` single-CEX concentration cap, sub-second `maker_subslot_lvr_bps` stress (`arXiv:2601.00738`), **H1 Basis+Carry** live on Extended (`NEAR +18.8% APR`, **2h payback**) | [5-DEX Scan](docs/reports/2026-11-26/hl_cross_dex_v2_scan.md) · [Paper v2 Log](docs/reports/2026-11-26/hl_cross_dex_paper_live.md) |
| **HIP-3 Builder-Perps (`xyz`/`io`/`para`)** | **10 builders, 178 markets, `$2.68B/24h`** + Split-Margin Paper | Zero-bridge same-chain arb in **Growth Mode (`0.90 bps` taker / `0.30 bps` maker, independent DEX margin)**: `MU` `83.9% APR` (`3.1h` payback), `NVDA` `41.3% APR` (`7.2h` payback), **`SKHX` (`30–46 bps` oracle div blocked)**, US `23x5` / `KRX` off-hours & crowded-short convexity | [HIP-3 Live](docs/reports/2026-11-26/hl_hip3_builder_arb_live.md) · [Frontier Persistence](docs/reports/2026-11-26/hl_frontier_persistence_live.md) |
| **Pendle Boros TTM & Bounded Outcome MM** | `249` Boros markets (`22` active) + `kHYPE/Felix/HyperLend` + Logit `[0,1]` MM | Dynamic time-to-maturity (`TTM`) lock hurdle (`compute_boros_ttm_lock_hurdle_apr`), `HYPE +8.94%` / `BTC +6.69%` fixed locks & `HL-Gate ETH` spread; logit-space binary/outcome MM quotes (`compute_logit_outcome_quotes`, Jacobian $p(1-p)$ + expiry jump skew) | [Boros Live](docs/reports/2026-11-26/hl_boros_fixed_funding_live.md) · [Yield Stack](docs/reports/2026-11-26/hl_hyperevm_yield_stack_live.md) |
| **HyperEVM (999) + HLP Hedge + H2–H6 Events** | `L1Read`, V3 depth, HLP child-vault delta, **3-regime H6** (15m cron) | `L1Read` **`0.00 bps`** drift; `USDT0` `+11.08 bps` peg adj; **`ETH $52.0M`** whale liq wall; **`INIT -110.9 bps` (`-840%` APR)** classified as `CROWDED_FUNDING_BASIS`; deposit-clean HLP `allTime.pnlHistory` + live HLP net-delta hedge analyzer | [HyperEVM Scan](docs/reports/2026-11-26/hl_hyperevm_defi_scan.md) · [H2–H6 Live](docs/reports/2026-11-26/hl_onchain_events_h2_h4_h5_live.md) |
| **52d `:00` Study & 58-Hyp Sandbox Audit** | **60,370** `:00` settlements + 60m live `bbo` ALO audit (19 alts) | `:00` `APR >= +50%` nets **`+21.48 bps` Maker** Holdout (`t=+2.3`); 6-family metamodel (`+32.18%` at ideal `1.5 bps`) collapses to **`−0.37%` Ex-`INIT`** at measured **`5.0 bps`** (`55%` fill) → isolated to **Sandbox** (`0%` Autopilot capital) | [BBO ALO Audit](docs/reports/2026-11-26/hl_alo_fill_portfolio_coins.md) · [52d `:00` Study](docs/reports/2026-11-26/hl_hourly_funding_settlement_52d_study.md) |

---

## Protocol-Native Microstructure & Risk Safeguards

- **Mempool Priority & Rate-Limit Discipline:** Explicit canonical L1 `cancel` + pure `Alo`-only batches (`ValueError` on mixed `GTC`/`IOC`), `tid` fill deduplication, startup `Standard` abstraction audit (`Unified Account` / `Portfolio Margin` flagged), and adaptive requote throttling scaled to HyperCore's `1 req / 1 USDC` budget (**`0.1x` / `1 req / 10 USDC` in HIP-3 Growth Mode**).
- **Adverse-Selection & Concave-Impact Realism (2026 `q-fin.TR`):** Separates `p = 1.0` directional sweeps from queue-depleted non-adverse touches (*Lalor & Swishchuk*), applies continuous asymmetric informed-flow surcharges $\alpha_{\text{tox}}$ (*Broker-Trader Game*), paces child-order slices by measured L2 `replenishment_half_life_sec` and concave impact $(Q/V_{\text{top5}})^\eta$ (*De Carvalho et al.*), and strips `BTC`-beta market drift from post-trade markouts.
- **Surveillance Audit, Cross-Sleeve `STP` & Sandbox Honesty:** Every rebalance logs pre-trade `surveillance_meta` (`algo_id`, `code_version`, `risk_snapshot_sha256`, `pre_trade_bbo`, `stp_prevented_coins`), blocks self-trading across sibling sub-accounts (`SubAccountRegistry`), rejects decaying post-TGE altcoin tails without look-ahead, and isolates unproven high-churn research inside the UI **Sandbox**.
- **Fail-Closed Execution Perimeter:** Automated worker and cron execution is hard-pinned to **`https://api.hyperliquid-testnet.xyz`** (`HL_ENABLE_TESTNET_EXECUTION=false` by default, zero Mainnet private keys or withdrawal permissions in scheduled automation).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Feeds["Live Market & On-Chain Feeds"]
        HL["HyperCore L1<br/>WS bbo + l2Book + trades + REST"]
        HIP3["HIP-3 Builders<br/>xyz · io · para (Growth Mode · 23x5)"]
        VEN17["9 CEX: Binance · Bybit · OKX · Gate · Bitget · MEXC · Kraken · Deribit · Phemex<br/>+ 7 DEX: Lighter · Extended · Aster · dYdX · Paradex · Variational · GRVT"]
        EVM["HyperEVM Chain 999<br/>L1Read · V3 Pools · Boros · HLP"]
    end

    subgraph Worker["Docker Worker (UTC jobs · hl_quant.scheduler)"]
        MM["A-S MM v3.1 + T-KAN LOB<br/>Non-Adv κ · asym α_tox · <8µs"]
        EXEC["Testnet ALO Executor<br/>STP · IOC Hedge · Concave Slicing"]
        CARRY["Spot+Perp · 5-DEX · CEXxDEX<br/>Stat-Arb · HIP-3 · 5 XS Sleeves"]
        AUTO["Autopilot V5 Graduated<br/>Risk Limits · Payback · Netting"]
        VIRT["Virtual Portfolios<br/>Forward Trial · AI Arena · Promotion Gate"]
        EVENT["15m On-Chain & Doctor Probes<br/>H2–H6 · INV-01..12 · Recon · Sandbox"]
    end

    subgraph Web["Dokploy Stack (GHCR Immutable :sha-*)"]
        VOL[("Shared Volume<br/>/app/data (Atomic Parquet/JSON)")]
        API["FastAPI Backend (:8000)<br/>/api/v1 · SIWE · Bearer · /metrics (opt. Bearer)"]
        SPA["React/TS Live Desk (:80)<br/>Fund · Markets · Strategies · Tools"]
    end

    HL --> MM --> VOL
    HL --> EXEC --> VOL
    VEN17 --> CARRY --> AUTO --> VOL
    AUTO -->|same snapshot| VIRT --> VOL
    HIP3 --> CARRY
    EVM --> EVENT --> VOL
    HL --> EVENT
    VOL --> API --> SPA
```

---

## Quick Start

Requires **Python >= 3.11.5** (and **Node >= 22** or **Docker** for the live web desk).

```bash
# 1. Install Python environment, dev tools & optional Testnet SDK
uv sync --all-extras

# 2. Run the linter, the Python suite and the frontend suite
make lint
make test
make frontend-test

# 3. Preview full stack (Nginx + React SPA + FastAPI) on http://localhost:8080
make docker-up

# 4. Safe 100% read-only live scans & microsecond MM latency benchmark (no API keys required)
make scan-hip3
make scan-boros
make scan-evm
make bench-mm
```

For production Dokploy setup with GHCR immutable `:sha-<commit>` images, Grafana/Prometheus alerts (`docs/grafana/`), and post-deploy `/build-info.json` verification, see **[docs/DEPLOYMENT_DOKPLOY.md](docs/DEPLOYMENT_DOKPLOY.md)** and **[Docker & Dokploy CI/CD Wiki](docs/wiki/Docker-Dokploy-Fullstack-CICD.md)**.

---

## Automated Operations & Workspace Agent Skills

Copy `.env.example` to `.env` for optional Testnet/Telegram keys. The single `worker` container runs all UTC jobs of `hl_quant.scheduler`, listed in the [Runbook](docs/wiki/Operations-Crons-and-Runbook.md) (production lists fewer: one `xs_meta_combiner` job runs the XS books and the promoted pool); for local macOS cron setups, 7 lock-aware wrappers (`hl_quant.ops_lock`) can be installed via `zsh scripts/ops/install_all_hl_crons.sh` and cleanly cut over to Dokploy via `scripts/ops/cutover_local_crons_to_dokploy.py`.

Coding agents (Antigravity, Claude Code, Codex, Gemini CLI) automatically discover **5 specialized project skills** in **[`.agents/skills/`](.agents/skills/)**:

| Skill | Purpose |
|---|---|
| [`hl-mm-and-microstructure`](.agents/skills/hl-mm-and-microstructure/SKILL.md) | Record Mainnet `bbo + l2Book`, calibrate $(\kappa, \kappa_{\text{non-adv}})$ & book replenishment, fit `<20 µs` `T-KAN`, run Testnet MM / `ALO` with `STP` & ex-BTC attribution |
| [`hl-carry-hip3-and-boros`](.agents/skills/hl-carry-hip3-and-boros/SKILL.md) | Operate & extend `Spot+Perp`, `5-DEX`, `CEX×DEX`, `Stat-Arb`, `HIP-3` split-margin, `Pendle Boros` TTM locks, logit `[0,1]` outcome MM, and the `Autopilot` fund policy / `Payback` |
| [`hl-live-desk-and-observability`](.agents/skills/hl-live-desk-and-observability/SKILL.md) | Extend FastAPI SLA-gated routes, OpenMetrics gauges, Grafana dashboards, and the React/TS Live Desk (`Simple/PRO`, `SIWE`, the `/wiki` guide) |
| [`hl-pr-release-and-dokploy`](.agents/skills/hl-pr-release-and-dokploy/SKILL.md) | Execute protected-`main` PR workflows (isolated worktrees, CI gates), sync `docs/wiki/` to GitHub Wiki, and deploy/rollback immutable `:sha-*` stacks on Dokploy |
| [`hl-alpha-research-protocol`](.agents/skills/hl-alpha-research-protocol/SKILL.md) | Run broad-spectrum alpha discovery and candidate refinement with anti-loop budgets, 3-stage screening, and disk hygiene |

---

## Repository Layout

- `src/hl_quant/` — Python package. Main parts:
  - `autopilot/` — the fund: tick, risk budget, reserve guard, rebalance decision; `autopilot/portfolios/` — portfolio files, allocators, Promotion Gate; `autopilot/ai_council/` — AI Arena.
  - `apps/`, `alpha/`, `portfolio/` — paper books by strategy, signals and shared portfolio math.
  - `scheduling/`, `api/`, `telemetry/`, `diagnostics/`, `execution/` — worker jobs, FastAPI routers, metrics, invariants and Testnet execution.
  - Root `hl_*.py` files are mostly stable entry points over these packages.
- `config/portfolios/` — the live fund policy and every virtual portfolio; `config/strategies/` — strategy defaults and their `HL_*` overrides.
- `frontend/` — Live Desk. Sections: Overview; Portfolio (`Autopilot Fund`, `Compare portfolios`, `AI Arena`, `My Wallet`); Markets (`Market Radar`); Strategies (`Catalog`, `Pipeline`, `Performance & Risk`, `Testnet & R&D`); Tools (`How It Works`, `What's New`, `Activity Log`, `Read-Only API`, `System`).
- `.agents/skills/`, `AGENTS.md` & [`SECURITY.md`](SECURITY.md) — workspace agent rules, security review policy, and 5 progressive-disclosure domain runbooks.
- `docker/`, `docs/grafana/` & `docker-compose*.yml` — multi-stage `backend`/`worker`/`frontend` containers, Prometheus alert rules, and the generated Grafana dashboard.
- `scripts/analytics/` & `scripts/ops/` — thin CLI entrypoints, lock-aware cron wrappers, Grafana builder, data backup rotation, Wiki publisher, and Dokploy SHA deployer.
- `tests/` — **automated unit, invariant, security & integration tests**, enforced alongside `frontend` on GitHub Actions.
- `docs/` — Dokploy runbook (`DEPLOYMENT_DOKPLOY.md`), threat model ([`threat-model.md`](docs/threat-model.md)), **11-page Wiki mirror** (`docs/wiki/`), and reproducible dated research reports (`docs/reports/`).
