# AGENTS

## Purpose
- Standalone Hyperliquid quantitative DeFi research, adverse-aware market-making, Testnet execution, and 4-workspace Live Desk suite (`src/hl_quant/`, `frontend/`).
- Zero dependencies on `BackTesterv2`, `ResearchLAB`, PyTorch, or DuckDB.

## Git & PR Workflow (Required)
- `main` is protected by a GitHub Ruleset (`Protect main (PR + CI)`): direct pushes, force-pushes, and branch deletions are blocked.
- All changes must go through a feature/fix/docs branch and Pull Request into `main`:
  1. Branch from up-to-date `origin/main` (`feat/...`, `fix/...`, `chore/...`, `docs/...`). If the local checkout has uncommitted work, use an isolated `git worktree` inside `.neira/` with `uv sync --all-extras`.
  2. Run `make lint && make test` (and `make frontend-test && make frontend-build` when `frontend/` changes) locally before pushing.
  3. Open a PR via `gh pr create` and wait for **both** required CI checks (`tests` and `frontend`) **and** reviewer / `chatgpt-codex-connector` code review completion before merging.
  4. Always inspect all PR reviews, issue comments, and inline review comments (`gh pr view <PR> --json reviews,comments` and `gh api repos/:owner/:repo/pulls/<PR>/comments`) before `gh pr merge`. Never merge with unresolved findings — fix valid findings on the PR branch, push, wait for CI + updated review, and only then merge via squash (`gh pr merge --squash --delete-branch`). GitHub automatically deletes merged head branches.

## Layout & Workspace Skills
- `src/hl_quant/`: reusable strategy, microstructure (`hl_lob_tkan.py`), MM, scanner, payback, telemetry, FastAPI (`api/`), and 44-job `scheduler.py` modules.
- `frontend/`: 4-workspace React + Vite + TypeScript Live Desk SPA (`Simple/PRO`, `Real/Demo`, MetaMask `SIWE`, `Sandbox`).
- `scripts/analytics/` & `scripts/ops/`: thin CLI entrypoints, lock-aware cron wrappers, Grafana builder (`build_grafana_dashboard.py`), and Dokploy deployer (`deploy_dokploy.py`).
- `docs/wiki/`: 11-page mirror of the GitHub Wiki (sync via `zsh scripts/ops/publish_wiki.sh`).
- `.agents/skills/`: 5 progressive-disclosure domain skills (`hl-mm-and-microstructure`, `hl-carry-hip3-and-boros`, `hl-live-desk-and-observability`, `hl-pr-release-and-dokploy`, `hl-alpha-research-protocol`) — load the matching `SKILL.md` before modifying its domain.
- `data/`, `.env`, and `.neira/` are local-only and gitignored.

## Safety & Security
- Never commit `.env`, API secrets, private keys, or internal `.neira/` notes.
- Automated order execution stays hard-pinned to `https://api.hyperliquid-testnet.xyz` (`HL_ENABLE_TESTNET_EXECUTION=false` by default) unless explicitly redesigned and approved.
- Security policy, review invariants, severity rubric, and accepted-risk boundaries live in `SECURITY.md` and `docs/threat-model.md`.

## Numeric Display Policy (Zero-Noise UI)
- All frontend numeric rendering MUST go through the shared formatters in `frontend/src/helpers.ts` (`fmtUsd`, `fmtSignedUsd`, `fmtCostUsd`, `fmtPct`, `fmtBps`, `fmtBeta`, `fmtPx`, `fmtPriceUsd`, `fmtInt`, `fmtGrouped`, `fx`, `signCls`) — never duplicate ad-hoc `fmtUsd`/`fmtPct`/`.toFixed(...)`/`toLocaleString(...)` helpers in components.
- **No pennies on `$1+` USD amounts & narrow no-break space thousands separator:** monetary amounts `>= $1` display as whole dollars grouped with narrow no-break space (`U+202F`, rendered at `0.20em` via the bundled `HLThinSep` micro-font — never `,` commas or wide full-cell monospace ASCII spaces: `$250 567`, `$92 779`, `+$70/д`, `-$5`); `$1M+` / `$1B+` compact with trailing zeros stripped (`$52M`, `$3.4M`, `$1.25M`); only genuine sub-dollar fees/dust (`$0.05..$0.99`) show up to 2 clean decimals, and `< $0.05` (`< $0.50` in whole-dollar mode) snaps to unsigned `$0`.
- **No micro-noise or trailing zeros on `%` / `bps` / ratios:** values below `0.01%` (e.g. `0.000001%`, `0.003%`) snap to unsigned `0%` with neutral `signCls`; `|v| >= 20%` uses whole percents (`37%`, `22%`, `+47% APR`); `1%..20%` uses at most 1 decimal; `0.01%..1%` uses at most 2 decimals; always strip trailing `.0` / `.00` (`37.0%` -> `37%`, `18.0h` -> `18h`, `β < 0.01` -> `0`).
- **Exception — unit asset prices (`fmtPx` / `fmtPriceUsd`):** token prices preserve up to 4 significant digits with trailing zeros trimmed and narrow no-break space thousands grouping (`$60 420`, `$0.4215`, `$0.00001234`). Raw `/api/v1/*` JSON payloads keep full numeric precision.

## Code & Security Review Guidelines
- Enforce all security invariants and false-positive boundaries in `SECURITY.md` and `docs/threat-model.md` on every PR.
- Flag any weakening of execution hard-pinning (`TESTNET_API_URL`, `require_mainnet_execution_opt_in`), risk/kill-switch or `circuit_breaker.json` latching, SIWE verification/replay/CSRF/IDOR checks (`live_desk.py`, `api/app.py`, `api/routers/auth.py`, `api/routers/live.py`), output redaction (`sanitize_json`, `_redact_*`), container `:ro`/secret isolation (`docker-compose.dokploy.yml`), or Nginx CSP/proxy headers (`docker/nginx.conf`).
- Preserve existing `/api/v1/*` JSON contracts and `frontend/src/types.ts` compatibility; avoid breaking field renames or silent schema drift.
- Require focused regression tests for changes to authentication, execution, risk/circuit-breaker, scheduler/locking, deployment, or proxy configuration.
- Treat edits to `AGENTS.md`, `SECURITY.md`, `docs/threat-model.md`, `.agents/skills/**`, and `.github/workflows/**` as security-sensitive to prevent instruction poisoning or CI bypass.
