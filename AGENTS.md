# AGENTS

## Purpose
- Standalone Hyperliquid quantitative DeFi research, adverse-aware market-making, Testnet execution, and 4-workspace Live Desk suite (`src/hl_quant/`, `frontend/`).
- Zero dependencies on `BackTesterv2`, `ResearchLAB`, PyTorch, or DuckDB.

## Git & PR Workflow (Required)
- `main` is protected by a GitHub Ruleset (`Protect main (PR + CI)`): direct pushes, force-pushes, and branch deletions are blocked.
- All changes must go through a feature/fix/docs branch and Pull Request into `main`:
  1. Branch from up-to-date `origin/main` (`feat/...`, `fix/...`, `chore/...`, `docs/...`). If the local checkout has uncommitted work, use an isolated `git worktree` inside `.neira/` with `uv sync --all-extras`.
  2. Run `make lint && make test` (and `make frontend-test && make frontend-build` when `frontend/` changes) locally before pushing.
  3. Open a PR via `gh pr create` and wait for both required CI checks (`tests` and `frontend`) to pass.
  4. Merge via squash (`gh pr merge --squash --delete-branch`); GitHub automatically deletes merged head branches.

## Layout & Workspace Skills
- `src/hl_quant/`: 49 reusable strategy, microstructure (`hl_lob_tkan.py`), MM, scanner, payback, telemetry, FastAPI (`api/`), and 21-job `scheduler.py` modules.
- `frontend/`: 4-workspace React + Vite + TypeScript Live Desk SPA (`Simple/PRO`, `Real/Demo`, MetaMask `SIWE`, `Sandbox`).
- `scripts/analytics/` & `scripts/ops/`: thin CLI entrypoints, lock-aware cron wrappers, Grafana builder (`build_grafana_dashboard.py`), and Dokploy deployer (`deploy_dokploy.py`).
- `docs/wiki/`: 11-page mirror of the GitHub Wiki (sync via `zsh scripts/ops/publish_wiki.sh`).
- `.agents/skills/`: 4 progressive-disclosure domain skills (`hl-mm-and-microstructure`, `hl-carry-hip3-and-boros`, `hl-live-desk-and-observability`, `hl-pr-release-and-dokploy`) — load the matching `SKILL.md` before modifying its domain.
- `data/`, `.env`, and `.neira/` are local-only and gitignored.

## Safety & Security
- Never commit `.env`, API secrets, private keys, or internal `.neira/` notes.
- Automated order execution stays hard-pinned to `https://api.hyperliquid-testnet.xyz` (`HL_ENABLE_TESTNET_EXECUTION=false` by default) unless explicitly redesigned and approved.
