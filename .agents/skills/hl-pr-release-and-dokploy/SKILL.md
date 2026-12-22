---
name: hl-pr-release-and-dokploy
description: >-
  Executes the repository's protected-main Pull Request workflow, isolated git worktree
  setup when local files are modified, GitHub Wiki synchronization, and Dokploy immutable
  SHA deployment or rollback. Use when shipping code/docs changes, resolving dirty-tree
  branching, publishing docs/wiki/, or deploying to Dokploy.
---

# Protected-Main PR Workflow, Wiki Sync & Dokploy Release

## 1. Protected `main` & Isolated Worktree Procedure

`main` is enforced by GitHub Ruleset **`Protect main (PR + CI)`** (direct push, force-push, and branch deletion are blocked; both `CI/tests` and `CI/frontend` must pass).

### Check working tree before branching
```bash
git fetch origin main
git status -sb
```

- **Clean working tree:** fast-forward `main` (`git checkout main && git merge --ff-only origin/main`) and create a topic branch (`git checkout -b feat/<slug>`).
- **Dirty working tree (uncommitted user edits present):** NEVER clobber, stash without permission, or stage unrelated files. Create an isolated worktree inside gitignored `.neira/` with its own `.venv`:
  ```bash
  git worktree add -B feat/<slug> .neira/wt-<slug> origin/main
  cd .neira/wt-<slug>
  uv sync --all-extras
  ```
  > Always run `uv sync --all-extras` inside the worktree so `.venv` imports the worktree's `src/hl_quant/` rather than the root checkout's editable install.

### Verify, Push, Check CI & Squash-Merge
```bash
# Inside the branch / worktree:
make lint
make test
# Also run when frontend/ is touched:
make frontend-test && make frontend-build

git push -u origin feat/<slug>
gh pr create --base main --head feat/<slug> --title "<type>(<scope>): <summary>" --body "..."

# Wait for BOTH CI checks AND reviewer / chatgpt-codex-connector review completion:
gh pr checks <PR_NUMBER> --watch
gh pr view <PR_NUMBER> --json reviews,comments
gh api repos/:owner/:repo/pulls/<PR_NUMBER>/comments
# Mandatory Code Review Gate: `chatgpt-codex-connector` review takes ~5-7 minutes after PR open or push.
# Always wait (e.g. via a 360s scheduled timer) for `codex-review-state:v1` `"status":"completed"` for the HEAD SHA,
# and resolve ALL unresolved GraphQL `reviewThreads` before merging. Fix valid findings on the PR branch, push, re-verify CI + updated review, then detach HEAD (if in worktree) and squash-merge:
git checkout --detach
gh pr merge <PR_NUMBER> --squash --delete-branch
```

### Cleanup & Fast-Forward Root Checkout
After merging, remove the temporary worktree (`git worktree remove --force .neira/wt-<slug> && git worktree prune`). If `git diff --name-only HEAD..origin/main` has zero overlap with any locally modified files in the root checkout, run `git merge --ff-only origin/main` in the root checkout.

## 2. Synchronizing the GitHub Wiki (`docs/wiki/`)

`docs/wiki/` is the version-controlled source of truth for the 11-page GitHub Wiki (`Home.md`, `_Sidebar.md`, `_Footer.md`, and 10 topic pages). Counts, the worker job table and the fund policy table are checked against code by `tests/invariants/test_docs_metrics_consistency.py` and `test_fund_wiki_policy_mirror.py`; do not write test or module totals into docs. After merging `docs/wiki/` changes into `main`:

```bash
zsh scripts/ops/publish_wiki.sh
```

The script clones `hyperliquid-quant-defi.wiki.git` into a temporary directory, syncs `docs/wiki/*.md`, commits if changed, and pushes to `origin/master`.

## 3. Dokploy Immutable `:sha-<commit>` Deployment & Rollback

On merge to `main`, `.github/workflows/release.yml` verifies tests, smoke-tests all 3 Docker images (`hl-backend`, `hl-worker`, `hl-frontend`), pushes `:sha-<40-char-sha>` to GHCR, and triggers `scripts/ops/deploy_dokploy.py` when `DOKPLOY_DEPLOY_ENABLED=true`.

### Manual deploy or rollback to a specific commit SHA
```bash
# Dry-run verification or live deploy via Dokploy API
.venv/bin/python scripts/ops/deploy_dokploy.py --sha <40-char-git-sha> --public-url https://<your-domain>
```

### Post-deploy verification checklist
1. `GET /build-info.json` and `GET /api/v1/build-info.json` match `<40-char-git-sha>`.
2. `GET /api/v1/scheduler/status` shows `worker_status.build_sha == <40-char-git-sha>` and fresh `heartbeat_utc`. The code defaults to 45 UTC jobs; production lists fewer because `HL_USE_XS_META_COMBINER=true` folds the `xs*` books and the promoted pool into `xs_meta_combiner`.
3. For migrating macOS local crons to the Dokploy worker:
   ```bash
   python3 scripts/ops/cutover_local_crons_to_dokploy.py --public-url https://<your-domain> --apply
   ```
