#!/bin/zsh
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Usage: typecheck_sharded.sh [--print-shards]

Runs pyright over every file of [tool.pyright].include (pyproject.toml) as two
concurrent processes: the heavy files that dominate pyright's critical path, and
all remaining files with PYRIGHT_REST_THREADS (default 3) checker threads.
Pyright cannot split one file across threads, and its own --threads chunking left
the slowest file (now scripts/analytics/run_hl_testnet_executor.py, ~12 s alone) on the
critical path together with others.
The union of both shards is exactly the configured include set; exits non-zero
if either shard reports an error.

  --print-shards   print "heavy<TAB>path" / "rest<TAB>path" lines and exit.

Env: PYRIGHT (default .venv/bin/pyright), PYTHON (default .venv/bin/python),
     PYRIGHT_REST_THREADS (default 3).
EOF
  exit 0
fi

SCRIPT_PATH="${0:A}"
ROOT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")/../.." && pwd)"
cd "${ROOT_DIR}"

PYRIGHT_BIN="${PYRIGHT:-${ROOT_DIR}/.venv/bin/pyright}"
PYTHON_BIN="${PYTHON:-${ROOT_DIR}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi
REST_THREADS="${PYRIGHT_REST_THREADS:-3}"

# Files whose single-file check dominates a thread of the rest of the tree. hl_cross_dex_paper.py
# (~35 s alone) left this list when it was split into hl_quant/apps/cross_dex (~3 s for all of it).
HEAVY_FILES=(
  scripts/analytics/run_hl_testnet_executor.py
)

# Read include from pyproject so the shards can never drift from the configured scope.
INCLUDE_DIRS=("${(@f)$("${PYTHON_BIN}" - <<'PY'
import sys, tomllib
cfg = tomllib.load(open("pyproject.toml", "rb"))["tool"]["pyright"]
if cfg.get("exclude") or cfg.get("ignore"):
    sys.exit("typecheck_sharded.sh: [tool.pyright] exclude/ignore is not supported; update the shard listing")
print("\n".join(cfg["include"]))
PY
)}")

ALL_FILES=("${(@f)$(find "${INCLUDE_DIRS[@]}" -name '*.py' -not -path '*/__pycache__/*' -not -path '*/.*' | LC_ALL=C sort)}")
for f in "${HEAVY_FILES[@]}"; do
  if (( ! ${ALL_FILES[(Ie)$f]} )); then
    echo "typecheck_sharded.sh: heavy file ${f} is not in the pyright include set; update HEAVY_FILES" >&2
    exit 2
  fi
done
REST_FILES=("${(@)ALL_FILES:|HEAVY_FILES}")

if [[ "${1:-}" == "--print-shards" ]]; then
  for f in "${HEAVY_FILES[@]}"; do print -r -- "heavy	${f}"; done
  for f in "${REST_FILES[@]}"; do print -r -- "rest	${f}"; done
  exit 0
fi

LOG_DIR="$(mktemp -d)"
trap 'rm -rf "${LOG_DIR}"' EXIT

start_s=${SECONDS}
"${PYRIGHT_BIN}" "${HEAVY_FILES[@]}" >"${LOG_DIR}/heavy.log" 2>&1 &
heavy_pid=$!
"${PYRIGHT_BIN}" --threads "${REST_THREADS}" "${REST_FILES[@]}" >"${LOG_DIR}/rest.log" 2>&1 &
rest_pid=$!

heavy_rc=0
rest_rc=0
wait "${heavy_pid}" || heavy_rc=$?
wait "${rest_pid}" || rest_rc=$?

echo "== pyright shard: heavy (${#HEAVY_FILES[@]} files) rc=${heavy_rc}"
cat "${LOG_DIR}/heavy.log"
echo "== pyright shard: rest (${#REST_FILES[@]} files, ${REST_THREADS} threads) rc=${rest_rc}"
cat "${LOG_DIR}/rest.log"
echo "== pyright checked $(( ${#HEAVY_FILES[@]} + ${#REST_FILES[@]} )) files in $(( SECONDS - start_s ))s"

if (( heavy_rc != 0 || rest_rc != 0 )); then
  exit 1
fi
