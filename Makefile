.PHONY: lint typecheck test check-portfolio test-invariants test-v2 check-api-types update-api-types api frontend-dev frontend-test frontend-build docker-up dashboard scan-hip3 scan-spot-perp run-autopilot scan-boros scan-evm bench-mm

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
PYRIGHT := .venv/bin/pyright
UVICORN := .venv/bin/uvicorn

lint:
	$(RUFF) check src scripts tests

typecheck:
	PYRIGHT=$(PYRIGHT) zsh scripts/ops/typecheck_sharded.sh

test:
	$(PYTEST) -q

check-portfolio:
	HL_DISABLE_DOTENV=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTEST) -n 0 -q -s -p no:cacheprovider tests/invariants/portfolio_replay.py tests/test_autopilot_recovery.py tests/test_paper_ledger_recovery.py

test-invariants:
	$(PYTEST) -q tests/invariants

test-v2:
	$(PYTEST) -q tests/invariants tests/test_v2_1_*.py tests/test_v2_2_*.py

check-api-types:
	$(PYTHON) scripts/ops/check_openapi_ts_contract.py

# Rewrites frontend/src/types.generated.ts from the Pydantic response models (src/hl_quant/api/schemas.py).
update-api-types:
	$(PYTHON) scripts/ops/generate_ts_types.py

api:
	PYTHONPATH=src $(UVICORN) hl_quant.api.app:app --reload --host 127.0.0.1 --port 8000

frontend-dev:
	cd frontend && npm run dev

frontend-test:
	cd frontend && npm test

frontend-build:
	cd frontend && npm run build

docker-up:
	docker compose up --build

dashboard:
	$(PYTHON) scripts/analytics/build_hl_portfolio_dashboard.py

scan-hip3:
	$(PYTHON) scripts/analytics/run_hl_hip3_arb_scan.py

scan-spot-perp:
	$(PYTHON) scripts/analytics/run_hl_spot_perp_scan.py

# Through the scheduler: config/strategies/autopilot.yaml and the worker's lock apply (the script alone uses CLI defaults).
run-autopilot:
	HL_TELEGRAM_ENABLED=false $(PYTHON) -m hl_quant.scheduler --run-once autopilot_allocator

scan-boros:
	$(PYTHON) scripts/analytics/run_hl_boros_scan.py

scan-evm:
	$(PYTHON) scripts/analytics/run_hl_hyperevm_defi_scan.py

bench-mm:
	$(PYTHON) scripts/analytics/run_hl_mm_testnet.py --benchmark-latency
