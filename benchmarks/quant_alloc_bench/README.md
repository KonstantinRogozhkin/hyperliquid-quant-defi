# QuantAllocBench

**Sequential Multi-Strategy Capital Allocation under Risk & Cost Constraints**

A standalone, network-isolated benchmark compatible with the `kaggle-benchmarks` SDK (`kbench`).
All episodes are strictly anonymized (no real dates, tickers, protocol names, or proprietary alpha source code).

## Structure
- `quant_alloc_bench/` — schemas, hard risk validator, 4 deterministic tools, replay scorer, baselines, `kbench_tasks.py`, and pilot CLIs.
- `notebooks/quant_alloc_bench_kaggle.ipynb` — ready-to-upload Kaggle Benchmarks evaluation notebook (`quant_alloc_single_step` & `quant_alloc_sequential`).
- `scripts/prepare_kaggle_bundle.py` — one-command anonymized dataset + `dataset-metadata.json` + pilot report bundler.
- `dataset-metadata.json` — Kaggle Dataset metadata template (Apache-2.0).
- `PROPOSAL_KAGGLE_FUND.md` — proposal for the $5M Kaggle Benchmark Fund with measured baseline pilot numbers.
- `Dockerfile` — network-isolated Python 3.12-slim container.

## Tracks
- **Track A (`quant_alloc_single_step`)**: 150 diagnostic episodes across 6 regimes (`calm_carry`, `funding_flip_crash`, `false_pump_overfit`, `fee_drag_decay`, `liquidity_issuer_stress`, `constraint_boundary`).
- **Track B (`quant_alloc_sequential`)**: 12 sequential 28-step rollouts where each decision alters current weights, drawdowns, and cumulative transaction costs.

## Quickstart

### 1. Run the Full Deterministic Pilot (150 Track A + 12 Track B)
```bash
PYTHONPATH=benchmarks/quant_alloc_bench python -m quant_alloc_bench.run_llm_pilot \
  --episodes-per-regime 25 \
  --sequential-episodes 12
```

Optional live LLM run (reads `HL_AI_COUNCIL_*_API_KEY` / provider env vars, never logs keys):
```bash
PYTHONPATH=benchmarks/quant_alloc_bench python -m quant_alloc_bench.run_llm_pilot \
  --episodes-per-regime 10 \
  --sequential-episodes 4 \
  --live-providers gemini,claude,gpt \
  --json-out live_pilot_results.json \
  --markdown-out live_pilot_report.md
```

### 2. Prepare Upload-Ready Kaggle Dataset Bundle
```bash
python benchmarks/quant_alloc_bench/scripts/prepare_kaggle_bundle.py \
  --output-dir data/kaggle_bundle \
  --episodes-per-regime 25 \
  --sequential-episodes 12
```

Then edit `data/kaggle_bundle/dataset-metadata.json` with your Kaggle username and upload:
```bash
kaggle datasets create -p data/kaggle_bundle
```

### 3. Run in Network-Isolated Container
```bash
docker build -t quant-alloc-bench benchmarks/quant_alloc_bench
docker run --rm --network none quant-alloc-bench
```
