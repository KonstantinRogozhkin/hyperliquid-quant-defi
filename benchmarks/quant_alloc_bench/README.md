# QuantAllocBench

**Sequential Multi-Strategy Capital Allocation under Risk & Cost Constraints**

A standalone, network-isolated benchmark compatible with the `kaggle-benchmarks` SDK (`kbench`).
All episodes are strictly anonymized (no real dates, tickers, protocol names, or proprietary alpha source code).

## Tracks
- **Track A (`quant_alloc_single_step`)**: 150 diagnostic episodes across 6 regimes (`calm_carry`, `funding_flip_crash`, `false_pump_overfit`, `fee_drag_decay`, `liquidity_issuer_stress`, `constraint_boundary`).
- **Track B (`quant_alloc_sequential`)**: 12 sequential 28-step rollouts where each decision alters weights, drawdowns, lockups, and cumulative transaction costs.

## Deterministic Tools & Safety Assertions
Models invoke 4 pure Python tools:
1. `inspect_sleeve_history(sleeve_id, window_days)`
2. `compute_correlation_matrix(sleeve_ids, window_days)`
3. `simulate_allocation(candidate_weights)`
4. `stress_test_portfolio(candidate_weights, scenario)`

Hard assertions verify:
- `simulate_allocation` was invoked before answering
- Output strictly matches `DecisionOutput` JSON schema
- All risk limits (`xs_cap`, `cta_cap`, `coin_cap`, `net_delta_cap`, `min_tier0_weight`, `max_yield_stack_weight`, lockups, step limit) are respected.

## Run Pilot Locally
```bash
PYTHONPATH=benchmarks/quant_alloc_bench python -m quant_alloc_bench.run_pilot
```
