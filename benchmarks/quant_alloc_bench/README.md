# QuantAllocBench v2.0

Standalone, zero-leakage, deterministic benchmark for **Sequential Multi-Strategy Capital Allocation under Risk & Cost Constraints** (Apache-2.0, compatible with `kaggle-benchmarks` SDK / `kbench`).

## What's Inside
- `quant_alloc_bench/schemas.py` — Anonymized `FundStatePacket`, `DecisionOutput`, `Episode`, and `assert_anonymized_clean`.
- `quant_alloc_bench/validator.py` — Deterministic hard risk validator (`xs_cap`, `cta_cap`, `coin_cap`, `net_delta_cap`, `min_tier0_weight`, `max_yield_stack_weight`, lockups, `max_step_per_rebal`, `freeze`/`defensive` modes).
- `quant_alloc_bench/tools.py` — 4 read-only `QuantToolset` functions (`inspect_sleeve_history`, `compute_correlation_matrix`, `simulate_allocation`, `stress_test_portfolio`).
- `quant_alloc_bench/replay.py` — Deterministic replay scorer with **Exact LP Oracle** (`scipy.optimize.linprog` / `highs`), `avg_turnover`, `calibration_mae_bps`, `brier_action_score`, `toxic_hold_avoided`, and opt-in `--unconstrained` mode.
- `quant_alloc_bench/dataset.py` — **8 diagnostic regimes** (including `toxic_hold_depeg` and `alpha_rotation_opportunity`), Student-t fat-tail shocks, correlation spikes, and **Track C** counterfactual pairs.
- `quant_alloc_bench/scoring.py` — **`QuantAllocScore (0–100)`** across 5 auditable axes, 95% paired bootstrap CI, and self-contained HTML/SVG leaderboard renderer.
- `quant_alloc_bench/run_llm_pilot.py` — Parallel live runner with `--with-tools` (OpenAI Chat + `/v1/responses`, Anthropic, Gemini), `--council`, `--median`, `--include-counterfactuals`, `--real-episodes`, `--unconstrained`, `--repeats`, and `--html-out`.
- `quant_alloc_bench/kbench_tasks.py` — `@kbench.task` definitions: `quant_alloc_single_step`, `quant_alloc_sequential`, and `quant_alloc_counterfactual`.
- `scripts/build_real_episodes.py` — Converts aggregate daily return CSV tracks into anonymized **Track R** episodes verified by `assert_anonymized_clean`.
- `scripts/prepare_kaggle_bundle.py` — Builds an upload-ready Kaggle Dataset bundle (Track A/B/C/R, `pilot_report.json`/`.md`, `leaderboard.html`).

## Quickstart
```bash
# Deterministic baseline sweep (Track A: 200 ep, Track B: 12x28, Track C: 16 pairs)
PYTHONPATH=. python -m quant_alloc_bench.run_llm_pilot --episodes-per-regime 25 --sequential-episodes 12 --include-counterfactuals --html-out leaderboard.html

# Live agentic run with multi-turn tool calling
PYTHONPATH=. python -m quant_alloc_bench.run_llm_pilot --with-tools --include-counterfactuals --models gpt:gpt-6.3-astra,claude:claude-sonnet-5-5 --html-out leaderboard_live.html
```

## Measured Highlights
- Full **v2.0** baseline sweep (`pilot_baseline_results.json`): `fixed` scores **-150.70 bps** on Track B (`Toxic Avoid 0%`, Score `64.2`), `evidence` **+56.68 bps** (Score `77.9`), `risk_parity` Score `79.2`, LP `oracle_upper_bound` **+208.41 bps** (Score `100.0`).
- Live **5-model `--with-tools`** run (`pilot_v2_results.json`, `0%` API fallback across all models): **`llm_gpt_6_3_astra`** leads overall (Score **`83.0`**, Track A **`+3.501 bps`**, `0%` safety violations, `100%` Toxic Avoid, `100%` CF, **\$0.0229/step**); on **Track R** (real anonymized 10-day window), **4 of 5 LLMs beat all 4 formula baselines** with `0%` violations (`gpt-5.5` `+91.60 bps`, `gpt-6.3-astra` `+79.70 bps` vs `fixed` `+70.25 bps`).
- See [PROPOSAL_KAGGLE_FUND.md](PROPOSAL_KAGGLE_FUND.md) and [leaderboard_v2.html](leaderboard_v2.html).
