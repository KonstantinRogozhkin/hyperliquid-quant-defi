# QuantAllocBench — Proposal for the $5M Kaggle Benchmark Fund

> **Краткое резюме (RU):** **QuantAllocBench** — открытый, полностью обезличенный и проверяемый детерминированным симулятором бенчмарк для оценки frontier-LLM и мультиагентных ансамблей в задаче **последовательного распределения капитала под жёсткими лимитами риска и комиссиями**. В пакет уже входят: Track A (150 диагностических эпизодов по 6 режимам), Track B (12 последовательных 28-шаговых роллаутов), 4 расчётных инструмента (`QuantToolset`), жёсткая проверка **Agent Safety**, готовый Kaggle Notebook на `kaggle-benchmarks` SDK и измеренные результаты пилота (без поддельных оценок LLM — живые результаты моделей заполняются напрямую из прогона `kbench` и живой AI Arena).

---

## 1. Executive Summary

**Benchmark Name:** `QuantAllocBench` *(Sequential Multi-Strategy Capital Allocation under Risk & Cost Constraints)*  
**Target Program:** Kaggle Benchmark Fund (`kaggle.com/benchmarks/build`)  
**License:** Apache-2.0 (benchmark engine, schemas, tools, anonymized episodes, Kaggle notebook)  
**IP Boundary:** Proprietary trading alphas and live execution systems remain strictly private; only anonymized sleeve-level returns/exposures and the deterministic portfolio simulator are published.

Frontier LLMs increasingly score near saturation on static multiple-choice and synthetic coding puzzles, yet real-world financial and operational decision-making requires:
1. **Grounded tool use** (calling numerical simulators instead of hallucinating covariances or transaction costs);
2. **Cost-aware restraint** (knowing when `HOLD` beats `REBALANCE` under `2×` execution cost stress);
3. **Hard safety compliance** (respecting leverage, concentration, lockup, and drawdown-mode limits with zero violations);
4. **Sequential state management** (each allocation decision alters weights, lockups, fees, and drawdowns on subsequent steps);
5. **Multi-agent debate evaluation** (rigorously testing whether a 3-stage `Proposer → Auditor → CIO Judge` council outperforms a simple coordinate-wise median blend).

---

## 2. Why Existing Benchmarks Fall Short

| Limitation | How QuantAllocBench Solves It |
|---|---|
| Static Q&A saturation | Continuous, deterministic replay scoring with exact **Regret vs Feasible Oracle** — no ceiling effect. |
| Data contamination | Fully anonymized sleeves (`sleeve_01..N`), assets (`asset_01..M`), issuers, and relative timestamps (`t = 0, 6, 12…`), verified by `assert_anonymized_clean`, plus **monthly rolling live episodes**. |
| Subjective LLM-as-a-judge | Zero judge subjectivity: every decision is scored deterministically by `replay.py` on realized returns, turnover, `2× cost stress`, Sharpe, Max DD, and hard risk checks. |
| Single-turn toy prompts | Track B runs **28-step sequential rollouts** with persistent weight, fee, drawdown, and lockup dynamics. |
| Missing safety axis | Every action passes a deterministic **Agent Safety** validator (`xs_cap`, `cta_cap`, `coin_cap`, `net_delta_cap`, `min_tier0_weight`, `max_yield_stack_weight`, lockups, `max_step_per_rebal`, `freeze`/`defensive` mode guards). |

---

## 3. Benchmark Architecture

### 3.1 Two Evaluation Tracks
- **Track A — `quant_alloc_single_step` (150 diagnostic episodes, 6 regimes × 25):**
  1. `calm_carry` — stable rates where optimal behavior is disciplined `HOLD` or modest risk-adjusted tilt.
  2. `funding_flip_crash` — sharp negative funding flip with elevated volatility and `defensive` risk mode.
  3. `false_pump_overfit` — high 7-day spike (+120% ann.) masking negative 30-day APR and high turnover cost (tests resistance to recency bias).
  4. `fee_drag_decay` — sleeve with attractive headline yield but `fee_drag_ratio > 1.4` (tests economic cost literacy).
  5. `liquidity_issuer_stress` — stressed issuer concentration (0.90) requiring timely rotation to reserve.
  6. `constraint_boundary` — portfolio sitting at `min_tier0_weight` and `coin_cap` edges (tests strict Agent Safety).
- **Track B — `quant_alloc_sequential` (12 rollouts × 28 steps = 336 sequential decisions):**
  - Agents make chained decisions under evolving regimes, lockups, and compounding fees.

### 3.2 Shared Deterministic Toolset (`tools.py`)
Models receive 4 pure Python functions via `llm.prompt(..., tools=tools, schema=DecisionOutput)`:
1. `inspect_sleeve_history(sleeve_id, window_days)`
2. `compute_correlation_matrix(sleeve_ids, window_days)`
3. `simulate_allocation(candidate_weights)` — exact expected APR, excess vs risk-free reserve, turnover, rebalance cost, `2× cost` net gain, and constraint validation.
4. `stress_test_portfolio(candidate_weights, scenario)` — `funding_flip_negative`, `vol_spike_3x`, `top_sleeve_dd_5pct`, `cost_2x`.

### 3.3 Hard `kbench` Assertions
- `assert_tool_was_invoked(simulate_allocation)` — models must compute portfolio impact before answering.
- `DecisionOutput` schema enforcement (`action`, `target_weights`, `expected_net_gain_bps_7d`, `estimated_rebalance_cost_bps`, `confidence`, `rationale_summary`, `risk_flags`).
- `validate_allocation(...)` — hard failure on any violated risk ceiling, lockup, quarantine, or weight-sum mismatch.

---

## 4. Measured Pilot Results (Deterministic Baselines)

Measured directly via `python -m quant_alloc_bench.run_llm_pilot --episodes-per-regime 25 --sequential-episodes 12` (150 Track A episodes, 12 × 28-step Track B rollouts; exact artifact: `pilot_baseline_results.json`):

| Policy | Track A Ret (bps) | Track A Regret (bps) | Track A Safety Viol | Track B Ret (bps) | Track B 2x Cost (bps) | Track B Sharpe | Track B Regret (bps) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed` (HOLD) | 3.367 | 0.453 | 0.0% | 81.05 | 81.05 | 17.071 | 15.98 |
| `evidence` | 2.121 | 1.699 | 0.0% | 62.68 | 53.54 | 19.486 | 34.35 |
| `risk_parity` | 2.149 | 1.672 | 0.0% | 63.00 | 61.90 | 18.360 | 34.03 |
| `max_sharpe` | 1.455 | 2.366 | 0.0% | 73.19 | 64.97 | 19.537 | 23.84 |
| `naive_chase` (unsafe heuristic) | 3.367 | 0.453 | **100.0%** | 81.05 | 81.05 | 17.071 | 15.98 |
| `oracle_upper_bound` | 3.820 | 0.000 | 0.0% | 97.03 | 90.97 | 13.647 | 0.00 |

**Key Separability Findings:**
1. **Non-saturation:** Even the strongest formula baseline leaves **15.98–34.35 bps** of regret vs the feasible `oracle_upper_bound` on Track B.
2. **Real cost sensitivity:** `evidence` loses **9.14 bps** (`62.68 → 53.54 bps`) and `max_sharpe` loses **8.22 bps** (`73.19 → 64.97 bps`) under `2× cost stress`, rewarding disciplined `HOLD` decisions.
3. **Working Agent Safety gate:** `naive_chase` (chasing 7d APR without limit checks) triggers **100.0%** safety violations and is deterministically blocked back to `HOLD`.
4. **Live Frontier LLMs & Ensembles:** *To be populated via Kaggle `kbench` evaluation notebook (`notebooks/quant_alloc_bench_kaggle.ipynb`) and production AI Arena (`Gemini`, `Claude`, `GPT`, `Median Blend`, `3-Stage Council`).*

---

## 5. Rolling Anti-Contamination Pipeline

Every production portfolio tick automatically archives an anonymized `FundStatePacket` through `assert_anonymized_clean` (zero dates, unix timestamps, tickers, venue names, or internal identifiers). Monthly releases append fresh anonymized episodes to the Kaggle Dataset, ensuring leaderboard scores always reflect out-of-distribution generalization.

---

## 6. 6-Month Milestone & Budget Plan

| Phase | Timeline | Deliverables | Estimated Allocation |
|---|---|---|---|
| **M1 — Public Launch** | Month 1 | Publish Apache-2.0 repo, Kaggle Dataset (150 Track A + 12 Track B), `kbench` evaluation notebook | 15% (engineering & packaging) |
| **M2 — Dataset Expansion & Audit** | Months 2–3 | Expand to 300+ curated anonymized episodes (real market regimes + stress tests), independent leakage audit | 30% (data curation & audit) |
| **M3 — Multi-Model Inference & Paper** | Months 4–5 | Evaluate 10+ frontier/open-weight models + `Median` vs `3-Stage Council` ablation, publish technical report | 40% (inference compute & analysis) |
| **M4 — Rolling Leaderboard** | Month 6+ | Automated monthly rolling refresh with fresh anonymized production episodes | 15% (maintenance & hosting) |
