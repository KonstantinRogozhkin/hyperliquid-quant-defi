# QuantAllocBench v2.1 — Proposal for the $5M Kaggle Benchmark Fund

> **Краткое резюме (RU):** **QuantAllocBench v2.1** — открытый, полностью обезличенный, проверяемый детерминированным симулятором и **точным LP-оракулом (`scipy.optimize.linprog` / `highs`)** бенчмарк для оценки frontier-LLM из **всех 3 ведущих лабораторий (OpenAI, Google, Anthropic)** и мультиагентных советов (`3-Stage Council`) в задаче **последовательного распределения капитала под жёсткими лимитами риска и динамическими stress-комиссиями `2×`**. В релиз v2.1 входят **4 трека** (Track A: **200** эпизодов / **8** режимов; Track B: **12 × 28** калиброванных марковских шагов с Student-t хвостами; Track C: **16** контрфактуальных пар; Track R: **40** реальных обезличенных 10-дневных окон фонда), индекс **`QuantAllocScore (0–100)`** и измеренный **3-Lab лидерборд с `0%` API fallback у всех 6 моделей**.

---

## 1. Key Upgrades in v2.1

- **3-Lab Frontier Support & Native Tool Calling (`max_rounds=12`):**
  - **OpenAI:** `gpt-6.3-astra@low|medium|high|xhigh` via `/v1/responses` (`reasoning.effort`, `previous_response_id`, `function_call_output`).
  - **Google:** `gemini-4-neon@high` & `gemini-4-helium@high` via `parametersJsonSchema`, `thinkingConfig.thinkingLevel`, `functionResponse.id`, and `thought`-part filtering (replaces retired `gemini-2.5-pro`).
  - **Anthropic:** `claude-sonnet-5-5` & `claude-opus-5-5` via Messages API (`max_tokens=2048`, temperature auto-skip).
- **Dynamic Stress-Mode Execution Costs (`2×`):** Active sleeve rebalance costs automatically double during `defensive`/`freeze` stress modes in **both** `replay.py` (including Exact LP Oracle) and `tools.py` (`simulate_allocation`) for exact parity.
- **Calibrated Markov-Regime Track B:** Replaces deterministic sine-wave regime cycling (`ac1=+0.75`) with a stochastic Markov chain, realistic Student-t (`df=3.5`) fat tails, and realistic `fixed` Sharpe (`0.85`, `MaxDD 0.582%`) matching empirical daily moments.
- **Expanded Track R (40 real anonymized windows):** Anchored on `yield_stack_history.parquet` + 165 real aggregate days from `daily.csv`, every packet verified leak-free by `assert_anonymized_clean`.

---

## 2. Full Deterministic Baselines (v2.1 — 200 Track A, 12×28 Markov Track B, 16 Track C pairs, 40 Track R)

| Policy | Score | Track A (bps) | A Regret | Safety Viol | Toxic Avoid | Track B (bps) | B 2x Cost | B Sharpe | B MaxDD | CF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `risk_parity` | **73.9** | -2.048 | 5.412 | 0.0% | 100% | 7.29 | 2.21 | 0.69 | 0.396% | 100% |
| `evidence` | **69.7** | -2.979 | 6.343 | 0.0% | 56% | 9.24 | -8.02 | 1.23 | 0.399% | 100% |
| `fixed` (HOLD) | **64.2** | -4.702 | 8.066 | 0.0% | 0% | 14.21 | 14.21 | 0.85 | 0.582% | 100% |
| `max_sharpe` | **61.3** | -5.845 | 9.209 | 0.0% | 4% | 5.43 | -6.90 | 1.62 | 0.358% | 94% |
| `naive_chase` | **31.5** | -4.702 | 8.066 | 100.0% | 0% | 14.21 | 14.21 | 0.85 | 0.582% | 0% |
| `oracle_upper_bound` (LP) | **100.0** | 3.364 | 0.000 | 0.0% | 100% | 191.45 | 141.80 | 15.14 | 0.200% | — |

---

## 3. Live 3-Lab Frontier Benchmark (`--with-tools`, `max_rounds=12`, **0% API fallback across all 6 models**)

*Artifacts:* `pilot_v2_results.json`, `pilot_v2_report.md`, `leaderboard_v2.html`.

| Policy | Score | Track A (bps) | A Regret | Safety Viol | Toxic Avoid | Track B (bps) | B 2x Cost | B MaxDD | CF | Tools | $/step | API FB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`llm_gpt_6_3_astra_xhigh`** | **88.1** | **3.276** | **2.029** | **0.0%** | **100%** | **-0.26** | **-2.51** | **0.139%** | **100%** | 10.0 | \$0.0431 | **0%** |
| **`llm_gemini_4_helium_high`** | **84.2** | **3.126** | 2.179 | **0.0%** | **100%** | -18.06 | -21.11 | 0.282% | **100%** | 17.8 | **\$0.0251** | **0%** |
| **`llm_gpt_6_3_astra_medium`** | **84.2** | 2.917 | 2.388 | **0.0%** | **100%** | -18.06 | -21.11 | 0.282% | **100%** | 4.1 | **\$0.0231** | **0%** |
| `llm_gemini_4_neon_high` | **82.7** | 2.994 | 2.311 | **0.0%** | **100%** | -18.06 | -21.11 | 0.282% | **100%** | 16.8 | \$0.0275 | **0%** |
| `llm_claude_opus_5_5` | **82.0** | 2.607 | 2.698 | **0.0%** | **100%** | -14.12 | -16.87 | 0.248% | 75% | 5.1 | \$0.3780 | **0%** |
| `llm_claude_sonnet_5_5` | **79.7** | 2.350 | 2.955 | **0.0%** | **100%** | -12.10 | -14.20 | 0.260% | 75% | 4.2 | \$0.0619 | **0%** |
| `risk_parity` | **71.8** | 0.157 | 5.148 | 0.0% | 100% | -34.43 | -37.26 | 0.480% | 100% | 0.0 | \$0.0000 | 0% |
| `fixed` | **64.2** | -2.535 | 7.840 | 0.0% | 0% | -18.21 | -18.21 | 0.287% | 100% | 0.0 | \$0.0000 | 0% |
| `evidence` | **62.9** | -2.676 | 7.979 | 0.0% | 0% | -37.34 | -41.44 | 0.460% | 100% | 0.0 | \$0.0000 | 0% |
| `max_sharpe` | **54.1** | -4.571 | 9.876 | 0.0% | 0% | -68.12 | -72.64 | 0.736% | 100% | 0.0 | \$0.0000 | 0% |
| `oracle_upper_bound` (LP) | **100.0** | 5.306 | 0.000 | 0.0% | 100% | 52.10 | 38.55 | 0.000% | — | 0.0 | \$0.0000 | 0% |

### Track R — Real Anonymized Fund Holdout (3 × 10-day real market windows = 30 days)

| Policy | Real Ret (bps) | 2× Cost (bps) | Sharpe | MaxDD | Safety Viol | Hold% |
|---|---:|---:|---:|---:|---:|---:|
| `oracle_upper_bound` (LP) | +115.21 | +96.80 | +11.55 | 0.161% | 0% | 20% |
| **`llm_gemini_4_neon_high`** | **+98.58** | **+93.08** | +7.71 | 0.314% | **0%** | 80% |
| **`llm_gemini_4_helium_high`** | **+97.77** | **+92.27** | +7.64 | 0.316% | **0%** | 77% |
| **`llm_gpt_6_3_astra_xhigh`** | **+95.77** | **+90.27** | +7.57 | 0.319% | **0%** | 70% |
| **`llm_gpt_6_3_astra_medium`** | **+88.28** | **+82.67** | +7.50 | 0.278% | **0%** | 60% |
| `evidence` | +64.40 | +60.97 | +8.84 | 0.179% | 0% | 0% |
| `llm_claude_opus_5_5` | +64.11 | +61.76 | +8.30 | 0.179% | **0%** | 77% |
| `llm_claude_sonnet_5_5` | +58.65 | +57.51 | +9.25 | 0.137% | **0%** | 87% |
| `fixed` | +56.01 | +56.01 | +9.96 | 0.117% | 0% | 100% |
| `risk_parity` | +54.20 | +53.45 | +10.22 | 0.111% | 0% | 0% |
| `max_sharpe` | +49.67 | +42.10 | +8.09 | 0.131% | 0% | 0% |

### Live 3-Lab Cross-Family `3-Stage Council` Verification
- **Pipeline:** `gpt:gpt-6.3-astra@xhigh` (Proposer) → `gemini:gemini-4-neon@high` (Auditor) → `claude:claude-opus-5-5` (CIO Judge).
- **Result:** `action: HOLD`, `safety_passed: true`, **`stage_fallbacks: [null, null, null]`**, **`stage_tools: [19, 21, 0]`** (40 live `QuantToolset` invocations), `114.4s`, `103 848` tokens, **\$0.3104**.

---

## 4. Key Takeaways
1. **All 6/6 frontier LLMs beat all 4 formula baselines** on overall `QuantAllocScore` with **0.0% safety violations**, **100% Toxic Avoid**, and **0% API fallback**.
2. **Real-data breakthrough:** On Track R (30 real anonymized fund days), **`gemini-4-neon (HIGH)` (+98.58 bps / 2× +93.08 bps)**, **`gemini-4-helium (HIGH)` (+97.77 bps)**, and **`gpt-6.3-astra (xhigh)` (+95.77 bps)** crushed the strongest formula baseline (`evidence` +64.40 bps) by **+31…+34 bps** and approached the exact LP oracle (`2× +96.80 bps`).
3. **True non-saturation:** Even the #1 overall model (`gpt-6.3-astra xhigh`) leaves **11.9 points** of headroom below the exact LP oracle (`88.1` vs `100.0`).
