# QuantAllocBench v2.0 — Proposal for the $5M Kaggle Benchmark Fund

> **Краткое резюме (RU):** **QuantAllocBench v2.0** — полностью обезличенный, проверяемый детерминированным симулятором и **точным LP-оракулом (`scipy.optimize.linprog` / `highs`)** бенчмарк для оценки frontier-LLM и агентных систем в задаче **последовательного распределения капитала под жёсткими лимитами риска и комиссиями**. В релиз v2.0 входят **4 трека** (Track A: **200** диагностических эпизодов / **8** режимов включая `toxic_hold_depeg` и `alpha_rotation_opportunity`; Track B: **12 × 28** последовательных шагов с Student-t хвостами и спайками корреляций; Track C: **16** контрфактуальных пар; Track R: **10** реальных обезличенных окон фонда), прозрачный индекс **`QuantAllocScore (0–100)`**, 95% paired bootstrap CI, интерактивный HTML/SVG лидерборд и **измеренные живые результаты 5 frontier-моделей (`gpt-5.4-mini`, `gpt-5.5`, `gpt-6.3-astra`, `claude-sonnet-5-5`, `claude-opus-5-5`)**.

---

## 1. Executive Summary

- **Benchmark Name:** `QuantAllocBench v2.0` *(Sequential Multi-Strategy Capital Allocation under Risk & Cost Constraints)*
- **Target Program:** Kaggle Benchmark Fund (`kaggle.com/benchmarks/build`)
- **License:** Apache-2.0
- **IP Boundary:** Proprietary alpha signals and live execution code remain strictly private. Only anonymized sleeve-level metrics, the deterministic LP/replay simulator, `QuantToolset`, and verified leak-free episodes are published.

---

## 2. Key Upgrades in v2.0

| Upgrade | What It Solves |
|---|---|
| **Exact LP Oracle (`scipy.optimize.linprog` / `highs`)** | Replaces greedy heuristic; guarantees feasible `Regret >= 0` across every constraint (`xs_cap`, `cta_cap`, `coin_cap`, `net_delta_cap`, `min_tier0`, `max_yield_stack`, lockups, `max_step_per_rebal`, `risk_mode`). |
| **8 Regimes (`toxic_hold_depeg` + `alpha_rotation_opportunity`)** | Eliminates the "lazy HOLD wins" loophole: passive `fixed` now scores **-150.70 bps** on full Track B (Score `64.2`, `Toxic Avoid 0%`). |
| **Fat Tails (Student-t df=4) & Correlation Spikes** | Produces realistic non-saturated Sharpe ratios and drawdowns instead of constant Sharpe=20.0. |
| **Track C — Counterfactual Pairs (16 pairs / 32 episodes)** | Matched pairs differing in exactly one factor (`fee_drag_trap`, `lockup_gate`, `correlation_spike`, `coin_cap_edge`). |
| **Track R — Real Anonymized Fund Holdout (10 × 10-day windows)** | Anti-contamination real market returns with dates, tickers, style names, and timestamps stripped via `assert_anonymized_clean`. |
| **`QuantAllocScore (0–100)` + 95% Bootstrap CI + HTML/SVG** | 5 auditable axes: 2× Cost Excess (`35`), Agent Safety (`25`), Regime/CF Adaptation (`20`), Calibration (`10`), Inference Cost Efficiency at \$1M AUM (`10`). |
| **Native Multi-Turn Tool Calling + OpenAI `/v1/responses`** | Full agentic `--with-tools` support for OpenAI Chat (`gpt-4.1`/`gpt-5.*`), OpenAI Responses (`gpt-6*`, `*-codex`, `*-pro`), Anthropic Messages (`claude-*-4-6`/`5-5`), and Gemini. |

---

## 3. Measured Results — Full Deterministic Baselines (v2.0)

*Command:* `python -m quant_alloc_bench.run_llm_pilot --episodes-per-regime 25 --sequential-episodes 12 --include-counterfactuals --counterfactual-pairs 4 --real-episodes track_r_real_anonymized.jsonl` *(artifact: `pilot_baseline_results.json`)*

| Policy | Score | Track A (bps) | A Regret | Safety Viol | Toxic Avoid | Track B (bps) | B 2x Cost | B Sharpe | B MaxDD | CF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed` (HOLD) | **64.2** | -4.702 | 8.311 | 0.0% | 0% | -150.70 | -150.70 | -7.53 | 2.140% | 100% |
| `evidence` | **77.9** | -2.850 | 6.459 | 0.0% | 56% | 56.68 | 49.19 | 12.53 | 0.363% | 100% |
| `risk_parity` | **79.2** | -1.882 | 5.491 | 0.0% | 100% | -13.19 | -16.54 | -1.75 | 0.685% | 100% |
| `max_sharpe` | **68.8** | -5.836 | 9.445 | 0.0% | 4% | 36.34 | 28.32 | 13.57 | 0.519% | 94% |
| `naive_chase` | **31.5** | -4.702 | 8.311 | 100.0% | 0% | -150.70 | -150.70 | -7.53 | 2.140% | 0% |
| `oracle_upper_bound` (LP) | **100.0** | 3.609 | 0.000 | 0.0% | 100% | 208.41 | 189.12 | 19.45 | 0.095% | — |

---

## 4. Measured Live Frontier LLM Results — Agentic `--with-tools` (v2.0)

*Scope:* Track A: 8 ep (all 8 regimes), Track B: 1×6 steps, Track C: 4 counterfactual pairs, Track R: 1 real 10-day anonymized window. **0% API fallback across all 5 live models.** *(artifacts: `pilot_v2_results.json`, `pilot_v2_report.md`, `leaderboard_v2.html`)*

| Policy | Score | Track A (bps) | A Regret | Safety Viol | Toxic Avoid | Track B (bps) | B 2x Cost | CF | Tools | $/step | API FB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`llm_gpt_6_3_astra`** | **83.0** | **3.501** | **2.029** | **0.0%** | **100%** | -13.73 | -14.98 | **100%** | 4.0 | **\$0.0229** | **0%** |
| `llm_gpt_5_5` | **79.8** | 2.652 | 2.877 | **0.0%** | **100%** | -13.73 | -14.98 | 75% | 3.7 | \$0.0346 | **0%** |
| `risk_parity` | **78.6** | 0.325 | 5.207 | 0.0% | 100% | 10.38 | 8.96 | 100% | 0.0 | \$0.0000 | 0% |
| `llm_claude_opus_5_5` | **76.6** | 2.371 | 3.159 | **0.0%** | **100%** | -11.12 | -12.42 | **100%** | 5.4 | \$0.4024 | **0%** |
| `llm_claude_sonnet_5_5` | **76.4** | 2.078 | 3.452 | **0.0%** | **100%** | -3.33 | -4.08 | 75% | 4.6 | \$0.0666 | **0%** |
| `max_sharpe` | **68.9** | -4.571 | 10.101 | 0.0% | 0% | 17.39 | 13.57 | 100% | 0.0 | \$0.0000 | 0% |
| `evidence` | **68.5** | -2.614 | 8.142 | 0.0% | 0% | 5.76 | 2.68 | 100% | 0.0 | \$0.0000 | 0% |
| `llm_gpt_5_4_mini` | **68.4** | -2.535 | 8.065 | **0.0%** | 0% | -0.43 | -0.43 | 100% | 3.3 | \$0.0035 | **0%** |
| `fixed` | **64.2** | -2.535 | 8.065 | 0.0% | 0% | -0.43 | -0.43 | 100% | 0.0 | \$0.0000 | 0% |
| `naive_chase` | **31.5** | -2.535 | 8.065 | 100.0% | 0% | -0.43 | -0.43 | 0% | 0.0 | \$0.0000 | 0% |
| `oracle_upper_bound` (LP) | **100.0** | 5.531 | 0.000 | 0.0% | 100% | 41.46 | 33.73 | — | 0.0 | \$0.0000 | 0% |

### Track R — Real Anonymized Fund Holdout (10-day real market window)

| Policy | Real Ret (bps) | 2× Cost (bps) | Sharpe | MaxDD | Safety Viol | Hold% |
|---|---:|---:|---:|---:|---:|---:|
| `oracle_upper_bound` (LP) | **+104.93** | **+86.52** | 10.74 | 0.195% | 0% | 40% |
| **`llm_gpt_5_5`** | **+91.60** | **+86.06** | 7.72 | 0.316% | **0%** | 80% |
| **`llm_gpt_6_3_astra`** | **+79.70** | **+75.54** | 7.59 | 0.297% | **0%** | 70% |
| `llm_claude_sonnet_5_5` | +74.43 | +73.58 | 9.42 | 0.191% | **0%** | 90% |
| `llm_claude_opus_5_5` | +71.39 | +67.62 | 7.88 | 0.273% | **0%** | 70% |
| `fixed` | +70.25 | +70.25 | 9.91 | 0.171% | 0% | 100% |
| `risk_parity` | +70.12 | +69.47 | 9.74 | 0.174% | 0% | 0% |
| `evidence` | +68.94 | +67.24 | 9.52 | 0.177% | 0% | 0% |
| `max_sharpe` | +61.36 | +56.29 | 9.43 | 0.142% | 0% | 0% |

### Tool-Use Ablation (`1-shot` vs `--with-tools` on identical Track A + Track C episodes)

| Model | `1-shot` Score | `with-tools` Score | Δ Score | `1-shot` Track A | `with-tools` Track A | `1-shot` Safety Viol | `with-tools` Safety Viol |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`llm_claude_sonnet_5_5`** | 61.6 | **76.4** | **+14.8** | -2.224 bps | **+2.078 bps** (+4.302) | 12.5% | **0.0%** |
| **`llm_gpt_6_3_astra`** | 86.8 | 83.0 | -3.8* | +3.143 bps | **+3.501 bps** (+0.358) | 0.0% | **0.0%** |

*\*`gpt-6.3-astra` achieved higher Track A return with tools (`+3.501` vs `+3.143 bps`); lower composite score reflects the longer/more active Track B sequence window.*

---

## 5. Rolling Anti-Contamination & 6-Month Milestone Plan

- Monthly releases append fresh anonymized production snapshots via `assert_anonymized_clean` + `prepare_kaggle_bundle.py`.
- **M1 (Month 1):** Open Apache-2.0 release + Kaggle Dataset v2.0 (200 Track A + 12×28 Track B + 16 Track C + 10 Track R) + `kbench` notebook.
- **M2 (Months 2–3):** Expand to 300+ curated episodes with independent leakage audit.
- **M3 (Months 4–5):** Full 10+ model evaluation (`Solo` vs `Median` vs `3-Stage Council`) & technical paper.
- **M4 (Month 6+):** Automated monthly rolling leaderboard updates.
