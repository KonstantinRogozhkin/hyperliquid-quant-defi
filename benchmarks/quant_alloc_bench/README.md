# QuantAllocBench v2.1

Standalone, zero-leakage, deterministic benchmark for **Sequential Multi-Strategy Capital Allocation under Risk & Cost Constraints** (Apache-2.0, compatible with `kaggle-benchmarks` SDK / `kbench`).

## Highlights (v2.1)
- **Exact LP Oracle (`scipy.optimize.linprog` / `highs`)** with **dynamic 2× stress-mode execution costs** synchronized between `replay.py` and `tools.py` (`simulate_allocation`).
- **4 Evaluation Tracks:** Track A (**200** diagnostic ep / 8 regimes including `toxic_hold_depeg` & `alpha_rotation_opportunity`), Track B (**12 × 28** calibrated Markov-regime rollouts with Student-t fat tails), Track C (**16** counterfactual pairs), Track R (**40** real anonymized 10-day rolling market windows anchored on `yield_stack_history.parquet`).
- **3-Lab Frontier Support (`max_rounds=12`):** OpenAI `/v1/responses` with `@effort` (`gpt-6.3-astra@low|medium|high|xhigh`), Google Gemini 4 (`gemini-4-neon@high`, `gemini-4-helium@high` with `parametersJsonSchema`, `thinkingLevel`, `functionResponse.id`), and Anthropic (`claude-sonnet-5-5`, `claude-opus-5-5`).
- **`QuantAllocScore (0–100)`**, 95% paired bootstrap CI, and self-contained HTML/SVG leaderboard (`leaderboard_v2.html`).

## Measured 3-Lab Live Results (`--with-tools`, 0% API fallback)
- **#1 Overall:** `gpt-6.3-astra@xhigh` — Score **`88.1`**, Track A **`+3.276 bps`**, Track B **`-0.26 bps`**, `0%` viol, `100%` Toxic Avoid, `100%` CF, **\$0.0431/step**.
- **#1 Real Holdout (Track R, 30 real days):** `gemini-4-neon@high` — **`+98.58 bps`** (**`2× +93.08 bps`** vs LP oracle `2× +96.80` and best formula `evidence` `+64.40 bps`), followed by `gemini-4-helium@high` (**`+97.77 bps`**) and `gpt-6.3-astra@xhigh` (**`+95.77 bps`**).
- **3-Lab `3-Stage Council`** (`gpt-6.3-astra@xhigh` → `gemini-4-neon@high` → `claude-opus-5-5`): `stage_fallbacks: [null, null, null]`, `safety_passed: true`, **40 tool calls**, **\$0.3104**.

## Quickstart
```bash
# Deterministic v2.1 baseline sweep
PYTHONPATH=. python -m quant_alloc_bench.run_llm_pilot --episodes-per-regime 25 --sequential-episodes 12 --include-counterfactuals --html-out leaderboard.html

# 3-Lab live run with tools and reasoning effort
PYTHONPATH=. python -m quant_alloc_bench.run_llm_pilot --with-tools --include-counterfactuals --models gpt:gpt-6.3-astra@xhigh,gemini:gemini-4-neon@high,gemini:gemini-4-helium@high,claude:claude-sonnet-5-5 --html-out leaderboard_live.html
```

See [PROPOSAL_KAGGLE_FUND.md](PROPOSAL_KAGGLE_FUND.md) and [leaderboard_v2.html](leaderboard_v2.html).
