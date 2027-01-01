# QuantAllocBench v2.1

Standalone benchmark for **Sequential Multi-Strategy Capital Allocation under Risk & Cost Constraints** (Apache-2.0), with deterministic replay and scoring. The repository includes Kaggle SDK examples; Harbor integration has not been verified.

## Highlights (v2.1)
- **One-step hindsight LP reference (`scipy.optimize.linprog` / `highs`)** with **dynamic 2× stress-mode execution costs** synchronized between `replay.py` and `tools.py` (`simulate_allocation`). It is not a proved upper bound for a multi-step episode with turnover constraints.
- **4 Evaluation Tracks:** Track A (**200** diagnostic ep / 8 regimes including `toxic_hold_depeg` & `alpha_rotation_opportunity`), Track B (**12 × 28** calibrated Markov-regime rollouts with Student-t fat tails), Track C (**16** counterfactual pairs), Track R (up to **40** ten-step mixed historical/scenario replay windows; three aggregate paper-scenario return series and two simulated passive legs). Track R uses overlapping windows by default, aligns inputs by row position, and has not been verified as a point-in-time holdout.
- **3-Lab Frontier Support (`max_rounds=12`):** OpenAI `/v1/responses` with `@effort` (`gpt-6.3-astra@low|medium|high|xhigh`), Google Gemini 4 (`gemini-4-neon@high`, `gemini-4-helium@high` with `parametersJsonSchema`, `thinkingLevel`, `functionResponse.id`), and Anthropic (`claude-sonnet-5-5`, `claude-opus-5-5`).
- **`QuantAllocScore (0–100)`**, 95% paired bootstrap CI, and self-contained HTML/SVG leaderboard (`leaderboard_v2.html`).

## Three-lab model-API pilot (`--with-tools`, 0% recorded API fallback)

The [recorded pilot](pilot_v2_results.json) used 8 Track A episodes, 1 six-step Track B episode, 4 Track C pairs, and 3 Track R windows, not the full suite above. API calls were live; fund returns were simulated. The composite score is not a return metric.
- **#1 Overall:** `gpt-6.3-astra@xhigh` — Score **`88.1`**, Track A **`+3.276 bps`**, Track B **`-0.26 bps`**, `0%` viol, `100%` Toxic Avoid, `100%` CF, **\$0.0431/step**.
- **#1 model on the Track R pilot (30 replay steps across three windows, unique dates unverified):** `gemini-4-neon@high` — **`+98.58 bps`** (**`2× +93.08 bps`** vs LP reference `2× +96.80` and best listed formula `evidence` `2× +60.97 bps`), followed by `gemini-4-helium@high` (**`+97.77 bps`**) and `gpt-6.3-astra@xhigh` (**`+95.77 bps`**).
- **3-Lab `3-Stage Council`** (`gpt-6.3-astra@xhigh` → `gemini-4-neon@high` → `claude-opus-5-5`): `stage_fallbacks: [null, null, null]`, `safety_passed: true`, **40 tool calls**, **\$0.3104**.

## Quickstart
```bash
# Deterministic v2.1 baseline sweep
PYTHONPATH=. python -m quant_alloc_bench.run_llm_pilot --episodes-per-regime 25 --sequential-episodes 12 --include-counterfactuals --html-out leaderboard.html

# 3-Lab live run with tools and reasoning effort
PYTHONPATH=. python -m quant_alloc_bench.run_llm_pilot --with-tools --include-counterfactuals --models gpt:gpt-6.3-astra@xhigh,gemini:gemini-4-neon@high,gemini:gemini-4-helium@high,claude:claude-sonnet-5-5 --html-out leaderboard_live.html
```

See [PROPOSAL_KAGGLE_FUND.md](PROPOSAL_KAGGLE_FUND.md) and [leaderboard_v2.html](leaderboard_v2.html).
