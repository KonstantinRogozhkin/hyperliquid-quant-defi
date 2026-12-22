---
name: hl-carry-hip3-and-boros
description: >-
  Guides delta-neutral funding carry sleeves (Spot+Perp, 5-DEX, CEXxDEX, Stat-Arb),
  HIP-3 cross-builder split-margin arbitrage, Pendle Boros TTM fixed-rate locks, bounded
  [0, 1] logit outcome MM, the live fund policy (config/portfolios/*.yaml), Yield Stack and
  Capital & Payback. Use when working
  on hl_spot_perp_arb.py, hl_cross_dex_paper.py, hl_cex_dex_paper.py, hl_stat_arb_paper.py,
  hl_hip3_builder_arb.py, hl_hip3_paper.py, hl_boros_fixed_funding.py, hl_autopilot.py (facade over
  src/hl_quant/autopilot/*.py), or hl_payback.py.
---

# Delta-Neutral Carry, HIP-3, Pendle Boros & Autopilot Allocation

## Core Accounting & Risk Invariants

1. **Idempotent Clock & Bounded NAV Guard:**
   - Every paper ledger (`hl_spot_perp_paper`, `hl_cross_dex_paper`, `hl_cex_dex_paper`, `hl_hip3_paper`, `hl_stat_arb_paper`, `hl_autopilot`) must skip duplicate sub-interval invocations cleanly and write state via atomic `.tmp.json` / `.tmp.parquet` `replace()`.
   - Preserve the two-stage `NAV_GUARD_CONFIRM_MS` sanity guard so a transient upstream quote glitch cannot permanently corrupt HWM or share price.
2. **Pre-Payback Churn Discipline (`hl_payback.py`):**
   - Never close a positive-expectancy carry slot on a single noisy 1-hour funding print before `min_hold_hours_before_soft_exit` or when 8-hour bleed is smaller than `payback_bleed_exit_cost_ratio * exit_cost`.
   - Exclude tick-0 cold-start portfolio build fees (`_post_bootstrap_cost_usd`) when computing ongoing daily fee-to-carry churn ratios.
3. **HIP-3 Builder-Perps (`hl_hip3_builder_arb.py`, `hl_hip3_paper.py`):**
   - **Independent DEX Margin:** `xyz`, `io`, and `para` clear and margin independently (`independent_dex_margin=True`, no cross-DEX margin netting). Always lock `2 * leg_notional / per_leg_leverage` margin across the two legs, and halve slot size (`isolated_slot_scale = 0.5`) on `onlyIsolated` markets.
   - **Oracle Divergence & Off-Hours Guards:** Reject entries with `oracle_divergence_bps > 15.0` (e.g. `SKHX` decoupling), emergency-exit above `35.0 bps`, and block new TradFi equity entries during `is_hip3_underlying_off_hours` (`US_OVERNIGHT`, `US_WEEKEND`, `US_MAINTENANCE` including the US `23x5` schedule starting `2026-12-06 21:00 ET`, plus `KRX` closed hours for Korean equities).
   - **Mark-Capped Basis Credit:** Never credit an L2 entry basis better than `mark_basis_bps`, and strip structural `oracle_divergence_bps` from credited basis.
4. **Pendle Boros & Bounded `[0, 1]` Markets:**
   - Boros denominates `notionalOI` and `volume24h` in each market's collateral token (`WBTC`, `WETH`, `USDT0`, `BNB`, `HYPE`) — always convert via `fetch_boros_collateral_assets` before applying USD liquidity floors (`>= $10k` 24h vol, `>= $100k` OI).
   - Use `compute_boros_ttm_lock_hurdle_apr` (`use_dynamic_boros_ttm_hurdle`) to account for variance compression $\sqrt{\text{days}/28}$ and amortized fee/jump drag near maturity.
   - For bounded binary/prediction contracts `(0, 1)`, quote in logit space via `compute_logit_outcome_quotes` (`hl_mm_avellaneda_stoikov.py`) so Jacobian $p(1-p)$ spread compression and expiry jump skew prevent boundary violations.
5. **Live Fund Policy, `CEX × DEX` & Universe Selection:**
   - `config/portfolios/autopilot.yaml` **is** the live paper fund's policy (allocator `v5_live_graduated`, class `VolTargetSharpePolicy`). Read limits from it, never from memory or older docs. `SAFETY_CEILINGS` / `MAX_ACTIVE_SLEEVE_WEIGHT` in `autopilot/risk_budget.py` reject a file above them; raising a ceiling is a separate reviewed code change.
   - Changing the policy also means updating `REFERENCE_PRIMARY` and the golden snapshots (`tests/invariants/test_primary_policy_golden.py`), `frontend/src/fundPolicy.json` and the policy table in the Autopilot wiki page.
   - Test an idea as a virtual portfolio first (`config/portfolios/<id>.yaml`, `runner: virtual`). It ticks in `fund_portfolios` on the fund's own snapshot, and `promotion.py` scores it. `ready` never switches the fund: the owner does, in a PR.
   - `promoted_alpha_pool_paper` gets 0% until its live record graduates it (`promoted_alpha_pool_graduation` in `config/strategies/autopilot.yaml`). Research metrics alone never give it capital.
   - `defensive` mode zeroes every `RISK_ON` sleeve: XS baskets, the promoted pool **and** `micro_alpha_paper`. Cut whole baskets, never one leg of a hedge.
   - `crisis_cta` is capped by the policy's `cta_cap` and has no place in the V5 allocator. When working on it, apply the `enable_cta_squeeze_guard` haircut (`tsmom_zscore <= -3.0` and `funding_apr <= -25%`; off in the production config) **after** `cta_max_asset_weight` clamping.
   - Keep `metamodel_paper` isolated in the **Sandbox** (`0%` Autopilot allocation while Sharpe `< 0.50` at measured `5.0 bps` HL cost).
   - In `CEX × DEX` (`hl_cex_dex_paper.py`), enforce `max_single_cex_venue_share <= 0.25` and model passive HyperCore pick-off drag via `maker_subslot_lvr_bps` (`estimate_subslot_maker_lvr_bps` in `execution_stress.py`).
   - In `universe_selection.py`, compute `compute_volume_decay_ratio` strictly on `hour_ms < split_hour_ms` (zero test leakage).
6. **Epoch-Aware Health & Carry Churn Guard (`hl_autopilot.py` / `autopilot/sleeve_quality.py`, `bayes_cusum.py`):**
   - When a sleeve upgrades its logic (`config_hash` change), slice health baseline (`epoch_start_equity_usd`), trailing DD, CUSUM, Empirical-Bayes Sharpe, and `trades.parquet` fallbacks to the active `config_hash` epoch so legacy pre-upgrade losses do not block the upgraded strategy's allocation floor.
   - **Carry Churn Guard:** Sleeves that hash dynamic live borrow/FX rates into `config_hash` every tick (`cex_dex_paper`, `cross_dex_paper`, `spot_perp_paper`, `stat_arb_paper`) must skip epoch slicing when recent transition rate is `>= 0.45`, preserving full tick history.
   - Keep `spot_perp_paper` zero-position idle sweeping active (`flat_carry_zero_ok`) even when internal `hlp_reserve_usd > 0`, and never reset Autopilot's global rebalance cooldown on a single-sleeve `scoped_cap_remediation_only` tick.
7. **HIP-3 Cold-Start Half-Life, Boros Cross-Venue EWMA & Stat-Arb Risk Hygiene:**
   - In `hl_hip3_paper.py`, evaluate empirical multi-hour persistence shelves *before* the cold-start `min_samples` fallback and *after* `shrink_short_samples`; keep `default_expected_half_life_hours = 36.0` (never `6.0`, which creates a `<= 2.4h` breakeven deadlock).
   - In `hl_boros_fixed_funding.py` / `hl_boros_paper.py`, never stamp or fall back to `hl_ewma_72h_floating_apr_pct` on non-Hyperliquid solo venues (`LIGHTER`, `BYBIT`, `OKX`, `KUCOIN`); track `source: "external" | "internal"` so cross-venue funding stays uncontaminated.
   - In `hl_stat_arb_paper.py`, enforce strict `AND` stationarity (`adf_tstat <= -2.86` and `reversion_prob >= threshold`), use vol-adaptive MAE stop (`max_loss_spread_vol_mult = 1.8`, cap `350 bps`) wired to both `stat_arb_paper` and `stat_arb_exit_monitor`, keep `cap_trim` hysteresis (`2%` / `$250`), and never scale 168h level-std `std_log_ratio` by `sqrt(24)` as a 24h diff-vol fallback.
8. **Neutral Alpha 5-Gate OOU Governance (`hl_rl_alpha_ensemble.py`, `rl_oou_validator.py`):**
   - Validate any new cross-sectional alpha candidate with `scripts/analytics/validate_rl_alpha_candidate.py` before paper intake: 2-prefix causality (`max_abs_diff == 0`), OOU Sharpe `>= 2.0` @ `5 bps` on `>= 20` non-blacklisted coins (verified on 90d multi-regime data), LOCO min Sharpe `>= 2.0`, `lag +1h/+2h >= 1.5`, ensemble corr `< 0.30`, and max pairwise corr `< 0.65` against each individual champion (blocks pseudo-orthogonal twins).
   - Pass `project_final=False` from `hl_xsec_alpha_paper.py` into `compute_rl_alpha_ensemble_snapshot` so dollar/beta/liquidity-cap projection runs once cleanly; align `scheduler.py` CLI defaults (`$5M/$5M/15bps`) with `default_rl_alpha_ensemble_config()`.
   - Never write forbidden external monorepo names (`BackTesterv2`, `ResearchLAB`) in `src/` or `scripts/analytics/` (including docstrings — enforced by `test_zero_external_monorepo_env_paths_in_src_and_analytics_scripts`).

9. **Yield Stack (`portfolio/yield_stack_mix.py`, `portfolio/pt_loop.py`):**
   - The stack holds per-issuer lots. Never re-optimize it for free: a switch must repay bridge, swap and mint costs, and a breach of an issuer cap trims only the excess (`forced_cap`), not the whole mix.
   - A Pendle PT loop earns leverage only with a verified PT borrow market and enough free liquidity. Otherwise it stays blocked, and a held loop is de-levered to the plain PT. Do not credit cross-chain borrow proxies.
   - Mark a loop from its two parts (PT yield and borrow rate), never from the net loop APR.
   - Allocator weights, the payback gate and AI Arena packets must read the same expected APR (`portfolio/xs_payback.py`, `estimate_sleeve_expected_apr_pct`); diverging estimates block or fake rotations.

## Validation Commands

```bash
# Safe read-only live scans (zero API keys)
make scan-hip3
make scan-boros
make scan-spot-perp

# Targeted unit tests across all carry, Boros, Autopilot & Payback modules
.venv/bin/pytest -q tests/test_hl_spot_perp_arb.py tests/test_hl_cross_dex_paper.py \
  tests/test_pr4_cex_dex_paper.py tests/test_hl_hip3_builder_arb.py tests/test_hl_hip3_paper.py \
  tests/test_hl_boros_fixed_funding.py tests/test_hl_autopilot.py \
  tests/test_payback_cex_dex_and_stat_arb.py tests/test_q4_2026_w2_regimes_stp.py

# Fund policy, Yield Stack lots and the /wiki mirror
.venv/bin/pytest -q tests/invariants/test_primary_policy_golden.py tests/test_yield_stack_held_mix.py \
  tests/test_pendle_pt_loop.py tests/invariants/test_fund_wiki_policy_mirror.py

# 5-gate OOU causality/LOCO/lag/orthogonality check on local xsec cache
.venv/bin/python scripts/analytics/validate_rl_alpha_candidate.py --candidate rl_alpha_ensemble --no-require-orthogonality
```
