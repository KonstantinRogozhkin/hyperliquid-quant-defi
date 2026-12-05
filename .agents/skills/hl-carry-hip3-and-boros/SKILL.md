---
name: hl-carry-hip3-and-boros
description: >-
  Guides delta-neutral funding carry sleeves (Spot+Perp, 5-DEX, CEXxDEX, Stat-Arb),
  HIP-3 cross-builder split-margin arbitrage, Pendle Boros TTM fixed-rate locks, bounded
  [0, 1] logit outcome MM, and Autopilot / Capital & Payback allocation. Use when working
  on hl_spot_perp_arb.py, hl_cross_dex_paper.py, hl_cex_dex_paper.py, hl_stat_arb_paper.py,
  hl_hip3_builder_arb.py, hl_hip3_paper.py, hl_boros_fixed_funding.py, hl_autopilot.py, or hl_payback.py.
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
5. **Autopilot, `CEX × DEX` & Universe Selection:**
   - Keep `crisis_cta` hard-capped at `<= 10.0%` of Autopilot NAV (user-authorized Wave-2 calibration via `HL_AP_MAX_DIRECTIONAL_WEIGHT=0.10`), and apply the `CTA -3.0σ` `enable_cta_squeeze_guard` haircut **after** `cta_max_asset_weight` clamping when `tsmom_zscore <= -3.0` and `funding_apr <= -25%`.
   - Keep `metamodel_paper` isolated in the **Sandbox** (`0%` Autopilot allocation while Sharpe `< 0.50` at measured `5.0 bps` HL cost).
   - In `CEX × DEX` (`hl_cex_dex_paper.py`), enforce `max_single_cex_venue_share <= 0.25` and model passive HyperCore pick-off drag via `maker_subslot_lvr_bps` (`estimate_subslot_maker_lvr_bps` in `execution_stress.py`).
   - In `universe_selection.py`, compute `compute_volume_decay_ratio` strictly on `hour_ms < split_hour_ms` (zero test leakage).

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
```
