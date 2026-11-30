---
name: hl-mm-and-microstructure
description: >-
  Guides HyperCore order-book recording, Avellaneda-Stoikov market-making calibration,
  pure-NumPy T-KAN microprice fitting, Testnet ALO execution, cross-subaccount STP, and
  BTC-deconfounded post-trade attribution. Use when modifying or running hl_mm_avellaneda_stoikov.py,
  hl_lob_tkan.py, hl_microstructure.py, hl_testnet_executor.py, or hl_post_trade_attribution.py.
---

# HyperCore Market Making, T-KAN LOB & Testnet ALO Execution

## Critical Protocol & Safety Invariants

1. **Testnet Hard-Pin:** `TESTNET_API_URL = "https://api.hyperliquid-testnet.xyz"` in `src/hl_quant/hl_testnet_executor.py` and `src/hl_quant/hl_mm_avellaneda_stoikov.py` must never point to Mainnet in automated execution. `DryRunAdapter` is the default unless `--execute-testnet` and `HL_TESTNET_PRIVATE_KEY` / `HL_TESTNET_ACCOUNT_ADDRESS` are explicitly supplied.
2. **HyperCore Mempool Priority:**
   - HyperCore prioritizes explicit canonical L1 `cancel` (`{"a", "o"}`) and **pure `Alo`-only** order batches ahead of incoming `IOC` taker sweeps **only** when `userAbstraction` is `Standard` (`disabled`/`default`/`standard`). `Unified Account` and `Portfolio Margin` forfeit mempool priority and must remain flagged.
   - Never mix `GTC` or `IOC` orders into `place_bulk_alo_orders` (`ValueError` guard).
   - Deduplicate WebSocket/REST partial fills by `(coin, tid)` via `_fill_dedup_key`.
3. **Hyperliquid Tick & Size Rounding:**
   - Prices: `<= 5` significant figures and `<= 6 - sz_decimals` decimal places; round `buy` down (`floor`) and `sell` up (`ceil`) so post-only `Alo` quotes never cross BBO.
   - Sizes: round down to `sz_decimals`; minimum notional `>= $15` on position-increasing orders, while a **single** `reduceOnly` order closing 100% of a position is exempt from the `$10` exchange minimum.
4. **API Rate-Limit Accounting:**
   - Standard HyperCore grants `1 req / 1 USDC` traded (`+10,000` initial buffer).
   - **HIP-3 Growth Mode** applies a `-90%` volume weight (`0.1 req / 1 USDC` = `1 req / 10 USDC`). Always pass `is_growth_mode=True` into `compute_adaptive_action_interval_ms` and `compute_post_trade_attribution` for Growth Mode markets.

## Domain Workflows

### 1. Record Mainnet Microstructure & Measure Book Replenishment
- Entry module: `src/hl_quant/hl_microstructure.py` (`scripts/analytics/run_hl_microstructure_study.py`).
- Always subscribe to `bbo` + `l2Book` + `trades` (never sparse `l2Book` alone for top-of-book fill simulation).
- `simulate_passive_alo_coin` and `estimate_book_replenishment_and_concave_impact` compute queue-aware `ALO` fill rates, `+5s/+30s/+60s` markouts, `replenishment_half_life_sec` after `>= p90` trade shocks, and concave impact exponent `concave_impact_eta` ($\eta \in [0.35, 0.85]$).

### 2. Calibrate Avellaneda–Stoikov & Run Market Maker v3
- Entry module: `src/hl_quant/hl_mm_avellaneda_stoikov.py`.
- **Adverse vs Non-Adverse Split (*Lalor & Swishchuk*):**
  - `calibrate_as_arrival_intensity(..., separate_adverse_fills=True)` separates directional sweeps (`adverse_drift_threshold_bps = 1.5`) from queue touches, populating `kappa_non_adverse_per_bp` and `adverse_fill_share`. Preserve `implied_min_half_spread_bps == round(adverse_term_bps + maker_fee_bps, 2)`.
  - `run_mm_paper_queue_tick(..., strict_adverse_fills=True)` awards `fills_delta = 1` (single swept side) when `scaled_move_bps >= half_sp_bps`; never award two-sided round-trip fills on directional sweeps.
- **Asymmetric Toxicity (*Broker-Trader*):** `OrderFlowToxicityEstimator.signed_vpin` + `compute_informed_flow_surcharge` widen the vulnerable quote via `bid_half_spread_bps` / `ask_half_spread_bps` while keeping the inventory-unloading quote closer to BBO.
- **Pure-NumPy `T-KAN` Microprice (`src/hl_quant/hl_lob_tkan.py`):**
  - Fit `TemporalKANSplineForecaster` strictly on causal lagged features (`build_lagged_matrix`) and gate live `tkan_tilt_bps` through `RollingAlphaDecayMonitor` so decayed `+5s` IC attenuates smoothly to `0.0`.
  - Keep single-tick inference (`predict_one` and `compute_as_quotes`) under **`20 µs` p50** on CPU (no PyTorch/SciPy overhead in the hot loop).

### 3. Rebalance Executor, `STP` & Post-Trade Attribution
- Before `_submit_alo_orders` in `execute_rebalance_cycle` (`hl_testnet_executor.py`), pass `sibling_open_orders_by_subaccount` when running multiple sub-accounts (`SubAccountRegistry`) so `check_subaccount_stp_conflicts` (`hl_portfolio_netting.py`) blocks self-trades.
- Keep `surveillance_meta` populated on every `audit.jsonl` cycle (`algo_id`, `code_version`, `decision_reason`, `risk_snapshot_sha256`, `pre_trade_bbo`, `stp_prevented_coins`).
- In `src/hl_quant/hl_post_trade_attribution.py`, `fetch_post_trade_snapshot` fetches `"BTC"` 1m benchmark candles (`include_btc_benchmark=True`) so `compute_post_trade_attribution` reports both raw `vw_markout_bps` and BTC-beta-adjusted `vw_deconfounded_markout_bps`.

## Validation Commands

```bash
# Latency gate (verify both MM and T-KAN stay < 20 µs p50)
make bench-mm
.venv/bin/pytest -q tests/test_hl_mm_avellaneda_stoikov.py tests/test_hl_microstructure.py \
  tests/test_hl_testnet_executor.py tests/test_hl_post_trade_attribution.py \
  tests/test_q4_2026_w1_mm_impact.py tests/test_q4_2026_w3_boros_tkan_attr.py
```
