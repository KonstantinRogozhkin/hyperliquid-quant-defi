# Overnight Candidates Backlog (from `wave2`–`wave256`, Dec 20–21, 2026)

Six concrete ideas surfaced during the 255-wave Codex session (`01a293b5-edce-7700-baf9-c1dd0bca475c`) that showed real economic signal or cost savings but stalled due to fixable modeling bottlenecks. Refine these **before** launching new blind cross-sectional sweeps.

Lightweight archived sources and reports live locally in `~/.codex/visualizations/2026/12/20/01a293b5-edce-7700-baf9-c1dd0bca475c/archived-top-waves/`.

## 1. `wave13` — Hedged LST Staking (`WBETH`, `BNSOL`, `kHYPE`/`stHYPE`)

- **Class:** B (Structural Carry & Capital Efficiency)
- **Observed evidence:** beat ordinary hedged spot in **96/96** rolling 84-day windows (`+0.756 pp` and `+0.784 pp` excess across early eras; `+0.480 pp` over 179d), daily `r = -0.035` vs PAP (weekly `-0.302` to `-0.490`).
- **Why Astra stalled:** kept 70% of test capital idle at `0%` interest and benchmarked the entire sleeve against a `7.07%` Tier-0 reserve; only tested ETH/SOL while `Spot+Perp` held `HYPE, NEAR, PUMP, ZEC`.
- **Refinement plan:**
  1. Model as a **direct leg upgrade** inside `src/hl_quant/hl_spot_perp_arb.py` (LST instead of plain spot, not a standalone cash-dragged sleeve).
  2. Add Yield Stack / Tier-0 yield on free collateral and realistic Hyperliquid/Binance margin split.
  3. Expand universe to **`kHYPE`/`stHYPE`** to match live `HYPE` spot-perp inventory; verify peg-deviation drawdown and redemption/order-book depth.

## 2. `wave136` / `wave243` — Cross-Sleeve Netting Before Rounding + Maker ALO

- **Class:** A (Execution & Cost Alpha)
- **Observed evidence:** on two research baskets at `$250k`, netting signed target positions before rounding cut 179d turnover from **`7.86x` to `4.28x`** and lifted 598d net PnL from **`+5.151%` to `+6.352%`** (`+1.20 pp` pure friction savings with no alpha risk).
- **Why Astra stalled:** evaluated netting only on two small synthetic baskets instead of the real fund sleeves (`PAP` runs `42x–46x`/month turnover and overlaps `Funding`, `Crowding Fade`, `HLP Flow`, and `CEX×DEX`).
- **Refinement plan:**
  1. Measure real cross-sleeve signed position overlap across `Autopilot` / `PAP` / `Funding` / `CEX×DEX` before order generation.
  2. Prototype unified pre-rounding netting + maker ALO (`1.5 bps` vs `4.5–10 bps` taker) in an isolated shadow paper replay.
  3. Keep kill-switch, per-sleeve attribution, and immediate risk exits unblocked.

## 3. `wave62` — Perp/Spot Basis Mean-Reversion (`2d` vs `5d`)

- **Class:** C (Short-Horizon Microstructure & Cross-Venue)
- **Observed evidence:** `+27.69%` over 790d, `+6.46%` over 179d (`+5.60%` at `10 bps`), MaxDD `5.43%`, daily `r = -0.025` vs live pool reconstruction.
- **Why Astra stalled:** held positions for **7 days** even though delaying entry by 2 days flipped PnL to **`-2.88%`** (classic fast-decay signal); rejected due to `r = +0.534` against an *archived non-production* model (`seller_recovery_slow`).
- **Refinement plan:**
  1. Test **`12h`, `24h`, `36h`, and `48h`** holding horizons (matching real decay half-life) with `1.5–5 bps` maker/taker fees.
  2. Enforce correlation gate strictly against the **active production pool** (leave archive similarity as diagnostic).
  3. Include liquid top-26 coins and check weekend vs weekday symmetry (to verify whether it is a generic short-horizon basis reversal).

## 4. `wave19` — Cboe `VIX/VIX3M` & `VVIX/VIX` Regime Risk Overlay

- **Class:** D (Portfolio Risk & Regime Overlays)
- **Observed evidence:** `VIX/VIX3M` returned **`+6.84%`** over 179d (`r = +0.064` vs PAP34) and earned **`+5.64 bps/day` on average during PAP's 55 losing days**; `VVIX/VIX` stayed positive on all 7 rebalance weekdays even at `10 bps/side`.
- **Why Astra stalled:** injected an artificial **2-day data lag** on Cboe closes and evaluated the signal only as a standalone alt-coin long/short basket.
- **Refinement plan:**
  1. Switch to realistic **`0–1d` lag** after Cboe close (`21:15 UTC`).
  2. Evaluate as a **regime risk scaler / leverage throttle** on `PAP` and `V3` (e.g., trim gross exposure or tilt defensive when `VIX/VIX3M` or `VVIX/VIX` spikes) rather than forcing altcoin directional legs.
  3. Verify drawdown reduction, worst-day improvement, and Sharpe uplift at matched volatility.

## 5. `wave244` + `wave251` — Equity-Option OI + `24h` First-Exit Basis Reversion

- **Class:** D / C (Options-Conditioned Microstructure)
- **Observed evidence:**
  - `wave244` (ThetaData/UW equity-option OI sequence): `+9.80%` over 598d (`+14.05%` at `40%` gross, MaxDD `-2.36%`), `r = +0.023 / -0.056` vs pool, positive across **7/7** entry weekdays, and positive under leave-one-coin-out (all 60) and leave-one-stock-out (all 5).
  - `wave251` (24h first-exit basis reversion): **`+15.34%`** raw / **`+11.39%`** post-clean over 598d (`+2.43%` vs `+0.44%` for `V3` over the 24 shared live days, `r = -0.25`).
- **Why Astra stalled:** excluded top-26 liquid coins, capped effective gross at `10–24%`, and held `wave251`'s **24-hour** first-exit event for **7 days**.
- **Refinement plan:**
  1. Re-run `wave251` at **`24h–48h` horizons including top-26 coins**, with clean fee stress (`1.5 / 5 / 10 bps`).
  2. Re-run `wave244` at realistic `40–60%` target gross and test adding **native crypto options** (`Deribit IV/skew/gamma`) alongside US crypto-equity OI.
  3. Check live-pool novelty strictly against `/api/v1/promoted-alphas` and verify whether the combined overlay improves `V3` worst-week outcomes.

## 6. `wave58` — Multi-Exchange Whale Spot/Perp Volume Spike

- **Class:** C (Cross-Venue Spot Flow)
- **Observed evidence:** single-venue Bitfinex spot volume spike on **10 top liquid coins** delivered **`+31.27%`** over 790d (`+26.31%` at `10 bps`, `+16.93%` at `20 bps`), `r = -0.117` vs pool, positive under leave-one-coin-out for all 10 coins and 6/7 entry days.
- **Why Astra stalled:** relied on a **single exchange (Bitfinex)**, leaving it exposed to exchange-specific regime shifts (lost `-19.10%` in 2021 on Binance execution).
- **Refinement plan:**
  1. Replace single-venue Bitfinex volume with a **multi-exchange composite** (`Coinbase + Kraken + Upbit + Bitfinex` spot volume normalized vs perp volume).
  2. Evaluate `24h–72h` horizons with realistic HL execution filters and 2021–2026 regime split.
  3. Verify concentration risk across coins and exchanges before any Stage 2 paper forward lock.
