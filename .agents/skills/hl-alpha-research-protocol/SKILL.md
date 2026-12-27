---
name: hl-alpha-research-protocol
description: >-
  Guides disciplined, broad-spectrum alpha discovery, candidate refinement, and
  execution/carry/overlay research for the Hyperliquid quant fund (live policy: V5 Graduated)
  without data-mining loops or quota exhaustion. Use when searching for new
  uncorrelated alphas, refining overnight candidates, or planning autonomous
  `/goal` research sessions. Excludes routine production PR merges, frontend
  UI edits, or live order execution.
---

# Alpha Research & Anti-Loop Protocol

Run wide, hypothesis-driven research aimed at **real net APR/Sharpe uplift of the live fund** (`config/portfolios/autopilot.yaml`, currently V5 Graduated; `V3`/`V4` survive only as virtual portfolios and in older notes) rather than generating hundreds of correlated 4h-candle variants.

## 1. Session Budgets & Stop-Conditions (Anti-Loop for `/goal`)

- **Hard cap per session:** test at most **3–5 distinct return-source classes** and **10–15 variants per family**. Never run 50–255 repetitive waves on the same dataset.
- **Pivot Rule:** if **2 consecutive families in the same class fail** (`p >= 0.05` after multiple-testing across the session, or net fund uplift `< +1 pp`), **immediately switch class** (Execution → Structural Carry → Microstructure → Regime Overlay → Event-Driven). Do not tweak windows/lags of a dead regression.
- **Early Stop:** once planned classes finish without clearing gates, **stop**, preserve quota, and output a compact decision matrix plus the single highest-leverage engineering step.
- **Refinement priority:** before inventing a brand-new signal from scratch, check [references/overnight-candidates-backlog.md](references/overnight-candidates-backlog.md) for existing high-potential candidates with known fixable bottlenecks.

## 2. Three-Stage Funnel (Lightweight Screening First)

1. **Stage 0 — Fast Screen (<= 2 min/family)**
   - Verify economic mechanism first (who is on the other side and why the edge persists).
   - Compute net PnL with realistic Hyperliquid fees (**maker ALO 1.5 bps** / **taker 4.5–5 bps**, funding included) and check rough correlation against the **live production pool** (`/api/v1/promoted-alphas`).
   - Rejected ideas get **1 trial-journal record and 1 line in the summary table** — no `comparison.html`, no 10k bootstrap, no `bundle.py`, no `forward.json`.
2. **Stage 1 — Horizon-Matched Stress (Stage 0 survivors only)**
   - Match holding horizon to signal half-life: **5m–48h** for microstructure/basis/first-exit, **weekly+** for carry/macro/LST.
   - Test on **both** the liquid top-26 universe and expanded alt universe (never exclude top-26 by default).
   - Run fee stress (`10–20 bps`), entry-time/day shifts, leave-one-coin-out, and **session-wide** multiple-testing adjustment covering *every* tested variant across families.
3. **Stage 2 — Fund Integration & Forward Lock (top 1–3 only)**
   - Measure uplift against the live policy, not V3. `PAP` (`promoted_alpha_pool_paper`) holds 0% of the fund until its live record graduates it, so adding a model to PAP alone moves fund APR by zero.
   - Evaluate all **3 integration modes**, not just "replace 10% of PAP":
     - **(a) Sleeve substitution:** swap a slice of an XS or carry sleeve the fund actually holds.
     - **(b) Margin overlay:** deploy on idle collateral with realistic margin/liquidation headroom.
     - **(c) Leg/engine upgrade:** replace ordinary spot with LST, add cross-sleeve netting, or scale the active sleeves' risk by a regime overlay.
   - Prove a fund-level change as a virtual portfolio (`config/portfolios/<id>.yaml`); the Promotion Gate scores it against the live fund.
   - Freeze `forward.json` only for the top 1–3 locked candidates that pass Stage 1.

### Trial Journal (mandatory)

A Sharpe ratio is evidence only next to the number of variants tried to find it. Record **every** checked variant, the rejected ones first of all, in the same step that computes its daily net returns. Do not leave it for the end of the session: the 2026-12-22 hunt saved daily series only for the top 5 of each track, and 56 of its 96 trials can no longer be measured.

```bash
.venv/bin/python scripts/analytics/trial_ledger.py record --session <id> --return-class C --mechanism "<same wording for every variant>" \
  --variant "<coins, windows, horizon>" --venue-scope forward_paper_external --verdict drop --returns daily.csv
.venv/bin/python scripts/analytics/trial_ledger.py summary
```

- `--returns` takes net-of-cost returns: a `day,ret` CSV/parquet, or the sandbox `--save-series` `.npz`. For a sandbox strategy also pass `--strategy` and `--config-json`. A variant dropped before it had a series is recorded without `--returns` and still counts.
- Another window, coin set, horizon or data period is another trial. An exact rerun adds nothing.
- `--verdict` is the decision at that moment; a record is not updated later. `summary` shows the DSR and FDR of every trial against all sessions together, so read it before a forward lock.
- The journal (`.neira/research-cache/trials.jsonl` in the main checkout) is append-only and shared by all worktrees: never edit, trim or delete it, also not during disk cleanup.

## 3. Six Orthogonal Return-Source Classes

Spread session effort across genuinely different economic engines:

- **Class A — Execution & Cost Alpha:** cross-sleeve netting *before* order rounding, maker ALO execution (`1.5` vs `4.5–10 bps`), small-trade deadbands, reserve-guard hysteresis to avoid churn.
- **Class B — Structural Carry & Capital Efficiency:** hedged LST staking (`WBETH`, `BNSOL`, `kHYPE`/`stHYPE`) as an upgrade to `Spot+Perp`, idle collateral yield in Tier-0/Yield Stack, cross-venue funding/basis, HIP-3 split-margin, Pendle Boros fixed-rate locks.
- **Class C — Short-Horizon Microstructure & Cross-Venue (5m–48h):** perp/spot basis reversion (`12h–48h`), first-exit mean-reversion (`24h`), L2 book recovery, liquidation absorption (`flow_capture`), multi-exchange whale spot/perp volume (`Coinbase + Kraken + Upbit + Bitfinex`).
- **Class D — Portfolio Risk & Regime Overlays:** macro/vol term structure (`Cboe VIX/VIX3M`, `VVIX/VIX` with realistic `0–1d` close lag) and crypto options (`Deribit IV/skew/gamma`, US crypto-equity OI) used as a **risk scaler or drawdown hedge** for the live fund, not only as a tiny standalone alt basket.
- **Class E — Event-Driven Flows:** listings, token unlocks, options expiries, stablecoin/ETF net flows.
- **Class F — Cross-Sectional Alpha (cap <= 20% of session budget):** use realistic gross exposure (not `3–7%` diluted residuals) and keep liquid top-26 instruments in scope.

## 4. Six Methodological Traps to Avoid

1. **Zero-yield idle cash bias:** never benchmark a carry leg holding 70% uninvested cash at `0%` against `~7%` Tier-0 yield — model idle collateral yield or compare leg-for-leg against ordinary spot.
2. **Archive correlation ban:** enforce `|r| < 0.20` strictly against the **live production pool**; treat correlation against discarded historical research archives as diagnostic only so dead experiments never block viable strategies.
3. **Horizon mismatch:** never hold a `24h` basis or breakout-reversion signal for `7 days` without testing `12h–48h` holding periods first.
4. **Diluted exposure:** never judge fund-doubling potential on a `3–7%` average gross basket; normalize to risk-matched exposure or report both unit-risk and fund-level impact.
5. **Artificial data lag:** do not inject an extra `2-day` lag onto feeds published the same evening (e.g., Cboe close at `21:15 UTC` is available `0–1d` later).
6. **Disk hygiene:** store shared market data read-only in `.neira/research-cache/`, never copy `.zip`/`.parquet` bundles into every wave directory, keep each session **<= 500 MB**, and delete intermediate files for rejected hypotheses before finishing.

## 5. Safety & Output Contract

- Research stays strictly isolated from live capital, promoted-alpha registry, secrets, and real order execution (`TESTNET_API_URL` hard-pin unchanged).
- End every research session with a concise matrix: `Class | Hypothesis | Fee/Horizon | Net PnL | Live-Pool r | Fund Δ | Verdict (Keep / Refine / Drop)` plus disk footprint used. Every row of the matrix must have its trial-journal record.
