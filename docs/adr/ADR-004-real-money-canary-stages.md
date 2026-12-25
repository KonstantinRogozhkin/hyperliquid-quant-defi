# ADR-004: Stages from paper to a small real-money canary

- **Status:** Stage 1 accepted (dry run only). Stages 2 and 3 are proposals and need their own review.
- **Date:** 2026-12-24
- **Scope:** `src/hl_quant/apps/cex_dex_canary/`, `config/strategies/cex_dex_canary.yaml`, job `cex_dex_canary_dry`

## Context

`cex_dex_paper` holds about 20% of the paper fund. Its profit depends on one assumption: both legs are filled as
makers. On the 41 paper trades routed to Bybit until 2026-12-24, base-tier fees leave +$551 when the Bybit leg is a
maker and +$354 when it is a taker; without INIT, +$194 and +$5. Paper trading cannot check that assumption.

## Decision

Real execution is approached in stages, in a package of its own. The Testnet executor stays pinned to Testnet.

1. **Dry run (this ADR).** The canary follows the paper sleeve's Bybit pairs at real size ($250 per venue, up to three
   $150 legs, 2x at most), plans post-only orders, watches public books and prints for two minutes and journals what
   would have happened. A fill needs the market to go through the price, so the measured maker share is a lower bound.
2. **Testnet gate.** One to two weeks of clean Testnet execution after the 2026-12-24 audit fixes.
3. **Real orders.** A separate change that needs the owner's explicit approval, a `SECURITY.md` and threat-model
   update, trade-only keys without withdrawal rights and bound to the server IP, and the same limits. The owner funds
   the accounts, installs the keys and switches it on.

## Why the dry run cannot trade

- `PublicDataTransport` passes only Hyperliquid `/info` queries of three types and Bybit `GET /v5/market/*` of three
  paths, without credential headers. Anything else raises before it reaches the network.
- The package reads no environment variables and imports nothing that signs or places orders. A test pins its imports.
- `mode` accepts only `dry_run`. Ceilings on capital, leg size, pairs, leverage and drawdown are constants in
  `contract.py`; the YAML can only tighten them.

## Emergency stop

A `STOP` file, the global circuit breaker, a 15% drawdown, a venue that lost half of its deposit or an unhedged leg
close the book at once and latch. `--clear-halt "<reason>"` lifts the latch and journals the reason.

A leg that lost its hedge stays on the book and is sold or bought back at the market at once, or on every next tick
while its venue has no usable book. Every other stop of the fund's books (market stress, an unreadable or stale
`circuit_breaker.json`) only stops new pairs. A pair is also refused when a leg would push its venue above
`max_leverage` of what is left of the deposit. Planned orders are written down before the session starts, so an
interrupted tick leaves a trace and its signal is not taken twice.

## Consequences

- The result to look at is `summary` in `hl_cex_dex_canary_dry/state.json`: share of pairs filled as maker on both
  legs, missed opens, and cost against the paper estimate, each with its sample size.
- The dry run knows nothing about queue position, rejected orders, latency to the venue or collateral transfers.
