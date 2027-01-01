# ADR-005: Version of the ledger `state.json`

- **Status:** Accepted. Every ledger is on version 1 and there are no upgrade steps yet.
- **Date:** 2026-12-30
- **Scope:** `common/state_format.py`, `storage/paper_ledger.py`, `storage/fund_ledger.py`, `alpha/forward_paper/tracker.py`

## Context

A paper book continues from its `state.json`. Only a few files said which format they were in, and nothing checked it.
After a rollback the older code read whatever the newer one had left, and twice the data had to be restored from a copy.

## Decision

`commit_paper_tick` and the fund's tick write an integer `state_format` as the first key of `state.json`.
`read_paper_state` and `read_fund_state` check it and take it off.

| File | What the tick does |
|---|---|
| no field | Reads it as version 1. Nothing is written until the tick commits as usual |
| older version | Applies the upgrade steps `n -> n + 1` in memory. The commit writes the new version |
| newer version | Raises `StateFormatError` before its first write, with or without tick history. The file stays as it is |

- **A version per ledger.** `BOOK_FORMAT` covers the books and `FUND_FORMAT` covers the fund and the virtual
  portfolios. A book that changes its format declares its own `StateFormat`, so a rollback stops that book only.
- **Inside the file.** The state is published last and atomically, so the version cannot part from the content. A
  separate file or an entry in the commit manifest is worse for a rollback: older code refuses a pending tick with a
  file name it does not know and could not finish it.
- **Not in memory.** The field never reaches the numbers, the tick rows, `checkpoint_version` comparisons (a hash of
  the whole file) or the state a tick returns.
- **Visible in the API.** `/api/v1/overview`, `/autopilot`, `/portfolios/{id}`, `/spot-perp` and `/hip3/persistence`
  serve the files almost as they are, so they gain one integer. It is not secret, and an older backend would show it
  after a rollback anyway.
- **Backups do not check it.** A copy of a newer state is a good copy, also when an older build makes it.

A decided tick that a newer build could not finish publishing is installed first and refused after that. Its files are
complete, and leaving half of them in place would tear the book.

## Forward tracker

It wrote `ticks.parquet` and then `state.json`. A process killed in between left rows that the state did not know: the
next run counted their P&L twice and their rebalance as one more cycle of the promotion gate. The scheduled job now
goes through `apps/forward_paper.py`, which publishes both files with `stage_tick` and finishes them with
`recover_tick`. `alpha/` may not import `storage/`, so the tracker gets the stage as an argument.

## Consequences

- Builds from before this change ignore the field. They read version 1 correctly
  (`tests/invariants/test_state_format_rollback.py`), but would also read version 2 without a word. Once a ledger is on
  version 2, do not roll back past this change.
- Readers other than the ledger's own tick (API, metrics, the fund looking at its books) open the file directly and
  neither check nor upgrade it. A new format must keep the fields they use, or they must learn both versions first.
- Files with another writer keep their own rules: `hl_xs_meta_combiner`, `hl_cex_dex_canary_dry`, `hl_nmr_hedge` and `hl_nmr_hedge_v3`,
  the market maker, the low-latency runner and Allora.
- How to roll back and how to raise a version: section 2c of `docs/wiki/Operations-Crons-and-Runbook.md`.
