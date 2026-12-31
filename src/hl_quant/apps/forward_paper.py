"""The scheduled forward-paper tick: one writer at a time, ticks and state published as one commit.

``alpha`` holds no storage code, so the ledger is opened here. Without it a process killed between the two files
leaves tick rows that the state does not know: the next run counts their P&L twice and their rebalance as an extra
cycle of the promotion gate.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from hl_quant.alpha.forward_paper.tracker import PAPER_DIR_NAME, run_forward_paper_tick
from hl_quant.alpha.forward_paper.venues import MarketSnapshot
from hl_quant.storage.paper_ledger import _FILES, paper_ledger_lock
from hl_quant.storage.tick_commit import stage_tick


def run_forward_paper_ledger_tick(
    data_root: Path,
    *,
    now_utc: datetime,
    fetcher: Callable[[Path, datetime], MarketSnapshot] | None = None,
) -> dict[str, Any]:
    with paper_ledger_lock(data_root / PAPER_DIR_NAME):
        return run_forward_paper_tick(
            data_root, now_utc=now_utc, fetcher=fetcher, stage=partial(stage_tick, files=_FILES)
        )


__all__ = ["run_forward_paper_ledger_tick"]
