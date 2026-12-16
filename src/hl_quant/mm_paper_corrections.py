"""One-off restatements of paper-MM history that was booked by an accounting bug, not by the market.

Each correction names the coin, the tick it was booked on and the exact inventory MTM in USD that the
bug produced. :func:`apply_mm_paper_corrections` removes it from ``summary.json`` (the coin's
``cum_inventory_mtm_usd`` / ``net_pnl_usd`` and the sleeve totals) and from ``ticks.parquet`` (the
booking tick's ``tick_pnl_usd`` and ``equity_usd`` of that tick and every later one).

Both files are fixed independently and only while they still hold the phantom, so the function is
idempotent and safe to call on every MM start/tick:

* ``summary.json`` is touched only while the coin's ``cum_inventory_mtm_usd`` still equals the recorded
  amount (to the cent). After the fix it is ~0, and new fills move it away from the amount anyway.
* ``ticks.parquet`` is touched only while the booking row still carries the phantom in
  ``tick_pnl_usd``. If that row is gone the series is left alone rather than guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import pandas as pd

from hl_quant.common.io import dict_or_empty, read_json_safe, write_json_atomic

logger = logging.getLogger(__name__)

_AMOUNT_TOL_USD = 0.01


@dataclass(frozen=True)
class MMPaperCorrection:
    id: str
    coin: str
    tick_ms: int
    inventory_mtm_usd: float
    reason: str


MM_PAPER_CORRECTIONS: tuple[MMPaperCorrection, ...] = (
    # 2026-12-08 01:42 UTC: xyz:SNXX re-denominated 2.0828 -> 16.5 (1:8 reverse split). The paper queue held a
    # ~$29 short and marked it at the price ratio (+692%), booking -$199.6 in one tick. #290 stopped this for
    # future splits; this restates the history. The amount is the coin's whole recorded inventory MTM: the
    # coin never traded after the split, and its pre-split MTM cannot be separated from the stored files.
    MMPaperCorrection(
        id="snxx_reverse_split_2026_12_08",
        coin="xyz:SNXX",
        tick_ms=1796694138163,
        inventory_mtm_usd=-199.6069,
        reason="1:8 reverse split marked as a +692% price move",
    ),
)


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _restate_summary(path: Path, corr: MMPaperCorrection) -> bool:
    doc = read_json_safe(path)
    if not isinstance(doc, dict):
        return False
    summaries = dict_or_empty(doc.get("summaries"))
    row = summaries.get(corr.coin)
    if not isinstance(row, dict):
        return False
    cur_mtm = _num(row.get("cum_inventory_mtm_usd"))
    if cur_mtm is None or abs(cur_mtm - corr.inventory_mtm_usd) > _AMOUNT_TOL_USD:
        return False

    amount = corr.inventory_mtm_usd
    row["cum_inventory_mtm_usd"] = round(cur_mtm - amount, 4)
    coin_net = _num(row.get("net_pnl_usd"))
    if coin_net is not None:
        row["net_pnl_usd"] = round(coin_net - amount, 4)
    summaries[corr.coin] = row
    doc["summaries"] = summaries

    tot_pnl = sum(float(_num(s.get("net_pnl_usd")) or 0.0) for s in summaries.values() if isinstance(s, dict))
    base_cap = _num(doc.get("starting_capital_usd"))
    doc["net_pnl_usd"] = round(tot_pnl, 4)
    if base_cap is not None:
        doc["equity_usd"] = round(base_cap + tot_pnl, 2)
    write_json_atomic(path, doc)
    return True


def _restate_ticks(path: Path, corr: MMPaperCorrection) -> bool:
    if not path.is_file():
        return False
    ticks = pd.read_parquet(path)
    if not {"tick_ms", "equity_usd", "tick_pnl_usd"}.issubset(ticks.columns):
        return False
    tick_ms = pd.to_numeric(ticks["tick_ms"], errors="coerce")
    booking = tick_ms == corr.tick_ms
    if not booking.any():
        return False
    # The phantom is negative: the booking row still holds it while its tick P&L is at least that bad.
    booked_pnl = pd.to_numeric(ticks.loc[booking, "tick_pnl_usd"], errors="coerce")
    if not bool((booked_pnl <= corr.inventory_mtm_usd + _AMOUNT_TOL_USD).all()):
        return False

    amount = corr.inventory_mtm_usd
    ticks.loc[booking, "tick_pnl_usd"] = (booked_pnl - amount).round(4)
    later = tick_ms >= corr.tick_ms
    ticks.loc[later, "equity_usd"] = (pd.to_numeric(ticks.loc[later, "equity_usd"], errors="coerce") - amount).round(2)

    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp.parquet")
    try:
        ticks.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return True


def apply_mm_paper_corrections(
    out_dir: Path,
    corrections: tuple[MMPaperCorrection, ...] = MM_PAPER_CORRECTIONS,
) -> list[str]:
    """Restate known phantom P&L in ``out_dir``'s ``summary.json`` and ``ticks.parquet``.

    Returns ``"<id>:summary"`` / ``"<id>:ticks"`` for every file actually changed (empty when nothing was
    left to fix). A failure is logged and never stops the MM tick that calls this.
    """
    changed: list[str] = []
    for corr in corrections:
        for part, fn, path in (
            ("ticks", _restate_ticks, out_dir / "ticks.parquet"),
            ("summary", _restate_summary, out_dir / "summary.json"),
        ):
            try:
                if fn(path, corr):
                    changed.append(f"{corr.id}:{part}")
            except Exception:
                logger.exception("mm paper correction %s failed on %s", corr.id, path)
    if changed:
        logger.warning("mm paper history restated in %s: %s", out_dir, ", ".join(changed))
    return changed
