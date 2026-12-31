"""Paper-book stops checked against live prices between the hourly ticks.

The cross-sectional paper books evaluate their per-coin stops (hard stop, stale-loser stop,
vol-scaled soft trim) only inside their own hourly tick, so a coin that breaks through its stop at
:20 waited until the next tick. The worker's live stop watch reads the read-only market-data
daemon's snapshot every few seconds and runs the books' own stop rule
(:func:`hl_quant.apps.xsec.stops.evaluate_stops`) on a copy of each book's state at live prices.
On a breach it starts that book's own ``--exit-only`` tick, which re-prices from the exchange and
executes stops and soft trims only: no new entries, no rebalance, no signal change. The stop logic
stays in one place and nothing is written by the watch itself.

Guards keep the regular cadence intact: the watch never starts a book within the books' 10-minute
idempotency guard of its last tick, nor within :data:`SLOT_MARGIN_MS` of its next scheduled tick
(an exit-only tick there would make the scheduled tick skip), and at most once per
:data:`TRIGGER_COOLDOWN_MS` per book (sooner if that tick failed). Paper books only; nothing here reaches testnet or real orders.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable

from hl_quant.common.num import as_float
from hl_quant.common.state_io import read_state
from hl_quant.domain.strategy_registry import STRATEGY_REGISTRY
from hl_quant.hl_live_marks import LiveMarks

# Any tick of the promoted pool evaluates all its models, so its stops run on its scheduled ticks only.
_STOPS_ON_SCHEDULED_TICKS = frozenset({"promoted_alpha_pool_paper"})
# Job name -> state directory under the paper data root: the registry's xsec-engine paper books
# (their job is named after the strategy id), minus the books above.
LIVE_STOP_BOOKS: dict[str, str] = {
    spec.id: spec.artifact_dir
    for spec in STRATEGY_REGISTRY
    if spec.engine == "xsec" and spec.artifact_dir and spec.id not in _STOPS_ON_SCHEDULED_TICKS
}
POLL_SECONDS = 15.0
# Leave the next scheduled tick alone: it must land outside the 10-minute guard of an exit-only tick.
SLOT_MARGIN_MS = 15 * 60_000
TRIGGER_COOLDOWN_MS = 15 * 60_000


def live_stop_watch_enabled() -> bool:
    return os.environ.get("HL_LIVE_STOP_WATCH", "").strip().lower() in {"1", "true", "yes", "on"}


def book_config(job_name: str) -> Any:
    """The config the meta-combiner gives the book."""
    from hl_quant.hl_xs_meta_combiner import XS_SLEEVE_SPECS, _build_sleeve_configs

    return _build_sleeve_configs(None, specs=tuple(s for s in XS_SLEEVE_SPECS if s[0] == job_name))[job_name]


@dataclass(frozen=True)
class LiveStopBreach:
    stopped: dict[str, float]
    soft_trimmed: dict[str, dict[str, float]]

    def summary(self) -> str:
        parts = [f"{c} {bps:.0f}bps" for c, bps in sorted(self.stopped.items())]
        parts += [f"{c} trim {d.get('ret_bps', 0.0):.0f}bps" for c, d in sorted(self.soft_trimmed.items())]
        return ", ".join(parts)


class LivePriceMissing(RuntimeError):
    """There is no live price to check the stops of an open book against."""


def check_live_stops(state: dict[str, Any], marks: LiveMarks, cfg: Any, *, now_ms: int) -> LiveStopBreach | None:
    """Run the book's stop rule on a copy of ``state`` at live prices; ``None`` when nothing breaches.

    Coins without a live price are skipped (the rule sees no context for them), as is everything
    when BTC (the residual's reference) has no live price.
    """
    from hl_quant.apps.xsec.stops import evaluate_stops
    from hl_quant.apps.xsec.valuation import Valuation

    positions_raw = state.get("positions")
    if not isinstance(positions_raw, dict) or not positions_raw:
        return None
    btc_px, btc_live = marks.price("BTC")
    if not btc_live or btc_px is None:
        return None
    work = copy.deepcopy(state)
    positions = {str(c): p for c, p in work["positions"].items() if isinstance(p, dict)}
    ctxs: dict[str, dict[str, Any]] = {}
    for coin in positions:
        px, live = marks.price(coin)
        if live and px is not None:
            ctxs[coin] = {"mark_px": px}
    if not ctxs:
        return None
    equity = as_float(work.get("equity_usd"), 0.0)
    valuation = Valuation(
        positions=positions,
        prev_equity=equity,
        prev_swept=0.0,
        prev_last_idle_ms=0,
        eff_idle_apr_pct=0.0,
        tick_idle_yield_usd=0.0,
        btc_px_now=float(btc_px),
        tick_price_pnl=0.0,
        tick_funding_pnl=0.0,
        tick_costs=0.0,
        trade_rows=[],
        closed_returns_bps=[],
        nav_guard_triggered=False,
        fresh_betas={},
        mid_equity=max(1.0, equity),
        dd_cur=0.0,
    )
    decisions = evaluate_stops(
        ts_ms=int(now_ms),
        state=work,
        ctxs=ctxs,
        cfg=cfg,
        candles={},
        config_epoch_changed=False,
        valuation=valuation,
    )
    if not decisions.stopped_coins and not decisions.soft_trimmed_coins:
        return None
    return LiveStopBreach(stopped=dict(decisions.stopped_coins), soft_trimmed=dict(decisions.soft_trimmed_coins))


def trigger_block_reason(
    *,
    state: dict[str, Any],
    now_ms: int,
    next_slot_ms: int | None,
    last_trigger_ms: int | None,
    min_tick_interval_ms: int,
) -> str | None:
    """Why a breach must not start an exit-only tick now (``None`` = go)."""
    last_tick_ms = int(as_float(state.get("last_tick_ms"), 0.0))
    if last_tick_ms > 0 and now_ms - last_tick_ms < max(0, int(min_tick_interval_ms)):
        return "tick_guard"
    if next_slot_ms is not None and next_slot_ms - now_ms <= SLOT_MARGIN_MS:
        return "next_slot_soon"
    if last_trigger_ms is not None and now_ms - last_trigger_ms < TRIGGER_COOLDOWN_MS:
        return "cooldown"
    if bool(state.get("disabled")):
        return "disabled"
    return None


def scan_books(
    paper_dir: Path,
    marks: LiveMarks,
    *,
    now_ms: int,
    job_names: list[str],
    next_slot_ms: Callable[[str], int | None],
    last_trigger_ms: dict[str, int],
    is_running: Callable[[str], bool],
) -> list[tuple[str, LiveStopBreach]]:
    """Books to start an exit-only tick for now, with the breach that justifies each.

    Raises ``LivePriceMissing`` for a book with positions while there are no live prices: its stops are not checked, and
    an empty answer would say that they are fine.
    """
    out: list[tuple[str, LiveStopBreach]] = []
    for name in job_names:
        subdir = LIVE_STOP_BOOKS.get(name)
        if subdir is None or is_running(name):
            continue
        state = read_state(Path(paper_dir) / subdir / "state.json")  # raises on a broken file: it may hold positions
        if state is None:
            continue
        if state.get("positions") and not marks.price("BTC")[1]:  # the daemon is down, or without the reference coin
            raise LivePriceMissing(name)
        try:
            cfg = book_config(name)
        except (KeyError, ValueError):  # no config factory yet, or a bad parameter, which fails the hourly tick aloud
            continue
        if trigger_block_reason(
            state=state,
            now_ms=now_ms,
            next_slot_ms=next_slot_ms(name),
            last_trigger_ms=last_trigger_ms.get(name),
            min_tick_interval_ms=int(getattr(cfg, "min_tick_interval_ms", 600_000)),
        ):
            continue
        breach = check_live_stops(state, marks, cfg, now_ms=now_ms)
        if breach is not None:
            out.append((name, breach))
    return out


__all__ = [
    "LIVE_STOP_BOOKS",
    "POLL_SECONDS",
    "SLOT_MARGIN_MS",
    "TRIGGER_COOLDOWN_MS",
    "LivePriceMissing",
    "LiveStopBreach",
    "book_config",
    "check_live_stops",
    "live_stop_watch_enabled",
    "scan_books",
    "trigger_block_reason",
]
