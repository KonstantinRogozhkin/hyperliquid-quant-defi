"""Tick every virtual portfolio of the fund on the market snapshot of the live fund's tick.

The live Autopilot tick runs first and fills a market snapshot (daily closes, mids, funding). The child books'
files are then frozen once (``freeze_inputs``: a copy of the inventory every tick reads, checked against
concurrent writers), and each enabled virtual portfolio runs the same Autopilot tick in its own state directory
with its own capital and policy, on that copy and on one shared reading of the child sleeves. So every portfolio
of a run, the forward-trial arms included, sees the same inputs and their tracks can be compared day by day.

After the ticks the worker stores each portfolio's leaderboard row (``performance.json``) and its child-cost
stress (``cost_stress.json``), and rebuilds the forward-trial summary (:mod:`.cohort`). No network calls, no
orders, and nothing is written outside ``<data_root>/hl_portfolios``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any

from hl_quant.autopilot.config import AutopilotConfig, logger
from hl_quant.autopilot.portfolios.cohort import child_costs, cohort_arms, record_cost_stress, write_trial_summary
from hl_quant.autopilot.portfolios.spec import PORTFOLIOS_DIR, PortfolioSpec
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.autopilot.tick_inputs import _read_tick_sleeves
from hl_quant.autopilot.trial_inputs import freeze_inputs
from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.common.portfolio_store import portfolio_store
from hl_quant.hl_portfolio_netting import frozen_exposure_cache
from hl_quant.log_safety import safe_exc_summary

# A child book written while its files are copied spoils the snapshot; the copy is retried this many times.
FREEZE_ATTEMPTS = 3


@contextmanager
def frozen_inputs(data_root: Path, market: dict[str, Any]) -> Iterator[Path]:
    """A read-only copy of the files the tick reads, under ``hl_portfolios`` (same filesystem, dot-named)."""
    base = Path(data_root) / PORTFOLIOS_DIR
    base.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, FREEZE_ATTEMPTS + 1):
        with TemporaryDirectory(dir=base, prefix=".frozen-") as tmp:
            frozen = Path(tmp)
            try:
                freeze_inputs(Path(data_root), frozen, market)
            except RuntimeError:
                if attempt == FREEZE_ATTEMPTS:
                    raise
                continue
            with frozen_exposure_cache(frozen):
                yield frozen
            return


def run_portfolio_ticks(
    data_root: Path,
    cfg: AutopilotConfig,
    market: dict[str, Any],
    specs: list[PortfolioSpec],
    *,
    now_ms: int,
) -> dict[str, Any]:
    """Tick each enabled virtual portfolio. One failing portfolio never stops the others."""
    if not market or not market.get("closes"):
        raise ValueError("Portfolio ticks need the market snapshot of the fund tick")
    todo = [spec for spec in specs if not spec.is_primary and spec.enabled]
    if not todo:
        return {}
    results: dict[str, Any] = {}
    with frozen_inputs(data_root, deepcopy(market)) as frozen:
        # One reading of the child books for every portfolio of this run.
        sleeves = _read_tick_sleeves(frozen, cfg)
        costs = child_costs(frozen)
        for spec in todo:
            results[spec.id] = _tick_one(data_root, frozen, cfg, market, sleeves, costs, spec, now_ms)
    write_json_atomic(
        data_root / PORTFOLIOS_DIR / "last_run.json",
        {"ts_ms": now_ms, "portfolios": results},
    )
    if cohort_arms(todo):
        try:
            write_trial_summary(data_root, todo)
        except Exception as exc:  # noqa: BLE001 - the summary is rebuilt from the ledgers on the next run
            logger.warning("forward trial summary failed: %s", safe_exc_summary(exc))
    return results


def _tick_one(
    data_root: Path,
    frozen: Path,
    cfg: AutopilotConfig,
    market: dict[str, Any],
    sleeves: dict[str, dict[str, Any]],
    costs: dict[str, float],
    spec: PortfolioSpec,
    now_ms: int,
) -> dict[str, Any]:
    store = portfolio_store(data_root, spec.id)
    own_cfg = replace(cfg, starting_capital_usd=spec.capital_usd or cfg.starting_capital_usd)
    started = time.monotonic()
    try:
        res = run_autopilot_tick(
            data_root=frozen,
            state_dir=store.root,
            cfg=own_cfg,
            now_ms=now_ms,
            market_snapshot=deepcopy(market),
            sleeve_snapshot=deepcopy(sleeves),
            risk_policy=spec.policy,
        )
    except Exception as exc:  # noqa: BLE001 - a research portfolio must not break the fund job
        logger.warning("portfolio %s tick failed: %s", spec.id, safe_exc_summary(exc))
        return {"status": "failed", "error": type(exc).__name__}
    state = res.get("state") or {}
    if str(res.get("status") or "ok") != "duplicate_tick_skipped":
        try:
            record_cost_stress(store, costs)
        except Exception as exc:  # noqa: BLE001 - an unpriced interval only weakens the cost stress
            logger.warning("portfolio %s cost stress failed: %s", spec.id, safe_exc_summary(exc))
        try:
            # The compare page reads this snapshot instead of rebuilding the curve on every request.
            from hl_quant.hl_portfolio_compare import write_virtual_performance

            write_virtual_performance(data_root, spec)
        except Exception as exc:  # noqa: BLE001 - the API falls back to computing it on request
            logger.warning("portfolio %s performance snapshot failed: %s", spec.id, safe_exc_summary(exc))
    return {
        "status": str(res.get("status") or "ok"),
        "last_tick_ms": as_int(state.get("last_tick_ms")),
        "net_equity_usd": round(as_float(state.get("net_equity_usd")), 2),
        "seconds": round(time.monotonic() - started, 3),
    }


__all__ = ["FREEZE_ATTEMPTS", "frozen_inputs", "run_portfolio_ticks"]
