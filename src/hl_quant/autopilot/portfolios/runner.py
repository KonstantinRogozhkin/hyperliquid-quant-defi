"""Tick every virtual portfolio of the fund on the market snapshot of the live fund's tick.

The live Autopilot tick runs first and fills a market snapshot (daily closes, mids, funding). Each
enabled virtual portfolio then runs the same Autopilot tick in its own state directory with its own
capital and policy, on that snapshot and on one shared reading of the child sleeves. No network calls,
no orders, and nothing is written outside ``<data_root>/hl_portfolios``.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import time
from typing import Any

from hl_quant.autopilot.config import AutopilotConfig, logger
from hl_quant.autopilot.tick import run_autopilot_tick
from hl_quant.autopilot.tick_inputs import _read_tick_sleeves
from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.autopilot.portfolios.spec import PORTFOLIOS_DIR, PortfolioSpec
from hl_quant.log_safety import safe_exc_summary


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
    results: dict[str, Any] = {}
    sleeves: dict[str, dict[str, Any]] | None = None
    for spec in specs:
        if spec.is_primary or not spec.enabled:
            continue
        if sleeves is None:
            # One reading of the child books for every portfolio of this tick.
            sleeves = _read_tick_sleeves(data_root, cfg)
        own_cfg = replace(cfg, starting_capital_usd=spec.capital_usd or cfg.starting_capital_usd)
        started = time.monotonic()
        try:
            res = run_autopilot_tick(
                data_root=data_root,
                state_dir=spec.state_dir(data_root),
                cfg=own_cfg,
                now_ms=now_ms,
                market_snapshot=deepcopy(market),
                sleeve_snapshot=deepcopy(sleeves),
                risk_policy=spec.policy,
            )
        except Exception as exc:  # noqa: BLE001 - a research portfolio must not break the fund job
            logger.warning("portfolio %s tick failed: %s", spec.id, safe_exc_summary(exc))
            results[spec.id] = {"status": "failed", "error": type(exc).__name__}
            continue
        state = res.get("state") or {}
        if str(res.get("status") or "ok") != "duplicate_tick_skipped":
            try:
                # The compare page reads this snapshot instead of rebuilding the curve on every request.
                from hl_quant.hl_portfolio_compare import write_virtual_performance

                write_virtual_performance(data_root, spec)
            except Exception as exc:  # noqa: BLE001 - the API falls back to computing it on request
                logger.warning("portfolio %s performance snapshot failed: %s", spec.id, safe_exc_summary(exc))
        results[spec.id] = {
            "status": str(res.get("status") or "ok"),
            "last_tick_ms": as_int(state.get("last_tick_ms")),
            "net_equity_usd": round(as_float(state.get("net_equity_usd")), 2),
            "seconds": round(time.monotonic() - started, 3),
        }
    if results:
        write_json_atomic(
            data_root / PORTFOLIOS_DIR / "last_run.json",
            {"ts_ms": now_ms, "portfolios": results},
        )
    return results


__all__ = ["run_portfolio_ticks"]
