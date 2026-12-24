"""Prospective XS time-stop diagnostic. Never feeds prices, targets or ledger PnL."""

from __future__ import annotations

from typing import Any

from hl_quant.alpha.xsec.config import MS_PER_HOUR
from hl_quant.alpha.xsec.features import _compute_one_way_cost_bps
from hl_quant.apps.xsec.fills import ExecutionBatch
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.portfolio.funding import hourly_settlements

HORIZON = 24
ENROLLMENT_DAYS = 30
# A stop found between ticks (:15-:50) is observed by the scheduled :05 ticks, up to 45 minutes off its own hour.
MAX_OBSERVATION_LAG_MS = MS_PER_HOUR * 3 // 4


def _observe(batch: ExecutionBatch, observation: dict[str, Any], history: list[dict[str, Any]]) -> float | None:
    """Stop minus holding the remaining signed quantity. Positive means the early close helped."""
    start = observation["start_ms"]
    hour = batch.ts_ms // MS_PER_HOUR - start // MS_PER_HOUR
    marks = observation["marks"]
    if hour <= len(marks):
        return None
    if hour != len(marks) + 1 or abs(batch.ts_ms - start - hour * MS_PER_HOUR) > MAX_OBSERVATION_LAG_MS:
        observation["censored"] = True
        return None
    ctx = batch.ctxs.get(observation["coin"]) or {}
    price = as_float(ctx.get("mark_px"))
    if price <= 0:
        observation["censored"] = True
        return None
    marks.append(price)
    if hour < HORIZON:
        return None
    rates = hourly_settlements(history, batch.ts_ms)
    first_hour = start // MS_PER_HOUR + 1
    if any(first_hour + i not in rates for i in range(HORIZON)):
        observation["censored"] = True
        return None
    qty = observation["qty"]
    funding = -qty * sum(px * rates[first_hour + i] for i, px in enumerate(marks))
    impact = opt_finite_float(ctx.get("impact_spread_bps"))
    if impact is None or impact < 0:
        impact = batch.cfg.max_impact_spread_bps
    _, _, bps = _compute_one_way_cost_bps(batch.cfg, impact)
    terminal_cost = abs(qty) * price * bps / 10_000
    hold = qty * (price - observation["price"]) + funding - terminal_cost
    return -observation["cost_usd"] - hold


def record_stop_forward(
    batch: ExecutionBatch,
    stopped: dict[str, dict[str, Any]],
    funding: dict[str, list[dict[str, Any]]],
    *,
    guarded: bool,
) -> None:
    """One predeclared entry cohort, isolated by config. No historical backfill or reselection."""
    state = batch.state
    cfg = batch.cfg
    if min(cfg.stale_loser_hours, cfg.stale_loser_stop_bps, cfg.per_coin_stop_loss_bps) <= 0:
        state.pop("stop_forward", None)
        state.pop("stop_forward_pending", None)
        return
    report = state.get("stop_forward")
    if not isinstance(report, dict) or report.get("config_hash") != batch.cfg_hash:
        report = {
            "config_hash": batch.cfg_hash,
            "start_ms": batch.ts_ms,
            "horizon_hours": HORIZON,
            "entry_cutoff_ms": batch.ts_ms + ENROLLMENT_DAYS * 24 * MS_PER_HOUR,
            "age_hours": cfg.stale_loser_hours,
            "loss_bps": cfg.stale_loser_stop_bps,
            "incremental_closes": 0,
            "excluded": 0,
            "completed": 0,
            "censored": 0,
            "helped": 0,
            "hurt": 0,
            "stop_minus_hold_usd": 0.0,
        }
        state["stop_forward"] = report
        state["stop_forward_pending"] = []
    pending = []
    for item in state.get("stop_forward_pending") or []:
        delta = None if guarded else _observe(batch, item, funding.get(item["coin"]) or [])
        if guarded or item.get("censored"):
            report["censored"] += 1
        elif delta is None:
            pending.append(item)
        else:
            report["completed"] += 1
            report["helped"] += int(delta > 0)
            report["hurt"] += int(delta < 0)
            report["stop_minus_hold_usd"] = round(report["stop_minus_hold_usd"] + delta, 6)

    for row in batch.trade_rows:
        coin = str(row.get("coin") or "")
        if coin not in stopped or row.get("action") != "CLOSE" or row.get("exit_reason") != "per_coin_stop_loss":
            continue
        pos = stopped[coin]
        opened = as_int(pos.get("opened_ms"))
        if not report["start_ms"] <= opened < report["entry_cutoff_ms"]:
            continue
        report["incremental_closes"] += 1
        qty = as_float(pos.get("qty"))
        # An hourly book rebalances on every scheduled tick, so excluding those would leave nothing to measure.
        rebalanced = batch.did_rebalance and cfg.rebalance_interval_hours > 1.0
        if guarded or rebalanced or not qty or coin in batch.positions:
            report["excluded"] += 1
            continue
        pending.append(
            {
                "coin": coin,
                "start_ms": batch.ts_ms,
                "qty": qty,
                "price": row["price"],
                "cost_usd": row["cost_usd"],
                "marks": [],
            }
        )
    report["pending"] = len(pending)
    report["as_of_ms"] = batch.ts_ms
    state["stop_forward_pending"] = pending
