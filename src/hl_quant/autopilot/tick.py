"""Orchestrate one serialized portfolio tick and publish its journal and checkpoint."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from hl_quant.autopilot.allocation_limits import AllocationSnapshot, _assess_breaches, _constrain_weights
from hl_quant.autopilot.allocation_targets import _model_targets
from hl_quant.autopilot.config import (
    HL_INFO_URL,
    AutopilotConfig,
    logger,
)
from hl_quant.autopilot.cta_settlement import _settle_cta
from hl_quant.autopilot.cta_tick import _cta_cost_bps, _mark_cta
from hl_quant.autopilot.fee_accounting import _reconcile_costs, _settle_fees
from hl_quant.autopilot.fund_checkpoint import _append_tick_row, _record_netting, _record_portfolio
from hl_quant.autopilot.fund_telemetry import AccountClose, _closing_exposure, _describe_constraints, _describe_sleeves
from hl_quant.autopilot.fund_valuation import _mark_portfolio, _measure_holdings
from hl_quant.autopilot.overlay_settlement import _settle_overlay
from hl_quant.autopilot.rebalance_booking import _book_rebalance, _book_residuals
from hl_quant.autopilot.rebalance_costs import RebalanceCosts, _price_rotation
from hl_quant.autopilot.rebalance_decision import RebalanceProposal, _decide_rebalance
from hl_quant.autopilot.rebalance_plan import _STEP_CLAMP_EXEMPT_SLEEVES as _STEP_CLAMP_EXEMPT_SLEEVES
from hl_quant.autopilot.rebalance_plan import _plan_transfers, _rebalance_bands
from hl_quant.autopilot.rebalance_plan import _rebalance_step_limit_reason as _rebalance_step_limit_reason
from hl_quant.autopilot.reserve_guard import ReserveGuard, reserve_guard
from hl_quant.autopilot.risk_budget import (
    RESERVE,
    PaperRiskPolicy,
    opening_budget,
    read_watch,
)
from hl_quant.autopilot.state import (
    _heal_legacy_single_period_perf_fee,
    _load_or_init_autopilot_state,
)
from hl_quant.autopilot.tick_inputs import TickContext, _backfill_tick_history, _load_tick_market, _read_tick_sleeves
from hl_quant.common.io import dict_or_empty, write_json_atomic
from hl_quant.common.num import as_float, as_int
from hl_quant.common.state_io import read_state
from hl_quant.domain.strategy_registry import allocator_tick_dirs
from hl_quant.portfolio.issuer_peg import IssuerPegs, held_issuers, with_issuer_pegs
from hl_quant.portfolio.open_leg_pnl import book_open_leg_pnl
from hl_quant.portfolio.pt_series import stack_sale, unbooked_loss, with_confirmed_pt_marks, with_pt_series
from hl_quant.portfolio.yield_stack_feed import carry_unquoted_held_lots, with_held_lots
from hl_quant.portfolio.yield_stack_mix import YieldStackSwitchPolicy, stack_leg_cost_bps
from hl_quant.storage.fund_ledger import FUND_FORMAT, fund_tick
from hl_quant.common.portfolio_store import portfolio_store


# Hours between two ticks of a book; every book not listed ticks at least hourly.
_BOOK_TICK_HOURS = {"metamodel_paper": 4}


def run_autopilot_tick(
    client: httpx.Client | None = None,
    *,
    data_root: Path,
    state_dir: Path | None = None,
    cfg: AutopilotConfig = AutopilotConfig(),
    now_ms: int | None = None,
    daily_closes: dict[str, list[float]] | None = None,
    info_url: str = HL_INFO_URL,
    btc_dvol: float | None = None,
    enable_dynamic_idle_floor_release: bool | None = None,
    enable_cusum_alpha_brake: bool | None = None,
    risk_policy: PaperRiskPolicy | None = None,
    market_snapshot: dict[str, Any] | None = None,
    sleeve_snapshot: dict[str, dict[str, Any]] | None = None,
    durable: bool = True,
) -> dict[str, Any]:
    """Run one idempotent Neutral-Autopilot multi-strategy portfolio tick with deadband rebalancing.

    ``durable=False`` skips fsync and commit digests; only for scratch ledgers discarded on failure.
    """
    directory = state_dir or (portfolio_store(data_root).root)
    with fund_tick(directory, durable=durable) as stage:
        return _run_autopilot_tick_locked(
            client,
            data_root=data_root,
            directory=directory,
            out_dir=stage,
            cfg=cfg,
            now_ms=now_ms,
            daily_closes=daily_closes,
            info_url=info_url,
            btc_dvol=btc_dvol,
            enable_dynamic_idle_floor_release=enable_dynamic_idle_floor_release,
            enable_cusum_alpha_brake=enable_cusum_alpha_brake,
            risk_policy=risk_policy,
            market_snapshot=market_snapshot,
            sleeve_snapshot=sleeve_snapshot,
        )


def _paid_to_ms(state: dict[str, Any]) -> dict[str, int]:
    """Books whose margin has earned the fund nothing since this time: frozen ones, and those back on a refused tick."""
    telemetry = dict_or_empty(state.get("risk_telemetry"))
    marks = {**dict_or_empty(telemetry.get("unpaid_books")), **dict_or_empty(telemetry.get("frozen_books"))}
    return {name: ms for name, mark in marks.items() if (ms := as_int(dict_or_empty(mark).get("paid_to_ms"))) > 0}


def _accrued_to_ms(state: dict[str, Any]) -> int:
    """The last tick, less the hours the NAV guard refused: the next tick accrues those for every book."""
    return as_int(state.get("last_tick_ms")) - int(max(0.0, as_float(state.get("nav_guard_deferred_hours"))) * 3_600_000)


def _unfrozen_hours(state: dict[str, Any], sleeves: dict[str, dict[str, Any]], max_hours: float) -> dict[str, float]:
    """Books that are back, with the hours for which the fund's yield on their margin was not paid.

    The book's own P&L of that time is in its equity. A book that started again held no margin then.
    """
    last_ms = as_int(state.get("last_tick_ms"))
    return {
        name: min(max_hours, max(0.0, (_accrued_to_ms(state) - paid_ms) / 3_600_000))
        for name, paid_ms in _paid_to_ms(state).items()
        if name in sleeves and as_int(sleeves[name].get("ledger_start_ms")) <= last_ms
    }


def _frozen_books(
    state: dict[str, Any], sleeves: dict[str, dict[str, Any]], data_root: Path, now_ms: int
) -> dict[str, dict[str, Any]]:
    """Held books without a usable checkpoint: why, and since which tick.

    Read as empty, such a book would be sold outside the cooldown and the payback gate with the interval's P&L lost;
    a tick that waited for it would hold up the stops of the whole fund. So the fund keeps the book at its last
    accepted equity, trades none of it and goes on. Its next good checkpoint brings the P&L of the time in between.
    A strategy that left the registry has no book to wait for: its money goes back to the reserve.
    """
    held = dict_or_empty(state.get("sleeve_allocations_usd"))
    before, paid_to = dict_or_empty(dict_or_empty(state.get("risk_telemetry")).get("frozen_books")), _paid_to_ms(state)
    deployed = dict_or_empty(state.get("last_sleeve_deployed_fracs"))
    frozen: dict[str, dict[str, Any]] = {}
    for name, folder in allocator_tick_dirs().items():
        if as_float(held.get(name)) <= 1.0 or name in sleeves:
            continue
        try:
            reason = "missing" if read_state(data_root / folder / "state.json") is None else "no_equity"
        except (OSError, ValueError):
            reason = "unreadable"
        since = as_int(dict_or_empty(before.get(name)).get("since_ms"), now_ms)
        used = min(1.0, max(0.0, as_float(deployed.get(name))))
        frozen[name] = {
            "reason": reason,
            "since_ms": since,
            "hours": round((now_ms - since) / 3_600_000, 1),
            "paid_to_ms": paid_to.get(name, _accrued_to_ms(state)),
            # Its margin, and its idle cash in Tier-0 that pays no management fee.
            "deployed_frac": used,
            "swept_share": round(max(0.0, 1.0 - used - 0.02), 6),
        }
        logger.warning("fund book %s is frozen: checkpoint %s, since %d", name, reason, since)
    return frozen


def _record_book_health(
    state: dict[str, Any], ctx: TickContext, frozen: dict[str, dict[str, Any]], paid_to: dict[str, int], *, refused: bool
) -> None:
    """What the fund knows about the files of its books, for the Doctor, the alerts and its own next tick.

    ``refused``: the NAV guard threw the marks of this tick away, and with them the pay for the hours a book was frozen.
    """
    unpaid = {name: {"paid_to_ms": paid_to[name]} for name in ctx.unfrozen_hours if refused and name in paid_to}
    found = {"stale_books": _stale_books(state, ctx.sleeves, ctx.ts_ms), "frozen_books": frozen, "unpaid_books": unpaid}
    state["risk_telemetry"] |= {key: books for key, books in found.items() if books}


def _stale_books(state: dict[str, Any], sleeves: dict[str, dict[str, Any]], now_ms: int) -> dict[str, dict[str, Any]]:
    """Held books that missed three ticks of their own, for the Doctor and the alerts. No weight depends on it.

    ``ledger_tick_ms`` is the book's full tick: the carry risk monitor rewrites the file without one.
    """
    stale = {}
    for name, usd in dict_or_empty(state.get("sleeve_allocations_usd")).items():
        ticked = as_int((sleeves.get(name) or {}).get("ledger_tick_ms"))
        age_h = (now_ms - ticked) / 3_600_000
        if as_float(usd) > 1.0 and ticked > 0 and age_h > 3 * _BOOK_TICK_HOURS.get(name, 1):
            stale[name] = {"last_tick_ms": ticked, "age_hours": round(age_h, 1)}
    return stale


def _run_autopilot_tick_locked(
    client: httpx.Client | None,
    *,
    data_root: Path,
    directory: Path,
    out_dir: Path,
    cfg: AutopilotConfig,
    now_ms: int | None,
    daily_closes: dict[str, list[float]] | None,
    info_url: str,
    btc_dvol: float | None,
    enable_dynamic_idle_floor_release: bool | None,
    enable_cusum_alpha_brake: bool | None,
    risk_policy: PaperRiskPolicy | None,
    market_snapshot: dict[str, Any] | None,
    sleeve_snapshot: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    obs_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    state_path = out_dir / "state.json"
    ticks_path = out_dir / "ticks.parquet"
    rebal_path = out_dir / "rebalances.parquet"

    if risk_policy:
        cfg = risk_policy.configure(cfg)
    epoch_config = {**cfg.to_dict(), "paper_risk": risk_policy.epoch_fields()} if risk_policy else cfg.to_dict()
    state = _load_or_init_autopilot_state(directory / "state.json", cfg, offline=daily_closes is not None)
    _heal_legacy_single_period_perf_fee(state, ticks_path=ticks_path, state_path=state_path, cfg=cfg)
    _backfill_tick_history(state, cfg, data_root, ticks_path, rebal_path)
    last_ms = as_int(state.get("last_tick_ms"), 0)
    previous_budget = (state.get("risk_telemetry") or {}).get("loss_budget") or {}
    watch = read_watch(directory, last_ms, ts_ms) if risk_policy else {}
    if watch:
        previous_budget = watch["budget"]
    elif risk_policy and not previous_budget and last_ms:
        previous_budget = opening_budget(out_dir, ts_ms, as_float(state.get("net_equity_usd")), risk_policy)
    urgent = bool(watch.get("urgent"))
    last_clamped_ms = as_int(state.get("last_clamped_ms"), 0)
    if last_ms > 0 and (
        ts_ms <= last_ms
        or (not urgent and cfg.min_tick_spacing_min > 0 and (ts_ms - last_ms) < cfg.min_tick_spacing_min * 60_000)
    ):
        return {"state": state, "status": "duplicate_tick_skipped"}
    if (
        bool(state.get("nav_guard_pending_ms"))
        and last_clamped_ms > 0
        and (ts_ms // 3_600_000) <= (last_clamped_ms // 3_600_000)
    ):
        return {"state": state, "status": "duplicate_tick_skipped"}
    sleeves = _read_tick_sleeves(data_root, cfg) if sleeve_snapshot is None else sleeve_snapshot
    # The trial's control arm has no policy, only the shared snapshot.
    guarded = risk_policy is not None or sleeve_snapshot is not None
    frozen_books, paid_to = _frozen_books(state, sleeves, data_root, ts_ms) if guarded else {}, _paid_to_ms(state)
    reserve_info = sleeves.get(RESERVE)
    if cfg.hold_yield_stack_mix and isinstance(reserve_info, dict):
        quoted = with_confirmed_pt_marks(state, reserve_info, now_ms=ts_ms)
        quoted = carry_unquoted_held_lots(state, quoted, now_ms=ts_ms)
        quoted = with_pt_series(quoted, now_ms=ts_ms)
        quoted = with_issuer_pegs(state, quoted, now_ms=ts_ms)
        quoted = with_held_lots(state, quoted, now_ms=ts_ms)
        if quoted is not reserve_info:  # a snapshot shared by several portfolios stays as it was
            sleeves = {**sleeves, RESERVE: quoted}
    guard = None
    if risk_policy:
        guard = ReserveGuard.from_snapshot(market_snapshot, ts_ms) or reserve_guard(data_root, ts_ms)
    publish_guard = guard is not None and market_snapshot is not None and not market_snapshot
    if guard and guard.blocked:
        sleeves.setdefault("tier0_lending_reserve", {}).update(
            reserve_blocked=True,
            reserve_guard_reason=guard.reason,
        )
    watch_marks = watch.get("price_checkpoints") or {}
    pegs = (sleeves.get(RESERVE) or {}).get("yield_stack_pegs") or IssuerPegs()
    stop_due = bool(pegs.due_stops(held_issuers(state)))
    hl_down = stop_due and not market_snapshot and watch.get("has_mids") is False
    offline_closes = daily_closes is not None
    market = _load_tick_market(
        client,
        cfg=cfg,
        data_root=data_root,
        info_url=info_url,
        daily_closes=daily_closes,
        market_snapshot=market_snapshot,
        obs_utc=obs_utc,
        ts_ms=ts_ms,
        state=state,
        risk_policy=risk_policy,
        watch_marks=watch_marks,
        sleeves=sleeves,
        btc_dvol=btc_dvol,
        stop_due=stop_due,
        hl_down=hl_down,
    )
    if publish_guard and guard and market_snapshot:
        # The fund's other portfolios tick on this snapshot later and must see the reserve as it was now.
        market_snapshot["reserve_guard"] = {**guard.public(), "as_of_ms": ts_ms}
    prev_ms = as_int(state.get("last_tick_ms"), 0)
    prior_deferred_hours = max(0.0, as_float(state.get("nav_guard_deferred_hours")))
    dt_hours = max(0.0, min(cfg.max_accrual_hours, (ts_ms - prev_ms) / 3_600_000.0)) if prev_ms > 0 else 0.0
    # Time-based accruals (HLP reserve yield, CTA perp carry, mgmt fee) skipped by a NAV-guard clamp
    # are carried forward and applied on the next accepted tick instead of being lost.
    accrual_hours = min(cfg.max_accrual_hours, dt_hours + prior_deferred_hours)
    prev_gross = as_float(state.get("gross_equity_usd"), cfg.starting_capital_usd)
    prev_net = as_float(state.get("net_equity_usd"), cfg.starting_capital_usd)
    start_cap = as_float(state.get("starting_capital_usd"), cfg.starting_capital_usd)

    from hl_quant.hl_circuit_breaker import is_entries_halted

    cb_halted, cb_halt_reason = is_entries_halted(data_root, now_ms=ts_ms, fund=True)

    ctx = TickContext(
        data_root=data_root,
        out_dir=out_dir,
        cfg=cfg,
        epoch_config=epoch_config,
        risk_policy=risk_policy,
        ts_ms=ts_ms,
        obs_utc=obs_utc,
        ticks_path=ticks_path,
        rebal_path=rebal_path,
        state=state,
        sleeves=sleeves,
        previous_budget=previous_budget,
        prev_ms=prev_ms,
        prior_deferred_hours=prior_deferred_hours,
        accrual_hours=accrual_hours,
        prev_gross=prev_gross,
        prev_net=prev_net,
        start_cap=start_cap,
        cb_halted=cb_halted,
        cb_halt_reason=cb_halt_reason,
        reserve_blocked=bool(guard and guard.blocked),
        stop_only=hl_down or market.prices_expired,
        frozen_books=frozen_books,
        unfrozen_hours=_unfrozen_hours(state, sleeves, cfg.max_accrual_hours),
    )

    cta = _mark_cta(market, ctx, offline_closes, watch_marks)
    model = _model_targets(market, ctx, cta, enable_dynamic_idle_floor_release, enable_cusum_alpha_brake)
    book = _mark_portfolio(market, ctx, cta, model)
    holdings = _measure_holdings(ctx, cta, model, book)
    breaches = _assess_breaches(ctx, model, book, holdings)
    limits = _constrain_weights(market, ctx, cta, model, book, holdings, breaches)
    allocation = AllocationSnapshot(
        cta=cta, model=model, book=book, holdings=holdings, breaches=breaches, limits=limits
    )
    bands = _rebalance_bands(ctx, allocation)
    plan = _plan_transfers(ctx, allocation, bands)
    stack = book.ys_mix
    stack_bps = stack_leg_cost_bps(cfg, stack.fractions, stack.lots) if stack else None
    costs = RebalanceCosts(
        cfg, sleeves, holdings.gross_before_rebal, stack_bps, cta_bps=_cta_cost_bps(cfg, cta.cta_snap["weights"]),
        stack_unbooked=unbooked_loss(stack, pegs, ts_ms), stack_sale=stack_sale(cfg, stack, pegs),
    )
    quote = _price_rotation(ctx, allocation, bands, plan, costs)
    decision = _decide_rebalance(ctx, allocation, bands, plan, quote)
    rotation = RebalanceProposal(bands=bands, plan=plan, costs=costs, quote=quote, decision=decision)
    if decision.should_rebalance:
        trade = _book_rebalance(ctx, allocation, rotation)
    else:
        trade = _book_residuals(ctx, allocation, rotation)
    gross = _settle_overlay(ctx, allocation, rotation, trade)
    fees = _settle_fees(ctx, cta, book, limits, gross)
    exposure = _settle_cta(ctx, cta, book, decision, gross)
    risk = _closing_exposure(ctx, cta, book, gross, exposure)
    summary = _describe_sleeves(ctx, allocation, gross, exposure)
    ledger = _reconcile_costs(ctx, book, decision, gross)
    constraints = _describe_constraints(ctx, allocation, rotation, trade, gross, fees)
    closing = AccountClose(
        trade=trade,
        gross=gross,
        fees=fees,
        exposure=exposure,
        risk=risk,
        summary=summary,
        ledger=ledger,
        constraints=constraints,
    )
    # Capture before the checkpoint replaces the previous tick's guard.
    reserve_paused = ctx.pause_reserve_accrual
    _record_portfolio(ctx, allocation, rotation, closing)
    weighted_lev = _record_netting(market, ctx, allocation, closing)
    book_open_leg_pnl(
        state, data_root=data_root, fund_dir=out_dir, prev_ms=prev_ms, now_ms=ts_ms, clamped=book.nav_guard_triggered,
        stack=stack, stack_policy=YieldStackSwitchPolicy.from_config(model.eff_cfg),
        archived=directory.resolve() == portfolio_store(data_root).root.resolve(),
    )
    if guard:
        state["risk_telemetry"]["reserve_guard"] = {
            **guard.public(), "cash_usd": round(gross.alloc_usd.get("uninvested_cash", 0.0), 2)
        }
    _record_book_health(state, ctx, frozen_books, paid_to, refused=book.nav_guard_triggered)
    _append_tick_row(ctx, allocation, rotation, closing, weighted_lev, reserve_paused=reserve_paused)
    write_json_atomic(state_path, FUND_FORMAT.dump(state))
    return {"state": state}
