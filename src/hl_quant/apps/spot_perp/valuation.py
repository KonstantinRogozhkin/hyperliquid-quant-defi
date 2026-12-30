from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hl_quant import persistence_clock as pc
from hl_quant.alpha.carry.lifecycle import held_hours
from hl_quant.alpha.carry.spot_perp.borrow import _evaluate_spot_perp_live_borrow, verify_live_borrow_availability
from hl_quant.alpha.carry.spot_perp.models import HOURS_PER_YEAR, NAV_GUARD_CONFIRM_MS
from hl_quant.alpha.carry.spot_perp.sizing import (
    _PerpMMR,
    _pos_net_equity,
    _pos_spot_equity,
    _resolve_spot_collateral_apr_pct,
    loop_collateral_token,
    portfolio_margin_haircut,
)
from hl_quant.apps.spot_perp.boros_lock import floating_start_ms, quote_boros_lock, rate_mode_row
from hl_quant.apps.spot_perp.context import SpotMarket, SpotSources, SpotTick
from hl_quant.apps.spot_perp.funding import fetch_settled_funding_sum
from hl_quant.apps.spot_perp.market import _resolve_khype_loop_rates, load_local_boros_fixed_rates
from hl_quant.common.io import write_json_atomic
from hl_quant.common.num import as_float, as_int, opt_finite_float
from hl_quant.autopilot.treasury import accrue_treasury_yield
from hl_quant.autopilot.reserve_yield import reserve_yield_blocked
from hl_quant.hl_telemetry_diagnostics import update_position_excursion
from hl_quant.portfolio.accounting import TickPnl


@dataclass(slots=True)
class SpotBook:
    dt_cap_h: float
    dt_hours: float
    prev_hlp_ms: int
    prev_idle_ms: int
    prev_equity: float
    positions: dict[str, dict[str, Any]]
    low_apr_streaks: dict[str, Any]
    ewma_exit_map: dict[str, dict[str, Any]]
    ewma_entry_map: dict[str, dict[str, Any]]
    ewma_24h_map: dict[str, dict[str, Any]]
    fh_state_map: dict[str, list[dict[str, Any]]]
    trade_rows: list[dict[str, Any]]
    tick_funding_usd: float
    tick_basis_mtm_usd: float
    tick_collateral_yield_usd: float
    tick_khype_borrow_cost_usd: float
    tick_costs_usd: float
    nav_guard_triggered: bool
    nav_guard_reason: str
    hlp_apr: float
    swept_prev: float
    # What the swept cash earns: the live Tier-0 rate, or 0 while the fund's reserve guard refuses it. The entry and
    # exit hurdles keep ``market.tier0_apr_eff``.
    reserve_apr_pct: float
    tick_idle_yield_usd: float
    free_cash: float
    hlp_usd: float
    tick_hlp_usd: float
    positions_backup: dict[str, dict[str, Any]]
    low_apr_backup: dict[str, Any]
    ewma_exit_backup: dict[str, dict[str, Any]]
    ewma_entry_backup: dict[str, dict[str, Any]]
    ewma_24h_backup: dict[str, dict[str, Any]]
    fh_state_backup: dict[str, list[dict[str, Any]]]
    hlp_usd_prev: float
    free_cash_prev: float


def prepare_book(*, tick: SpotTick, sources: SpotSources, market: SpotMarket) -> SpotBook:
    dt_cap_h = 168.0 if tick.state.get("nav_guard_pending_ms") else 24.0
    dt_hours = max(0.0, min(dt_cap_h, (tick.ts_ms - tick.prev_ms) / 3_600_000.0)) if tick.prev_ms > 0 else 0.0
    prev_hlp_ms = as_int(tick.state.get("last_hlp_accrual_ms"), tick.prev_ms) or tick.prev_ms
    hlp_dt_hours = max(0.0, min(dt_cap_h, (tick.ts_ms - prev_hlp_ms) / 3_600_000.0)) if prev_hlp_ms > 0 else 0.0
    prev_idle_ms = as_int(tick.state.get("last_idle_accrual_ms"), tick.prev_ms) or tick.prev_ms
    idle_dt_hours = max(0.0, min(dt_cap_h, (tick.ts_ms - prev_idle_ms) / 3_600_000.0)) if prev_idle_ms > 0 else 0.0
    prev_equity = as_float(tick.state.get("equity_usd"), tick.cfg.starting_capital_usd)

    positions: dict[str, dict[str, Any]] = tick.state.get("positions") or {}
    low_apr_streaks: dict[str, Any] = tick.state.get("low_apr_streaks") or {}
    ewma_exit_map: dict[str, dict[str, Any]] = dict(tick.state.get("ewma_exit_apr_by_symbol") or {})
    ewma_entry_map: dict[str, dict[str, Any]] = dict(tick.state.get("ewma_entry_apr_by_symbol") or {})
    ewma_24h_map: dict[str, dict[str, Any]] = dict(tick.state.get("ewma_24h_apr_by_symbol") or {})
    fh_state_map: dict[str, list[dict[str, Any]]] = {
        k: list(v) for k, v in (tick.state.get("funding_history_by_symbol") or {}).items() if isinstance(v, list)
    }
    ewma_exit_backup = {k: dict(v) for k, v in ewma_exit_map.items() if isinstance(v, dict)}
    ewma_entry_backup = {k: dict(v) for k, v in ewma_entry_map.items() if isinstance(v, dict)}
    ewma_24h_backup = {k: dict(v) for k, v in ewma_24h_map.items() if isinstance(v, dict)}
    fh_state_backup = {k: list(v) for k, v in fh_state_map.items()}
    low_apr_backup = dict(low_apr_streaks)
    trade_rows: list[dict[str, Any]] = []

    def _update_ewma_map(
        ewma_map: dict[str, dict[str, Any]],
        base_sym: str,
        apr_pct: float,
        tau_h: float,
        seed_rates: list[float] | None = None,
        max_seed_len: int = 8,
    ) -> None:
        prev_rec = ewma_map.get(base_sym)
        if not isinstance(prev_rec, dict) or prev_rec.get("val") is None:
            if seed_rates and len(seed_rates) >= 2:
                tail = seed_rates[-min(len(seed_rates), max_seed_len) :]
                a_seed = 1.0 - math.exp(-1.0 / max(tau_h, 0.1))
                v = float(tail[0]) * HOURS_PER_YEAR * 100.0
                for r_h in tail[1:]:
                    v = a_seed * (float(r_h) * HOURS_PER_YEAR * 100.0) + (1.0 - a_seed) * v
                ewma_map[base_sym] = {"val": round(v, 4), "last_ms": tick.ts_ms, "samples": len(tail)}
            else:
                ewma_map[base_sym] = {"val": round(apr_pct, 4), "last_ms": tick.ts_ms, "samples": 1}
            return
        last_ewma_ms = int(prev_rec.get("last_ms") or 0)
        dt_e = max(0.0, (tick.ts_ms - last_ewma_ms) / 3_600_000.0) if last_ewma_ms > 0 else 0.0
        prev_val = float(prev_rec["val"])
        prev_samples = int(prev_rec.get("samples", 1))
        if dt_e > 0.0:
            alpha = 1.0 - math.exp(-dt_e / max(tau_h, 0.1))
            new_val = alpha * apr_pct + (1.0 - alpha) * prev_val
            new_samples = prev_samples + (1 if dt_e >= 0.25 else 0)
        else:
            new_val = prev_val
            new_samples = prev_samples
        ewma_map[base_sym] = {"val": round(new_val, 4), "last_ms": tick.ts_ms, "samples": new_samples}

    for opp_i in market.scan.opportunities:
        b_i = opp_i.base_symbol
        if "non_finite_funding" in opp_i.reject_reason or not math.isfinite(opp_i.funding_apr_pct):
            continue
        seed_i = market.raw_m_hist_by_base.get(b_i) or market.fh_cache.get(b_i)
        _update_ewma_map(ewma_exit_map, b_i, opp_i.funding_apr_pct, tick.cfg.ewma_exit_tau_hours, seed_i)
        _update_ewma_map(ewma_entry_map, b_i, opp_i.funding_apr_pct, tick.cfg.ewma_entry_tau_hours, seed_i)
        _update_ewma_map(ewma_24h_map, b_i, opp_i.funding_apr_pct, 24.0, seed_i, max_seed_len=24)
        hist_list = fh_state_map.setdefault(b_i, [])
        if not hist_list or tick.ts_ms > as_int(hist_list[-1].get("t"), 0):
            hist_list.append({"t": tick.ts_ms, "r": opp_i.funding_rate_h})
            if len(hist_list) > 168:
                fh_state_map[b_i] = hist_list[-168:]

    tick_funding_usd = 0.0
    tick_basis_mtm_usd = 0.0
    tick_collateral_yield_usd = 0.0
    tick_khype_borrow_cost_usd = 0.0
    tick_costs_usd = 0.0
    nav_guard_triggered = False
    nav_guard_reason = ""

    # 1. Accrue HLP reserve yield & pull swept Treasury cash + idle lending yield into working cash
    hlp_apr = (
        market.scan.hlp_apr_pct
        if (math.isfinite(market.scan.hlp_apr_pct) and market.scan.hlp_apr_pct != 0.0)
        else as_float(tick.state.get("hlp_apr_pct"), tick.cfg.default_hlp_apr_pct)
    )
    if sources.hlp_summary is None and market.live_hlp_apr > 0.0 and hlp_apr == float(tick.cfg.default_hlp_apr_pct):
        hlp_apr = market.live_hlp_apr
    hlp_usd_prev = as_float(tick.state.get("hlp_reserve_usd"), 0.0)
    free_cash_prev = as_float(tick.state.get("free_cash_usd"), 0.0)
    swept_prev = max(
        0.0, as_float(tick.state.get("swept_treasury_usd"), as_float(tick.state.get("pooled_treasury_usd"), 0.0))
    )
    reserve_apr_pct = 0.0 if reserve_yield_blocked(market.eff_data_root, tick.ts_ms) else market.tier0_apr_eff
    tick_idle_yield_usd = (
        accrue_treasury_yield(swept_prev, reserve_apr_pct, idle_dt_hours)
        if (
            (tick.cfg.enable_treasury_auto_sweep or tick.cfg.enable_idle_hlp_sweep)
            and idle_dt_hours > 0.0
            and swept_prev > 0.0
        )
        else 0.0
    )
    free_cash = round(free_cash_prev + swept_prev + tick_idle_yield_usd, 4)
    positions_backup = {k: dict(v) for k, v in positions.items()}
    hlp_usd = hlp_usd_prev
    tick_hlp_usd = hlp_usd * (hlp_apr / 100.0 / HOURS_PER_YEAR) * hlp_dt_hours if hlp_dt_hours > 0 else 0.0
    hlp_usd = round(hlp_usd + tick_hlp_usd, 4)

    return SpotBook(
        dt_cap_h=dt_cap_h,
        dt_hours=dt_hours,
        prev_hlp_ms=prev_hlp_ms,
        prev_idle_ms=prev_idle_ms,
        prev_equity=prev_equity,
        positions=positions,
        low_apr_streaks=low_apr_streaks,
        ewma_exit_map=ewma_exit_map,
        ewma_entry_map=ewma_entry_map,
        ewma_24h_map=ewma_24h_map,
        fh_state_map=fh_state_map,
        trade_rows=trade_rows,
        tick_funding_usd=tick_funding_usd,
        tick_basis_mtm_usd=tick_basis_mtm_usd,
        tick_collateral_yield_usd=tick_collateral_yield_usd,
        tick_khype_borrow_cost_usd=tick_khype_borrow_cost_usd,
        tick_costs_usd=tick_costs_usd,
        nav_guard_triggered=nav_guard_triggered,
        nav_guard_reason=nav_guard_reason,
        hlp_apr=hlp_apr,
        swept_prev=swept_prev,
        reserve_apr_pct=reserve_apr_pct,
        tick_idle_yield_usd=tick_idle_yield_usd,
        free_cash=free_cash,
        hlp_usd=hlp_usd,
        tick_hlp_usd=tick_hlp_usd,
        positions_backup=positions_backup,
        low_apr_backup=low_apr_backup,
        ewma_exit_backup=ewma_exit_backup,
        ewma_entry_backup=ewma_entry_backup,
        ewma_24h_backup=ewma_24h_backup,
        fh_state_backup=fh_state_backup,
        hlp_usd_prev=hlp_usd_prev,
        free_cash_prev=free_cash_prev,
    )


def mark_positions(*, tick: SpotTick, sources: SpotSources, market: SpotMarket, book: SpotBook) -> dict[str, float]:
    # 2. Mark-to-market open positions (delta-neutral spot + short perp) & accrue settled hourly funding
    # Per-position accrual clock: a position skipped on an earlier tick (missing quote) keeps its
    # own ``last_accrual_ms``, so its settled-funding window starts where it last accrued.
    pos_start_ms = {base: pc.position_accrual_start_ms(pos, tick.prev_ms) for base, pos in book.positions.items()}
    float_start_ms = {
        base: floating_start_ms(book.positions[base], start_ms=start, now_ms=tick.ts_ms, cfg=tick.cfg)
        for base, start in pos_start_ms.items()
    }
    settled_rates: dict[Any, float] = {}
    cap_window_ms = int(book.dt_cap_h * 3_600_000)
    if tick.prev_ms > 0 and book.positions and sources.markets is None and sources.http_client is not None:
        by_start: dict[int, list[str]] = {}
        for base, start in float_start_ms.items():
            eff_s = max(start, tick.ts_ms - cap_window_ms) if book.dt_cap_h > 0 else start
            if eff_s > 0 and (tick.ts_ms // 3_600_000) - (eff_s // 3_600_000) > 0:
                by_start.setdefault(eff_s, []).append(base)
        for start, bases in by_start.items():
            fetched = fetch_settled_funding_sum(
                sources.http_client,
                bases,
                start + 1,
                tick.ts_ms,
                info_url=sources.info_url,
                max_window_hours=book.dt_cap_h,
            )
            for b_sym, r_val in fetched.items():
                settled_rates[(start, b_sym)] = r_val
                settled_rates[b_sym] = r_val

    pos_dt_hours_by_base: dict[str, float] = {}
    for base, pos in list(book.positions.items()):
        opp = market.by_base.get(base)
        if opp is None:
            if tick.prev_ms > 0:
                pos["hours_held"] = held_hours(
                    stored_hours=as_float(pos.get("hours_held"), 0.0),
                    opened_ms=as_int(pos.get("opened_ms"), 0),
                    now_ms=tick.ts_ms,
                    step_hours=book.dt_hours,
                )
            continue
        qty = as_float(pos.get("qty"), 0.0)
        prev_spot = as_float(pos.get("last_spot_px"), 0.0)
        prev_perp = as_float(pos.get("last_perp_px"), 0.0)
        cur_spot = opp.spot_mid_px if (math.isfinite(opp.spot_mid_px) and opp.spot_mid_px > 0.0) else prev_spot
        cur_perp = opp.perp_mark_px if (math.isfinite(opp.perp_mark_px) and opp.perp_mark_px > 0.0) else prev_perp
        if cur_spot <= 0.0 or cur_perp <= 0.0:
            continue
        if prev_spot <= 0.0:
            prev_spot = cur_spot
        if prev_perp <= 0.0:
            prev_perp = cur_perp

        is_rev = pos.get("direction") == "reverse"
        if is_rev:
            # Reverse carry: short spot borrow (-qty); long perp (+qty)
            spot_pnl = qty * (prev_spot - cur_spot)
            perp_pnl = qty * (cur_perp - prev_perp)
        else:
            # Forward carry: spot leg is long (+qty); perp leg is short (-qty)
            spot_pnl = qty * (cur_spot - prev_spot)
            perp_pnl = qty * (prev_perp - cur_perp)
        basis_pnl = spot_pnl + perp_pnl
        perp_notional = qty * cur_perp
        spot_notional = qty * cur_spot
        if is_rev:
            prev_spot_col = as_float(
                pos.get("spot_collateral_usd"), as_float(pos.get("spot_notional_usd"), spot_notional)
            )
            pos["spot_collateral_usd"] = round(prev_spot_col + spot_pnl, 4)
        else:
            pos["spot_collateral_usd"] = round(spot_notional, 4)
        p_start = pos_start_ms.get(base, tick.prev_ms)
        f_start = float_start_ms.get(base, p_start)
        eff_f_start = max(f_start, tick.ts_ms - cap_window_ms) if book.dt_cap_h > 0 else f_start
        # Same cap as the global clock (168h while a NAV-guard confirmation is pending).
        pos_dt_hours = (
            max(0.0, min(book.dt_cap_h, (tick.ts_ms - p_start) / 3_600_000.0)) if p_start > 0 else book.dt_hours
        )
        pos_dt_hours_by_base[base] = pos_dt_hours
        # A lock that matured inside this window pays its coupon up to the maturity, the floating rate runs after it.
        locked_hours = (
            max(0.0, pos_dt_hours - (tick.ts_ms - as_int(pos.get("boros_maturity_ms"), 0)) / 3_600_000.0)
            if f_start > p_start
            else 0.0
        )
        pos_settlements = (tick.ts_ms // 3_600_000) - (f_start // 3_600_000) if p_start > 0 else 0
        pos["last_accrual_ms"] = tick.ts_ms
        settled_r = settled_rates.get((eff_f_start, base), settled_rates.get(base))
        eff_boros = (
            sources.boros_rates
            if sources.boros_rates is not None
            else (
                load_local_boros_fixed_rates(market.eff_data_root, now_ms=tick.ts_ms)
                if tick.cfg.enable_boros_fixed_lock
                else {}
            )
        )
        pos_is_boros = (
            tick.cfg.enable_boros_fixed_lock
            and pos.get("rate_mode") == "boros_fixed"
            and tick.ts_ms < as_int(pos.get("boros_maturity_ms"), 0)
            and as_float(pos.get("boros_locked_apr_pct")) > 0.0
        )
        fund_sign = -1.0 if is_rev else 1.0
        locked_rate_h = as_float(pos.get("boros_locked_apr_pct")) / 100.0 / HOURS_PER_YEAR
        if pos_is_boros:
            fund_pnl = perp_notional * locked_rate_h * pos_dt_hours
        elif tick.prev_ms > 0 and sources.markets is None and pos_settlements == 0:
            # Sub-hour re-run with zero `:00` settlements crossed accrues zero settled funding.
            fund_pnl = 0.0
        elif settled_r is not None:
            fund_pnl = fund_sign * perp_notional * as_float(settled_r, 0.0)
        else:
            # ``fundingHistory`` failed: live, the coupon of every ``:00`` crossed is due in full, whatever
            # part of the hour this tick covers. Injected markets keep the pro-rata accrual.
            due_hours = (
                pc.settled_hours_between(f_start, tick.ts_ms, cap_hours=book.dt_cap_h)
                if sources.markets is None and p_start > 0
                else pos_dt_hours - locked_hours
            )
            fund_pnl = fund_sign * perp_notional * as_float(opp.funding_rate_h, 0.0) * due_hours
        fund_pnl += perp_notional * locked_rate_h * locked_hours
        if not (math.isfinite(spot_pnl) and math.isfinite(perp_pnl) and math.isfinite(fund_pnl)):
            continue

        borrow_fee_usd = 0.0
        if is_rev and pos_dt_hours > 0.0:
            if sources.borrow_quotes is None and (market.eff_use_live_borrow or market.eff_borrow_reserves is not None):
                b_acc_dec = _evaluate_spot_perp_live_borrow(
                    str(pos.get("spot_token") or base),
                    base,
                    is_proxy_hedge=bool(pos.get("is_proxy_hedge", False)),
                    notional_usd=max(spot_notional, 1.0),
                    reserves=market.eff_borrow_reserves,
                    cfg=tick.cfg,
                    now_ms=tick.ts_ms,
                    fail_closed_override=False,
                )
                if b_acc_dec.source not in {"default_fallback", "stale_fallback", "missing"}:
                    pos["borrow_apr_pct"] = float(b_acc_dec.borrow_apr_pct)
                    pos["borrow_rate_source"] = b_acc_dec.source
                    pos["borrow_utilization_pct"] = float(b_acc_dec.utilization_pct)
                    pos["borrow_venue"] = b_acc_dec.source
            elif sources.borrow_quotes is not None:
                b_acc_ver = verify_live_borrow_availability(
                    str(pos.get("spot_token") or base),
                    required_notional_usd=max(spot_notional, 1.0),
                    borrow_quotes=sources.borrow_quotes,
                    max_quote_age_ms=tick.cfg.max_borrow_quote_age_ms,
                    now_ms=tick.ts_ms,
                    max_utilization_pct=tick.cfg.max_borrow_utilization_pct,
                )
                if b_acc_ver.verified and b_acc_ver.borrow_apr_pct is not None:
                    pos["borrow_apr_pct"] = float(b_acc_ver.borrow_apr_pct)
                    pos["borrow_verified"] = True
                    pos["borrow_venue"] = b_acc_ver.venue
                    pos["borrow_rate_source"] = b_acc_ver.venue
                    if b_acc_ver.selected_quote is not None:
                        pos["borrow_utilization_pct"] = b_acc_ver.selected_quote.utilization_pct
            b_apr = as_float(pos.get("borrow_apr_pct"), tick.cfg.default_spot_borrow_apr_pct)
            borrow_fee_usd = spot_notional * (b_apr / 100.0 / HOURS_PER_YEAR) * pos_dt_hours
            book.free_cash = round(book.free_cash - borrow_fee_usd, 4)
            pos["cum_borrow_usd"] = round(as_float(pos.get("cum_borrow_usd"), 0.0) + borrow_fee_usd, 4)
            pos["cum_cost_usd"] = round(as_float(pos.get("cum_cost_usd"), 0.0) + borrow_fee_usd, 4)
            book.tick_costs_usd += borrow_fee_usd

        if not pos_is_boros and pos.get("rate_mode") == "boros_fixed":
            # The lock matured: its margin is cash again before a new lock is considered.
            book.trade_rows.append(rate_mode_row(tick, base, pos, "BOROS_UNLOCK"))
            book.free_cash = round(book.free_cash + max(0.0, as_float(pos.get("boros_margin_usd"), 0.0)), 4)
            pos["rate_mode"] = "floating"
            pos["boros_margin_usd"] = 0.0

        col_apr = _resolve_spot_collateral_apr_pct(
            base,
            loop_collateral_token(
                str(pos.get("spot_token") or opp.spot_token), khype_loop=bool(pos.get("khype_collateral_loop"))
            ),
            market.ys_inputs,
            tick.cfg,
            direction=("reverse" if is_rev else "forward"),
        )
        # Evaluate switching floating position to Boros fixed-rate lock (funding collateral from free_cash)
        # A halt keeps what is there: a lock takes new margin. An exit-only tick may still lock.
        if (
            tick.cfg.enable_boros_fixed_lock
            and not tick.entries_halted
            and not is_rev
            and not pos_is_boros
            and base.upper() in eff_boros
        ):
            ewma24_rec = book.ewma_24h_map.get(base)
            lock = quote_boros_lock(
                eff_boros[base.upper()],
                live_apr_pct=opp.funding_apr_pct,
                ewma_24h_apr_pct=as_float((ewma24_rec or {}).get("val"), opp.funding_apr_pct),
                perp_notional_usd=perp_notional,
                locked_capital_usd=_pos_net_equity(pos, include_boros=False),
                collateral_apr_pct=col_apr,
                tier0_apr_pct=market.tier0_apr_eff,
                cfg=tick.cfg,
                now_ms=tick.ts_ms,
            )
            if (
                lock is not None
                and book.free_cash - lock.margin_usd >= book.prev_equity * tick.cfg.min_cash_buffer_share
            ):
                book.free_cash = round(book.free_cash - lock.margin_usd, 4)
                pos["rate_mode"] = "boros_fixed"
                pos["boros_locked_apr_pct"] = lock.apr_pct
                pos["boros_maturity_ms"] = lock.maturity_ms
                pos["boros_margin_usd"] = lock.margin_usd
                book.trade_rows.append(rate_mode_row(tick, base, pos, "BOROS_LOCK"))

        # Update perp margin with unrealized perp PnL + funding accrued on perp account
        cur_perp_margin_val = as_float(pos.get("perp_margin_usd"), 0.0)
        raw_perp_margin = cur_perp_margin_val + perp_pnl + fund_pnl
        if bool(pos.get("only_isolated", False)) and raw_perp_margin < 0.0:
            # Isolated perp limited liability: loss on the isolated perp leg cannot exceed posted margin.
            perp_pnl = -cur_perp_margin_val - fund_pnl
            basis_pnl = spot_pnl + perp_pnl
            perp_margin = 0.0
        else:
            perp_margin = raw_perp_margin
        max_lev = max(1, as_int(pos.get("max_leverage"), as_int(opp.max_leverage, 10)))
        pos["max_leverage"] = max_lev
        mmr = _PerpMMR(max_lev)

        pos["last_spot_px"] = cur_spot
        pos["last_perp_px"] = cur_perp
        pos["spot_notional_usd"] = round(spot_notional, 4)
        pos["perp_notional_usd"] = round(perp_notional, 4)
        pos["perp_margin_usd"] = round(perp_margin, 4)
        if pos.get("portfolio_margin") and not is_rev:
            pos.setdefault("spot_token", opp.spot_token)
            hc = portfolio_margin_haircut(pos["spot_token"], tick.cfg)
            if hc is not None:  # else ``rebalance_margin`` moves the pair to its own margin
                pos["pm_collateral_haircut"] = hc
            pm_credit = spot_notional * (1.0 - hc) if hc is not None else 0.0
            pos["pm_collateral_credit_usd"] = round(pm_credit, 4)
            eff_pm_margin = perp_margin + pm_credit
            pos["effective_perp_leverage"] = round(perp_notional / max(eff_pm_margin, 1.0), 3)
            pos["perp_liq_distance_pct"] = round(
                max(0.0, (eff_pm_margin / max(perp_notional, 1.0) - mmr) / (1.0 + mmr) * 100.0), 2
            )
        else:
            pos["effective_perp_leverage"] = round(perp_notional / max(perp_margin, 1.0), 3)
            pos["perp_liq_distance_pct"] = round(
                max(0.0, (perp_margin / max(perp_notional, 1.0) - mmr) / (1.0 + mmr) * 100.0), 2
            )
        pos["hours_held"] = held_hours(
            stored_hours=as_float(pos.get("hours_held"), 0.0),
            opened_ms=as_int(pos.get("opened_ms"), 0),
            now_ms=tick.ts_ms,
            step_hours=pos_dt_hours,
        )
        if "non_finite_funding" not in opp.reject_reason and math.isfinite(opp.funding_apr_pct):
            pos["live_funding_apr_pct"] = opp.funding_apr_pct
        if "non_finite_mark" not in opp.reject_reason and math.isfinite(opp.mark_basis_bps):
            pos["live_mark_basis_bps"] = opp.mark_basis_bps
        pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd"), 0.0) + fund_pnl, 4)
        pos["cum_basis_mtm_usd"] = round(as_float(pos.get("cum_basis_mtm_usd"), 0.0) + basis_pnl, 4)

        if col_apr > 0.0 and pos_dt_hours > 0.0:
            col_yield = spot_notional * (col_apr / 100.0 / HOURS_PER_YEAR) * pos_dt_hours
            book.free_cash = round(book.free_cash + col_yield, 4)
            pos["collateral_apr_pct"] = round(col_apr, 2)
            pos["cum_collateral_yield_usd"] = round(as_float(pos.get("cum_collateral_yield_usd"), 0.0) + col_yield, 4)
            book.tick_collateral_yield_usd += col_yield
        elif not tick.cfg.enable_yield_bearing_collateral and "collateral_apr_pct" in pos:
            pos["collateral_apr_pct"] = 0.0
        else:
            pos["collateral_apr_pct"] = round(col_apr, 2)

        # P1 #7: Composite kHYPE / HyperLend collateral loop borrow accrual & live locked-margin telemetry
        khype_borrowed = max(0.0, as_float(pos.get("khype_borrowed_margin_usd"), 0.0))
        if bool(pos.get("khype_collateral_loop")) and khype_borrowed > 0.0 and not is_rev:
            _k_stake_live, k_borrow_live = _resolve_khype_loop_rates(market.ys_inputs, tick.cfg, market.eff_data_root)
            pos["khype_staking_apr_pct"] = round(col_apr if col_apr > 0.0 else _k_stake_live, 2)
            pos["khype_borrow_apr_pct"] = round(k_borrow_live, 2)
            pos["khype_cdp_ltv"] = round(khype_borrowed / max(spot_notional, 1.0), 4)
            pos["khype_net_collateral_apr_pct"] = round(
                pos["khype_staking_apr_pct"] - pos["khype_cdp_ltv"] * k_borrow_live, 2
            )
            if pos_dt_hours > 0.0:
                khype_borrow_fee = khype_borrowed * (k_borrow_live / 100.0 / HOURS_PER_YEAR) * pos_dt_hours
                book.free_cash = round(book.free_cash - khype_borrow_fee, 4)
                pos["cum_khype_borrow_cost_usd"] = round(
                    as_float(pos.get("cum_khype_borrow_cost_usd"), 0.0) + khype_borrow_fee, 4
                )
                pos["cum_borrow_usd"] = round(as_float(pos.get("cum_borrow_usd"), 0.0) + khype_borrow_fee, 4)
                pos["cum_cost_usd"] = round(as_float(pos.get("cum_cost_usd"), 0.0) + khype_borrow_fee, 4)
                book.tick_khype_borrow_cost_usd += khype_borrow_fee
                book.tick_costs_usd += khype_borrow_fee
            pos["cum_net_collateral_yield_usd"] = round(
                as_float(pos.get("cum_collateral_yield_usd"), 0.0)
                - as_float(pos.get("cum_khype_borrow_cost_usd"), 0.0),
                4,
            )
        own_perp_locked = max(0.0, as_float(pos.get("perp_margin_usd"), 0.0) - khype_borrowed)
        pos["margin_locked_usd"] = round(own_perp_locked, 4)
        pos["capital_lock_multiplier"] = round((_pos_spot_equity(pos) + own_perp_locked) / max(spot_notional, 1.0), 4)
        ewma24_rec_pos = book.ewma_24h_map.get(base)
        ewma24_raw_pos = (
            as_float(ewma24_rec_pos.get("val"), as_float(pos.get("live_funding_apr_pct"), 0.0))
            if isinstance(ewma24_rec_pos, dict)
            else as_float(pos.get("live_funding_apr_pct"), 0.0)
        )
        ewma24_dir_pos = (
            (-ewma24_raw_pos - as_float(pos.get("borrow_apr_pct"), tick.cfg.default_spot_borrow_apr_pct))
            if is_rev
            else ewma24_raw_pos
        )
        net_col_apr_pos = (
            as_float(pos.get("khype_net_collateral_apr_pct"), col_apr)
            if bool(pos.get("khype_collateral_loop"))
            else col_apr
        )
        is_locked_now = pos.get("rate_mode") == "boros_fixed"
        pos_own_cap_now = max(1.0, _pos_net_equity(pos, include_boros=is_locked_now))
        earned_apr_now = as_float(pos.get("boros_locked_apr_pct"), 0.0) if is_locked_now else ewma24_dir_pos
        pos["ewma_24h_funding_apr_pct"] = round(ewma24_dir_pos, 4)
        pos["live_locked_roe_apr_pct"] = round(
            ((earned_apr_now + net_col_apr_pos) * perp_notional) / pos_own_cap_now, 2
        )

        cum_col_usd = as_float(pos.get("cum_collateral_yield_usd"), 0.0)
        gross_pos_carry = pos["cum_funding_usd"] + pos["cum_basis_mtm_usd"] + cum_col_usd
        pos["net_pnl_usd"] = round(
            gross_pos_carry - as_float(pos.get("cum_cost_usd"), 0.0),
            4,
        )
        update_position_excursion(pos, notional_usd=perp_notional, pnl_usd=pos["net_pnl_usd"])
        if tick.cfg.use_alo_maker_execution and pos.get("execution_mode") == "ALO":
            alo_pos_bps = opt_finite_float(pos.get("alo_effective_cost_bps"))
            est_exit_bps_pb = (
                alo_pos_bps
                if alo_pos_bps is not None
                else (
                    float(opp.alo_effective_cost_bps)
                    if opp.alo_effective_cost_bps is not None
                    else tick.cfg.one_way_fee_bps
                )
            )
        else:
            est_exit_bps_pb = tick.cfg.one_way_fee_bps + as_float(pos.get("entry_l2_slip_bps"), 3.0)
        est_rt_cost = as_float(pos.get("entry_cost_usd"), 0.0) + perp_notional * est_exit_bps_pb / 1e4
        pos["payback_achieved"] = bool((gross_pos_carry - as_float(pos.get("cum_borrow_usd"), 0.0)) >= est_rt_cost)

        book.tick_funding_usd += fund_pnl
        book.tick_basis_mtm_usd += basis_pnl
    return pos_dt_hours_by_base


@dataclass(slots=True)
class NavDecision:
    nav_guard_pending: int | None
    nav_guard_pending_ret: float | None
    swept_usd: float


def apply_nav_guard(*, tick: SpotTick, market: SpotMarket, book: SpotBook) -> NavDecision:
    # 2b. Bounded NAV Sanity Guard (Neutral Trade circuit breaker). A jump is clamped once; if
    # it persists on a tick >= NAV_GUARD_CONFIRM_MS later it is accepted as genuine. A clamped
    # tick keeps ``last_tick_ms`` so the confirming tick re-accrues funding/HLP/basis over the
    # whole interval (nothing is lost and the ledger cannot freeze forever).
    raw_tick_pnl = TickPnl(
        funding=book.tick_funding_usd,
        mark=book.tick_basis_mtm_usd,
        vault_yield=book.tick_hlp_usd,
        collateral_yield=book.tick_collateral_yield_usd,
        reserve_yield=book.tick_idle_yield_usd,
        borrow_cost=book.tick_khype_borrow_cost_usd,
    ).gross
    raw_ret_pct = (raw_tick_pnl / book.prev_equity * 100.0) if book.prev_equity > 0 else 0.0
    pending_raw = as_int(tick.state.get("nav_guard_pending_ms"), 0)
    nav_guard_pending: int | None = pending_raw if pending_raw > 0 else None
    pending_ret_raw = tick.state.get("nav_guard_pending_ret_pct")
    pending_ret_f = as_float(pending_ret_raw, float("nan")) if pending_ret_raw is not None else float("nan")
    nav_guard_pending_ret: float | None = pending_ret_f if math.isfinite(pending_ret_f) else None
    jump_exceeded = book.prev_equity > 0 and (
        (not math.isfinite(raw_ret_pct))
        or (tick.cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > tick.cfg.max_tick_nav_jump_pct)
    )
    if jump_exceeded and nav_guard_pending is not None and tick.ts_ms - nav_guard_pending >= NAV_GUARD_CONFIRM_MS:
        confirmed = math.isfinite(raw_ret_pct) and (
            nav_guard_pending_ret is None
            or (
                (raw_ret_pct * nav_guard_pending_ret) > 0.0
                and abs(raw_ret_pct - nav_guard_pending_ret)
                <= max(tick.cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
            )
        )
        if confirmed:
            book.nav_guard_reason = (
                f"Tick NAV jump {raw_ret_pct:+.2f}% persisted since the clamped tick; accepted as genuine"
            )
            nav_guard_pending = None
            nav_guard_pending_ret = None
            jump_exceeded = False
        else:
            nav_guard_pending = tick.ts_ms
            nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
    elif not jump_exceeded:
        nav_guard_pending = None
        nav_guard_pending_ret = None
    swept_usd = 0.0 if (tick.cfg.enable_treasury_auto_sweep or tick.cfg.enable_idle_hlp_sweep) else book.swept_prev
    if jump_exceeded:
        if nav_guard_pending is None:
            nav_guard_pending = tick.ts_ms
        if nav_guard_pending_ret is None:
            nav_guard_pending_ret = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        book.nav_guard_triggered = True
        book.nav_guard_reason = (
            "Tick NAV jump non-finite; pausing entries & clamping MTM"
            if not math.isfinite(raw_ret_pct)
            else (
                f"Tick NAV jump {raw_ret_pct:+.2f}% exceeded "
                f"+/-{tick.cfg.max_tick_nav_jump_pct:.1f}% guard; pausing entries & clamping MTM"
            )
        )
        tick.state["nav_guard_triggers"] = as_int(tick.state.get("nav_guard_triggers"), 0) + 1
        # Revert anomalous tick MTM to protect equity ledger integrity
        book.positions = book.positions_backup
        book.trade_rows = []
        book.hlp_usd = book.hlp_usd_prev
        book.free_cash = book.free_cash_prev
        swept_usd = book.swept_prev
        book.ewma_exit_map = book.ewma_exit_backup
        book.ewma_entry_map = book.ewma_entry_backup
        book.ewma_24h_map = book.ewma_24h_backup
        book.fh_state_map = book.fh_state_backup
        book.low_apr_streaks = book.low_apr_backup
        book.tick_funding_usd = 0.0
        book.tick_basis_mtm_usd = 0.0
        book.tick_hlp_usd = 0.0
        book.tick_collateral_yield_usd = 0.0
        book.tick_khype_borrow_cost_usd = 0.0
        book.tick_idle_yield_usd = 0.0
        book.tick_costs_usd = 0.0

    write_json_atomic(tick.state_dir / "snapshot.json", market.scan.to_dict())

    return NavDecision(
        nav_guard_pending=nav_guard_pending, nav_guard_pending_ret=nav_guard_pending_ret, swept_usd=swept_usd
    )
