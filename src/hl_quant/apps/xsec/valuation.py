from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hl_quant import persistence_clock as pc
from hl_quant.alpha.xsec.config import NAV_GUARD_CONFIRM_MS, XSecAlphaConfig, _int_safe
from hl_quant.alpha.xsec.features import (
    _compute_coin_btc_betas,
    _extract_closed_hourly_closes,
    _pos_margin_locked_usd,
)
from hl_quant.common.num import as_float, opt_finite_float
from hl_quant.autopilot.reserve_yield import accrue_idle_cash_reserve_yield
from hl_quant.hl_telemetry_diagnostics import update_position_excursion
from hl_quant.portfolio.accounting import TickPnl
from hl_quant.portfolio.funding import settle_funding


@dataclass(frozen=True, slots=True)
class Valuation:
    positions: dict[str, dict[str, Any]]
    prev_equity: float
    prev_swept: float
    prev_last_idle_ms: int
    eff_idle_apr_pct: float
    tick_idle_yield_usd: float
    btc_px_now: float
    tick_price_pnl: float
    tick_funding_pnl: float
    tick_costs: float
    trade_rows: list[dict[str, Any]]
    closed_returns_bps: list[float]
    nav_guard_triggered: bool
    fresh_betas: dict[str, float]
    mid_equity: float
    dd_cur: float


def mark_portfolio(
    *,
    ts_ms: int,
    prev_ms: int,
    state_dir: Path,
    state: dict[str, Any],
    ctxs: dict[str, dict[str, Any]],
    dt_cap_h: float,
    cfg: XSecAlphaConfig,
    candles: dict[str, list[dict[str, Any]]],
    fund_hist: dict[str, list[dict[str, Any]]],
    precomputed_betas: dict[str, float] | None,
) -> Valuation:
    # 1. Idle-cash Tier-0 reserve sweep accrual (idempotent)
    positions: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in (state.get("positions") or {}).items() if isinstance(v, dict)
    }
    positions_backup = {k: dict(v) for k, v in positions.items()}
    prev_equity = as_float(state.get("equity_usd"), cfg.starting_capital_usd)
    prev_swept = max(0.0, as_float(state.get("swept_treasury_usd"), 0.0))
    prev_last_idle_ms = max(0, _int_safe(state.get("last_idle_accrual_ms"), prev_ms)) or prev_ms
    locked_start = sum(abs(as_float(p.get("notional_usd"))) for p in positions.values()) / max(
        cfg.per_leg_margin_leverage, 1.0
    )
    idle_accrual = accrue_idle_cash_reserve_yield(
        state,
        now_ms=ts_ms,
        locked_capital_usd=locked_start,
        equity_usd=prev_equity,
        reserve_apr_pct=cfg.idle_cash_lending_apr_pct,
        data_root=state_dir.parent,
        has_open_positions=bool(positions),
        margin_buffer_share=cfg.margin_buffer_share,
        dt_cap_hours=dt_cap_h,
        prev_tick_ms=prev_ms,
    )
    eff_idle_apr_pct = float(idle_accrual["reserve_apr_pct"])
    tick_idle_yield_usd = float(idle_accrual["tick_reserve_yield_usd"])

    # 2. Mark-to-Market + Exact Integer-Hour Funding Accrual on Open Positions
    btc_px_now = as_float((ctxs.get("BTC") or {}).get("mark_px"), 0.0)
    btc_closed_bars: list[tuple[int, float]] = (
        _extract_closed_hourly_closes(candles.get("BTC") or [], now_ms=ts_ms) if candles else []
    )
    if btc_px_now <= 0.0 and btc_closed_bars:
        btc_px_now = as_float(btc_closed_bars[-1][1], 0.0)

    def _resolve_btc_px_at_ms(target_ms: int) -> float:
        if btc_closed_bars and target_ms > 0:
            before = [px for t_b, px in btc_closed_bars if t_b <= target_ms and px > 0.0]
            if before:
                return float(before[-1])
            nearest = min(btc_closed_bars, key=lambda item: abs(item[0] - target_ms))
            if nearest[1] > 0.0:
                return float(nearest[1])
        return btc_px_now

    tick_price_pnl = 0.0
    tick_funding_pnl = 0.0
    tick_costs = 0.0
    trade_rows: list[dict[str, Any]] = []
    closed_returns_bps: list[float] = list(state.get("closed_trade_returns_bps") or [])

    pending = dict(state.get("pending_funding") or {})
    prior_funding = 0.0
    # An already closed position can still have outstanding settlements.
    for coin in pending.keys() - positions.keys():
        _, prior, unpaid = settle_funding(
            fund_hist.get(coin) or [], pending=pending[coin], start_ms=ts_ms, end_ms=ts_ms,
            cap_hours=dt_cap_h, notional=0.0, indicative_rate=0.0, opened_ms=0,
        )
        prior_funding += prior
        pending[coin] = unpaid

    for coin, pos in list(positions.items()):
        if as_float(pos.get("entry_btc_px"), 0.0) <= 0.0:
            backfill_btc = _resolve_btc_px_at_ms(_int_safe(pos.get("opened_ms"), 0))
            if backfill_btc > 0.0:
                pos["entry_btc_px"] = backfill_btc
        if as_float(pos.get("last_btc_px"), 0.0) <= 0.0:
            init_last_btc = btc_px_now if btc_px_now > 0.0 else as_float(pos.get("entry_btc_px"), 0.0)
            if init_last_btc > 0.0:
                pos["last_btc_px"] = init_last_btc
        c_ctx = ctxs.get(coin)
        if not isinstance(c_ctx, dict):
            continue
        cur_px = as_float(c_ctx.get("mark_px"), 0.0)
        last_px = as_float(pos.get("last_mark_px"), as_float(pos.get("entry_px"), 0.0))
        qty = as_float(pos.get("qty"), 0.0)
        if cur_px <= 0.0 or last_px <= 0.0 or abs(qty) <= 1e-12:
            continue
        p_start = pc.position_accrual_start_ms(pos, prev_ms)
        price_d = qty * (cur_px - last_px)
        beta_i = as_float(pos.get("btc_beta"), 1.0)
        prev_btc_px = as_float(pos.get("last_btc_px"), btc_px_now)
        r_coin_step = (cur_px - last_px) / last_px
        r_btc_step = (btc_px_now - prev_btc_px) / prev_btc_px if (btc_px_now > 0.0 and prev_btc_px > 0.0) else 0.0
        resid_price_d = (qty * last_px) * (r_coin_step - beta_i * r_btc_step)
        if not math.isfinite(resid_price_d):
            resid_price_d = price_d
        cur_signed_ntl = qty * cur_px
        fund_h = as_float(c_ctx.get("funding_hourly"), 0.0)
        fund_d, prior, unpaid = settle_funding(
            fund_hist.get(coin) or [], pending=pending.get(coin, []), start_ms=p_start,
            end_ms=ts_ms, cap_hours=dt_cap_h, notional=cur_signed_ntl,
            indicative_rate=fund_h, opened_ms=_int_safe(pos.get("opened_ms"), 0),
        )
        prior_funding += prior
        if unpaid or coin in pending:
            pending[coin] = unpaid
        if not (math.isfinite(price_d) and math.isfinite(fund_d)):
            continue
        tick_price_pnl += price_d
        tick_funding_pnl += fund_d
        prev_cum_price_pnl = as_float(pos.get("cum_price_pnl_usd"))
        pos["last_mark_px"] = cur_px
        if btc_px_now > 0.0:
            pos["last_btc_px"] = btc_px_now
        pos["notional_usd"] = round(abs(cur_signed_ntl), 2)
        pos["signed_notional_usd"] = round(cur_signed_ntl, 2)
        pos["margin_locked_usd"] = _pos_margin_locked_usd(cur_signed_ntl, cfg.per_leg_margin_leverage)
        pos["last_accrual_ms"] = ts_ms
        pos["hours_held"] = round(as_float(pos.get("hours_held")) + max(0.0, (ts_ms - p_start) / 3_600_000.0), 2)
        pos["cum_price_pnl_usd"] = round(prev_cum_price_pnl + price_d, 4)
        pos["cum_resid_price_pnl_usd"] = round(
            as_float(pos.get("cum_resid_price_pnl_usd"), prev_cum_price_pnl) + resid_price_d,
            4,
        )
        pos["cum_funding_usd"] = round(as_float(pos.get("cum_funding_usd")) + fund_d, 4)
        pos["net_pnl_usd"] = round(
            pos["cum_price_pnl_usd"] + pos["cum_funding_usd"] - as_float(pos.get("cum_cost_usd")),
            4,
        )
        update_position_excursion(pos, notional_usd=max(abs(cur_signed_ntl), 1.0), pnl_usd=pos["net_pnl_usd"])

    # 3. Two-Stage Bounded NAV Sanity Guard (before committing rebalance trades)
    tick_funding_pnl += prior_funding
    raw_tick_pnl = TickPnl(funding=tick_funding_pnl, mark=tick_price_pnl, reserve_yield=tick_idle_yield_usd).gross
    raw_ret_pct = (raw_tick_pnl / max(prev_equity, 1.0)) * 100.0
    nav_guard_triggered = False
    pending_ms_f = opt_finite_float(state.get("nav_guard_pending_ms"))
    nav_guard_pending = int(pending_ms_f) if (pending_ms_f is not None and pending_ms_f > 0.0) else None
    nav_guard_pending_ret = opt_finite_float(state.get("nav_guard_pending_ret_pct"))
    jump_exceeded = prev_equity > 0.0 and (
        (not math.isfinite(raw_ret_pct))
        or (cfg.max_tick_nav_jump_pct > 0.0 and abs(raw_ret_pct) > cfg.max_tick_nav_jump_pct)
    )
    if jump_exceeded and nav_guard_pending is not None and (ts_ms - nav_guard_pending) >= NAV_GUARD_CONFIRM_MS:
        confirmed = math.isfinite(raw_ret_pct) and (
            nav_guard_pending_ret is None
            or (
                (raw_ret_pct * nav_guard_pending_ret) > 0.0
                and abs(raw_ret_pct - nav_guard_pending_ret)
                <= max(cfg.max_tick_nav_jump_pct, 0.5 * abs(nav_guard_pending_ret))
            )
        )
        if confirmed:
            jump_exceeded = False
            state.pop("nav_guard_pending_ms", None)
            state.pop("nav_guard_pending_ret_pct", None)
        else:
            # Opposite direction or inconsistent magnitude -> restart confirmation window
            state["nav_guard_pending_ms"] = ts_ms
            state["nav_guard_pending_ret_pct"] = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
    elif not jump_exceeded:
        state.pop("nav_guard_pending_ms", None)
        state.pop("nav_guard_pending_ret_pct", None)

    if jump_exceeded:
        nav_guard_triggered = True
        state["nav_guard_triggers"] = int(state.get("nav_guard_triggers") or 0) + 1
        if nav_guard_pending is None:
            state["nav_guard_pending_ms"] = ts_ms
            state["nav_guard_pending_ret_pct"] = round(raw_ret_pct, 6) if math.isfinite(raw_ret_pct) else None
        positions = positions_backup
        tick_price_pnl = 0.0
        tick_funding_pnl = 0.0
        tick_idle_yield_usd = 0.0

    elif pending or "pending_funding" in state:
        state["pending_funding"] = {c: rows for c, rows in pending.items() if rows}
        state["funding_unconfirmed_count"] = sum(len(rows) for rows in pending.values())
        state["funding_estimate_pending_usd"] = round(sum(
            item["estimate"] for rows in pending.values() for item in rows
        ), 6)
        state["cum_late_closed_funding_usd"] = round(
            as_float(state.get("cum_late_closed_funding_usd")) + prior_funding, 6
        )

    fresh_betas: dict[str, float] = {}
    if (not nav_guard_triggered) and positions and candles:
        if precomputed_betas is not None:
            fresh_betas = {c: float(precomputed_betas[c]) for c in positions if c in precomputed_betas}
            missing_pos_coins = [c for c in positions if c not in fresh_betas]
            if missing_pos_coins:
                fresh_betas.update(
                    _compute_coin_btc_betas(
                        candles,
                        missing_pos_coins,
                        now_ms=ts_ms,
                        beta_lookback_hours=cfg.beta_lookback_hours,
                    )
                )
        else:
            fresh_betas = _compute_coin_btc_betas(
                candles,
                positions.keys(),
                now_ms=ts_ms,
                beta_lookback_hours=cfg.beta_lookback_hours,
            )
        for coin_b, pos_b in positions.items():
            if coin_b in fresh_betas:
                pos_b["btc_beta"] = round(float(fresh_betas[coin_b]), 4)

    mid_equity = max(1.0, prev_equity + tick_price_pnl + tick_funding_pnl + tick_idle_yield_usd)
    hwm_cur = max(as_float(state.get("hwm_equity_usd"), cfg.starting_capital_usd), mid_equity)
    dd_cur = max(0.0, (hwm_cur - mid_equity) / max(hwm_cur, 1.0) * 100.0)

    return Valuation(
        positions=positions,
        prev_equity=prev_equity,
        prev_swept=prev_swept,
        prev_last_idle_ms=prev_last_idle_ms,
        eff_idle_apr_pct=eff_idle_apr_pct,
        tick_idle_yield_usd=tick_idle_yield_usd,
        btc_px_now=btc_px_now,
        tick_price_pnl=tick_price_pnl,
        tick_funding_pnl=tick_funding_pnl,
        tick_costs=tick_costs,
        trade_rows=trade_rows,
        closed_returns_bps=closed_returns_bps,
        nav_guard_triggered=nav_guard_triggered,
        fresh_betas=fresh_betas,
        mid_equity=mid_equity,
        dd_cur=dd_cur,
    )
