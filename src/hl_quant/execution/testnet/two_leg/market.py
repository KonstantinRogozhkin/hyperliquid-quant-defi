"""Account and market reads of the two-leg entry, and the checks a delayed leg has to pass again."""

from __future__ import annotations

import math

from hl_quant.execution.testnet.planner import _emit_sliced_alo_leg
from hl_quant.execution.testnet.two_leg.context import TwoLegRun
from hl_quant.risk.precision import round_hl_price
from hl_quant.risk.violations import (
    AccountSnapshot,
    PlannedOrder,
    evaluate_testnet_l2_liquidity_filters,
    oracle_band_blocked_coins,
)


def _current_now_ms(run: TwoLegRun) -> int:
    return run.cycle_start_ms + int(max(0.0, run.monotonic_fn() - run.cycle_start_mono) * 1000.0)


def _order_ntl(run: TwoLegRun, o: PlannedOrder) -> float:
    cur_bbo = run.cur_bbo
    if o.coin in cur_bbo:
        mid = 0.5 * (float(cur_bbo[o.coin][0]) + float(cur_bbo[o.coin][1]))
        if mid > 0.0:
            return abs(float(o.sz)) * mid
    return abs(float(o.notional_usd))


def _read_account(run: TwoLegRun) -> AccountSnapshot:
    """``fetch_account_fn`` with spaced retries: a 429 burst outlives the reader's own 0.15 s of retries."""
    first_try = run.monotonic_fn()
    for attempt in range(3):
        try:
            return run.fetch_account_fn()
        except Exception:
            # Intentional broad catch: any failed read is retried briefly, then handled by the guard around the unit.
            if attempt == 2 or run.monotonic_fn() - first_try > 10.0:
                raise
            run.sleep_fn(run.poll_s * (attempt + 1))
    raise RuntimeError("unreachable")


def _refresh_market(run: TwoLegRun, coins: list[str]) -> list[str]:
    """Re-read quotes, oracle and depth of ``coins``; returns the reason when a read failed."""
    if run.fetch_bbo_fn is None:
        return []
    cur_bbo = run.cur_bbo
    try:
        fresh_bbo = run.fetch_bbo_fn(coins)
        if isinstance(fresh_bbo, dict):
            for c_k in coins:
                if c_k in fresh_bbo:
                    cur_bbo[c_k] = fresh_bbo[c_k]
                else:
                    cur_bbo.pop(c_k, None)
    except Exception:
        return ["bbo_refresh_failed"]
    if run.fetch_reference_px_fn is not None:
        try:
            fresh_ref = run.fetch_reference_px_fn()
            if isinstance(fresh_ref, dict) and fresh_ref:
                run.cur_ref_px.update(fresh_ref)
        except Exception:
            return ["reference_px_refresh_failed"]
    if run.fetch_book_depth_fn is not None:
        try:
            fresh_d = run.fetch_book_depth_fn(coins)
            if isinstance(fresh_d, dict):
                if run.cur_depth is None:
                    run.cur_depth = {}
                for c_k in coins:
                    if c_k in fresh_d:
                        run.cur_depth[c_k] = fresh_d[c_k]
                    else:
                        run.cur_depth.pop(c_k, None)
        except Exception:
            return ["book_depth_refresh_failed"]
    return []


def _refresh_and_validate_orders(
    run: TwoLegRun,
    orders: list[PlannedOrder],
    *,
    refresh_market: bool,
) -> tuple[list[PlannedOrder], list[str]]:
    """Refresh quotes/oracle/depth when requested and validate freshness + market gates."""
    cur_bbo = run.cur_bbo
    limits = run.limits
    coins = sorted({o.coin for o in orders})
    if not coins:
        return [], []
    if refresh_market:
        failed = _refresh_market(run, coins)
        if failed:
            return [], failed

    eval_now_ms = _current_now_ms(run)
    reasons: list[str] = []
    sub_bbo: dict[str, tuple[float, float, int]] = {}
    for c_k in coins:
        if c_k not in cur_bbo:
            reasons.append(f"missing_quote:{c_k}")
            continue
        bid_k, ask_k, q_ts = cur_bbo[c_k]
        if not (math.isfinite(bid_k) and math.isfinite(ask_k) and bid_k > 0.0 and ask_k > bid_k):
            reasons.append(f"invalid_bbo:{c_k}")
            continue
        if limits.max_stale_feed_sec > 0.0 and int(q_ts or 0) > 0:
            age_s = (eval_now_ms - int(q_ts)) / 1000.0
            if age_s > float(limits.max_stale_feed_sec):
                reasons.append(f"stale_feed:{c_k}({age_s:.1f}s>{limits.max_stale_feed_sec:.1f}s)")
                continue
        sub_bbo[c_k] = (bid_k, ask_k, int(q_ts))
    if reasons:
        return [], reasons

    o_blocked = oracle_band_blocked_coins(sub_bbo, run.cur_ref_px if run.cur_ref_px else None, limits)
    if o_blocked:
        return [], [f"oracle_band:{c_k}" for c_k in sorted(o_blocked)]

    ntl_by_coin: dict[str, float] = {}
    for o in orders:
        ntl_by_coin[o.coin] = ntl_by_coin.get(o.coin, 0.0) + _order_ntl(run, o)
    l2_rej = evaluate_testnet_l2_liquidity_filters(
        sub_bbo,
        limits,
        book_depth_usd=run.cur_depth,
        order_notional_by_coin=ntl_by_coin,
    )
    if l2_rej:
        return [], [f"l2_liquidity:{c_k}:{','.join(rs)}" for c_k, rs in sorted(l2_rej.items())]

    if not refresh_market or run.fetch_bbo_fn is None:
        return list(orders), []
    return _reprice_and_reslice(run, orders, sub_bbo)


def _reprice_and_reslice(
    run: TwoLegRun,
    orders: list[PlannedOrder],
    sub_bbo: dict[str, tuple[float, float, int]],
) -> tuple[list[PlannedOrder], list[str]]:
    limits = run.limits
    # Re-price passive post-only ALO orders to the refreshed BBO AND re-slice through
    # _emit_sliced_alo_leg so higher refreshed prices NEVER bypass limits.max_child_usd.
    grouped_totals: dict[tuple[str, str, bool], float] = {}
    grouped_order: list[tuple[str, str, bool]] = []
    for o in orders:
        gk = (o.coin, o.side, bool(o.reduce_only))
        if gk not in grouped_totals:
            grouped_order.append(gk)
            grouped_totals[gk] = float(o.sz)
        else:
            grouped_totals[gk] += float(o.sz)
    repriced: list[PlannedOrder] = []
    for c_k, side_k, is_ro_k in grouped_order:
        spec = run.meta.get(c_k)
        if spec is None or c_k not in sub_bbo:
            return [], [f"missing_meta_or_bbo:{c_k}"]
        bid_k, ask_k, _ = sub_bbo[c_k]
        fresh_px = round_hl_price(bid_k if side_k == "buy" else ask_k, spec.sz_decimals, side=side_k)
        tot_sz_k = grouped_totals[(c_k, side_k, is_ro_k)]
        resliced = _emit_sliced_alo_leg(
            c_k,
            side_k,
            tot_sz_k,
            fresh_px,
            spec.sz_decimals,
            reduce_only=is_ro_k,
            is_full_close=False,
            max_child_usd=limits.max_child_usd,
            min_order_usd=limits.min_order_usd,
            start_child_index=0,
            ref_px=fresh_px,
        )
        if not resliced:
            return [], [f"repriced_below_min_order:{c_k}"]
        repriced.extend(resliced)
    return repriced, []
