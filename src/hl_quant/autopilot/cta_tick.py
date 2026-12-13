"""Mark the held crisis CTA book, apply reduce-only rules and settle post-trade quantities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hl_quant.alpha.cta.crisis_cta import (
    CTA_HIP3_STANDARD_FEE_COINS,
    _is_cta_regime_active,
    compute_crisis_cta_weights,
)
from hl_quant.autopilot.config import (
    HOURS_PER_YEAR,
    AutopilotConfig,
)
from hl_quant.autopilot.market_data import _load_local_funding_apr_map
from hl_quant.autopilot.risk_budget import _position_mark
from hl_quant.autopilot.tick_inputs import TickContext, TickMarket
from hl_quant.common.io import read_json_safe
from hl_quant.common.num import as_float


def _restrict_cta_to_reductions(cta_snap: dict[str, Any], cta_prev_ref: dict[str, float]) -> None:
    clamped_w: dict[str, float] = {}
    unchanged_cb = set(cta_snap.get("unchanged_coins") or [])
    for coin in sorted(set(cta_snap["weights"]) | set(cta_prev_ref)):
        pw = as_float(cta_prev_ref.get(coin), 0.0)
        tw = as_float(cta_snap["weights"].get(coin), 0.0)
        if abs(pw) <= 1e-12:
            nw = 0.0
        elif pw * tw < 0.0:
            nw = 0.0
        elif abs(tw) > abs(pw):
            nw = pw
            unchanged_cb.add(coin)
        else:
            nw = tw
        if abs(nw) > 1e-12:
            clamped_w[coin] = round(nw, 6)
    cta_snap["weights"] = clamped_w
    cb_per_coin_turn = {
        c: round(abs(clamped_w.get(c, 0.0) - as_float(cta_prev_ref.get(c), 0.0)), 6)
        for c in set(clamped_w) | set(cta_prev_ref)
        if abs(clamped_w.get(c, 0.0) - as_float(cta_prev_ref.get(c), 0.0)) > 1e-9
    }
    cta_snap["per_coin_turnover"] = cb_per_coin_turn
    cta_snap["turnover"] = round(sum(cb_per_coin_turn.values()), 6)
    cta_snap["gross_leverage"] = round(sum(abs(v) for v in clamped_w.values()), 6)
    cta_snap["net_exposure"] = round(sum(clamped_w.values()), 6)
    cta_snap["unchanged_coins"] = sorted(unchanged_cb)


def _cta_turnover_rate(cfg: AutopilotConfig, cta_snap: dict[str, Any]) -> float:
    per_coin_turn_map = cta_snap.get("per_coin_turnover")
    if cfg.use_sleeve_maker_rebalance_costs and isinstance(per_coin_turn_map, dict) and per_coin_turn_map:
        rate = 0.0
        for c_turn, dw_turn in per_coin_turn_map.items():
            is_gm = ":" in str(c_turn) and str(c_turn) not in CTA_HIP3_STANDARD_FEE_COINS
            bps_c = float(cfg.cta_hip3_growth_turnover_cost_bps) if is_gm else float(cfg.cta_turnover_cost_bps)
            rate += max(0.0, as_float(dw_turn)) * (bps_c / 1e4)
        return rate
    return cta_snap["turnover"] * (cfg.cta_turnover_cost_bps / 1e4)


@dataclass(frozen=True, slots=True)
class CtaValuation:
    """Prior quantities, live valuation and proposed CTA signal before portfolio-level limits."""

    cta_state: dict[str, Any]
    prior_cta_net_cost: float
    prev_cta_w: dict[str, float]
    prev_cta_px: dict[str, float]
    cta_alloc_prev: float
    eff_prev_cta_qty: dict[str, float]
    cta_tick_ret: float
    cta_prev_ref: dict[str, float]
    cta_funding_map: dict[str, float]
    cta_snap: dict[str, Any]
    cta_reduce_only: bool
    cta_turnover_cost_ret: float
    signed_prev_w: dict[str, float]
    cta_funding_ret: float
    cta_cost_ret: float
    tier0_apr_cta: float
    cta_collateral_yield_ret: float
    cta_hist_rets: list[float]
    cta_hist_dts: list[float]
    eff_btc_dvol: float | None
    cta_regime_active: bool
    cta_active_tick: bool
    cta_idle_share_live: float
    cta_net_ret: float
    new_last_closes: dict[str, float]


def _mark_cta(
    market: TickMarket,
    ctx: TickContext,
    offline_closes: bool,
    watch_marks: dict[str, Any],
    btc_dvol: float | None,
) -> CtaValuation:
    cfg = ctx.cfg
    # 1. Update Crisis-Alpha CTA sleeve MTM & target weights
    raw_cta_st = ctx.state.get("cta_state")
    cta_state = dict(raw_cta_st) if isinstance(raw_cta_st, dict) else {}
    prior_cta_net_cost = as_float(cta_state.get("cum_cost_usd"))
    raw_cta_w = cta_state.get("weights")
    prev_cta_w: dict[str, float] = (
        {str(k): as_float(v, float("nan")) for k, v in raw_cta_w.items() if math.isfinite(as_float(v, float("nan")))}
        if isinstance(raw_cta_w, dict)
        else {}
    )
    raw_cta_px = cta_state.get("last_closes")
    prev_cta_px: dict[str, float] = (
        {
            str(k): as_float(v, float("nan"))
            for k, v in raw_cta_px.items()
            if math.isfinite(as_float(v, float("nan"))) and as_float(v, 0.0) > 0.0
        }
        if isinstance(raw_cta_px, dict)
        else {}
    )
    cta_state["weights"] = prev_cta_w
    cta_state["last_closes"] = prev_cta_px
    raw_prev_qty = cta_state.get("positions_qty")
    prev_cta_qty: dict[str, float] = (
        {str(k): as_float(v) for k, v in raw_prev_qty.items()} if isinstance(raw_prev_qty, dict) else {}
    )
    alloc_map_prev = ctx.state.get("sleeve_allocations_usd")
    cta_alloc_prev = max(0.0, as_float((alloc_map_prev if isinstance(alloc_map_prev, dict) else {}).get("crisis_cta")))

    # Mark with the live mid; if it is unavailable this tick, hold the previous mark (zero return)
    # instead of falling back to a daily close that differs from the live mark the last tick used
    # (which booked a phantom PnL that reversed on the next tick).
    # A watch belongs to this portfolio only. Keep shared trial inputs and trading signals untouched.
    cta_quotes = dict(market.live_marks)
    if not offline_closes:
        for coin, qty in prev_cta_qty.items():
            last = prev_cta_px.get(coin, 0.0)
            if qty and last > 0:
                cta_quotes[coin] = _position_mark(
                    as_float(market.live_marks.get(coin)),
                    last,
                    [ctx.prev_ms, last, qty],
                    (watch_marks.get("crisis_cta") or {}).get(coin),
                    now_ms=ctx.ts_ms,
                    monitoring=False,
                )["price"]
    cta_mark_map: dict[str, float] = {}
    for c, vals in market.closes_map.items():
        if not vals:
            continue
        raw_last = as_float(vals[-1], 0.0)
        cand_px = (
            raw_last
            if offline_closes  # explicit closes supplied (simulation / backfill): mark with them
            else (
                as_float(cta_quotes.get(c))
                or (as_float(prev_cta_px.get(c)) if as_float(prev_cta_px.get(c)) > 0 else raw_last)
            )
        )
        if math.isfinite(cand_px) and cand_px > 0.0:
            cta_mark_map[c] = cand_px
    for coin in set(prev_cta_w) | set(prev_cta_qty):
        if coin not in cta_mark_map:
            px_live = as_float(cta_quotes.get(coin)) or as_float(prev_cta_px.get(coin))
            if px_live > 0:
                cta_mark_map[coin] = float(px_live)

    cta_tick_ret = 0.0
    cta_px_pnl_usd = 0.0
    eff_prev_cta_qty: dict[str, float] = {}
    drifted_cta_w: dict[str, float] = {}
    if ctx.prev_ms > 0 and (prev_cta_w or prev_cta_qty):
        for coin in sorted(set(prev_cta_w) | set(prev_cta_qty)):
            p0 = as_float(prev_cta_px.get(coin))
            p1 = as_float(cta_mark_map.get(coin)) or p0
            if coin in prev_cta_qty:
                q_c = prev_cta_qty[coin]
            elif cta_alloc_prev > 0 and p0 > 0:
                q_c = (cta_alloc_prev * as_float(prev_cta_w.get(coin))) / p0
            else:
                q_c = 0.0
            eff_prev_cta_qty[coin] = q_c
            if cta_alloc_prev > 0 and p1 > 0 and p0 > 0:
                cta_px_pnl_usd += q_c * (p1 - p0)
        if cta_alloc_prev > 0:
            cta_tick_ret = cta_px_pnl_usd / cta_alloc_prev
            cta_mtm_val = max(cta_alloc_prev + cta_px_pnl_usd, 1e-9)
            for coin, q_c in eff_prev_cta_qty.items():
                p1 = as_float(cta_mark_map.get(coin)) or as_float(prev_cta_px.get(coin))
                if abs(q_c) > 1e-12 and p1 > 0:
                    drifted_cta_w[coin] = (q_c * p1) / cta_mtm_val
        else:
            for coin, w in prev_cta_w.items():
                p1 = as_float(cta_mark_map.get(coin), 0.0)
                p0 = as_float(prev_cta_px.get(coin))
                if p1 > 0 and p0 > 0:
                    cta_tick_ret += as_float(w, 0.0) * ((p1 - p0) / p0)

    cta_prev_ref = drifted_cta_w if (ctx.prev_ms > 0 and drifted_cta_w) else prev_cta_w
    cta_funding_map = {**_load_local_funding_apr_map(ctx.data_root), **market.live_funding_map}
    raw_short_troughs = cta_state.get("short_troughs")
    prev_short_troughs = (
        {
            str(k): as_float(v, float("nan"))
            for k, v in raw_short_troughs.items()
            if math.isfinite(as_float(v, float("nan"))) and as_float(v, 0.0) > 0.0
        }
        if isinstance(raw_short_troughs, dict)
        else {}
    )
    raw_long_peaks = cta_state.get("long_peaks")
    prev_long_peaks = (
        {
            str(k): as_float(v, float("nan"))
            for k, v in raw_long_peaks.items()
            if math.isfinite(as_float(v, float("nan"))) and as_float(v, 0.0) > 0.0
        }
        if isinstance(raw_long_peaks, dict)
        else {}
    )
    cta_snap = compute_crisis_cta_weights(
        market.closes_map,
        prev_weights=cta_prev_ref,
        cfg=cfg,
        funding_apr_by_coin=cta_funding_map,
        live_marks=market.live_marks,
        short_troughs=prev_short_troughs,
        long_peaks=prev_long_peaks,
    )
    cta_reduce_only = ctx.cb_halted or (
        ctx.risk_policy is not None
        and ctx.previous_budget.get("mode", "normal") != "normal"
        and ctx.previous_budget.get("day_utc") == ctx.ts_ms // 86_400_000
    )
    if cta_reduce_only:
        _restrict_cta_to_reductions(cta_snap, cta_prev_ref)
    cta_turnover_cost_ret = _cta_turnover_rate(cfg, cta_snap)
    # Signed perp carry on the exposure held over the elapsed interval:
    # on Hyperliquid, a long (w > 0) pays positive funding (+w * apr), while a short (w < 0) receives
    # positive funding (+w * apr < 0 cost = positive carry). Fall back to conservative gross cost only
    # when live funding is unavailable for that coin.
    signed_prev_w: dict[str, float] = {}
    if eff_prev_cta_qty and cta_alloc_prev > 0:
        for c, q in eff_prev_cta_qty.items():
            signed_prev_w[c] = (q * as_float(prev_cta_px.get(c))) / cta_alloc_prev
    else:
        for c, w in prev_cta_w.items():
            signed_prev_w[c] = as_float(w, 0.0)
    cta_funding_ret = 0.0
    for c, sw in signed_prev_w.items():
        if abs(sw) <= 1e-12:
            continue
        base_c = c.split(":", 1)[-1].upper()
        if ":" in c:
            dex_pref = c.split(":", 1)[0].lower()
            f_apr_found = cta_funding_map.get(c, cta_funding_map.get(f"{dex_pref}:{base_c}"))
        else:
            f_apr_found = cta_funding_map.get(c, cta_funding_map.get(base_c))
        if f_apr_found is not None:
            cta_funding_ret += sw * (as_float(f_apr_found, 0.0) / 100.0 / HOURS_PER_YEAR) * ctx.accrual_hours
        else:
            cta_funding_ret += abs(sw) * (cfg.cta_funding_cost_apr_pct / 100.0 / HOURS_PER_YEAR) * ctx.accrual_hours
    cta_cost_ret = cta_turnover_cost_ret + cta_funding_ret
    tier0_apr_cta = as_float(
        (ctx.sleeves.get("tier0_lending_reserve") or {}).get("apr_pct"),
        cfg.default_tier0_lending_apr_pct,
    )
    cta_collateral_yield_ret = 0.0
    cta_idle_share_live = 0.0
    if cfg.enable_cta_collateral_yield:
        cta_gross_lev_prev = sum(abs(sw) for sw in signed_prev_w.values())
        cta_margin_used = cta_gross_lev_prev * max(0.0, cfg.cta_margin_requirement_ratio)
        cta_idle_share_live = max(0.0, min(cfg.cta_max_idle_collateral_share, 1.0 - cta_margin_used))
        if ctx.accrual_hours > 0.0 and tier0_apr_cta > 0.0:
            cta_collateral_yield_ret = (
                cta_idle_share_live * (tier0_apr_cta / 100.0 / HOURS_PER_YEAR) * ctx.accrual_hours
            )
    cta_hist_raw = cta_state.get("return_history")
    cta_hist_rets: list[float] = []
    cta_hist_dts: list[float] = []
    if isinstance(cta_hist_raw, list):
        for rec in cta_hist_raw:
            if not isinstance(rec, dict):
                continue
            r_v = as_float(rec.get("ret"), float("nan"))
            dt_v = as_float(rec.get("dt_h"), float("nan"))
            if math.isfinite(r_v) and math.isfinite(dt_v) and dt_v > 0.0:
                cta_hist_rets.append(r_v)
                cta_hist_dts.append(dt_v)
    eff_btc_dvol = btc_dvol
    if cfg.enable_cta_regime_gate and eff_btc_dvol is None:
        mm_sum = read_json_safe(ctx.data_root / "hl_mm_paper_queue" / "summary.json") or {}
        raw_dvol = mm_sum.get("btc_dvol")
        if raw_dvol is None:
            xs_sv_st = read_json_safe(ctx.data_root / "hl_xs_session_vol_paper" / "state.json") or {}
            raw_dvol = xs_sv_st.get("btc_dvol") or xs_sv_st.get("last_btc_dvol")
        if raw_dvol is None and not offline_closes:
            try:
                from hl_quant.hl_mm_avellaneda_stoikov import fetch_deribit_btc_dvol

                raw_dvol = fetch_deribit_btc_dvol(timeout_s=3.0)
            except Exception:
                raw_dvol = None
        if raw_dvol is not None:
            cand_dv = as_float(raw_dvol, float("nan"))
            if math.isfinite(cand_dv) and cand_dv > 0.0:
                eff_btc_dvol = cand_dv
    cta_regime_active = _is_cta_regime_active(market.closes_map, cfg=cfg, btc_dvol=eff_btc_dvol)
    cta_active_tick = any(abs(float(w)) > 1e-9 for w in cta_snap["weights"].values()) and cta_regime_active
    ctx.sleeves["crisis_cta"] = {
        "active": cta_active_tick,
        "idle_collateral_swept_share": round(cta_idle_share_live, 4),
        "returns": cta_hist_rets,
        "returns_dt_hours": cta_hist_dts,
    }
    cta_net_ret = cta_tick_ret - cta_cost_ret + cta_collateral_yield_ret
    new_last_closes = dict(cta_mark_map)
    for coin, w in prev_cta_w.items():
        if abs(as_float(w, 0.0)) > 1e-9 and coin not in new_last_closes:
            preserved_px = as_float(market.live_marks.get(coin)) or as_float(prev_cta_px.get(coin))
            if preserved_px > 0:
                new_last_closes[coin] = preserved_px
    for coin, a_det in cta_snap["assets"].items():
        sig_close = (
            as_float(a_det.get("last_close")) or as_float(prev_cta_px.get(coin)) or as_float(new_last_closes.get(coin))
        )
        if as_float(a_det.get("last_close")) <= 0 and sig_close > 0:
            a_det["last_close"] = round(sig_close, 6)
        mark_val = as_float(cta_mark_map.get(coin)) or as_float(new_last_closes.get(coin)) or sig_close
        a_det["mark_px"] = round(mark_val, 6)
    return CtaValuation(
        cta_state=cta_state,
        prior_cta_net_cost=prior_cta_net_cost,
        prev_cta_w=prev_cta_w,
        prev_cta_px=prev_cta_px,
        cta_alloc_prev=cta_alloc_prev,
        eff_prev_cta_qty=eff_prev_cta_qty,
        cta_tick_ret=cta_tick_ret,
        cta_prev_ref=cta_prev_ref,
        cta_funding_map=cta_funding_map,
        cta_snap=cta_snap,
        cta_reduce_only=cta_reduce_only,
        cta_turnover_cost_ret=cta_turnover_cost_ret,
        signed_prev_w=signed_prev_w,
        cta_funding_ret=cta_funding_ret,
        cta_cost_ret=cta_cost_ret,
        tier0_apr_cta=tier0_apr_cta,
        cta_collateral_yield_ret=cta_collateral_yield_ret,
        cta_hist_rets=cta_hist_rets,
        cta_hist_dts=cta_hist_dts,
        eff_btc_dvol=eff_btc_dvol,
        cta_regime_active=cta_regime_active,
        cta_active_tick=cta_active_tick,
        cta_idle_share_live=cta_idle_share_live,
        cta_net_ret=cta_net_ret,
        new_last_closes=new_last_closes,
    )
