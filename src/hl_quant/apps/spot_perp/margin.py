from __future__ import annotations

import math
from typing import Any

from hl_quant.alpha.carry.spot_perp.sizing import (
    _effective_liq_guard,
    _PerpMMR,
    _pos_net_equity,
    _pos_spot_equity,
    portfolio_margin_haircut,
    resolve_tier_perp_leverage,
)
from hl_quant.apps.spot_perp.context import SpotTick
from hl_quant.apps.spot_perp.valuation import SpotBook
from hl_quant.common.num import as_float


def _margin_guard(base: str, pos: dict[str, Any], *, tick: SpotTick) -> tuple[float, float, float, float]:
    """``(max leverage, min liquidation distance %, margin for that distance, target margin)`` of the short leg."""
    perp_ntl = float(pos.get("perp_notional_usd", 0.0))
    mmr = _PerpMMR(pos.get("max_leverage", 10))
    is_squeeze = base.upper() in tick.squeeze_coins
    max_lev, min_liq_dist = _effective_liq_guard(base, is_squeeze, tick.cfg)
    target_lev = resolve_tier_perp_leverage(
        str(pos.get("asset_tier") or "Crypto - Small/Meme"),
        tick.cfg,
        max_leverage=int(pos.get("max_leverage") or 10),
        base_symbol=base,
    )
    if is_squeeze:
        target_lev = min(target_lev, 1.25)
    min_margin_for_liq = perp_ntl * (mmr + (min_liq_dist / 100.0) * (1.0 + mmr))
    return max_lev, min_liq_dist, min_margin_for_liq, max(perp_ntl / max(target_lev, 1.0), min_margin_for_liq)


def _move_to_own_margin(base: str, pos: dict[str, Any], *, tick: SpotTick, book: SpotBook, hlp_floor_usd: float) -> None:
    """Fund a short that was opened against a spot token HyperCore does not take as collateral.

    Until 25 December 2026 the book counted 85% of any spot leg as margin. The exchange never offered that, so the
    pair gets its own margin from free cash (and from the idle cash parked in HLP above ``hlp_floor_usd``) once
    instead of being liquidated for the book's accounting error.
    """
    perp_ntl = float(pos.get("perp_notional_usd", 0.0))
    mmr = _PerpMMR(pos.get("max_leverage", 10))
    _, _, _, target_margin = _margin_guard(base, pos, tick=tick)
    need = max(0.0, target_margin - float(pos["perp_margin_usd"]))
    if tick.cfg.enable_idle_hlp_sweep:
        released = max(0.0, min(book.hlp_usd - hlp_floor_usd, need - book.free_cash))
        book.hlp_usd = round(book.hlp_usd - released, 4)
        book.free_cash = round(book.free_cash + released, 4)
    topup = min(need, max(0.0, book.free_cash))
    margin = round(float(pos["perp_margin_usd"]) + topup, 4)
    book.free_cash = round(book.free_cash - topup, 4)
    pos.update(
        portfolio_margin=False,
        pm_collateral_haircut=0.0,
        pm_collateral_credit_usd=0.0,
        perp_margin_usd=margin,
        margin_locked_usd=round(max(0.0, margin), 4),
        capital_lock_multiplier=round(
            (_pos_spot_equity(pos) + max(0.0, margin)) / max(as_float(pos.get("spot_notional_usd"), 0.0), 1.0), 4
        ),
        effective_perp_leverage=round(perp_ntl / max(margin, 1.0), 3),
        perp_liq_distance_pct=round(max(0.0, (margin / max(perp_ntl, 1.0) - mmr) / (1.0 + mmr) * 100.0), 2),
    )
    if topup > 0.0:
        tick.state["rebalances_count"] = int(tick.state.get("rebalances_count", 0)) + 1
        book.trade_rows.append(
            {
                "tick_ms": tick.ts_ms,
                "observed_at_utc": tick.obs_utc,
                "action": "MARGIN_TOPUP",
                "base_symbol": base,
                "spot_pair": pos["spot_pair"],
                "notional_usd": round(topup, 2),
                "funding_apr_pct": pos.get("live_funding_apr_pct", 0.0),
                "cost_usd": 0.0,
                "reason": "spot_is_not_pm_collateral",
            }
        )


def rebalance_margin(*, tick: SpotTick, book: SpotBook) -> None:
    # 3. Auto-rebalance perp margin if a sharp rally erodes short-perp margin beyond max_perp_leverage,
    # but NEVER resurrect an already-liquidated position (check maintenance margin BEFORE MARGIN_TOPUP).
    if not book.nav_guard_triggered:
        cur_eq_step3 = sum(_pos_net_equity(p) for p in book.positions.values()) + book.hlp_usd + book.free_cash
        base_target_hlp_step3 = cur_eq_step3 * min(tick.cfg.hlp_reserve_share, tick.cfg.max_hlp_reserve_share)
        for base, pos in list(book.positions.items()):
            mmr_pre = _PerpMMR(pos.get("max_leverage", 10))
            perp_ntl = float(pos.get("perp_notional_usd", 0.0))
            is_rev_pos = pos.get("direction") == "reverse"
            if pos.get("portfolio_margin") and portfolio_margin_haircut(pos.get("spot_token"), tick.cfg) is None:
                _move_to_own_margin(base, pos, tick=tick, book=book, hlp_floor_usd=base_target_hlp_step3)
            is_pm_pos = bool(pos.get("portfolio_margin")) and not is_rev_pos
            if is_pm_pos:
                hc_pre = float(pos.get("pm_collateral_haircut", tick.cfg.portfolio_margin_collateral_haircut))
                pm_credit_pre = float(pos.get("spot_notional_usd", 0.0)) * (1.0 - hc_pre)
                eff_margin_pre = float(pos.get("perp_margin_usd", 0.0)) + pm_credit_pre
            else:
                pm_credit_pre = 0.0
                eff_margin_pre = float(pos.get("perp_margin_usd", 0.0))
            spot_liq_breached_pre = is_rev_pos and (
                _pos_spot_equity(pos) <= float(pos.get("spot_notional_usd", 0.0)) * mmr_pre
            )
            if (
                eff_margin_pre <= perp_ntl * mmr_pre
                or float(pos.get("perp_liq_distance_pct", 100.0)) <= 0.0
                or spot_liq_breached_pre
            ):
                # Already breached maintenance margin -> let Step 4 liquidate rather than rescuing post-hoc.
                continue

            eff_lev = float(pos.get("effective_perp_leverage", 0.0))
            liq_dist = float(pos.get("perp_liq_distance_pct", 100.0))
            is_squeeze = base.upper() in tick.squeeze_coins
            eff_max_lev, req_min_liq_dist, min_margin_for_liq, target_margin = _margin_guard(base, pos, tick=tick)

            # F17: Internal zero-fee two-leg margin rebalance for Reverse Carry (short spot + long perp)
            if is_rev_pos and perp_ntl > 0.0:
                spot_col_cur = _pos_spot_equity(pos)
                spot_ntl_cur = float(pos.get("spot_notional_usd", 0.0))
                min_spot_col_floor = spot_ntl_cur * max(0.50, mmr_pre + (req_min_liq_dist / 100.0) * (1.0 + mmr_pre))
                if spot_col_cur < min_spot_col_floor:
                    excess_perp = max(0.0, float(pos["perp_margin_usd"]) - target_margin)
                    spot_need = max(0.0, spot_ntl_cur - spot_col_cur)
                    xfer = min(excess_perp, spot_need)
                    if xfer > 1.0:
                        pos["perp_margin_usd"] = round(float(pos["perp_margin_usd"]) - xfer, 4)
                        pos["spot_collateral_usd"] = round(spot_col_cur + xfer, 4)
                        pos["effective_perp_leverage"] = round(perp_ntl / max(pos["perp_margin_usd"], 1.0), 3)
                        pos["perp_liq_distance_pct"] = round(
                            max(0.0, (pos["perp_margin_usd"] / max(perp_ntl, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                            2,
                        )
                        eff_lev = float(pos["effective_perp_leverage"])
                        liq_dist = float(pos["perp_liq_distance_pct"])
                        tick.state["rebalances_count"] = int(tick.state.get("rebalances_count", 0)) + 1
                elif float(pos["perp_margin_usd"]) < target_margin and spot_col_cur > spot_ntl_cur * 1.05:
                    excess_spot = max(0.0, spot_col_cur - spot_ntl_cur)
                    perp_need = max(0.0, target_margin - float(pos["perp_margin_usd"]))
                    xfer = min(excess_spot, perp_need)
                    if xfer > 1.0:
                        pos["spot_collateral_usd"] = round(spot_col_cur - xfer, 4)
                        pos["perp_margin_usd"] = round(float(pos["perp_margin_usd"]) + xfer, 4)
                        pos["effective_perp_leverage"] = round(perp_ntl / max(pos["perp_margin_usd"], 1.0), 3)
                        pos["perp_liq_distance_pct"] = round(
                            max(0.0, (pos["perp_margin_usd"] / max(perp_ntl, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                            2,
                        )
                        eff_lev = float(pos["effective_perp_leverage"])
                        liq_dist = float(pos["perp_liq_distance_pct"])
                        tick.state["rebalances_count"] = int(tick.state.get("rebalances_count", 0)) + 1

            # H2: Composite kHYPE / HyperLend CDP LTV repayment & liquidation guard on sharp HYPE drawdowns.
            khype_borrowed_cur = max(0.0, as_float(pos.get("khype_borrowed_margin_usd"), 0.0))
            spot_ntl_cur_k = float(pos.get("spot_notional_usd", 0.0))
            if bool(pos.get("khype_collateral_loop")) and khype_borrowed_cur > 0.0 and not is_rev_pos:
                cur_cdp_ltv = (khype_borrowed_cur / spot_ntl_cur_k) if spot_ntl_cur_k > 1e-6 else float("inf")
                pos["khype_cdp_ltv"] = round(cur_cdp_ltv, 4) if math.isfinite(cur_cdp_ltv) else 999.0
                if cur_cdp_ltv > tick.cfg.khype_loop_repay_ltv:
                    target_debt = max(0.0, spot_ntl_cur_k * tick.cfg.khype_loop_max_ltv)
                    repay_need = max(0.0, khype_borrowed_cur - target_debt)
                    repaid_total = 0.0
                    # 1) Withdraw excess short-perp margin above safe target_margin (equity-conserving)
                    excess_perp_for_repay = max(0.0, float(pos.get("perp_margin_usd", 0.0)) - target_margin)
                    repay_from_perp = min(repay_need, excess_perp_for_repay)
                    if repay_from_perp > 1e-4:
                        pos["perp_margin_usd"] = round(float(pos["perp_margin_usd"]) - repay_from_perp, 4)
                        khype_borrowed_cur = round(max(0.0, khype_borrowed_cur - repay_from_perp), 4)
                        repay_need = max(0.0, repay_need - repay_from_perp)
                        repaid_total += repay_from_perp
                    # 2) Top-up repayment from free_cash (and excess idle HLP if enabled, equity-conserving)
                    if repay_need > 1e-4:
                        if (
                            repay_need > book.free_cash
                            and tick.cfg.enable_idle_hlp_sweep
                            and book.hlp_usd > base_target_hlp_step3
                        ):
                            hlp_rel_k = min(book.hlp_usd - base_target_hlp_step3, repay_need - book.free_cash)
                            if hlp_rel_k > 0.0:
                                book.hlp_usd = round(book.hlp_usd - hlp_rel_k, 4)
                                book.free_cash = round(book.free_cash + hlp_rel_k, 4)
                        repay_from_cash = min(repay_need, max(0.0, book.free_cash))
                        if repay_from_cash > 1e-4:
                            book.free_cash = round(book.free_cash - repay_from_cash, 4)
                            khype_borrowed_cur = round(max(0.0, khype_borrowed_cur - repay_from_cash), 4)
                            repay_need = max(0.0, repay_need - repay_from_cash)
                            repaid_total += repay_from_cash
                    if repaid_total > 1e-4:
                        pos["khype_borrowed_margin_usd"] = khype_borrowed_cur
                        new_eff_m_k = float(pos["perp_margin_usd"]) + pm_credit_pre
                        pos["effective_perp_leverage"] = round(perp_ntl / max(new_eff_m_k, 1.0), 3)
                        pos["perp_liq_distance_pct"] = round(
                            max(0.0, (new_eff_m_k / max(perp_ntl, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                            2,
                        )
                        pos["margin_locked_usd"] = round(
                            max(0.0, float(pos["perp_margin_usd"]) - khype_borrowed_cur), 4
                        )
                        eff_lev = float(pos["effective_perp_leverage"])
                        liq_dist = float(pos["perp_liq_distance_pct"])
                        tick.state["rebalances_count"] = int(tick.state.get("rebalances_count", 0)) + 1
                        book.trade_rows.append(
                            {
                                "tick_ms": tick.ts_ms,
                                "observed_at_utc": tick.obs_utc,
                                "action": "KHYPE_CDP_REPAY",
                                "base_symbol": base,
                                "spot_pair": pos["spot_pair"],
                                "notional_usd": round(repaid_total, 2),
                                "funding_apr_pct": pos.get("live_funding_apr_pct", 0.0),
                                "cost_usd": 0.0,
                                "reason": f"khype_cdp_ltv>{tick.cfg.khype_loop_repay_ltv:.2f}",
                            }
                        )
                    new_cdp_ltv = (khype_borrowed_cur / spot_ntl_cur_k) if spot_ntl_cur_k > 1e-6 else float("inf")
                    pos["khype_cdp_ltv"] = round(new_cdp_ltv, 4) if math.isfinite(new_cdp_ltv) else 999.0
                    pos["capital_lock_multiplier"] = round(
                        (_pos_spot_equity(pos) + max(0.0, float(pos["perp_margin_usd"]) - khype_borrowed_cur))
                        / max(spot_ntl_cur_k, 1.0),
                        4,
                    )
                    if new_cdp_ltv >= tick.cfg.khype_loop_liq_ltv:
                        pos["_khype_cdp_force_close"] = "khype_cdp_ltv_liquidation_guard"

            pm_var_shortfall = (
                max(
                    0.0,
                    perp_ntl * max(0.02, float(tick.cfg.portfolio_margin_buffer_share)) - float(pos["perp_margin_usd"]),
                )
                if (is_pm_pos and float(pos["perp_margin_usd"]) < 0.0)
                else 0.0
            )
            if eff_lev > eff_max_lev or liq_dist < req_min_liq_dist or pm_var_shortfall > 1.0:
                if is_pm_pos:
                    eff_shortfall = max(0.0, target_margin - eff_margin_pre, pm_var_shortfall)
                else:
                    eff_shortfall = max(0.0, target_margin - float(pos["perp_margin_usd"]))
                reason_tag = (
                    "upside_squeeze_50pct_floor"
                    if is_squeeze
                    else (
                        f"liq_dist<{req_min_liq_dist:.0f}%"
                        if liq_dist < req_min_liq_dist
                        else ("pm_variation_margin" if pm_var_shortfall > 1.0 else f"perp_lev>{eff_max_lev:.1f}x")
                    )
                )
                if tick.cfg.auto_top_up_margin:
                    if (
                        eff_shortfall > book.free_cash
                        and tick.cfg.enable_idle_hlp_sweep
                        and book.hlp_usd > base_target_hlp_step3
                    ):
                        hlp_rel = min(book.hlp_usd - base_target_hlp_step3, eff_shortfall - book.free_cash)
                        if hlp_rel > 0.0:
                            book.hlp_usd = round(book.hlp_usd - hlp_rel, 4)
                            book.free_cash = round(book.free_cash + hlp_rel, 4)
                    topup = min(eff_shortfall, max(0.0, book.free_cash))
                    if topup > 1.0:
                        pos["perp_margin_usd"] = round(float(pos["perp_margin_usd"]) + topup, 4)
                        book.free_cash = round(book.free_cash - topup, 4)
                        new_eff_m = float(pos["perp_margin_usd"]) + pm_credit_pre
                        pos["effective_perp_leverage"] = round(perp_ntl / max(new_eff_m, 1.0), 3)
                        pos["perp_liq_distance_pct"] = round(
                            max(0.0, (new_eff_m / max(perp_ntl, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                            2,
                        )
                        tick.state["rebalances_count"] = int(tick.state.get("rebalances_count", 0)) + 1
                        book.trade_rows.append(
                            {
                                "tick_ms": tick.ts_ms,
                                "observed_at_utc": tick.obs_utc,
                                "action": "MARGIN_TOPUP",
                                "base_symbol": base,
                                "spot_pair": pos["spot_pair"],
                                "notional_usd": round(topup, 2),
                                "funding_apr_pct": pos.get("live_funding_apr_pct", 0.0),
                                "cost_usd": 0.0,
                                "reason": reason_tag,
                            }
                        )
                # If free cash was insufficient to restore the liquidation-distance floor, deleverage proportionally
                if float(pos.get("perp_liq_distance_pct", 100.0)) + 1e-6 < req_min_liq_dist and min_margin_for_liq > 0:
                    cur_margin = float(pos["perp_margin_usd"])
                    cur_eff_margin = cur_margin + pm_credit_pre
                    req_ratio = mmr_pre + (req_min_liq_dist / 100.0) * (1.0 + mmr_pre)
                    fee_rate = (tick.cfg.one_way_fee_bps + 3.0) / 1e4
                    spot_col_old = _pos_spot_equity(pos)
                    spot_ntl_old = float(pos["spot_notional_usd"])
                    if is_pm_pos:
                        net_release_usd = spot_col_old - perp_ntl * fee_rate
                        num = cur_margin + net_release_usd
                        denom = (req_ratio + 1e-6) * perp_ntl + net_release_usd - pm_credit_pre
                        if net_release_usd <= 0.0 or denom <= 0.0 or num <= 0.0:
                            pos["_deleverage_force_close"] = f"deleverage_unrecoverable_{reason_tag}"
                            scale = 0.0
                        else:
                            scale = num / denom
                    else:
                        new_perp_ntl_np = cur_eff_margin / max(req_ratio, 1e-6)
                        scale = new_perp_ntl_np / max(perp_ntl, 1.0)
                        if scale <= 0.0:
                            pos["_deleverage_force_close"] = f"deleverage_unrecoverable_{reason_tag}"
                    if 0.0 < scale < 1.0 - 1e-6:
                        new_spot_col = round(spot_col_old * scale, 4)
                        new_spot_ntl = round(spot_ntl_old * scale, 4)
                        new_perp_ntl_r = round(perp_ntl * scale, 4)
                        reduce_ntl = max(0.0, perp_ntl - new_perp_ntl_r)
                        exit_cost = reduce_ntl * fee_rate
                        khype_b_old = max(0.0, as_float(pos.get("khype_borrowed_margin_usd"), 0.0))
                        khype_b_new = round(khype_b_old * scale, 4)
                        khype_repay = max(0.0, khype_b_old - khype_b_new)
                        raw_freed = spot_col_old - new_spot_col - khype_repay - exit_cost
                        pos["qty"] = float(pos["qty"]) * scale
                        pos["spot_notional_usd"] = new_spot_ntl
                        pos["spot_collateral_usd"] = new_spot_col
                        pos["perp_notional_usd"] = new_perp_ntl_r
                        if khype_b_old > 0.0:
                            pos["khype_borrowed_margin_usd"] = khype_b_new
                            pos["khype_cdp_ltv"] = round(khype_b_new / max(new_spot_ntl, 1.0), 4)
                        if is_pm_pos:
                            hc_pre = float(
                                pos.get("pm_collateral_haircut", tick.cfg.portfolio_margin_collateral_haircut)
                            )
                            pm_credit_new = new_spot_ntl * (1.0 - hc_pre)
                            pos["pm_collateral_credit_usd"] = round(pm_credit_new, 4)
                            buf_share = max(0.02, float(tick.cfg.portfolio_margin_buffer_share))
                            target_perp_after = max(
                                buf_share * new_perp_ntl_r,
                                req_ratio * new_perp_ntl_r - pm_credit_new,
                            )
                            perp_deficit = max(0.0, target_perp_after - cur_margin)
                            to_perp = min(max(0.0, raw_freed), perp_deficit)
                            to_free = raw_freed - to_perp
                            pos["perp_margin_usd"] = round(cur_margin + to_perp, 4)
                            cur_eff_margin = float(pos["perp_margin_usd"]) + pm_credit_new
                        else:
                            to_free = raw_freed
                            cur_eff_margin = cur_margin
                        pos["cum_cost_usd"] = round(float(pos.get("cum_cost_usd", 0.0)) + exit_cost, 4)
                        pos["effective_perp_leverage"] = round(new_perp_ntl_r / max(cur_eff_margin, 1.0), 3)
                        pos["perp_liq_distance_pct"] = round(
                            max(0.0, (cur_eff_margin / max(new_perp_ntl_r, 1.0) - mmr_pre) / (1.0 + mmr_pre) * 100.0),
                            2,
                        )
                        book.tick_costs_usd += exit_cost
                        book.free_cash = round(book.free_cash + to_free, 4)
                        tick.state["rebalances_count"] = int(tick.state.get("rebalances_count", 0)) + 1
                        book.trade_rows.append(
                            {
                                "tick_ms": tick.ts_ms,
                                "observed_at_utc": tick.obs_utc,
                                "action": "DELEVERAGE",
                                "base_symbol": base,
                                "spot_pair": pos["spot_pair"],
                                "notional_usd": round(reduce_ntl, 2),
                                "funding_apr_pct": pos.get("live_funding_apr_pct", 0.0),
                                "cost_usd": round(exit_cost, 2),
                                "reason": f"deleverage_{reason_tag}",
                            }
                        )
                        if is_pm_pos and float(pos.get("perp_liq_distance_pct", 100.0)) + 1e-6 < req_min_liq_dist:
                            pos["_deleverage_force_close"] = f"deleverage_shortfall_{reason_tag}"
