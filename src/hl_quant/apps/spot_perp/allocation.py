from __future__ import annotations

from dataclasses import dataclass

from hl_quant.alpha.carry.spot_perp.borrow import _evaluate_spot_perp_live_borrow, verify_live_borrow_availability
from hl_quant.alpha.carry.spot_perp.models import HOURS_PER_YEAR, SpotPerpOpportunity
from hl_quant.apps.spot_perp.budget import EntryBudget
from hl_quant.apps.spot_perp.context import SpotMarket, SpotSources, SpotTick
from hl_quant.apps.spot_perp.eligibility import EntryTerms
from hl_quant.apps.spot_perp.valuation import SpotBook
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection


@dataclass(slots=True)
class SpotAllocation:
    open_borrow_utilization_pct: float | None
    available_to_deploy: float
    open_borrow_apr: float
    open_ewma24_dir: float
    open_expected_roe: float
    alloc_eq: float
    notional: float
    khype_borrowed_open: float
    perp_margin: float
    open_borrow_rate_source: str | None
    open_borrow_venue: str | None
    open_borrow_verified: bool | None


def size_and_verify_borrow(
    *,
    opp: SpotPerpOpportunity,
    available_to_deploy: float,
    tick: SpotTick,
    sources: SpotSources,
    market: SpotMarket,
    book: SpotBook,
    budget: EntryBudget,
    terms: EntryTerms,
    overflow_only_cap: float | None,
    req_nominal_funding: float | None,
    cap_hurdle_floor: float | None,
) -> SpotAllocation | None:
    alloc_eq = min(terms.slot_eq, available_to_deploy)
    if terms.use_khype_loop_open:
        notional = alloc_eq * terms.eff_cap_eff_open
        own_perp_margin = alloc_eq - notional
        khype_borrowed_open = round(notional * terms.khype_borrowed_ratio, 4)
        perp_margin = own_perp_margin + khype_borrowed_open
    else:
        notional = alloc_eq * terms.cap_eff
        own_perp_margin = alloc_eq - notional
        khype_borrowed_open = 0.0
        perp_margin = own_perp_margin
    open_borrow_apr = float(opp.borrow_apr_pct)
    open_borrow_verified = opp.borrow_verified
    open_borrow_venue = opp.borrow_venue
    open_borrow_rate_source = opp.borrow_rate_source
    open_borrow_utilization_pct = opp.borrow_utilization_pct
    open_ewma24_dir = terms.ewma24_dir_open
    open_expected_roe = terms.expected_roe
    if (
        opp.direction == "reverse"
        and sources.borrow_quotes is None
        and (market.eff_use_live_borrow or market.eff_borrow_reserves is not None)
    ):
        b_open_dec = _evaluate_spot_perp_live_borrow(
            opp.spot_token,
            opp.base_symbol,
            is_proxy_hedge=opp.is_proxy_hedge,
            notional_usd=notional,
            reserves=market.eff_borrow_reserves,
            cfg=tick.cfg,
            now_ms=tick.ts_ms,
        )
        open_borrow_rate_source = b_open_dec.source
        open_borrow_utilization_pct = b_open_dec.utilization_pct
        if b_open_dec.blocked:
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=opp.base_symbol,
                venue="hyperliquid",
                apr_pct=open_expected_roe,
                reason="borrow_liquidity_blocked",
                detail=f"live_borrow_blocked:{b_open_dec.block_reason}",
                direction=opp.direction,
                borrow_apr_pct=float(b_open_dec.borrow_apr_pct),
            )
            return None
        open_borrow_apr = float(b_open_dec.borrow_apr_pct)
        if b_open_dec.source not in {"default_fallback", "stale_fallback", "missing"}:
            open_borrow_verified = True
            open_borrow_venue = b_open_dec.source
    elif opp.direction == "reverse" and (tick.cfg.require_verified_live_borrow or sources.borrow_quotes is not None):
        b_open_ver = verify_live_borrow_availability(
            opp.spot_token,
            required_notional_usd=notional,
            borrow_quotes=sources.borrow_quotes,
            max_quote_age_ms=tick.cfg.max_borrow_quote_age_ms,
            now_ms=tick.ts_ms,
            max_utilization_pct=tick.cfg.max_borrow_utilization_pct,
        )
        if (
            not b_open_ver.verified
            and b_open_ver.reason == "no_borrow_quotes"
            and not opp.is_proxy_hedge
            and opp.spot_token.upper() != opp.base_symbol.upper()
        ):
            b_open_ver = verify_live_borrow_availability(
                opp.base_symbol,
                required_notional_usd=notional,
                borrow_quotes=sources.borrow_quotes,
                max_quote_age_ms=tick.cfg.max_borrow_quote_age_ms,
                now_ms=tick.ts_ms,
                max_utilization_pct=tick.cfg.max_borrow_utilization_pct,
            )
        if not b_open_ver.verified or b_open_ver.borrow_apr_pct is None:
            if tick.cfg.require_verified_live_borrow:
                record_gate_rejection(
                    tick.state,
                    ts_ms=tick.ts_ms,
                    symbol=opp.base_symbol,
                    venue="hyperliquid",
                    apr_pct=open_expected_roe,
                    reason="borrow_liquidity_unverified",
                    detail=f"unverified_live_borrow:{b_open_ver.reason}",
                    direction=opp.direction,
                    borrow_apr_pct=open_borrow_apr,
                )
                return None
        else:
            open_borrow_apr = float(b_open_ver.borrow_apr_pct)
            open_borrow_verified = True
            open_borrow_venue = b_open_ver.venue
            borrow_delta_apr = open_borrow_apr - float(opp.borrow_apr_pct)
            if abs(borrow_delta_apr) > 1e-9:
                open_ewma24_dir = terms.ewma24_dir_open - borrow_delta_apr
                open_eff_opp_apr = terms.eff_opp_apr - borrow_delta_apr
                open_hurdle_nom = (
                    (terms.eff_ewma_hurdle_apr - borrow_delta_apr)
                    if tick.cfg.use_24h_ewma_roe_hurdle
                    else open_eff_opp_apr
                )
                open_expected_roe = open_hurdle_nom * terms.eff_cap_eff_open + terms.col_bonus_apr
                if borrow_delta_apr > 1e-9:
                    open_dir_fund_apr = -float(opp.funding_apr_pct) - open_borrow_apr
                    size_reject_detail: str | None = None
                    if open_dir_fund_apr < tick.cfg.entry_apr_pct and not terms.basis_fast_track_open:
                        size_reject_detail = (
                            f"size_borrow_apr={open_borrow_apr:.2f}%>scanned={opp.borrow_apr_pct:.2f}%,"
                            f"net_apr={open_dir_fund_apr:.2f}%<{tick.cfg.entry_apr_pct:.1f}%"
                        )
                    elif not terms.basis_fast_track_open:
                        eff_carry_h = open_dir_fund_apr / (HOURS_PER_YEAR * 100.0)
                        recalc_pb_h = (terms.rt_cost_bps_hurdle / 1e4) / eff_carry_h if eff_carry_h > 0.0 else None
                        if recalc_pb_h is None or recalc_pb_h > tick.cfg.max_payback_hours:
                            size_reject_detail = (
                                f"size_borrow_apr={open_borrow_apr:.2f}%,payback>{tick.cfg.max_payback_hours:.0f}h"
                            )
                    if size_reject_detail is None:
                        if req_nominal_funding is not None:
                            if open_hurdle_nom < req_nominal_funding:
                                size_reject_detail = (
                                    f"size_borrow_apr={open_borrow_apr:.2f}%,"
                                    f"ewma24={open_hurdle_nom:.2f}%<req_nom={req_nominal_funding:.2f}%"
                                )
                        elif cap_hurdle_floor is not None:
                            if open_expected_roe <= cap_hurdle_floor:
                                size_reject_detail = (
                                    f"size_borrow_apr={open_borrow_apr:.2f}%,"
                                    f"roe={open_expected_roe:.2f}%<=cap_hurdle={cap_hurdle_floor:.2f}%"
                                )
                    if size_reject_detail is None and not terms.basis_fast_track_open:
                        if overflow_only_cap is None:
                            if open_expected_roe < budget.hurdle_apr or (
                                tick.cfg.min_roe_excess_over_reserve_apr_pct > 0.0
                                and open_expected_roe
                                <= max(book.hlp_apr, market.tier0_apr_eff)
                                + tick.cfg.min_roe_excess_over_reserve_apr_pct
                            ):
                                size_reject_detail = (
                                    f"size_borrow_apr={open_borrow_apr:.2f}%,"
                                    f"roe={open_expected_roe:.2f}%<hurdle={budget.hurdle_apr:.2f}%"
                                )
                        elif (
                            tick.cfg.min_roe_excess_over_reserve_apr_pct > 0.0
                            and open_expected_roe <= market.tier0_apr_eff + 1.0
                        ):
                            size_reject_detail = (
                                f"size_borrow_apr={open_borrow_apr:.2f}%,"
                                f"roe={open_expected_roe:.2f}%<=floor={market.tier0_apr_eff + 1.0:.1f}%"
                            )
                    if size_reject_detail is not None:
                        record_gate_rejection(
                            tick.state,
                            ts_ms=tick.ts_ms,
                            symbol=opp.base_symbol,
                            venue="hyperliquid",
                            apr_pct=open_expected_roe,
                            reason="roe_hurdle",
                            detail=size_reject_detail,
                            direction=opp.direction,
                            borrow_apr_pct=open_borrow_apr,
                        )
                        return None

    return SpotAllocation(
        open_borrow_utilization_pct=open_borrow_utilization_pct,
        available_to_deploy=available_to_deploy,
        open_borrow_apr=open_borrow_apr,
        open_ewma24_dir=open_ewma24_dir,
        open_expected_roe=open_expected_roe,
        alloc_eq=alloc_eq,
        notional=notional,
        khype_borrowed_open=khype_borrowed_open,
        perp_margin=perp_margin,
        open_borrow_rate_source=open_borrow_rate_source,
        open_borrow_venue=open_borrow_venue,
        open_borrow_verified=open_borrow_verified,
    )
