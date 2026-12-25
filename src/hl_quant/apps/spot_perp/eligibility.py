from __future__ import annotations

from dataclasses import dataclass

from hl_quant import cross_dex_scanner as cds
from hl_quant.alpha.carry.spot_perp.models import SpotPerpOpportunity
from hl_quant.alpha.carry.spot_perp.sizing import (
    _compute_khype_loop_sizing,
    _effective_liq_guard,
    _is_khype_loop_eligible,
    _is_liquid_pair,
    _PerpMMR,
    _resolve_spot_collateral_apr_pct,
    is_good_settlement_entry_window,
    loop_collateral_token,
    portfolio_margin_haircut,
    resolve_tier_perp_leverage,
)
from hl_quant.apps.spot_perp.budget import EntryBudget
from hl_quant.apps.spot_perp.context import SpotMarket, SpotSources, SpotTick
from hl_quant.apps.spot_perp.market import _resolve_khype_loop_rates, _split_raw_l2_book
from hl_quant.apps.spot_perp.valuation import SpotBook
from hl_quant.common.num import as_float
from hl_quant.hl_telemetry_diagnostics import record_gate_rejection
from hl_quant.persistence_clock import streak_count


@dataclass(slots=True)
class EntryTerms:
    slot_eq: float
    basis_fast_track_open: bool
    boosted_entry_slip: float | None
    cap_eff: float
    cap_lock_mult_open: float
    col_apr_open: float
    col_bonus_apr: float
    cur_sp_streak: int
    eff_cap_eff_open: float
    eff_ewma_hurdle_apr: float
    eff_opp_apr: float
    ewma24_dir_open: float
    expected_roe: float
    hurdle_nominal_apr_open: float
    khype_borrow_apr_open: float
    khype_borrowed_ratio: float
    khype_staking_apr_open: float
    mmr_open: float
    net_col_yield_on_notional: float
    opp_total_net_apr: float
    pm_haircut: float | None  # set for a portfolio-margin entry only
    rt_cost_bps_hurdle: float
    use_khype_loop_open: bool
    use_pm_open: bool


def price_candidate(
    *,
    closed_this_tick: set[str],
    sp_blacklist: set[str],
    opp: SpotPerpOpportunity,
    tick: SpotTick,
    sources: SpotSources,
    market: SpotMarket,
    book: SpotBook,
    budget: EntryBudget,
) -> EntryTerms | None:
    if not opp.eligible:
        if (
            tick.cfg.use_alo_maker_execution
            and opp.base_symbol not in book.positions
            and opp.base_symbol not in closed_this_tick
            and ("invalid_book" in opp.reject_reason or "crossed_book" in opp.reject_reason)
        ):
            detail_r = "invalid_book" if "invalid_book" in opp.reject_reason else "crossed_book"
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=opp.base_symbol,
                venue="hyperliquid",
                apr_pct=opp.net_deposit_apr_pct,
                reason="l2_slip",
                detail=detail_r,
                direction=opp.direction,
                borrow_apr_pct=opp.borrow_apr_pct,
            )
        elif (
            tick.cfg.require_verified_live_borrow
            and opp.direction == "reverse"
            and opp.base_symbol not in book.positions
            and opp.base_symbol not in closed_this_tick
            and "unverified_live_borrow:" in opp.reject_reason
        ):
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=opp.base_symbol,
                venue="hyperliquid",
                apr_pct=opp.net_deposit_apr_pct,
                reason="borrow_liquidity_unverified",
                detail=opp.reject_reason,
                direction=opp.direction,
                borrow_apr_pct=opp.borrow_apr_pct,
            )
        return None
    if opp.base_symbol in book.positions or opp.base_symbol in closed_this_tick:
        return None
    if opp.base_symbol.strip().upper() in sp_blacklist:
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=opp.base_symbol,
            venue="hyperliquid",
            apr_pct=opp.net_deposit_apr_pct,
            reason="blocked_coin",
            detail="blacklisted_coin",
            direction=opp.direction,
            borrow_apr_pct=opp.borrow_apr_pct,
        )
        return None
    ewma_ent_rec_ft = book.ewma_entry_map.get(opp.base_symbol)
    ewma_ent_raw_ft = (
        float(ewma_ent_rec_ft["val"])
        if isinstance(ewma_ent_rec_ft, dict) and ewma_ent_rec_ft.get("val") is not None
        else opp.funding_apr_pct
    )
    ewma_ent_samples_ft = int(ewma_ent_rec_ft.get("samples", 1)) if isinstance(ewma_ent_rec_ft, dict) else 1
    ewma_ent_dir_ft = -ewma_ent_raw_ft - opp.borrow_apr_pct if opp.direction == "reverse" else ewma_ent_raw_ft
    dir_mark_ft = -opp.mark_basis_bps if opp.direction == "reverse" else opp.mark_basis_bps
    live_dir_ft = (-opp.funding_apr_pct - opp.borrow_apr_pct) if opp.direction == "reverse" else opp.funding_apr_pct
    high_funding_fast_track = (
        not opp.is_proxy_hedge and live_dir_ft >= 25.0 and ewma_ent_dir_ft >= 20.0 and dir_mark_ft >= 0.0
    )
    cur_sp_streak = streak_count(budget.clean_streaks.get(opp.base_symbol))
    bluechip_soft_starter = (
        tick.cfg.enable_bluechip_soft_starter
        and tick.cfg.use_tier_based_leverage
        and opp.direction == "forward"
        and not opp.is_proxy_hedge
        and not opp.only_isolated
        and _is_liquid_pair(opp.base_symbol, tick.cfg)
        and cur_sp_streak >= 1
        and live_dir_ft >= tick.cfg.entry_apr_pct
        and ewma_ent_dir_ft >= tick.cfg.entry_apr_pct
        and dir_mark_ft >= 0.0
    )
    req_sp_streak = 1 if (high_funding_fast_track or bluechip_soft_starter) else tick.cfg.min_clean_streak
    is_bluechip_starter_entry = bool(
        bluechip_soft_starter and not high_funding_fast_track and cur_sp_streak < tick.cfg.min_clean_streak
    )
    if cur_sp_streak < req_sp_streak:
        record_gate_rejection(
            tick.state,
            ts_ms=tick.ts_ms,
            symbol=opp.base_symbol,
            venue="hyperliquid",
            apr_pct=opp.net_deposit_apr_pct,
            reason="persistence",
            detail=f"streak={cur_sp_streak}",
            direction=opp.direction,
            borrow_apr_pct=opp.borrow_apr_pct,
        )
        return None

    # F10: Per-coin pre-settlement (< 45m before :00) 4-6h EWMA confirmation filter
    if tick.cfg.enforce_settlement_window and tick.cfg.enforce_pre_settlement_ewma_filter:
        ewma_ent_rec = book.ewma_entry_map.get(opp.base_symbol)
        ewma_ent_raw = (
            float(ewma_ent_rec["val"])
            if isinstance(ewma_ent_rec, dict) and ewma_ent_rec.get("val") is not None
            else opp.funding_apr_pct
        )
        ewma_ent_samples = int(ewma_ent_rec.get("samples", 1)) if isinstance(ewma_ent_rec, dict) else 1
        ewma_ent_dir = -ewma_ent_raw - opp.borrow_apr_pct if opp.direction == "reverse" else ewma_ent_raw
        ewma_confirmed = (
            ewma_ent_samples >= max(1, int(tick.cfg.min_ewma_entry_samples)) and ewma_ent_dir >= tick.cfg.entry_apr_pct
        )
        if not is_good_settlement_entry_window(
            tick.ts_ms,
            ewma_confirmed=ewma_confirmed,
            pre_settlement_block_minutes=tick.cfg.pre_settlement_block_minutes,
        ):
            record_gate_rejection(
                tick.state,
                ts_ms=tick.ts_ms,
                symbol=opp.base_symbol,
                venue="hyperliquid",
                apr_pct=opp.net_deposit_apr_pct,
                reason="ewma_gate",
                detail=f"pre_settlement_ewma={ewma_ent_dir:.1f}%,n={ewma_ent_samples}",
                direction=opp.direction,
                borrow_apr_pct=opp.borrow_apr_pct,
            )
            return None

    slot_eq = tick.cfg.slot_equity_usd
    if is_bluechip_starter_entry:
        slot_eq *= max(0.25, min(1.0, float(tick.cfg.bluechip_soft_starter_scale)))
    if opp.is_proxy_hedge:
        slot_eq *= tick.cfg.proxy_slot_scale
    if opp.only_isolated:
        slot_eq *= tick.cfg.isolated_slot_scale
    is_squeeze_open = opp.base_symbol.upper() in tick.squeeze_coins
    eff_lev_open = resolve_tier_perp_leverage(
        opp.asset_tier, tick.cfg, max_leverage=opp.max_leverage, base_symbol=opp.base_symbol
    )
    if is_squeeze_open:
        eff_lev_open = min(eff_lev_open, 1.25)

    pm_haircut = portfolio_margin_haircut(opp.spot_token, tick.cfg)
    use_pm_open = bool(
        tick.cfg.enable_portfolio_margin
        and pm_haircut is not None
        and opp.direction != "reverse"
        and not opp.only_isolated
        and not opp.is_proxy_hedge
        and not is_squeeze_open
    )
    pm_buf_share = max(0.02, min(0.50, float(tick.cfg.portfolio_margin_buffer_share)))
    if use_pm_open:
        cap_eff = 1.0 / (1.0 + pm_buf_share)
    else:
        cap_eff = eff_lev_open / (eff_lev_open + 1.0)

    mmr_open = _PerpMMR(opp.max_leverage)
    _eff_max_lev_open, req_min_liq_open = _effective_liq_guard(opp.base_symbol, is_squeeze_open, tick.cfg)
    est_one_way_bps_open = (
        float(opp.alo_effective_cost_bps)
        if (tick.cfg.use_alo_maker_execution and opp.alo_effective_cost_bps is not None)
        else (tick.cfg.one_way_fee_bps + (float(opp.entry_l2_slip_bps) if opp.entry_l2_slip_bps is not None else 3.0))
    )
    if not use_pm_open and (tick.cfg.use_tier_based_leverage or eff_lev_open > 2.5):
        req_r_liq = mmr_open + ((req_min_liq_open + 0.5) / 100.0) * (1.0 + mmr_open) + est_one_way_bps_open / 1e4
        if req_r_liq >= 0.99:
            return None
        if (1.0 / max(eff_lev_open, 1.0)) < req_r_liq:
            eff_lev_open = min(eff_lev_open, max(1.0, (1.0 / req_r_liq) - 1e-4))
            cap_eff = eff_lev_open / (eff_lev_open + 1.0)

    boosted_entry_slip: float | None = None
    if (
        tick.cfg.high_conviction_slot_scale > 1.0
        and not opp.is_proxy_hedge
        and not opp.only_isolated
        and opp.funding_apr_pct >= 20.0
        and opp.entry_l2_slip_bps is not None
        and opp.entry_l2_slip_bps <= 2.0
    ):
        candidate_slot_eq = min(budget.cur_equity * 0.22, slot_eq * tick.cfg.high_conviction_slot_scale)
        boosted_clip_usd = candidate_slot_eq * cap_eff
        if sources.book_fetcher is not None or sources.http_client is not None:
            try:
                pb, pa = _split_raw_l2_book(market.get_book(opp.base_symbol))
                sb, sa = _split_raw_l2_book(market.get_book(opp.spot_pair))
                _b_exec, b_entry, b_full_ok = cds.compute_executable_cross_dex_entry_bps(
                    pb, pa, sb, sa, short_hl=(opp.direction != "reverse"), clip_usd=boosted_clip_usd
                )
                if b_full_ok and b_entry is not None and b_entry <= tick.cfg.max_l2_slip_bps:
                    slot_eq = candidate_slot_eq
                    boosted_entry_slip = b_entry
            except Exception:
                pass
    if (
        tick.cfg.slow_payback_slot_scale < 1.0
        and opp.payback_hours is not None
        and opp.payback_hours > tick.cfg.fast_payback_hours
    ):
        slot_eq *= max(0.25, tick.cfg.slow_payback_slot_scale)

    use_khype_loop_open = _is_khype_loop_eligible(
        opp.base_symbol,
        opp.spot_token,
        tick.cfg,
        direction=opp.direction,
        use_portfolio_margin=use_pm_open,
        only_isolated=opp.only_isolated,
        is_proxy_hedge=opp.is_proxy_hedge,
    )
    col_apr_open = _resolve_spot_collateral_apr_pct(
        opp.base_symbol,
        loop_collateral_token(opp.spot_token, khype_loop=use_khype_loop_open),
        market.ys_inputs,
        tick.cfg,
        direction=opp.direction,
    )
    khype_own_margin_ratio = 0.0
    khype_borrowed_ratio = 0.0
    khype_staking_apr_open = col_apr_open
    khype_borrow_apr_open = 0.0
    net_col_yield_on_notional = col_apr_open
    if use_khype_loop_open:
        khype_own_margin_ratio, khype_borrowed_ratio, cap_lock_mult_open = _compute_khype_loop_sizing(
            eff_lev_open,
            max_ltv=tick.cfg.khype_loop_max_ltv,
            own_margin_floor=tick.cfg.khype_loop_own_margin_floor,
        )
        k_stake_r, k_borrow_r = _resolve_khype_loop_rates(market.ys_inputs, tick.cfg, market.eff_data_root)
        khype_staking_apr_open = col_apr_open if col_apr_open > 0.0 else k_stake_r
        khype_borrow_apr_open = k_borrow_r
        net_col_yield_on_notional = khype_staking_apr_open - khype_borrowed_ratio * khype_borrow_apr_open
        eff_cap_eff_open = 1.0 / cap_lock_mult_open
    else:
        eff_cap_eff_open = cap_eff
        cap_lock_mult_open = 1.0 / max(eff_cap_eff_open, 1e-6)

    col_bonus_apr = net_col_yield_on_notional * eff_cap_eff_open
    opp_total_net_apr = opp.net_deposit_apr_pct + col_bonus_apr
    opp_cap_eff = (opp.capital_efficiency_pct / 100.0) if opp.capital_efficiency_pct > 0 else eff_cap_eff_open
    eff_opp_apr = (opp.net_deposit_apr_pct / opp_cap_eff) if opp_cap_eff > 0 else 0.0

    ewma24_rec_open = book.ewma_24h_map.get(opp.base_symbol)
    ewma24_raw_open = (
        as_float(ewma24_rec_open.get("val"), opp.funding_apr_pct)
        if isinstance(ewma24_rec_open, dict)
        else opp.funding_apr_pct
    )
    ewma24_dir_open = (-ewma24_raw_open - opp.borrow_apr_pct) if opp.direction == "reverse" else ewma24_raw_open
    if opp.is_proxy_hedge:
        ewma24_dir_open = ewma24_dir_open - tick.cfg.proxy_apr_discount_pct
    eff_ewma_hurdle_apr = (
        max(ewma24_dir_open, 0.5 * ewma_ent_dir_ft + 0.5 * ewma24_dir_open)
        if (high_funding_fast_track and ewma_ent_samples_ft >= 2)
        else ewma24_dir_open
    )
    hurdle_nominal_apr_open = eff_ewma_hurdle_apr if tick.cfg.use_24h_ewma_roe_hurdle else eff_opp_apr
    expected_roe = hurdle_nominal_apr_open * eff_cap_eff_open + col_bonus_apr

    # F14 + Audit 0ded5a8: Exact Locked Capital ROE Entry Hurdle (24h EWMA when enabled)
    rt_cost_bps_hurdle = (
        2.0 * float(opp.alo_effective_cost_bps)
        if (tick.cfg.use_alo_maker_execution and opp.alo_effective_cost_bps is not None)
        else 2.0 * est_one_way_bps_open
    )
    dir_mark_open = -opp.mark_basis_bps if opp.direction == "reverse" else opp.mark_basis_bps
    cred_basis_open = (
        cds.credited_entry_basis_bps(opp.exec_basis_bps, dir_mark_open) if opp.exec_basis_bps is not None else None
    )
    basis_fast_track_open = (
        not tick.cfg.use_24h_ewma_roe_hurdle
        and tick.cfg.positive_basis_fast_track_cover_ratio > 0.0
        and not opp.is_proxy_hedge
        and eff_opp_apr >= 0.0
        and cred_basis_open is not None
        and cred_basis_open >= tick.cfg.positive_basis_fast_track_cover_ratio * max(rt_cost_bps_hurdle, 1.0)
    )

    return EntryTerms(
        slot_eq=slot_eq,
        basis_fast_track_open=basis_fast_track_open,
        boosted_entry_slip=boosted_entry_slip,
        cap_eff=cap_eff,
        cap_lock_mult_open=cap_lock_mult_open,
        col_apr_open=col_apr_open,
        col_bonus_apr=col_bonus_apr,
        cur_sp_streak=cur_sp_streak,
        eff_cap_eff_open=eff_cap_eff_open,
        eff_ewma_hurdle_apr=eff_ewma_hurdle_apr,
        eff_opp_apr=eff_opp_apr,
        ewma24_dir_open=ewma24_dir_open,
        expected_roe=expected_roe,
        hurdle_nominal_apr_open=hurdle_nominal_apr_open,
        khype_borrow_apr_open=khype_borrow_apr_open,
        khype_borrowed_ratio=khype_borrowed_ratio,
        khype_staking_apr_open=khype_staking_apr_open,
        mmr_open=mmr_open,
        net_col_yield_on_notional=net_col_yield_on_notional,
        opp_total_net_apr=opp_total_net_apr,
        pm_haircut=pm_haircut if use_pm_open else None,
        rt_cost_bps_hurdle=rt_cost_bps_hurdle,
        use_khype_loop_open=use_khype_loop_open,
        use_pm_open=use_pm_open,
    )
